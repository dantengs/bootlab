"""Benchmark sampling, exit status and the solver timings used for scheduling."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bootlab import bench, benchrun, layout  # noqa: E402


def table(*rows):
    return "".join(f"{i} {t} 1e+20 +1.0 -1.0\n" for i, t in rows)


class BenchDriver(unittest.TestCase):
    def test_sampler_interrupts_wait_before_join_even_on_error(self):
        with mock.patch.object(benchrun, "threading") as threads, \
                mock.patch.object(benchrun.execute, "node_used_mb", side_effect=[100, 130, 120]):
            stop = threads.Event.return_value
            stop.wait.side_effect = [False, True]
            with self.assertRaises(ValueError), benchrun.NodeRise() as rise:
                threads.Thread.call_args.kwargs["target"]()
                raise ValueError("generator failed")
            self.assertEqual(rise.mb, 30)
            self.assertEqual(stop.wait.call_args_list, [mock.call(2), mock.call(2)])
            self.assertEqual(threads.mock_calls[-2:], [mock.call.Event().set(), mock.call.Thread().join()])

    def test_whole_seconds_and_reset_tables(self):
        self.assertEqual(benchrun.steady_seconds(table((4, 1), (5, 1), (6, 2))), 0.5)
        self.assertIsNone(benchrun.steady_seconds(table((4, 1), (12, 1))))
        self.assertIsNone(benchrun.steady_seconds(table((4, 1), (5, 0), (6, 2))))
        self.assertIsNone(benchrun.steady_seconds(table((5, 1), (4, 2), (6, 3))))
        self.assertIsNone(benchrun.steady_seconds(table((4, 3), (5, 8), (1, 1), (2, 3))))

    def test_sdp_build_rejects_bad_memory_even_in_latest_row(self):
        row = dict(model="m", precision=785, procs=6, held_mb=225, **{"lambda": 11})
        rows = [dict(row, held_mb=200), row]
        for invalid in (None, True, "1", float("nan"), float("inf"), 0, -1):
            rows.extend([dict(row, held_mb=invalid), dict(row, model="other", held_mb=invalid)])
        data = {"sdp_build": rows}
        self.assertIs(bench.sdp_build_row(data, "m", 11, 785, 6), row)
        self.assertIsNone(bench.sdp_build_row(data, "other", 11, 785, 6))

    def test_failed_step_with_a_table_is_skipped(self):
        options = {"start": [1], "mixed_precision": True, "gap_upper_limit": "1e-12"}
        problem = SimpleNamespace(model={}, coords=["x"], run={"skydive": options}, model_name="m",
                                  numerics={"lambda": 11}, wide_scalar=False, solver_precision=lambda: 1024)
        node = SimpleNamespace(cores=128, mem_mb=1000, solo=lambda: ["node"])

        def launch(site, node, argv, p, cpus, mem, mpi, log, hosts):
            self.assertEqual(argv[argv.index("--sdpDir") + 1], "full")
            self.assertEqual(argv[argv.index("--precision") + 1], "1024")
            log.write_text(table((4, 1), (12, 5)) + "maxIterations exceeded\n")
            return SimpleNamespace(wait=lambda: 137 if p == 128 else 0)

        site = SimpleNamespace(driver_reserve_mb=10, generator="gen", pmp2sdp="convert")
        wave = [{"held_mb": 1, "cgroup_peak_mb": 1}]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(benchrun, "machine", return_value="test"), \
                mock.patch.object(benchrun, "NodeRise"), \
                mock.patch.object(benchrun.pmp, "write_request"), mock.patch.object(benchrun.pmp, "pmp_lists"), \
                mock.patch.object(benchrun.pmp, "generate", return_value=1), \
                mock.patch.object(benchrun.execute, "build_sdps", side_effect=[({"c": d}, wave) for d in ("low", "full")]), \
                mock.patch.object(benchrun.execute, "sdp_size", side_effect=[(200, 40), (274, 46)]), \
                mock.patch.object(benchrun.execute, "launch", launch):
            rows = benchrun.measure(problem, site, node, Path(tmp), Path(tmp), mock.Mock())
        self.assertEqual([(r["precision"], r["N"], r["blocks"]) for r in rows["solver"]], [(1024, 274, 46)])
        self.assertEqual([(r["procs_per_node"], r["s_per_iter"]) for r in rows["solver"]], [(64, 0.5)])

    def test_measure_reuses_existing_full_sdp_without_builds(self):
        problem = SimpleNamespace(model={}, model_name="m", coords=["x"], run={"skydive": {"start": [1]}},
                                  numerics={"lambda": 11}, wide_scalar=False, solver_precision=lambda: 768)
        node = SimpleNamespace(cores=128, mem_mb=1000, solo=lambda: ["node"])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(benchrun, "machine", return_value="test"), \
                mock.patch.object(benchrun, "precisions", return_value=[]), \
                mock.patch.object(benchrun.execute, "sdp_size", return_value=(274, 46)) as size, \
                mock.patch.object(benchrun.execute, "launch") as launch:
            launch.return_value.wait.return_value = 137
            rows = benchrun.measure(problem, SimpleNamespace(driver_reserve_mb=10), node, Path(tmp), Path(tmp), mock.Mock())
        sdp = Path(tmp) / "sdp-768" / "c"
        size.assert_called_once_with(sdp)
        self.assertEqual(rows["sdp_build"], [])
        argv = launch.call_args.args[2]
        self.assertEqual(argv[argv.index("--sdpDir") + 1], str(sdp))
        self.assertEqual(argv[argv.index("--precision") + 1], "768")

    def test_old_rows_with_invalid_times_still_contribute_memory(self):
        row = {"problem": "test", "model": "m", "lambda": 11, "N": 274, "blocks": 46, "program": "sdpb 3.0sky",
               "nodes": 1, "procs_per_node": 32, "source": "test", "max_memused_gb": 20}
        bad_times = (0, -1, None, True, "1", float("nan"), float("inf"))
        data = {"solver": [row] + [dict(row, s_per_iter=t) for t in bad_times]}
        self.assertEqual(bench.solver_procs(data, 128, 274, 46)[0], 128)
        self.assertEqual(layout.solver_memory_gb(data, ("m", 11)), 20)
        data["solver"].extend([dict(row, procs_per_node=64, s_per_iter=2),
                               dict(row, nodes=2, s_per_iter=0), dict(row, nodes=2, s_per_iter=1.5)])
        self.assertEqual(bench.solver_procs(data, 128, 274, 46)[0], 64)
        self.assertEqual(layout.solver_times(data, ("m", 11), 32), {2: 1.5})
