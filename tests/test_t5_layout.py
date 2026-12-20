"""Synthetic scheduling, benchmark and site-probe decisions. No Slurm job or copy is launched."""
import io
import json
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bootlab import bench, benchrun, cli, execute, layout, probe, sitegen
from test_sitegen import node


TYPES = {"cpu": {"hosts": ["n1", "n2", "n3"], "physical_cores": 64, "mem_gb": 256}}
IDLE = [(h, "idle") for h in TYPES["cpu"]["hosts"]]
MN = layout.Multinode(["cpu"], ["n1", "n2"], 2, 0.8, 1.15)


def timing(nodes, seconds, *, bits=1024, ppn=64, version="3.0sky"):
    return {"model": "m", "lambda": 11, "problem": "test", "program": f"sdpb {version}", "precision": bits,
            "nodes": nodes, "procs_per_node": ppn, "s_per_iter": seconds, "N": 274, "blocks": 46, "source": "test"}


class Planning(unittest.TestCase):
    def test_resume_needs_enough_distinct_compatible_peers_even_when_old_hosts_idle(self):
        then = dict(nodes=["n1", "n3"], node_type="cpu", ppn=64)
        for snapshot in (IDLE, [(h, "allocated") for h, _ in IDLE]):
            with self.subTest(snapshot=snapshot), self.assertRaisesRegex(SystemExit, "peers"):
                layout.resume_plan(then, TYPES, layout.Multinode(["cpu"], ["n1"], 2, 0.8, 1.15), snapshot)
        self.assertEqual(layout.resume_plan(then, TYPES, MN, IDLE).hosts, ["n1", "n2"])

    def test_resume_respects_named_hosts_and_checkpoint_width(self):
        then = dict(nodes=["n1", "n2"], node_type="cpu", ppn=64)
        with self.assertRaisesRegex(SystemExit, "peer"):
            layout.resume_plan(then, TYPES, MN, IDLE, {"nodes": ["n1", "n3"]})
        with self.assertRaisesRegex(SystemExit, "processes per node"):
            layout.resume_plan(dict(then, ppn=128), TYPES, MN, IDLE)
        busy = [(h, "allocated") for h, _ in IDLE]
        self.assertEqual(layout.resume_plan(dict(then, nodes=["n1"]), TYPES, MN, busy).hosts, ["n1"])

    def test_submit_uses_the_actual_solver_version_and_precision(self):
        rows = [timing(1, 10), timing(2, 9), timing(1, 10, bits=512), timing(2, 5, bits=512),
                timing(1, 20, version="3.1"), timing(2, 10, version="3.1")]
        site = SimpleNamespace(multinode=vars(MN), node_types=TYPES, bench_dir="unused", transport="ib",
                               dynamical_sdp="dynamical_sdp_3.0sky",
                               generators={"g": {"dynamical_sdp": "dyn_3.1", "sdpb": "/x/sdpb_3.0sky"}})
        problem = SimpleNamespace(run={"resources": {"nodes": "auto"}, "skydive": {}}, model_name="m", numerics={"lambda": 11},
                                  model={"generator": "g"}, builtin=False, solver_precision=lambda: 1024)
        args = SimpleNamespace(resume=False, target="card.toml", dry=True)
        with mock.patch.object(cli.inputs, "load", return_value=problem), \
                mock.patch.object(cli.execute, "site_name"), mock.patch.object(cli.execute, "load_site", return_value=site), \
                mock.patch.object(cli.execute, "site_launcher", return_value=("slurm", "")), \
                mock.patch.object(cli.subprocess, "run", return_value=SimpleNamespace(stdout="n1 idle\nn2 idle\n")), \
                mock.patch.object(bench, "load_bench", return_value={"solver": rows}), \
                mock.patch.object(cli, "sbatch_command", return_value=["sbatch"]) as sbatch, redirect_stdout(io.StringIO()):
            cli.cmd_submit(args)
            self.assertEqual(sbatch.call_args.args[1].nodes, 1)
            problem.solver_precision = lambda: 512
            cli.cmd_submit(args)
            self.assertEqual(sbatch.call_args.args[1].nodes, 2)
            problem.solver_precision = lambda: 1024
            problem.builtin = True
            cli.cmd_submit(args)
            self.assertEqual(sbatch.call_args.args[1].nodes, 2)
            del problem.run["skydive"]
            problem.run["scan"] = {}
            cli.cmd_submit(args)
            self.assertEqual(sbatch.call_args.args[1].nodes, 1)
            problem.solver_precision = lambda: 512
            cli.cmd_submit(args)
            self.assertEqual(sbatch.call_args.args[1].nodes, 1)
            problem.run["resources"]["nodes"] = ["n1", "n2"]
            with self.assertRaisesRegex(SystemExit, "one node"):
                cli.cmd_submit(args)
            problem.builtin = False
            del problem.run["scan"]
            problem.run["feasibility"] = {}
            with self.assertRaisesRegex(SystemExit, "one node"):
                cli.cmd_submit(args)
            problem.run["resources"]["nodes"] = "auto"
            with mock.patch.object(layout, "choose_nodes", wraps=layout.choose_nodes) as choose:
                cli.cmd_submit(args)
                self.assertEqual(choose.call_args.kwargs["program"], "sdpb_3.1.0")
                self.assertEqual(choose.call_args.args[0]["max_nodes"], 1)
                problem.run["feasibility"]["sdpb_version"] = "3.0sky"
                cli.cmd_submit(args)
                self.assertEqual(choose.call_args.kwargs["program"], "sdpb_3.0sky")

    def test_auto_caps_speedup_at_compatible_peers_without_dropping_minimum(self):
        data = {"cpu": {"solver": [timing(1, 10), timing(2, 5)]}}
        mn = layout.Multinode(["cpu"], ["n1"], 2, 0.8, 1.15)
        def choose(snapshot, **options):
            return layout.choose_nodes({"nodes": "auto", **options}, TYPES, mn, data, ("m", 11), snapshot)
        self.assertEqual(choose(IDLE).nodes, 1)
        waiting = choose([(h, "allocated") for h, _ in IDLE])
        self.assertIn("--constraint=cpu", layout.sbatch_args(waiting))
        with self.assertRaises(SystemExit):
            choose(IDLE, min_cores=65)

    def test_nearest_precision_tie_uses_higher_width_for_both_decisions(self):
        rows = [timing(1, 1, bits=512, ppn=32), timing(1, 5), timing(1, 6, ppn=32),
                timing(2, 3), timing(1, 2, bits=512), timing(2, 1.8, bits=512)]
        self.assertEqual(bench.solver_procs({"solver": rows}, 64, 274, 46)[0], 64)
        for ordered in (rows, rows[::-1]):
            for bits, best, times in [(768, 64, {1: 5, 2: 3}), (650, 32, {1: 2, 2: 1.8})]:
                data = {"solver": ordered}
                self.assertEqual(bench.solver_procs(data, 64, 274, 46, precision=bits)[0], best)
                self.assertEqual(layout.solver_times(data, ("m", 11), 64, precision=bits), times)
        rows.append(dict(timing(2, 0.1), N=999))
        self.assertEqual(layout.solver_times({"solver": rows}, ("m", 11), 64, precision=1024), {1: 5, 2: 3})
        self.assertEqual(layout.solver_times({"solver": rows}, ("m", 11), 64, program="sdpb_4.0"), {})

    def test_measure_records_generator_that_ran(self):
        problem = SimpleNamespace(model={}, model_name="m", numerics={"lambda": 11}, coords=["x"],
                                  run={"skydive": {"start": [1]}}, wide_scalar=False, solver_precision=lambda: 768)
        site = SimpleNamespace(generator="/opt/custom", pmp2sdp="pmp2sdp_test")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(benchrun, "machine", return_value="test"), \
                mock.patch.object(benchrun, "NodeRise"), mock.patch.object(benchrun, "procs_to_try", return_value=[]), \
                mock.patch.object(benchrun.pmp, "generate", return_value=0.25), \
                mock.patch.object(benchrun.pmp, "write_request"), mock.patch.object(benchrun.pmp, "pmp_lists"), \
                mock.patch.object(benchrun.execute, "sdp_size", return_value=(274, 46)), \
                mock.patch.object(benchrun.execute, "build_sdps", return_value=({"c": "sdp"},
                                  [{"held_mb": 1, "cgroup_peak_mb": 1}])):
            rows = benchrun.measure(problem, site, SimpleNamespace(cores=64), Path(d), Path(d), mock.Mock())
        self.assertEqual(rows["generator"][0]["program"], "/opt/custom pmp")
        self.assertEqual(rows["sdp_build"][0]["program"], "pmp2sdp_test")


def pair(a="n1", b="n2", prefix="10.0.0.", variant="srun-ipoib", seconds=1.5):
    return {"job": "9", "hosts": [a, b], "startup": [{"name": "rc", "exit": 0} for _ in range(3)],
            "networks": [{"kind": "ipoib", "prefix": prefix}],
            "copies": [{"variant": variant, "seconds": [seconds] * 3}]}


def generate(*pairs):
    recs = [node(h, [0.1] * 3, [5.0] * 3) for h in TYPES["cpu"]["hosts"]]
    probe = {"nodes": {r["host"]: [r] for r in recs}, "pairs": list(pairs), "plan": {"apptainer_setup": "setup"},
             "types": {"cpu": {**TYPES["cpu"], "mem_mb": 268435456}}}
    return sitegen.generate(probe, {}, set())[0]


class ProbeSelection(unittest.TestCase):
    def test_clock_and_pair_do_not_touch_stale_paths(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(probe.getpass, "getuser", return_value="u"), \
                mock.patch.dict(probe.os.environ, SLURM_JOB_ID="1"), \
                mock.patch.object(probe, "light", side_effect=InterruptedError):
            old = Path(d) / "u-bootlab-probe-1-clock"
            old.write_text("existing")
            previous = Path(d) / "u-bootlab-probe-1-pair"
            previous.mkdir()
            self.assertIn("offset_s", probe.server_clock(d))
            with self.assertRaises(InterruptedError):
                probe.shared_pair(SimpleNamespace(shared=d), ["n1", "n2"])
            self.assertEqual(old.read_text(), "existing")
            self.assertEqual(set(Path(d).iterdir()), {old, previous})

    def test_local_timeout_even_if_mpi_returns_zero(self):
        for prefix in ("mpi-full", "mpi-half0", "sdpb"):
            def run(cmd, seconds, log, env):
                log.touch()
                return {"exit": 0, "timed_out": log.name.startswith(prefix)}
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(probe, "REPEATS", 1), mock.patch.object(probe, "limited", side_effect=run), \
                    mock.patch.object(probe, "core_threads"), mock.patch.object(execute, "local_env", return_value={}), \
                    mock.patch.object(execute, "write_rankfile"), mock.patch.object(execute, "local_argv"), \
                    mock.patch.object(probe, "binding_check", return_value={"ok": True}):
                args = SimpleNamespace(sif="image", sdp=d, sdp_precision=512)
                self.assertFalse(probe.mpi_local(args, [0, 1], Path(d))["ok"])

    def test_only_cleanup_after_exclusive_remote_mkdir(self):
        args = SimpleNamespace(shared="/data", local=[], sif="image", setup=":")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(probe, "read", return_value=""), \
                mock.patch.object(probe, "local_candidates", return_value=[dict(path=d, writable=True,
                                  local_block_device=True, same_device_as_shared=False, free_gb=1000)]), \
                mock.patch.object(probe.multiprocessing, "get_context"), \
                mock.patch.object(probe, "run", return_value={"exit": 1}), \
                mock.patch.object(execute, "on_hosts", side_effect=[FileExistsError(), None]) as claim, \
                mock.patch.object(execute, "clear_remote", create=True) as cleanup, \
                mock.patch.object(execute, "distribute", side_effect=RuntimeError("failed")) as distribute:
            first = probe.copies(args, ["n1", "n2"], pair()["networks"], Path(d))
            self.assertIn("FileExistsError", first[-1]["error"])
            distribute.assert_not_called()
            cleanup.assert_not_called()
            self.assertIn("mkdir -m 700 --", claim.call_args.args[2])
            second = probe.copies(args, ["n1", "n2"], pair()["networks"], Path(d))
            self.assertIn("RuntimeError", second[-1]["error"])
            self.assertNotEqual(first[0]["src"], second[0]["src"])
            cleanup.assert_called_once_with(*distribute.call_args.args, ["n2"])
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_timeout_zero_exit_does_not_qualify(self):
        p = pair()
        p["startup"][0]["timed_out"] = True
        self.assertFalse(generate(p)["multinode"].get("allowed", True))

    def test_only_selected_peers_supply_network_and_copy_cost(self):
        good = pair()
        other = pair("n2", "n3", prefix="10.7.7.", seconds=80)
        failed = pair("n1", "n3", prefix="10.8.8.", seconds=90)
        failed["startup"][0]["exit"] = 1
        for pairs in ((good, other, failed), (failed, other, good)):
            site = generate(*pairs)
            self.assertEqual(site["multinode"]["peers"], ["n1", "n2"])
            self.assertEqual(site["multinode"]["copy_network"], "10.0.0.")
            self.assertEqual(site["scratch"], "/scratch/$USER-bootlab")

    def test_merge_and_generate_use_the_same_pairs_and_keep_raw_records(self):
        good, bad = pair(), pair("n1", "n3", seconds=100)
        bad["startup"][0]["exit"] = 1
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d)
            plan = {"types": {"cpu": {**TYPES["cpu"], "mem_mb": 262144}}}
            (root / "plan.json").write_text(json.dumps(plan))
            (root / "node-1.json").write_text(json.dumps(node("n1", [0.1] * 3, [5.0] * 3)))
            (root / "pair-1.json").write_text(json.dumps(good))
            (root / "pair-2.json").write_text(json.dumps(bad))
            probe.cmd_merge(SimpleNamespace(dir=d))
            merged = json.loads((root / "probe.json").read_text())
        self.assertEqual(merged["scratch_options"]["n1"]["/scratch"]["parts"]["copy"], 1.5)
        self.assertEqual(sitegen.generate(merged, {}, set())[0]["scratch"], "/scratch/$USER-bootlab")
        self.assertEqual(merged["pairs"], [good, bad])

    def test_missing_and_failed_copy_do_not_price_local_as_free(self):
        for copies in ([], [{"variant": "srun-ipoib", "seconds": [], "error": "failed"}],
                       [{"variant": "srun-ipoib", "seconds": [0.1], "exit": 1}],
                       [{"variant": "srun-ipoib", "seconds": [0.1], "timed_out": True}],
                       [{"variant": "srun-ipoib", "seconds": [0.1], "error": "failed"}]):
            p = dict(pair(), copies=copies)
            self.assertNotIn("/scratch", sitegen.scratch_options(node("n1", [0.1], [5.0]), p))
            self.assertEqual(generate(p)["scratch"], "shared")

    def test_only_ssh_succeeded(self):
        p = pair(variant="ssh-ipoib")
        p["copies"].append({"variant": "srun-ipoib", "seconds": [], "error": "failed"})
        site = generate(p)
        self.assertEqual(site["scratch"], "/scratch/$USER-bootlab")
        mn = layout.multinode_of(tomllib.loads(sitegen.write_toml(site, {})))
        self.assertEqual(mn.transfer, "ssh")
        self.assertEqual((mn.ipoib_prefix, mn.remote_setup), ("10.0.0.", "setup"))
        self.assertEqual(mn.ssh[0], "ssh")

    def test_no_common_copy_route_uses_shared_scratch(self):
        site = generate(pair(), pair("n2", "n3"), pair("n1", "n3", variant="ssh-ipoib"))
        self.assertEqual(site["scratch"], "shared")
