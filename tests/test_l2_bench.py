"""Offline regression gates. No cluster, container or benchmark timings in the unit suite."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.l2 import bench
from tools.l2 import ising


class L2Bench(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_shared_card(self):
        single, dual = [ising.prepare(self.tmp, self.tmp / name, flag)
                        for name, flag in (("s", False), ("d", True))]
        self.assertEqual(single.coords, ising.AXES)
        self.assertEqual(single.solver_precision(), 320)
        self.assertEqual(single.spins, list(range(6)))
        self.assertFalse(single.run["skydive"]["dual_mu"])
        self.assertTrue(dual.run["skydive"]["dual_mu"])
        for problem in (single, dual):
            problem.run["skydive"] = {k: v for k, v in problem.run["skydive"].items() if not k.startswith("dual_mu")}
        self.assertEqual(single.run, dual.run)
        self.assertEqual((single.model, single.spectrum, single.objective), (dual.model, dual.spectrum, dual.objective))

    def test_cold_at_committed_point_and_strict_target(self):
        row = dict(x=ising.START, step=3, dual="0.0075297", primal="0.00752976")
        raw = dict(dualObjective="0.00752971", primalObjective="0.00752972")
        ising.verify_cold(row, raw, row["x"])
        for bad, x in ((raw, row["x"][::-1]), (dict(raw, primalObjective=str(ising.TARGET)), row["x"]),
                       (dict(raw, dualObjective="0.00752969"), row["x"]),
                       (dict(raw, primalObjective="0.00752970"), row["x"])):
            with self.assertRaises(ValueError):
                ising.verify_cold(row, bad, x)

    def test_resume_requires_all_coordinates_and_discrete_fields(self):
        rows = [dict(step=i, verdict="stepped", solver_mode={"mode": "dual_mu"}, iterations=i+10,
                     reason="stepped", climbed=False, find_minimum=True, navigator="1", primal="2", dual="1",
                     gap="0.3", alpha_p="1", alpha_d="1", beta="0.3", x=["1"], ext_step=["2"],
                     gradient=["3"], hessian=[["4"]]) for i in (1, 2, 3)]
        self.assertEqual(ising.compare(rows, rows)["identical_steps"], 3)
        for key, value in (("step", 2), ("iterations", 14), ("solver_mode", {}), ("x", ["1."+"0"*70+"1"]),
                           ("gradient", []), ("hessian", [["NaN"]]), ("verdict", "aborted")):
            bad = deepcopy(rows)
            bad[2][key] = value
            with self.assertRaises(ValueError):
                ising.compare(rows, bad)
        with self.assertRaises(ValueError):
            ising.compare(rows, rows[:-1])

    def test_trace(self):
        self.assertEqual(bench.trace()["segments"], 8)

    def test_compact_only_discards_known_work(self):
        root = self.tmp / "bench"
        keep = ("dual/checkpoint/kept/2/rank", "cold-start/pmp/parts/model",
                "analytic/pmp/parts/model", "navigate/out/00002/pmp/request.json", "other/blocks/file")
        discard = ("single/checkpoint/file", "resumed/checkpoint/file", "analytic/sdp/block",
                   "navigate/out/00002/pmp/parts/model", "cold-single/blocks/cache")
        for item in keep + discard:
            (root / item).parent.mkdir(parents=True, exist_ok=True)
            (root / item).write_bytes(b"x")
        self.assertEqual(bench.compact(root), {"before_bytes": 10, "after_bytes": 5})
        self.assertTrue(all((root / item).is_file() for item in keep))
        self.assertTrue(all(not (root / item).exists() for item in discard))

    def test_components_do_not_launch_solvers(self):
        with self.assertRaises(SystemExit):
            bench.main(["--suite", "components", "--out", str(self.tmp / "out"),
                        "--source", str(self.tmp), "--image", "unexpected"])
        self.assertFalse((self.tmp / "out").exists())

    def test_independent_solver_and_gradient_checks(self):
        row = dict(x=ising.START, step=1, dual="0.0075298", primal="0.0075299", gradient=["1", "2", "3"])
        raw = dict(x=ising.START, dualObjective="0.00752985", primalObjective="0.00752985000001")
        nav = dict(value=raw["dualObjective"], gradient=dict(zip(ising.AXES, row["gradient"])))
        ising.cross_check(row, raw, nav)
        with self.assertRaisesRegex(ValueError, "SDPX and SDPB"):
            ising.cross_check(row, raw, dict(nav, value="0.0075298500000000000001"))
        nav["gradient"]["theta"] = "2"
        with self.assertRaisesRegex(ValueError, "cold differences"):
            ising.cross_check(row, raw, nav)

    def test_stale_source_cannot_launch_or_publish_samples(self):
        source, out = self.tmp / "source", self.tmp / "parts"
        source.mkdir()
        (source / "report.json").write_text(json.dumps(dict(schema=bench.SCHEMA, suite="e2e", passed=True,
                                                          component_input_sha256="stale")))
        with patch.object(bench.efm, "check_available"), patch.object(bench, "environment") as start, \
                patch.object(bench, "fingerprint", return_value="different"):
            self.assertEqual(bench.main(["--suite", "components", "--source", str(source), "--out", str(out)]), 1)
            start.assert_not_called()
        report = ising.read(out / "report.json")
        self.assertFalse(report["passed"])
        self.assertEqual((report["e2e"], report["components"]), ({}, {}))
        self.assertIn("changed source", report["error"])

    def test_failed_component_kept_with_time_and_no_reuse(self):
        source, out = self.tmp / "source", self.tmp / "parts"
        source.mkdir()
        (source / "report.json").write_text(json.dumps(dict(schema=bench.SCHEMA, suite="all", passed=True,
                                                          component_input_sha256="same")))
        args = ["--suite", "components", "--source", str(source), "--out", str(out)]
        with patch.object(bench.efm, "check_available"), patch.object(bench, "fingerprint", return_value="same"), \
                patch.object(bench, "trace", side_effect=ValueError("bad trace")):
            self.assertEqual(bench.main(args), 1)
            with self.assertRaises(FileExistsError):
                bench.main(args)
        report = ising.read(out / "report.json")
        self.assertFalse(report["passed"])
        self.assertEqual(report["e2e"], {})
        self.assertFalse(report["components"]["navigator_trace"]["passed"])
        self.assertGreater(report["components"]["navigator_trace"]["wall_ns"], 0)
