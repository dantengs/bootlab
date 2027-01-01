"""No external solver or site is required to test the quick benchmark."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import quick_bench as quick


class QuickBenchmark(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_portable_and_comparison(self):
        out = self.tmp / "run"
        self.assertEqual(quick.main(["--out", str(out)]), 0)
        data = json.loads((out / "report.json").read_text())
        self.assertTrue(data["passed"])
        self.assertEqual(set(data["cases"]), {"requests", "navigator", "replay", "decisions",
                                              "acceptance", "checkpoint", "planning"})
        self.assertEqual(quick.compare(data, data), dict.fromkeys(data["cases"], 1))
        baseline = deepcopy(data)
        for sample, t in zip(baseline["cases"]["requests"]["samples"], (1, 1000, 2)):
            sample["wall_ns"] = t
        self.assertEqual(quick.compare(baseline, data)["requests"], data["cases"]["requests"]["median_ns"] / 2)
        baseline["cases"]["requests"]["samples"][0]["passed"] = False
        with self.assertRaises(ValueError):
            quick.compare(data, baseline)
        baseline = deepcopy(data)
        baseline["conditions"]["suite_sha256"] = "different"
        with self.assertRaises(ValueError):
            quick.compare(data, baseline)
        for update in (dict(result={}), dict(wall_ns=True), dict(stages_ns={"unplanned": 1})):
            baseline = deepcopy(data)
            baseline["cases"]["requests"]["samples"][0].update(update)
            with self.assertRaises(ValueError):
                quick.compare(data, baseline)
        with self.assertRaises(FileExistsError):
            quick.main(["--out", str(out)])

    def test_failed_sample_is_retained(self):
        out = self.tmp / "error"
        with patch.dict(quick.CASES, {"requests": Mock(side_effect=[{}, ValueError("wrong point")])}):
            self.assertEqual(quick.main(["--out", str(out)]), 1)
        data = json.loads((out / "report.json").read_text())
        self.assertFalse(data["passed"])
        entry = data["cases"]["requests"]
        self.assertNotIn("median_ns", entry)
        self.assertTrue(entry["warmup"]["passed"])
        self.assertIn("wrong point", entry["samples"][0]["error"])

    def test_reported_success_cannot_replace_the_analytic_check(self):
        out = self.tmp / "out.txt"
        y = self.tmp / "y.txt"
        fields = dict(terminateReason='"found primal-dual optimal solution"', primalError="0", dualError="0",
                      primalObjective="5", dualObjective="5", dualityGap="0", **{"Solver runtime": "0"})

        def write(**updates):
            out.write_text("".join(f"{k} = {v};\n" for k, v in {**fields, **updates}.items()))

        y.write_text("2 1\n2.5\n-0.5\n")
        write()
        quick.verify_solution(self.tmp)
        out.write_text("dualError = 0.75;\n"+out.read_text())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            quick.verify_solution(self.tmp)
        write(primalError="1e-32")
        quick.verify_solution(self.tmp)
        with self.assertRaises(ValueError):
            quick.verify_solution(self.tmp, dict(quick.LIMITS, primalErrorThreshold="1e-36"))
        for updates in (dict(primalError="1e-20"), dict(dualError="1e-20"),
                        dict(primalObjective="4", dualObjective="4"), dict(dualityGap="nan")):
            write(**updates)
            with self.assertRaises(ValueError):
                quick.verify_solution(self.tmp)
        write()
        y.write_text("2 1\n2.5\n0.5\n")
        with self.assertRaises(ValueError):
            quick.verify_solution(self.tmp)
