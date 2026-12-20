"""Scan thresholds must come from the call that produced a result."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bootlab import scan


class ScanLimits(unittest.TestCase):
    def setUp(self):
        self.logs = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.problem = SimpleNamespace(run={"solver": {}}, objective={"kind": "bound"})
        self.row = dict(point=0, x=["1"], solve_key="current", exit_code=0, verdict="optimal", reason=scan.OPTIMUM,
                        primal="1e-20", dual="0", gap="1e-20", primal_error="0", dual_error="0")

    def verified(self, **updates):
        return scan.verified({**self.row, **updates}, self.problem, self.logs)

    def test_keyed_optimum_needs_a_gap_threshold_even_with_zero_errors(self):
        self.assertFalse(self.verified(primal="3", dual="1", gap="0.5"))
        self.assertFalse(self.verified())
        self.assertFalse(self.verified(limits={"gap_threshold": None}))
        self.assertTrue(self.verified(limits={"gap_threshold": "1e-19"}))
        self.assertFalse(self.verified(limits={"gap_threshold": "1e-20"}))
        self.problem.run["solver"] = {"dualityGapThreshold": "1e-18"}
        self.assertTrue(self.verified())

    def test_later_generator_defaults_cannot_relax_any_saved_limit(self):
        (self.logs / "sdpb.args.json").write_text(json.dumps([
            "--dualityGapThreshold", "1e-12", "--primalErrorThreshold", "1e-12", "--dualErrorThreshold", "1e-12"]))
        self.assertTrue(self.verified())
        self.assertFalse(self.verified(limits={"gap_threshold": "1e-30"}))
        for side in ("primal", "dual"):
            self.assertFalse(self.verified(limits={side + "_error_threshold": "1e-30"},
                                           **{side + "_error": "1e-20"}))
        self.problem.run["solver"] = {"dualityGapThreshold": "1e-22"}
        self.assertFalse(self.verified(limits={"gap_threshold": "1e-12"}))

    def test_generator_limits_of_a_different_attempt_cannot_fill_a_missing_threshold(self):
        (self.logs / "sdpb.args.json").write_text('["--dualityGapThreshold", "1e-12"]')
        (self.logs / "solve.json").write_text(json.dumps({**self.row, "solve_key": "different"}))
        self.assertFalse(self.verified())
        self.assertTrue(self.verified(limits={"gap_threshold": "1e-15"}))

    def test_legacy_row_and_one_sided_feasibility_keep_their_own_rules(self):
        del self.row["solve_key"]
        self.assertTrue(self.verified())
        self.problem.objective["kind"] = "feasibility"
        self.assertTrue(self.verified(solve_key="current", reason="found primal feasible solution",
                                      dual_error="1", gap="0.5"))
