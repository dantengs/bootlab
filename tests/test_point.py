import unittest

from bootlab import point
from bootlab.solver_io import DUAL_FEASIBLE, PRIMAL_DUAL_OPTIMAL, PRIMAL_FEASIBLE


class PointVerdictTest(unittest.TestCase):
    def test_jump_defaults_keep_nmax_scale_and_disable_other_stops(self):
        for nmax, scale, complementarity in [(6, "1e20", "1e100"), (11, "1e50", "1e130"),
                                              (21, "1e60", "1e200")]:
            settings = point.jump_defaults(nmax)
            self.assertEqual(settings["initialMatrixScalePrimal"], scale)
            self.assertEqual(settings["maxComplementarity"], complementarity)
            for side in ("Primal", "Dual"):
                self.assertTrue(settings[f"detect{side}FeasibleJump"])
                self.assertFalse(settings[f"find{side}Feasible"])
                self.assertEqual(settings[f"{side.lower()}ErrorThreshold"], "1e-200")

    def test_jump_and_unexpected_sign_terminations(self):
        for reason, expected in [(PRIMAL_FEASIBLE, "allowed"), ("primal feasible jump detected", "allowed"),
                                 (DUAL_FEASIBLE, "excluded"), ("dual feasible jump detected", "excluded")]:
            self.assertEqual(point.verdict(reason, "jump"), (expected, reason))
            self.assertEqual(point.verdict(reason, "sign"), ("aborted", f"failed: unexpected {reason}"))

    def test_sign_needs_bounds_and_consistent_gap(self):
        # Objective difference / max(1, |P|+|D|) = 0.01 in each case.
        for primal, dual, expected in [("-0.10", "-0.11", "allowed"),
                                       ("0.11", "0.10", "excluded"),
                                       ("0.005", "-0.005", "undecided"),
                                       ("0", "-0.01", "undecided")]:
            self.assertEqual(point.verdict(PRIMAL_DUAL_OPTIMAL, "sign", primal, dual, "0.01", "0.02"),
                             (expected, PRIMAL_DUAL_OPTIMAL))
        for values in [(None, "-0.11", "0.01", "0.02"), ("-0.10", "-0.11", None, "0.02"),
                       ("-0.10", "-0.11", "0.1", "0.2"), ("NaN", "0", "0", "1"),
                       ("0.11", "0.10", "0.01", "0.01"), (".10", ".09000005", ".0099949", ".009994945")]:
            self.assertEqual(point.verdict(PRIMAL_DUAL_OPTIMAL, "sign", *values)[0], "aborted")
        self.assertEqual(point.verdict(PRIMAL_DUAL_OPTIMAL, "jump", "0", "0", "0", "1e-6")[0], "excluded")
        self.assertEqual(point.verdict(PRIMAL_DUAL_OPTIMAL, "jump")[0], "aborted")

    def test_cold_skip_and_warm_abort(self):
        for reason in ("maxIterations exceeded", "maxComplementarity exceeded", "primal step too small",
                       "dual step too small"):
            self.assertEqual(point.verdict(reason, "jump")[0], "skipped")
            self.assertEqual(point.verdict(reason, "jump", warm_from=0)[0], "aborted")
        for reason in ("maxRuntime exceeded", "SIGTERM signal received", "unexpected"):
            self.assertEqual(point.verdict(reason, "jump")[0], "aborted")

    def test_assess_requires_exit_and_valid_residuals(self):
        solver = {"primalErrorThreshold": "1e-8", "dualErrorThreshold": "1e-8",
                  "dualityGapThreshold": "0.02"}
        raw = {"terminateReason": PRIMAL_DUAL_OPTIMAL, "primalObjective": "-0.10",
               "dualObjective": "-0.11", "dualityGap": "0.01",
               "primalError": "1e-9", "dualError": "1e-9", "Solver runtime": "2"}
        self.assertEqual(point.assess(raw, solver, "sign")[0], "allowed")
        self.assertEqual(point.assess(raw, solver, "jump")[0], "aborted")
        self.assertEqual(point.assess(raw, solver, "sign", exit_code=1)[0], "aborted")
        stopped = {**raw, "terminateReason": "SIGTERM signal received", "dualObjective": "0", "dualityGap": "0.10"}
        self.assertEqual(point.assess(stopped, solver, "jump", exit_code=15),
                         ("aborted", "unfinished: SIGTERM signal received (sdpb exit 15)"))
        self.assertEqual(point.assess({**stopped, "Solver runtime": None}, solver, "jump", exit_code=15),
                         ("aborted", "failed: sdpb exit 15"))
        for code in (0, 15):
            forged = {**stopped, "dualObjective": "91"}
            self.assertTrue(point.assess(forged, solver, "jump", exit_code=code)[1].startswith("failed:"))
        self.assertEqual(point.assess(raw, solver, "jump", exit_code=15), ("aborted", "failed: sdpb exit 15"))
        self.assertEqual(point.assess(None, solver, "sign")[0], "aborted")
        for change in ({"dualError": "1e-7"}, {"dualError": None}, {"primalError": "NaN"},
                       {"terminateReason": ""}, {"Solver runtime": None}):
            self.assertEqual(point.assess({**raw, **change}, solver, "sign")[0], "aborted")
        unilateral = {**raw, "terminateReason": PRIMAL_FEASIBLE, "dualError": "1",
                      "dualObjective": "0", "dualityGap": "0.10"}
        self.assertEqual(point.assess(unilateral, solver, "jump")[0], "aborted")
        solver["findPrimalFeasible"] = True
        self.assertEqual(point.assess(unilateral, solver, "jump")[0], "allowed")
        self.assertEqual(point.assess({**unilateral, "primalError": "1"}, solver, "jump")[0], "aborted")

    def test_jump_needs_enabled_event_and_complete_finite_output(self):
        solver = point.jump_defaults(6)
        for side, expected in (("primal", "allowed"), ("dual", "excluded")):
            # A feasible jump can occur above the configured 1e-200 residual threshold.
            raw = {"terminateReason": f"{side} feasible jump detected", "primalObjective": "-1",
                   "dualObjective": "0", "dualityGap": "1", "primalError": "1e-178",
                   "dualError": "6e-190", "Solver runtime": "0"}
            self.assertEqual(point.assess(raw, solver, "jump")[0], expected)
            self.assertEqual(point.assess(raw, solver, "jump", exit_code=False)[0], "aborted")
            for change in ({"dualObjective": "1"}, {"dualityGap": "0.2"}):
                self.assertEqual(point.assess({**raw, **change}, solver, "jump")[0], "aborted")
            disabled = {**solver, f"detect{side.title()}FeasibleJump": False}
            self.assertEqual(point.assess(raw, disabled, "jump")[0], "aborted")
            for k in raw:
                missing = raw.copy()
                del missing[k]
                self.assertEqual(point.assess(missing, solver, "jump")[0], "aborted", k)
                self.assertEqual(point.assess({**raw, k: "NaN"}, solver, "jump")[0], "aborted", k)
            for bad in ({"primalError": "-1"}, {"dualError": "Infinity"}, {"dualityGap": "-1"}):
                self.assertEqual(point.assess({**raw, **bad}, solver, "jump")[0], "aborted")

    def test_strict_output_rejects_duplicates_and_incomplete_records(self):
        text = ('terminateReason = "dual feasible jump detected";\nprimalObjective = -1;\n'
                'dualObjective   = 0;\ndualityGap = 1;\nprimalError = 2.0e-27;\n'
                'dualError = 0;\nSolver runtime  = 0;\n')
        self.assertEqual(point.parse_output(text)["primalError"], "2.0e-27")
        for bad in ('terminateReason = "maxIterations exceeded";\n' + text, text + "dualError = 1;\n",
                    text + "Solver runtime = 0;\n", text.replace("dualError = 0;", ""),
                    text.replace("2.0e-27", "NaN"), text.replace("2.0e-27", '"0__0"'), text.rstrip(";\n")):
            with self.assertRaises(ValueError):
                point.parse_output(bad)


if __name__ == "__main__":
    unittest.main()
