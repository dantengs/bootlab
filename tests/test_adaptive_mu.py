"""Isolate the controller from the SDP solver. All objective intervals here are synthetic."""
from decimal import Decimal as D
from types import SimpleNamespace
import unittest
from unittest import mock

from bootlab import adaptive_mu as ad, skydive
from bootlab.solver_modes import option_errors, DualMu
from bootlab.errors import SolverFormatError


def low(p="7.745001e-6", d="7.745e-6", trace="1e-12"):
    return dict(primal=p, dual=d, trace=trace, primal_error="1e-28", dual_error="0")


class AdaptiveMu(unittest.TestCase):
    def setUp(self):
        self.opts = dict(dual_mu=True, dual_mu_adaptive=True)
        self.start = dict(high_gap="1e-10", low_gap="1e-12")
        self.base = DualMu.configured(self.opts)

    def next(self, a, target=None, state=None):
        dive = SimpleNamespace(alpha_p=a, alpha_d=a, primal="9e-5", dual="-1e-5")
        control = ad.feedback(self.opts, target or self.start, dive, state or low())
        result = control["next"]
        return ad.resolve(self.base, result)

    def test_guard_and_legacy(self):
        run = dict(solver=dict(dualityGapThreshold="1e-15"), skydive=self.opts)
        self.assertEqual(option_errors(run), [])
        for invalid in (dict(dual_mu=False), dict(dual_mu_adaptive=1),
                        dict(dual_mu_high_gap="1e-3"), dict(dual_mu_low_gap="2e-12")):
            with mock.patch.dict(self.opts, invalid):
                self.assertTrue(option_errors(run))
        self.opts.update(dual_mu_adaptive=False, dual_mu_low_gap="2e-12")
        self.assertEqual(option_errors(run), [])
        self.assertFalse(DualMu.configured(self.opts).adaptive)
        for targets in (None, {}, dict(high_gap="1e-3", low_gap="1e-10"),
                        dict(self.start, low_gap="NaN"), dict(self.start, low_gap="1e-11")):
            with self.assertRaises(SolverFormatError):
                ad.resolve(self.base, targets)

    def test_feedback_only_changes_future_targets(self):
        t = self.start
        for a, h, l in [("1", "1e-10", "1e-12"), ("0.0002795", "4e-10", "4e-12"),
                        ("0.00283", "1.6e-9", "1.6e-11"), ("0.01", "3.2e-9", "3.2e-11"),
                        ("0.1", "3.2e-9", "3.2e-11"), ("0.8", "3.2e-9", "3.2e-11")]:
            current = self.next(a, t)
            self.assertEqual((D(current.high), D(current.low)), (D(h), D(l)))
            t = dict(high_gap=current.high, low_gap=current.low)
        t = dict(high_gap="6e-5", low_gap="1e-8")
        for a, h, l in [("0.02", "1e-4", "1e-8"), ("0.001", "1e-4", "1e-8"),
                        ("0.2", "1e-4", "1e-8"), ("1", "5e-5", "1e-8")]:
            current = self.next(a, t)
            self.assertEqual((D(current.high), D(current.low)), (D(h), D(l)))
            t = dict(high_gap=current.high, low_gap=current.low)
        self.assertEqual(self.start["high_gap"], "1e-10")

    def test_small_step_limits_warm_centering_growth(self):
        t = dict(high_gap="1e-7", low_gap="1e-9")
        mode = self.next("0.00047777", t, low("0.007525001", "0.007525", "1e-9"))
        self.assertEqual((D(mode.high), D(mode.low)), (D("4e-7"), D("4e-9")))

    def test_stable_growth_uses_accepted_progress_and_damped_step(self):
        self.opts.update(dual_mu_stable_centering=True)
        dive = SimpleNamespace(alpha_p="0.0003", alpha_d="0.0004", ext_step=["0.1", "0.25"],
                               gradient=["2", "-1"])
        current = low("1.000000000001", "1")
        def decide(previous=None):
            return ad.feedback(self.opts, self.start, dive, current, previous)

        # Exactly 5% from -gradient dot ext_step, with no second damping.
        self.assertEqual(decide()["reason"], "hold_progress")
        dive.ext_step[1] = "0.249999999999999999999999999999"
        raised = decide()
        self.assertEqual(raised["reason"], "feedback")
        self.assertEqual(D(raised["next"]["high_gap"]), D("4e-10"))
        self.assertEqual(D(raised["next"]["low_gap"]), D("1e-12"))
        for p, d, expected in [("1.1", "1.09", "hold_progress"), ("0.9", "0.89", "hold_rebound"),
                               ("1.01", "0.99", "feedback")]:
            result = decide({"low_state": low(p, d)})
            self.assertEqual(result["reason"], expected)
            self.assertEqual(D(result["next"]["high_gap"]), D("4e-10" if expected == "feedback" else "1e-10"))
        for old in ({}, {"low_state": low("0", "1")}):
            with self.assertRaises(SolverFormatError):
                decide(old)
        dive.gradient = ["1"]
        with self.assertRaises(SolverFormatError):
            decide()

    def test_stable_inherited_targets_only_tighten_and_can_finish(self):
        self.opts.update(dual_mu_stable_centering=True)
        # Synthetic low interval, starting with representative targets.
        t = dict(high_gap="2.56e-8", low_gap="2.56e-10")
        dive = SimpleNamespace(alpha_p="0.002", alpha_d="0.002", gradient=["-0.01"], ext_step=["1e-5"])
        up = ad.feedback(self.opts, t, dive, low("7.700256e-6", "7.7e-6", t["low_gap"]))["next"]
        self.assertEqual((D(up["high_gap"]), D(up["low_gap"])), (D("1.024e-7"), D(t["low_gap"])))
        tighter = ad.feedback(self.opts, t, dive, low("2e-10", "-5.6e-11", t["low_gap"]))
        self.assertEqual(tighter["reason"], "tighten_crossing")
        self.assertEqual(D(tighter["next"]["high_gap"]), D(t["high_gap"]))
        self.assertEqual(D(tighter["next"]["low_gap"]), D("1e-12"))
        self.assertEqual(ad.feedback(self.opts, tighter["next"], dive, low("9e-11", "8.9e-11"),
                                     tighter)["next"], ad.SINGLE)
        self.assertEqual(ad.feedback(self.opts, t, dive, low("-1e-11", "-2.66e-10", t["low_gap"]))["next"],
                         ad.SINGLE)

    def test_centering_does_not_use_high_dual_sign(self):
        wide = dict(high_gap="1e-4", low_gap="1e-8")
        self.assertIsNotNone(self.next("0.4", wide, low("1.01e-6", "1e-6", "1e-8")))
        # Wide low crossing tightens. A tight crossing or negative upper bound switches.
        tightened = self.next("0.4", wide, low("9e-9", "-1e-9", "1e-8"))
        self.assertEqual(D(tightened.low), D("1e-12"))
        self.assertIsNone(self.next("0.4", state=low("1e-12", "0")))
        self.assertIsNone(self.next("0.4", state=low("1.01e-10", "1e-10")))
        self.assertIsNone(self.next("0.4", wide, low("-1e-8", "-2e-8", "1e-8")))
        self.assertEqual(ad.feedback(self.opts, ad.SINGLE, None, None)["next"], ad.SINGLE)

    def test_adjusts_low_by_relative_width_without_float_rounding(self):
        t = dict(high_gap="1e-4", low_gap="1e-8")
        for d, expected in (("1e-7", "1e-9"), ("9.9999999999999999999999999999e-8", "1e-10")):
            p = "1.1e-7" if d == "1e-7" else "1.09999999999999999999999999999e-7"
            self.assertEqual(D(self.next("0.5", t, low(p, d, "1e-8")).low), D(expected))
        self.assertEqual(D(self.next("0.5", t, low("3e-7", "1e-7", "1e-8")).low), D("1e-11"))

    def test_missing_repeated_or_malformed_low_diagnostics_fail_closed(self):
        log = mock.Mock()
        values = low()
        def message(data):
            return "finite-mu low_state " + " ".join(f"{k}={v}" for k, v in data.items()) + "\n"
        log.read_text.return_value = message(values)
        self.assertEqual(ad.read_low_state(log, "1e-12", "1e-20", {}), values)
        for s in ("", message(values)*2, message(values).rstrip() + " primal=1\n",
                  message(dict(values, primal_error="nan")),
                  message(dict(values, primal="1e-9")), message(dict(values, trace="1e-11")),
                  message(dict(values, dual_error="1e-6")), message(dict(values, extra="1"))):
            log.read_text.return_value = s
            with self.assertRaises(SolverFormatError):
                ad.read_low_state(log, "1e-12", "1e-20", {})

    def test_acceptance_preserves_tight_targets_and_switch_on_resume(self):
        row = dict(ext_step=["1"], hessian=[["3"]], gradient=["2"], navigator="1",
                   iterations=4, find_minimum=True, dual_feedback={"next": ad.SINGLE})
        for recovered in (skydive.step_bfgs(row, 1), skydive.advance_bfgs({}, row)):
            self.assertEqual(recovered["dual_targets"], ad.SINGLE)
            self.assertEqual(recovered["prev_step"], ["1"])
