"""Synthetic policy inputs. Run-level scheduling is tested separately."""
import subprocess
import sys
import unittest
from pathlib import Path

from bootlab import jump, precision, trajectory
from bootlab.solver_contract import JumpProfile


def step(**fields):
    return {"verdict": "stepped", "step": 1, "call_iterations": 3, "climbed": False,
            "find_minimum": False, "navigator": "-1", "alpha_d": "0.05", "ext_step": ["1", "0"],
            "precision": 512, "gap": "1", **fields}


class PolicyImports(unittest.TestCase):
    def test_each_rule_runs_in_isolation(self):
        check = """
import sys
sys.path.insert(0, sys.argv[1])
from bootlab.solver_contract import Capabilities
from bootlab import trajectory
profile = Capabilities.current_single_mu("1").jump_profile
assert "bootlab.jump" not in sys.modules and "bootlab.precision" not in sys.modules
if sys.argv[2] == "jump":
    from bootlab import jump
    jump.decide({}, [], profile=profile)
    assert "bootlab.precision" not in sys.modules
else:
    from bootlab import precision
    precision.decide({"verdict": "stepped", "precision": 512}, [], 1024, sizing_gap="1")
    assert "bootlab.jump" not in sys.modules
"""
        src = Path(__file__).resolve().parents[1] / "src"
        for rule in ("jump", "precision"):
            run = subprocess.run([sys.executable, "-I", "-B", "-c", check, src, rule],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_legacy_history_helpers_share_the_implementation(self):
        self.assertIs(jump.accepted_step, trajectory.accepted_step)
        self.assertIs(jump.origin, trajectory.origin)
        self.assertIs(jump.after_jump, trajectory.after_jump)
        self.assertIs(precision.state_records, trajectory.state_records)


class JumpRules(unittest.TestCase):
    def test_invalid_profiles_fail_before_a_solve(self):
        for opts in ({"max_jump": 0}, {"max_jump": -1}, {"max_jump": 1.5}, {"max_jump": True},
                     {"step_fraction": 0}, {"cos_accept": float("nan")}, {"cos_single": 1, "cos_double": 0.5},
                     {"iterations_per_extra_step": -1}, {"cooldown": -1}, {"sign_cooldown": -1}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                JumpProfile(**opts)

    def test_step_fraction_cap_and_turn_thresholds(self):
        def multiplier(line, **settings):
            return jump.decide(line, [step()], profile=JumpProfile(**settings))["jump"]

        self.assertEqual(multiplier(step(), step_fraction=0.2), 4)
        self.assertEqual(multiplier(step(), max_jump=3), 3)
        bend = step(ext_step=["1", "0.1"])  # cos ~0.995
        self.assertEqual(multiplier(bend), 2)
        self.assertEqual(multiplier(bend, max_jump=1), 1)
        self.assertEqual(multiplier(bend, cos_single=0.996), 1)
        self.assertEqual(multiplier(bend, cos_double=0.994), 8)

    def test_iteration_budget_and_cooldown(self):
        profile = JumpProfile(iteration_base=1, iterations_per_extra_step=0.5, cooldown=5)
        history = [step(jump=4)]
        self.assertEqual(jump.decide(step(call_iterations=2), history, profile=profile)["jump"], 8)
        self.assertEqual(jump.decide(step(), history, profile=profile),
                         {"jump": 1, "jump_cooldown": 5,
                          "jump_note": "cos 1.00000000; 3 iterations after a step 4 times ahead, over 2.5"})
        entered = jump.decide(step(), [step(jump=4, find_minimum=True)], profile=profile)
        self.assertEqual(entered["jump_cooldown"], 5)
        self.assertIn("m = 1 for 5 calls", entered["jump_note"])

    def test_turn_and_sign_cooldowns_and_legacy_override(self):
        profile = JumpProfile(cos_accept=0.989, cooldown=4, sign_cooldown=7)
        history = [step(jump=4)]
        turned = step(ext_step=["1", "0.18"])  # cos ~0.984
        self.assertEqual(jump.decide(turned, history, profile=profile)["jump_cooldown"], 4)
        flip = step(navigator="1")
        self.assertEqual(jump.decide(flip, history, profile=profile)["jump_cooldown"], 7)
        legacy = jump.decide(flip, history, jump.FOREVER, profile=profile)
        self.assertEqual(legacy, jump.decide(flip, history))
        self.assertIn("no more large steps", legacy["jump_note"])


class SizingGap(unittest.TestCase):
    def test_backend_gap_takes_precedence_without_changing_the_record(self):
        line = step()
        self.assertEqual(precision.decide(line, [], 1024)["precision_next"], 512)
        raised = precision.decide(line, [], 1024, sizing_gap="1e-50")
        self.assertEqual(raised["precision_next"], 768)
        self.assertIn("gap 1e-50", raised["precision_note"])
        self.assertEqual(line, step())

    def test_unusable_gap_never_falls_back_to_a_favorable_record(self):
        for gap in (None, "0", "0.000", 0, -1, True, "NaN", "Infinity", "", "bad", "1e-310", "1e-9999"):
            with self.subTest(gap=gap):
                self.assertEqual(precision.choose(1024, gap), 1024)
                decision = precision.decide(step(), [], 1024, sizing_gap=gap)
                self.assertEqual((decision["precision_state"], decision["precision_next"]), ("locked", 1024))

    def test_high_without_gap_waits_but_zero_locks(self):
        line = step(precision=1024)
        history = [step(precision_state="high", precision=1024)]
        opts = {"precision_return_after": 1}
        self.assertEqual(precision.decide(line, history, 1024, opts)["precision_state"], "low")
        for gap, state in ((None, "high"), ("0", "locked")):
            decision = precision.decide(line, history, 1024, opts, sizing_gap=gap)
            self.assertEqual((decision["precision_state"], decision["precision_next"]), (state, 1024))
