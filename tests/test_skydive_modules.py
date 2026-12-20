"""Small invariants at the new module boundaries, without a running solver."""
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import inputs, jump, skydive, skydive_journal as journal, skydive_state as state, skydive_step


class SkydiveModules(unittest.TestCase):
    def test_receipt_and_state_work_without_driver_or_launcher(self):
        # Exercise the lazy paths too. An import-only check misses the old from_v1 dependency.
        check = """
import json
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from bootlab import inputs, skydive_journal, skydive_state
from bootlab.solver_contract import EffectiveSolve, SolveResult, check_result
saved = json.loads(Path(sys.argv[2]).read_text())
result = SolveResult.from_v1(saved)
state = saved['call']['state']
request = SimpleNamespace(solver={}, precision=state['precision'], gap_upper_limit=state['gap_upper_limit'],
                          gap_threshold=state['gap_threshold'])
check_result(result, EffectiveSolve.requested(request), len(saved['call']['coords']))
assert skydive_journal.complete_dive(result.dive, 3, state['total_iterations'])
assert result.to_v1(saved) == saved
assert inputs.check_gap_limit({'skydive': {'gap_upper_limit': '0.1'}, 'numerics': {'lambda': 11}}) == []
loaded = {'bootlab.' + name for name in ('execute', 'runtime_site', 'runtime_process', 'skydive',
                                         'solver_backends', 'pmp', 'cli')} & sys.modules.keys()
assert not loaded, loaded
"""
        receipt = ROOT / "tests/fixtures/solver_contract/ising_l11/stepped/solve.json"
        run = subprocess.run([sys.executable, "-I", "-B", "-c", check, ROOT / "src", receipt],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_legacy_functions_share_one_implementation(self):
        self.assertIs(inputs.solver_defaults, skydive.solver_defaults)
        self.assertIs(skydive.call_state, state.call_state)
        self.assertIs(skydive.optimal_ending, state.optimal_ending)
        self.assertIs(skydive.completed_dive, journal.completed_dive)
        self.assertIs(skydive.resume_state, journal.resume_state)
        self.assertIs(skydive.block_tables, skydive_step.block_tables)

    def test_live_and_resumed_bfgs_match_for_asymmetric_coordinates(self):
        # Synthetic. An empty second Hessian must keep the first accepted one in row order.
        problem = SimpleNamespace(coords=["z", "a"], run={"skydive": {"find_boundary_direction": [1, 0]}})
        first = dict(step=1, verdict="stepped", x=["2", "3"], navigator="5", gradient=["7", "8"],
                     ext_step=["0.1", "-0.2"], hessian=[["11", "12"], ["21", "22"]], iterations=7,
                     find_minimum=True, precision_next=512, procs=2)
        last = dict(first, step=2, x=["2.1", "2.8"], navigator="-1", iterations=10, jump=2,
                    hessian=[[], []], find_minimum=False, precision_next=1024)
        history = [first, last]
        original = deepcopy(history)
        live = state.advance_bfgs(state.advance_bfgs({}, first), last)
        restored = journal.resume_state(problem, None, hot=True, lines=history)
        self.assertEqual(history, original)
        self.assertEqual(live["prev_hessian"], ["11", "12", "21", "22"])
        self.assertEqual((live["boundary_step"], live["boundary_navigator"]), (2, "-1"))
        self.assertEqual(restored["bfgs"], live)
        self.assertTrue(restored["boundary_on"])
        self.assertEqual(list(restored["x"].items()), [("z", "2.3"), ("a", "2.4")])

    def test_box_limits_a_proposal_but_does_not_clamp_a_retry(self):
        line = dict(step=2, verdict="stepped", ext_step=["0.1"], alpha_d="0.05", climbed=False, find_minimum=True)
        first = dict(line, step=1, find_minimum=False)
        fields = state.bounded_jump(line, [first], {"x": "0.8"}, [0], [1], jump.FOREVER)
        self.assertEqual(fields["jump"], 1)
        self.assertIn("8 steps ahead would leave the box", fields["jump_note"])
        retry = state.bounded_jump(line, [dict(first, jump=8)], {"x": "0.8"}, [0], [1], jump.FOREVER)
        self.assertEqual(retry["jump_retry"], {"m": 4, "step": 1, "record": 1})
        self.assertEqual(retry["jump"], 4)

    def test_preserve_sources_until_settled(self):
        # (verdict, precision, extras, ordinary, pending retry).
        for verdict, bits, extra, ordinary, retry in [
            ("stepped", 512, {}, False, False),
            ("stepped", 512, {"jump_retry": {"record": 3}}, True, True),
            ("stepped", 512, {"precision_state": "confirm"}, False, True),
            ("aborted", 512, {}, False, True),
            ("optimal", 512, {}, False, True),
            ("optimal", 1024, {}, True, True),
        ]:
            row = dict(verdict=verdict, precision=bits, **extra)
            with self.subTest(row=row):
                self.assertIs(state.preserve_checkpoint(row, None, 1024), ordinary)
                self.assertIs(state.preserve_checkpoint(row, {"record": 3}, 1024), retry)
