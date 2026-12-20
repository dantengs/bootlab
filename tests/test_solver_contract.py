"""Replay two v0.1.0 Ising calls without starting a solver or restoring its checkpoint."""
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import execute, skydive
from bootlab.replay_backend import recorded_request
from bootlab.solver_contract import Capabilities, SolveResult

CASES = ROOT / "tests" / "fixtures" / "solver_contract" / "ising_l11"
STEP = CASES / "stepped"
OPTIMUM = CASES / "optimal"


def read_json(path):
    return json.loads(path.read_text())


def flag_values(argv, flag, size=1):
    start = argv.index(flag) + 1
    return argv[start:start + size]


class SolverContract(unittest.TestCase):
    def test_contract_import_leaves_execution_and_jump_unloaded(self):
        check = """
import sys
from pathlib import Path
src = Path(sys.argv[1])
sys.path.insert(0, str(src))
import bootlab.solver_contract as contract
assert Path(contract.__file__).resolve() == src / "bootlab" / "solver_contract.py"
loaded = {"bootlab.execute", "bootlab.jump"}.intersection(sys.modules)
assert not loaded, loaded
"""
        run = subprocess.run([sys.executable, "-I", "-B", "-c", check, ROOT / "src"],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_request_matches_ordered_sdps_and_recorded_argv(self):
        saved = read_json(STEP / "solve.json")
        request = recorded_request(STEP)
        argv = shlex.split((STEP / "dynamical_sdp.cmd").read_text())
        self.assertEqual(request.coords, ("deltaSig", "deltaEps", "theta"))
        self.assertEqual(request.x, tuple(saved["call"]["x"]))
        self.assertEqual(request.neighbors, tuple(request.center.parent / f"plus_{i}" for i in range(3)))
        self.assertEqual((STEP / "new_sdp_dirs.nsv").read_bytes(),
                         b"".join(p.as_posix().encode() + b"\0" for p in request.neighbors))
        self.assertEqual((request.precision, request.gap_threshold, request.gap_upper_limit), (785, "1e-6", "0.1"))
        self.assertEqual(request.box_min, flag_values(argv, "--boundingBoxMin", 3))
        self.assertEqual(request.box_max, flag_values(argv, "--boundingBoxMax", 3))
        self.assertEqual(request.total_iterations, int(flag_values(argv, "--totalIterationCount")[0]))
        self.assertEqual(request.prev_step, flag_values(argv, "--prevExternalStep", 3))
        self.assertEqual(request.prev_gradient, flag_values(argv, "--prevGradientBFGS", 3))
        self.assertEqual(request.prev_hessian or request.hessian_guess, flag_values(argv, "--prevHessianBFGS", 9))

    def test_stepped_result_matches_next_calls_bfgs_arguments(self):
        saved = read_json(STEP / "solve.json")
        result = SolveResult.from_v1(saved)
        dive = result.to_dive()
        self.assertTrue(skydive.complete_dive(dive, 3, saved["call"]["state"]["total_iterations"]))
        raw = execute.read_kv(STEP / "out" / "out.txt")
        self.assertEqual((dive.verdict, dive.reason, dive.gap), ("stepped", raw["terminateReason"], raw["dualityGap"]))
        next_argv = shlex.split((STEP / "next-dynamical_sdp.cmd").read_text())
        self.assertEqual(dive.ext_step, flag_values(next_argv, "--prevExternalStep", 3))
        self.assertEqual(dive.gradient, flag_values(next_argv, "--prevGradientBFGS", 3))
        self.assertEqual([value for row in dive.hessian for value in row], flag_values(next_argv, "--prevHessianBFGS", 9))
        self.assertEqual(result.effective.sizing_gap, raw["dualityGap"])

    def test_optimal_raw_files_match_saved_dive(self):
        saved = read_json(OPTIMUM / "solve.json")
        raw = execute.read_kv(OPTIMUM / "out" / "out.txt")
        code = read_json(OPTIMUM / "call.json")["exit_code"]
        parsed = execute.read_dive(OPTIMUM / "out", code, OPTIMUM / "dynamical_sdp.out", OPTIMUM / "dynamical_sdp.err")
        self.assertEqual(asdict(parsed), saved["dive"])
        request = recorded_request(OPTIMUM)
        result = SolveResult.from_dive(parsed, request, raw_output=raw, solution_files=())
        self.assertEqual(result.to_dive(), parsed)
        self.assertEqual(result.terminate_reason, "found primal-dual optimal solution")
        self.assertEqual((result.primal_error, result.dual_error), (raw["primalError"], raw["dualError"]))
        self.assertEqual((parsed.navigator, parsed.ext_step, parsed.gradient, parsed.hessian), (None, [], [], []))
        self.assertEqual(result.effective.sizing_gap, raw["dualityGap"])
        self.assertEqual(result.effective.gap_threshold, "1e-15")
        self.assertEqual(result.effective.precision, 785)
        self.assertEqual((result.effective.primal_error_threshold, result.effective.dual_error_threshold),
                         ("1e-12", "1e-12"))
        self.assertEqual(result.solution_files, ())

    def test_v1_field_presence_and_values_survive_projection(self):
        for case in (STEP, OPTIMUM):
            with self.subTest(case=case.name):
                saved = read_json(case / "solve.json")
                self.assertEqual(json.dumps(SolveResult.from_v1(saved).to_v1(saved), sort_keys=True),
                                 json.dumps(saved, sort_keys=True))
        # Older schema variant: an absent optional field alongside a present JSON null.
        saved = read_json(OPTIMUM / "solve.json")
        del saved["dive"]["ext_step_plus"]
        result = SolveResult.from_v1(saved)
        self.assertIsNone(result.solution_files)
        self.assertEqual((result.primal_error, result.dual_error), (None, None))
        self.assertEqual((result.effective.primal_error_threshold, result.effective.dual_error_threshold),
                         (None, None))
        self.assertIsNone(result.to_dive().ext_step_plus)
        self.assertEqual(result.to_v1(saved), saved)
        # A writer must serialize the result even when the envelope came from an older call.
        changed = SolveResult.from_dive(replace(result.to_dive(), primal="0.00"), recorded_request(OPTIMUM))
        written = changed.to_v1(saved)
        self.assertEqual(written["dive"]["primal"], "0.00")
        self.assertNotIn("ext_step_plus", written["dive"])
        self.assertIn("navigator", written["dive"])
        self.assertIsNone(written["dive"]["navigator"])
        self.assertNotEqual(saved["dive"]["primal"], "0.00")

    def test_nonzero_exit_rejects_stale_optimum(self):
        # Controlled perturbation: keep the real files, substitute exit 9 and omit stderr.
        request = recorded_request(OPTIMUM)
        dive = execute.read_dive(OPTIMUM / "out", 9, OPTIMUM / "dynamical_sdp.out")
        old_output = execute.read_kv(OPTIMUM / "out" / "out.txt")
        result = SolveResult.from_dive(dive, request, raw_output=old_output)
        self.assertEqual((result.dive.verdict, result.dive.reason), ("aborted", "failed: dynamical_sdp exit 9"))
        self.assertEqual((result.dive.primal, result.dive.dual, result.dive.gap), (None, None, None))
        self.assertIsNone(result.effective.sizing_gap)
        self.assertIsNone(result.terminate_reason)
        self.assertIsNone(result.primal_error)
        self.assertIsNone(result.dual_error)
        self.assertEqual(result.to_dive(), dive)

    def test_nonzero_sigterm_keeps_reported_values(self):
        # Controlled perturbation: label a copy of the recorded output as a clean SIGTERM.
        request = recorded_request(OPTIMUM)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            original = (OPTIMUM / "out" / "out.txt").read_text()
            (out / "out.txt").write_text(original.replace("found primal-dual optimal solution", "SIGTERM signal received", 1))
            raw = execute.read_kv(out / "out.txt")
            dive = execute.read_dive(out, 143)
        result = SolveResult.from_dive(dive, request, raw_output=raw)
        self.assertEqual((result.dive.verdict, result.category), ("aborted", "unfinished"))
        self.assertEqual(result.dive.reason, "unfinished: SIGTERM signal received")
        self.assertEqual(result.terminate_reason, "SIGTERM signal received")
        self.assertEqual((result.dive.primal, result.primal_error, result.effective.sizing_gap),
                         (raw["primalObjective"], raw["primalError"], raw["dualityGap"]))

    def test_single_mu_sizing_before_and_after_a_call(self):
        saved = read_json(STEP / "solve.json")
        request = recorded_request(STEP)
        caps = Capabilities.current_single_mu("0.1", sign_cooldown=5)
        self.assertEqual(caps.initial_sizing_gap, "0.1")
        profile = caps.jump_profile
        self.assertEqual((profile.max_jump, profile.iteration_base, profile.iterations_per_extra_step,
                          profile.cooldown, profile.sign_cooldown), (8, 3, 1.5, 2, 5))
        for gap in (saved["dive"]["gap"], "0.000", None):
            with self.subTest(gap=gap):
                dive = replace(execute.Dive(**saved["dive"]), gap=gap)
                self.assertEqual(SolveResult.from_dive(dive, request).effective.sizing_gap, gap)
