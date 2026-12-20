"""Synthetic large-step rejection and executed retry. No historical retry outputs were retained."""
import json
import shutil
from unittest import mock

from test_solver_backends import RecordedSkydiveCase
from test_solver_contract import ROOT, STEP, read_json
from registry_replay import stub_sdp_build
from bootlab import execute, skydive
from bootlab.replay_backend import ReplayBackend


def diagonal(n):
    return [str(n), "0", "0", "0", str(n), "0", "0", "0", str(n)]


def jump_case(case, n, sigma, prev_dx, source, before, after):
    # Reuse the Ising command's launcher, ordered solver options, paths and box only.
    # All four points, BFGS inputs/outputs, summaries and successful exit codes are synthetic.
    template = read_json(STEP / "solve.json")["call"]
    state = {key: template["state"][key] for key in ("box_min", "box_max", "hessian_guess", "gap_upper_limit")}
    state.update(total_iterations=before, first_call=n == 1)
    argv = (STEP / "dynamical_sdp.cmd").read_text().split(" --totalIterationCount ")[0]
    argv += f" --totalIterationCount {before} --boundingBoxMax {' '.join(state['box_max'])}"
    argv += f" --boundingBoxMin {' '.join(state['box_min'])} --useExactHessian False"
    if source:
        state.update(prev_step=[prev_dx, "0", "0"], prev_gradient=[str(source), "0", "0"],
                     prev_hessian=diagonal(source))
        argv += f" --prevExternalStep {prev_dx} 0 0 --prevGradientBFGS {source} 0 0"
    argv += " --prevHessianBFGS " + " ".join(state.get("prev_hessian", state["hessian_guess"]))
    out = case / "out"
    out.mkdir(parents=True)
    (case / "dynamical_sdp.cmd").write_text(argv + "\n")
    shutil.copyfile(STEP / "new_sdp_dirs.nsv", case / "new_sdp_dirs.nsv")
    (case / "solve.json").write_text(json.dumps({"call": {"coords": template["coords"], "state": state,
                                                           "step": n, "x": [sigma, "1.4", "0.956"]}}))
    (case / "call.json").write_text('{"exit_code": 0}')
    (out / "out.txt").write_text('terminateReason = "met criteria to update sdp input files";\n'
                                 "primalObjective = 1.1;\ndualObjective = 1;\ndualityGap = 0.1;\n")
    (out / "skydiving_out.txt").write_text(f"findMinimumQ = {int(n == 3)};\nclimbedQ = {int(n == 4)};\n"
                                          "NavigatorValue = 1;\ndualStepSize = 0.05;\n")
    (out / "externalParamStep.txt").write_text("3 1\n" + ("0 1e-4 0" if n == 3 else "1e-4 0 0"))
    (out / "gradient.txt").write_text(f"3 1\n{n} 0 0")
    (out / "hessBFGS.txt").write_text("3 3\n" + " ".join(diagonal(n)))
    (out / "iterations.txt").write_text(str(after))
    return case


class RegistryJump(RecordedSkydiveCase):
    def test_rejected_eightfold_step_replays_fourfold_retry(self):
        # Expected input to each solve: sigma, scaled source step, BFGS source, iterations in/out.
        calls = [("0.519", None, None, 0, 100), ("0.5191", "1e-4", 1, 100, 103),
                 ("0.5199", "0.0008", 2, 103, 113), ("0.5195", "0.0004", 2, 113, 116)]
        cases = [jump_case(self.root / f"case-{n}", n, *call) for n, call in enumerate(calls, 1)]
        self.problem.run["skydive"].update(large_steps=True, max_steps=4)
        for name in ("model.json", "spectrum.toml", "objective.toml"):
            shutil.copyfile(ROOT / "examples" / "ising" / name, self.root / name)
        run = skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch",
                          backend="replay", replay_case=cases)
        self.assertIsInstance(run.backend, ReplayBackend)
        # A previous generator failure at the start makes the source step and record distinct.
        run.record({"step": 1, "x": self.problem.run["skydive"]["start"], "verdict": "aborted",
                    "node": self.node.host, "precision": 785, "reason": "failed: generator exit 1"})
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3409):
            run.loop(**{**skydive.start_state(self.problem), "procs": 128})

        records = skydive.read_records(self.root)
        self.assertEqual([r["step"] for r in records], [1, 1, 2, 3, 4])
        records = records[1:]
        self.assertEqual([r["x"][0] for r in records], [c[0] for c in calls])
        self.assertEqual([r["iterations"] for r in records], [100, 103, 113, 116])
        self.assertEqual([r["jump"] for r in records], [1, 8, 4, 1])
        self.assertEqual(records[2]["jump_retry"], {"m": 4, "step": 2, "record": 3})
        self.assertNotIn("jump_retry", records[3])
        result = read_json(self.root / "result.json")
        self.assertEqual(result["x"], ["0.5196", "1.4", "0.956"])
        self.assertEqual(result["position"]["moves"][-1]["from_record"], 3)
        self.assertEqual(result["position"]["moves"][-1]["to_record"], 5)
        self.assertFalse(run.ck.exists())
