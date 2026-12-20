"""Run the real dispatch and loop. Only generation, SDP construction and time are simulated."""
import json
import shutil
from dataclasses import replace
from unittest import mock

from test_solver_backends import RecordedSkydiveCase
from test_solver_contract import OPTIMUM, ROOT, read_json
from bootlab import execute, regress, report, skydive
from bootlab.replay_backend import ReplayBackend
from bootlab.solver_contract import SolveResult


class SolverIntegrity(RecordedSkydiveCase):
    def prepare(self, backend, seconds=3409):
        run = skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch", backend=backend)

        def build(n, x, bits):
            step, logs = run.work / f"step_{n}", run.dir / "steps" / str(n)
            step.mkdir(parents=True, exist_ok=True)
            logs.mkdir(parents=True, exist_ok=True)
            return step, logs, {"c": step / "pmp.nsv"}

        def sdps(n, lists, root, logs, bits):
            return {name: root / name for name in ("c", "plus_0", "plus_1", "plus_2")}

        self.enterContext(mock.patch.object(run, "make_pmps", build))
        self.enterContext(mock.patch.object(run, "build_sdps", sdps))
        self.enterContext(mock.patch.object(execute, "job_seconds_left", return_value=seconds))
        return run

    def test_effective_settings_checked_before_keep_log_or_efm(self):
        self.problem.run["skydive"]["find_boundary_direction"] = ["1", "0", "0"]
        backend = mock.Mock(capabilities=self.caps)
        run = self.prepare(backend)
        dive = execute.Dive("optimal", execute.PRIMAL_DUAL_OPTIMAL, primal="5e-8", dual="-5e-8",
                            gap="1e-7", iterations=1)

        def mismatch(request):
            result = SolveResult.from_dive(dive, request, exit_code=0)
            result.effective = replace(result.effective, **{key: value})
            return result

        backend.solve.side_effect = mismatch
        with mock.patch.object(run, "keep_generation") as keep, mock.patch.object(run, "optimal") as certify, \
                mock.patch.object(run, "efm_stage") as efm:
            for key, value in (("precision", 512), ("gap_threshold", "1e-8"), ("gap_upper_limit", "0.9"),
                               ("primal_error_threshold", None), ("dual_error_threshold", "1e-8")):
                with self.subTest(key=key), self.assertRaisesRegex(execute.SolverFormatError, key):
                    run.loop(**{**skydive.start_state(self.problem), "procs": 1, "boundary_on": True})
            s = skydive.start_state(self.problem)
            state = skydive.call_state(self.problem, s["bfgs"], True, "1e-6")
            run.efm["gap"] = "1e-40"
            with self.assertRaisesRegex(execute.SolverFormatError, "dual_error_threshold"):
                run.efm_continue(s["x"], dive, state, 1, 1, run.work / "step_1", self.root / "pmp.nsv")
            for method in (keep, certify, efm):
                method.assert_not_called()
        for name in ("solves.jsonl", "result.json", "checkpoint", "endpoint"):
            self.assertFalse((self.root / name).exists())

    def replay_optimum(self):
        self.use_optimum_card()
        case = shutil.copytree(OPTIMUM, self.root / "case")
        saved = read_json(case / "solve.json")
        call = saved["call"]
        # Synthetic single-record history around the original step, without the first 156 rows.
        call.update(record=1, previous=None, source=None)
        (case / "solve.json").write_text(json.dumps(saved))
        for name in ("model.json", "spectrum.toml", "objective.toml"):
            shutil.copyfile(ROOT / "examples" / "ising" / name, self.root / name)
        execute.prepare_scratch(self.site, self.node, self.root, self.root / "scratch")
        request = self.local_request(case)
        run = self.prepare(ReplayBackend(case, self.caps), 900 + int(request.solver["maxRuntime"]))
        x = dict(zip(call["coords"], call["x"]))
        return run, (x, 156, call["state"], False, request.procs)

    def test_changed_spectrum_rejected_before_append(self):
        run, args = self.replay_optimum()
        self.assertEqual(run.p.spectrum["gap"][0]["delta"], "3")
        run.p.spectrum["gap"][0]["delta"] = "4"
        with self.assertRaisesRegex(ValueError, "inputs"):
            run.loop(*args)
        for name in ("solves.jsonl", "result.json", "endpoint"):
            self.assertFalse((self.root / name).exists())

    def test_replay_rejects_an_interrupted_run_before_touching_its_journal(self):
        run, args = self.replay_optimum()
        run.ck.mkdir(exist_ok=True)
        journal = self.root / "solves.jsonl"
        journal.write_bytes(b'{"step": 1}\n')
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            run.loop(*args)
        self.assertEqual(journal.read_bytes(), b'{"step": 1}\n')
        self.assertFalse((self.root / "result.json").exists())

    def test_replay_cannot_publish_or_resume_a_certificate(self):
        run, args = self.replay_optimum()
        with mock.patch.object(run, "optimal") as certify, mock.patch.object(run, "efm_at_end") as efm:
            run.loop(*args)
        certify.assert_not_called()
        efm.assert_not_called()
        row, = skydive.read_records(self.root)
        result = read_json(self.root / "result.json")
        self.assertEqual((result["status"], result["replay"]["job"]), ("replayed", 2))
        self.assertEqual(row["replay"], result["replay"])
        self.assertFalse((self.root / "endpoint").exists())
        self.assertFalse(skydive.physical_record(row, self.problem))
        self.assertIn("replay", report.summary_md("test", self.problem.run, [row], result, "")[0])
        with self.assertRaisesRegex(SystemExit, "replay"):
            skydive.read_records(self.root, problem=self.problem, repair_tail=True)
        self.assertEqual(skydive.read_records(self.root), [row])
        with self.assertRaisesRegex(ValueError, "replay"):
            regress.check(self.root)

    def test_replay_step_and_history_must_match(self):
        run, args = self.replay_optimum()
        case = run.backend.case
        saved = read_json(case / "solve.json")
        for key, wrong in (("step", 158), ("record", 2), ("previous", "other"), ("source", [1, 1])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                (case / "solve.json").write_text(json.dumps({**saved, "call": {**saved["call"], key: wrong}}))
                run.loop(*args)
        self.assertFalse((self.root / "solves.jsonl").exists())

    def test_reconstructed_call_without_inputs_remains_replay_only(self):
        run, args = self.replay_optimum()
        path = run.backend.case / "solve.json"
        saved = read_json(path)
        del saved["call"]["inputs"]
        path.write_text(json.dumps(saved))
        run.loop(*args)
        result = read_json(self.root / "result.json")
        self.assertEqual(result["status"], "replayed")
        self.assertFalse(result["replay"]["inputs_verified"])
        self.assertFalse((self.root / "endpoint").exists())
