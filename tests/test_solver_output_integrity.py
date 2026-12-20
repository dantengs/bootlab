"""Corrupt only temporary copies of recorded Ising output."""
import json
import shutil
from unittest import mock

from test_solver_backends import RecordedSkydiveCase
from test_solver_contract import OPTIMUM, STEP, read_json
from bootlab import execute, skydive
from bootlab.replay_backend import ReplayBackend
from bootlab.solver_backends import read_result


class SolverOutputIntegrity(RecordedSkydiveCase):
    def test_receipt_cannot_override_summary_or_present_matrix(self):
        request = self.local_request(STEP)
        for i, (name, value) in enumerate((
            ("out.txt", 'terminateReason = "SIGTERM signal received";\ndualityGap = 0.9;\n'),
            ("out.txt", 'terminateReason = "met criteria to update sdp input files";\ndualityGap = 0.9;\n'),
            ("skydiving_out.txt", "NavigatorValue = 0;\n"), ("skydiving_out.txt", "findMinimumQ = 0;\n"),
            ("skydiving_out.txt", "dualStepSize = 0;\n"), ("skydiving_out.txt", "climbedQ = 1;\n"),
            ("iterations.txt", "149"), ("gradient.txt", "3 1\n1 2 3"),
        )):
            with self.subTest(name=name, value=value):
                case = shutil.copytree(STEP, self.root / str(i))
                (case / "out" / name).write_text(value)
                with self.assertRaisesRegex(execute.SolverFormatError, "solve.json"):
                    ReplayBackend(case, self.caps, from_receipt=True).solve(request)
                self.assertFalse(request.out_dir.exists())

    def test_receipt_fills_only_missing_fields(self):
        case = shutil.copytree(STEP, self.root / "partial")
        request = self.local_request(case)
        saved = read_json(case / "solve.json")
        del saved["dive"]["beta"]
        (case / "solve.json").write_text(json.dumps(saved))
        (case / "out" / "skydiving_out.txt").write_text("beta = 0.3;\n")
        result = ReplayBackend(case, self.caps, from_receipt=True).solve(request)
        self.assertEqual(result.dive.beta, "0.3")
        self.assertTrue(result.dive.find_minimum)
        self.assertEqual(result.dive.navigator, saved["dive"]["navigator"])

    def test_failed_process_does_not_recover_a_successful_receipt(self):
        case = shutil.copytree(STEP, self.root / "failed")
        request = self.local_request(case)
        launch = read_json(case / "call.json")
        (case / "call.json").write_text(json.dumps({**launch, "exit_code": 9}))
        result = ReplayBackend(case, self.caps, from_receipt=True).solve(request)
        self.assertEqual((result.dive.verdict, result.category, result.exit_code), ("aborted", "failed", 9))
        self.assertIsNone(result.terminate_reason)
        self.assertIsNone(result.dive.gap)

    def test_optimum_preserves_unreported_evidence_and_checks_raw_replay(self):
        case = shutil.copytree(OPTIMUM, self.root / "optimum")
        request = self.local_request(case)
        saved = read_json(case / "solve.json")
        saved["dive"]["gap"] = None
        (case / "solve.json").write_text(json.dumps(saved))
        with self.assertRaisesRegex(execute.SolverFormatError, "gap"):
            ReplayBackend(case, self.caps).solve(request)
        summary = case / "out" / "out.txt"
        summary.write_text("".join(l for l in summary.read_text().splitlines(True) if not l.startswith("dualityGap")))
        result = ReplayBackend(case, self.caps, from_receipt=True).solve(request)
        self.assertIsNone(result.dive.navigator)
        self.assertIsNone(result.effective.sizing_gap)
        self.assertEqual((result.dive.ext_step, result.dive.gradient, result.dive.hessian), ([], [], []))

    def test_receipt_arrays_must_match_the_request(self):
        request = self.local_request(STEP)
        saved = read_json(STEP / "solve.json")["dive"]
        for key, bad in (("gradient", ["1", "2"]), ("ext_step", ["1", "NaN", "0"]),
                         ("hessian", [[], ["0"], []]), ("ext_step_plus", ["1", "2", "inf"])):
            with self.subTest(key=key), self.assertRaisesRegex(execute.SolverFormatError, key):
                read_result(request, STEP / "out", STEP / "dynamical_sdp", 0, saved_dive={**saved, key: bad})

    def test_matrix_shape_count_and_finiteness(self):
        request = self.local_request(STEP)
        out = shutil.copytree(STEP / "out", request.out_dir)
        files = {"externalParamStep.txt": "3 1\n1 2 3", "gradient.txt": "3 1\n4 5 6",
                 "hessBFGS.txt": "9 1\n1 2 3 4 5 6 7 8 9", "iterations.txt": "147"}
        for name, text in files.items():
            (out / name).write_text(text)
        self.assertEqual(read_result(request, out, request.log, 0).dive.hessian[1], ["4", "5", "6"])
        for name, bad in (("externalParamStep.txt", "3 1\n1 2"), ("gradient.txt", "3 1\n1 2 3 4"),
                          ("gradient.txt", "1 3\n1 2 3"), ("gradient.txt", "-3 -1\n1 2 3"),
                          ("gradient.txt", "3 1\n1 NaN 3"), ("hessBFGS.txt", "1 9\n1 2 3 4 5 6 7 8 9"),
                          ("hessBFGS.txt", "3 3\n1 2 3 4 5 6 7 8 Inf")):
            with self.subTest(name=name, bad=bad), self.assertRaises(execute.SolverFormatError):
                (out / name).write_text(bad)
                read_result(request, out, request.log, 0)
            (out / name).write_text(files[name])
        for name in ("externalParamStep.txt", "gradient.txt"):
            (out / name).write_text("2 1\n1 2")
        (out / "hessBFGS.txt").write_text("2 2\n1 0 0 1")
        with self.assertRaisesRegex(execute.SolverFormatError, "3 finite coordinates"):
            read_result(request, out, request.log, 0)

    def test_cpu_rejects_short_step_before_record_or_checkpoint(self):
        run = skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch")
        step = run.work / "step_1"
        sdps = {name: step / name for name in ("c", "plus_0", "plus_1", "plus_2")}

        def short_step(site, node, procs, center, neighbors, out, *args, **kwargs):
            shutil.copytree(STEP / "out", out)
            (out / "externalParamStep.txt").write_text("3 1\n1 2")
            return 0

        with mock.patch.object(run, "make_pmps", return_value=(step, self.root / "logs", {"c": step / "c.nsv"})), \
                mock.patch.object(run, "build_sdps", return_value=sdps), \
                mock.patch.object(execute, "job_seconds_left", return_value=3409), \
                mock.patch.object(execute, "run_dynamical_sdp", short_step), \
                mock.patch.object(run, "keep_generation") as keep, \
                self.assertRaisesRegex(execute.SolverFormatError, "externalParamStep"):
            run.loop(**{**skydive.start_state(self.problem), "procs": 1})
        keep.assert_not_called()
        self.assertFalse((self.root / "solves.jsonl").exists())
        self.assertFalse((self.root / "result.json").exists())
