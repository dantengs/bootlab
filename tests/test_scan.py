"""Scan resume on the three-point built-in demo fixture, with the external programs replaced."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import builtin, cli, execute, inputs, scan  # noqa: E402


def optimum(i, x, **changes):
    return {"point": i, "x": [x], "verdict": "optimal", "reason": scan.OPTIMUM,
            "primal": "1", "dual": "1", "gap": "1e-34", **changes}


class Resume(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run_dir = root / "run"
        shutil.copytree(ROOT / "tests" / "fixtures" / "runs" / "builtin-demo", self.run_dir)
        self.journal = self.run_dir / "solves.jsonl"
        self.toml = self.run_dir / "run.toml"
        sif = root / "image"
        sif.touch()
        gen = {"program": "generator", "pmp2sdp": "pmp2sdp", "sdpb": "sdpb", "container": True}
        self.site = execute.Site("test", str(sif), [str(root)], "", str(root / "scratch"), str(root),
                                 "", "", 0, root / "bench", generators={"current": gen})
        self.node = execute.Node("test", "test", 4, 1024)
        self.calls = []
        self.generator_fails = False
        self.reason = scan.OPTIMUM
        self.enterContext(mock.patch.object(builtin, "generate", side_effect=self.generate))
        self.enterContext(mock.patch.object(execute, "build_sdps", side_effect=self.build_sdps))
        self.enterContext(mock.patch.object(execute, "job_seconds_left", return_value=3600))
        self.enterContext(mock.patch.object(execute, "run_sdpb", side_effect=self.solve))

    def generate(self, site, gen, node, request, local, log):
        log.with_suffix(".err").write_text("generator failed\n" if self.generator_fails else "")
        if self.generator_fails:
            raise execute.StepFailed("generator exit 1")
        p = request.parent / "p"
        p.mkdir(exist_ok=True)
        (p / "pmp.nsv").write_text("")
        (p / "sdpb.args.json").write_text('["--precision", "768", "--dualityGapThreshold", "1e-30"]')
        (p / "bound.json").write_text("{}")

    def build_sdps(self, site, node, lists, root, *args, **kw):
        p = root / "p"
        p.mkdir(parents=True)
        (p / "objectives.json").write_text('{"b":[0]}')
        (p / "block_info_0.json").touch()
        return {"p": p}, []

    def solve(self, site, node, program, procs, sdp, out, ck, args, log):
        self.calls.append(int(out.parent.name.split("_")[1]))
        self.assertFalse((out / "out.txt").exists())
        (out / "out.txt").write_text(f'terminateReason = "{self.reason}";\n'
                                     'primalObjective = 1;\ndualObjective   = 1;\ndualityGap      = 1e-34;\n'
                                     'primalError     = 1e-48;\ndualError       = 1e-48;\nSolver runtime  = 2;\n')
        return 15 if self.reason == "SIGTERM signal received" else 0

    def scan(self):
        cli.run_scan(inputs.load(self.toml), self.site, self.node, self.run_dir, "resume")
        result = json.loads((self.run_dir / "result.json").read_text())
        return result["status"], result["points"], result["attempts"]

    def record(self, *lines):
        self.journal.write_text("".join(json.dumps(line) + "\n" for line in lines))

    def test_sigterm(self):
        self.reason = "SIGTERM signal received"
        self.assertEqual(self.scan(), ("unfinished", 0, 1))
        self.reason = scan.OPTIMUM
        self.assertEqual(self.scan(), ("done", 3, 4))
        self.assertEqual(self.scan(), ("done", 3, 4))
        self.assertEqual(self.calls, [0, 0, 1, 2])
        rows, _ = scan.read_records(self.run_dir)
        self.assertEqual([(l["point"], l["x"]) for l in rows], [(0, ["0"]), (0, ["0"]), (1, ["-1"]), (2, ["1"])])
        self.assertEqual(rows[0]["verdict"], "aborted")
        self.assertIn("SIGTERM", (self.run_dir / "points/attempts/0/1/out.txt").read_text())
        summary = (self.run_dir / "summary.md").read_text()
        self.assertIn("3/3 (4 recorded attempts)", summary)
        self.assertIn("| 0 | 0 | attempt | unfinished: SIGTERM", summary)
        self.assertIn("| 0 | 0 | complete | found primal-dual", summary)

    def test_generator_failure(self):
        self.enterContext(mock.patch.object(scan.time, "monotonic", side_effect=count(step=1.5)))
        self.generator_fails = True
        self.assertEqual(self.scan(), ("failed", 0, 1))
        self.assertIn("recorded phases 1.5 s: generator 1.5 s, pmp2sdp not timed, solver not timed",
                      (self.run_dir / "summary.md").read_text())
        self.generator_fails = False
        self.assertEqual(self.scan(), ("done", 3, 4))
        journal = self.journal.read_bytes()
        self.assertEqual(self.scan(), ("done", 3, 4))
        self.assertEqual(self.journal.read_bytes(), journal)
        self.assertEqual(self.calls, [0, 1, 2])
        self.assertIn("generator failed", (self.run_dir / "points/attempts/0/1/generator.err").read_text())
        summary = (self.run_dir / "summary.md").read_text()
        self.assertIn("Events:\n\n- point 0: failed: generator exit 1", summary)
        timing = "recorded phases 15.0 s: generator 6.0 s, pmp2sdp 4.5 s, solver 4.5 s"
        self.assertIn(timing, summary)
        log = (self.run_dir / "driver.log").read_text()
        self.assertIn("!! point 0: failed: generator exit 1", log)
        self.assertIn("3/3 complete (4 recorded attempts)", log)
        self.assertIn(timing, log)

    def test_conversion_failure_keeps_the_elapsed_phases(self):
        with mock.patch.object(execute, "build_sdps", side_effect=execute.StepFailed("pmp2sdp exit 1")), \
                mock.patch.object(scan.time, "monotonic", side_effect=count(step=1.5)):
            self.assertEqual(self.scan(), ("failed", 0, 1))
        lines, _ = scan.read_records(self.run_dir)
        self.assertEqual(lines[0]["seconds"], {"pmp": 1.5, "sdp": 1.5})
        self.assertEqual(self.calls, [])

    def test_keeps_later_legacy_points_and_checks_exact_coordinates(self):
        self.toml.write_text(self.toml.read_text().replace('[["0"]', '[["1.0000000000000000000000001"]'))
        self.record(optimum(0, "1"), optimum(1, "-1e0"), optimum(1, "-1.000"), optimum(2, "1"),
                    optimum(0, "1.0000000000000000000000001", gap=None), optimum(3, "0"))
        (self.run_dir / "result.json").write_text('{"status":"done","reason":"3 points","points":3}')
        self.assertEqual(cli.write_summary(self.run_dir), "not finished (2/3 complete)")
        self.assertIn("Time: no phase times recorded.", (self.run_dir / "summary.md").read_text())
        self.assertEqual(self.scan(), ("done", 3, 7))
        self.assertEqual(self.calls, [0])

    def test_equal_coordinates_are_two_points_and_final_newline_is_optional(self):
        self.toml.write_text(self.toml.read_text().replace('["-1"]', '["0.0000"]'))
        self.journal.write_text(json.dumps(optimum(0, "0")))
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.calls, [1, 2])

    def interrupt_after_solve(self, fragment=None):
        def stop(driver, line):
            if fragment:
                self.journal.write_bytes(fragment)
            raise KeyboardInterrupt

        with mock.patch.object(scan.Scan, "record", stop), self.assertRaises(KeyboardInterrupt):
            self.scan()

    def test_recovers_solver_output_after_a_torn_record_on_another_scratch(self):
        self.enterContext(mock.patch.object(scan.time, "monotonic", side_effect=count(step=1.5)))
        fragment = b'{"point": 0, "x": ["0"], "verdict": "opt'
        self.interrupt_after_solve(fragment)
        self.assertIn("0/3 complete", cli.write_summary(self.run_dir))
        self.assertEqual(self.journal.read_bytes(), fragment)
        self.site.scratch += "-new"
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.calls, [0, 1, 2])
        self.assertEqual(self.journal.with_suffix(".jsonl.tail").read_bytes(), fragment + b"\n")
        self.assertIn("point 0: recovered", (self.run_dir / "driver.log").read_text())
        lines, _ = scan.read_records(self.run_dir)
        self.assertTrue(lines[0]["recovered"])
        self.assertEqual(lines[0]["seconds"], {"pmp": 1.5, "sdp": 1.5, "solve": 1.5})
        summary = (self.run_dir / "summary.md").read_text()
        self.assertIn("- partial journal record saved to solves.jsonl.tail", summary)
        self.assertIn("- point 0: recovered from out.txt", summary)
        self.assertIn("recorded phases 13.5 s: generator 4.5 s, pmp2sdp 4.5 s, solver 4.5 s", summary)

    def test_old_recovery_uses_the_solvers_own_runtime(self):
        self.interrupt_after_solve()
        saved = self.run_dir / "points/0/solve.json"
        row = json.loads(saved.read_text())
        del row["seconds"]["solve"]
        saved.write_text(json.dumps(row))
        self.assertEqual(self.scan(), ("done", 3, 3))
        lines, _ = scan.read_records(self.run_dir)
        self.assertEqual(lines[0]["seconds"]["solve"], 2)

    def test_pending_receipt_requires_explicit_integer_success(self):
        self.interrupt_after_solve()
        saved = self.run_dir / "points/0/solve.json"
        row = json.loads(saved.read_text())
        driver = scan.Scan(inputs.load(self.toml), self.site, self.node, self.run_dir)
        for code in (1, False, 0.0, "0", None):
            with self.subTest(exit_code=code):
                saved.write_text(json.dumps({**row, "exit_code": code}))
                self.assertIsNone(driver.recover(0, ["0"]))
        del row["exit_code"]  # crash after out.txt, before publishing the process status
        saved.write_text(json.dumps(row))
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.calls, [0, 0, 1, 2])

    def test_conflicting_output_cannot_be_recovered_or_accepted_live(self):
        self.interrupt_after_solve()
        out = self.run_dir / "points/0/out.txt"
        valid = out.read_text()
        for conflict in ('terminateReason = "maxIterations exceeded";', 'dualError = 1;', 'dualityGap = 1;'):
            with self.subTest(conflict=conflict):
                out.write_text(conflict + "\n" + valid)
                with self.assertRaises(execute.StepFailed):
                    scan.read_output(out)
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.calls, [0, 0, 1, 2])

    def test_keyed_journal_needs_process_status_even_with_complete_numbers(self):
        self.assertEqual(self.scan(), ("done", 3, 3))
        rows = [json.loads(row) for row in self.journal.read_text().splitlines()]
        del rows[0]["exit_code"]
        self.record(*rows)
        self.assertIn("2/3 complete", cli.write_summary(self.run_dir))

    def test_recomputes_output_from_a_different_solver_setup(self):
        self.interrupt_after_solve()
        self.toml.write_text(self.toml.read_text() + 'maxIterations = "500"\n')
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.calls, [0, 0, 1, 2])

    def test_recorded_bound_uses_the_same_inputs_as_the_solver_call(self):
        self.assertEqual(self.scan(), ("done", 3, 3))
        before = self.journal.read_bytes()
        self.toml.write_text(self.toml.read_text() + 'precision = 896\n')
        self.assertIn("0/3 complete", cli.write_summary(self.run_dir))
        self.assertEqual(self.scan(), ("done", 3, 6))
        spectrum = self.run_dir / "spectrum.toml"
        original = spectrum.read_text()
        spectrum.write_text(original.replace('"3.5"', '"4"'))
        self.assertIn("0/3 complete", cli.write_summary(self.run_dir))
        self.assertEqual(self.scan(), ("done", 3, 9))
        spectrum.write_text(original)
        self.assertEqual(self.scan(), ("done", 3, 9))
        self.assertTrue(self.journal.read_bytes().startswith(before))
        self.assertEqual(self.calls, [0, 1, 2] * 3)

    def test_interrupted_change_keeps_later_matching_results(self):
        self.assertEqual(self.scan(), ("done", 3, 3))
        rows, _ = scan.read_records(self.run_dir)
        saved = json.loads((self.run_dir / "points/0/solve.json").read_text())
        self.assertEqual(saved["solve_key"], rows[0]["solve_key"])
        model = self.run_dir / "model.json"
        card = model.read_text()
        model.write_text(card.replace('"DemoBound"', '"otherBound"'))
        self.reason = "SIGTERM signal received"
        self.assertEqual(self.scan(), ("unfinished", 0, 4))
        model.write_text(card)
        self.toml.write_text(self.toml.read_text().replace('[["0"]', '[["0.5"]'))
        driver = scan.Scan(inputs.load(self.toml), self.site, self.node, self.run_dir)
        self.assertEqual(driver.done(), 2)
        self.reason = scan.OPTIMUM
        self.assertEqual(self.scan(), ("done", 3, 5))
        self.assertEqual(self.calls, [0, 1, 2, 0, 0])

    def test_program_change_is_checked_after_recording_too(self):
        self.assertEqual(self.scan(), ("done", 3, 3))
        Path(self.site.sif).write_text("different executable image")
        self.assertEqual(self.scan(), ("done", 3, 6))

    def test_generator_behind_identical_wrapper_invalidates_results_and_pmp(self):
        binary = self.run_dir / "gen"
        binary.write_bytes(b"version-1")
        wrapper = self.run_dir / "wrapper"
        wrapper.write_text(f'#!/bin/sh\nexec "{binary.as_posix()}" "$@"\n')
        self.site.generators["current"].update(container=False, program=str(wrapper))
        problem = inputs.load(self.toml)
        first = scan.Scan(problem, self.site, self.node, self.run_dir)
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.scan(), ("done", 3, 3))
        binary.write_bytes(b"version-2")
        second = scan.Scan(problem, self.site, self.node, self.run_dir)
        self.assertEqual(self.scan(), ("done", 3, 6))
        self.assertEqual(self.calls, [0, 1, 2] * 2)
        self.assertNotEqual(first.pmp_dir, second.pmp_dir)
        current = json.loads((self.run_dir / "result.json").read_text())
        self.assertEqual(current["versions"]["generator_binary_sha256"], hashlib.sha256(b"version-2").hexdigest())

    def test_indirect_wrapper_cannot_certify_a_reusable_generator(self):
        launcher, wrapper = self.run_dir / "launcher", self.run_dir / "wrapper"
        other, binary = self.run_dir / "other", self.run_dir / "gen"
        other.write_bytes(b"other")
        binary.write_bytes(b"gen")
        launcher.write_text(f'#!/bin/sh\nexec "{binary}" "$@"\n')
        self.site.generators["current"].update(container=False, program=str(wrapper))
        problem = inputs.load(self.toml)
        for script in (f'exec "{sys.executable}" "{binary}" "$@"',
                       f'exec /usr/bin/env "{binary}" "$@"', f'exec "{launcher}" "$@"',
                       f'if [ -x "{binary}" ]; then exec "{binary}" "$@"; fi\nexec "{other}" "$@"'):
            with self.subTest(script=script):
                wrapper.write_text("#!/bin/sh\n" + script + "\n")
                first = scan.Scan(problem, self.site, self.node, self.run_dir)
                second = scan.Scan(problem, self.site, self.node, self.run_dir)
                self.assertNotEqual(first.key, second.key)
                self.assertNotEqual(first.pmp_dir, second.pmp_dir)

    def test_declared_generator_change_invalidates_pending_receipt(self):
        wrapper, binary = self.run_dir / "wrapper", self.run_dir / "gen"
        wrapper.write_text('#!/bin/sh\nexec "$PROGRAM" "$@"\n')
        binary.write_bytes(b"old")
        self.site.generators["current"].update(container=False, program=str(wrapper), binary=str(binary))
        self.interrupt_after_solve()
        binary.write_bytes(b"new")
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.calls, [0, 0, 1, 2])

    def test_unresolved_host_wrapper_never_reuses_another_invocations_results(self):
        wrapper = self.run_dir / "wrapper"
        wrapper.write_text('#!/bin/sh\nexec "$UNKNOWN/gen" "$@"\n')
        self.site.generators["current"].update(container=False, program=str(wrapper))
        self.record(optimum(0, "0"))
        self.assertEqual(self.scan(), ("done", 3, 4))
        self.assertEqual(self.scan(), ("done", 3, 7))
        self.assertEqual(self.calls, [0, 1, 2] * 2)

    def test_old_per_call_receipt_cannot_identify_a_different_journal_result(self):
        self.interrupt_after_solve()
        driver = scan.Scan(inputs.load(self.toml), self.site, self.node, self.run_dir)
        path = self.run_dir / "points/0/solve.json"
        old = json.loads(path.read_text())
        old["solve_key"] = driver.old_key
        path.write_text(json.dumps(old))
        (self.run_dir / "scan-setup.json").unlink()
        self.record(optimum(0, "0", dual="99"))
        self.assertEqual(self.scan(), ("done", 3, 4))
        self.assertEqual(self.calls, [0, 1, 2])
        rows, _ = scan.read_records(self.run_dir)
        self.assertEqual([row["dual"] for row in rows[:2]], ["99", "1"])
        self.assertEqual(rows[1]["solve_key"], driver.key)

    def test_generator_cache_depends_on_block_not_solver_precision(self):
        def parts():
            return scan.Scan(inputs.load(self.toml), self.site, self.node, self.run_dir).pmp_dir

        old = parts()
        self.toml.write_text(self.toml.read_text() + 'precision = 896\n')
        self.assertEqual(parts(), old)
        self.toml.write_text(self.toml.read_text().replace("block_precision = 768", "block_precision = 640"))
        self.assertNotEqual(parts(), old)

    def test_legacy_precision_uses_both_actual_commands_not_the_bound_defaults(self):
        self.record(*(optimum(i, x) for i, x in enumerate(("0", "-1", "1"))))
        self.toml.write_text(self.toml.read_text() + 'precision = 896\n')
        for i, converter in enumerate((768, 896, 896)):
            where = self.run_dir / "points" / str(i)
            where.mkdir(parents=True)
            (where / "pmp2sdp-p.cmd").write_text(f"pmp2sdp --precision {converter} --input p")
            (where / "sdpb.cmd").write_text("sdpb --precision 896 --sdpDir p")
        self.assertIn("2/3 complete", cli.write_summary(self.run_dir))
        self.assertEqual(self.scan(), ("done", 3, 4))
        self.assertEqual(self.calls, [0])
        self.assertIn("full solve identity was not recorded", (self.run_dir / "summary.md").read_text())
        self.assertNotIn("solve_key", scan.read_records(self.run_dir)[0][1])

    def test_legacy_input_digest_survives_retry_and_partial_failure(self):
        self.record(*(optimum(i, x) for i, x in enumerate(("0", "-1", "1"))))
        spectrum = self.run_dir / "spectrum.toml"
        saved = {"inputs": {"spectrum.toml": hashlib.sha256(spectrum.read_bytes()).hexdigest()}}
        (self.run_dir / "result.json").write_text(json.dumps(saved))
        spectrum.write_text(spectrum.read_text().replace('"3.5"', '"4"'))
        self.reason = "SIGTERM signal received"
        self.assertEqual(self.scan(), ("unfinished", 0, 4))
        self.assertIn("0/3 complete", cli.write_summary(self.run_dir))
        self.reason = scan.OPTIMUM
        self.assertEqual(self.scan(), ("done", 3, 7))
        self.assertEqual(self.calls, [0, 0, 1, 2])
        self.assertEqual(json.loads((self.run_dir / "result.legacy.json").read_text()), saved)

    def test_legacy_run_card_distinguishes_the_points_actually_run_with_it(self):
        self.record(*(optimum(i, x) for i, x in enumerate(("0", "-1", "1"))))
        driver = scan.Scan(inputs.load(self.toml), self.site, self.node, self.run_dir)
        cli.log_run_toml(driver, self.run_dir)
        driver.detail("point 0 at ['0']")
        self.toml.write_text(self.toml.read_text() + 'maxIterations = 500\n')
        cli.log_run_toml(driver, self.run_dir)
        driver.detail("point 1 at ['-1']")
        driver.detail("point 2 at ['1']")
        self.assertIn("2/3 complete", cli.write_summary(self.run_dir))
        self.assertEqual(self.scan(), ("done", 3, 4))
        self.assertEqual(self.calls, [0])

    def test_recomputes_unrecorded_output_after_the_point_changes(self):
        self.interrupt_after_solve()
        self.toml.write_text(self.toml.read_text().replace('[["0"]', '[["0.000000000000000000000001"]'))
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.calls, [0, 0, 1, 2])

    def test_recomputes_truncated_output_even_with_the_correct_setup(self):
        self.interrupt_after_solve()
        out = self.run_dir / "points/0/out.txt"
        out.write_text(out.read_text().split("Solver runtime")[0])
        self.assertEqual(self.scan(), ("done", 3, 3))
        self.assertEqual(self.calls, [0, 0, 1, 2])

    def test_reports_middle_corruption_before_launching_anything(self):
        original = json.dumps(optimum(0, "0")) + "\n{invalid\n" + json.dumps(optimum(2, "1")) + "\n"
        self.journal.write_text(original)
        with self.assertRaisesRegex(SystemExit, r"solves\.jsonl:2: invalid JSON"):
            self.scan()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.journal.read_text(), original)

    def test_submit_resume_accepts_an_uncommitted_scan_tail(self):
        self.journal.write_text('{"point":')
        self.site.launcher, self.site.python = "slurm", sys.executable
        self.site.node_types = {"test": {"physical_cores": 4, "hosts": ["test"]}}
        with mock.patch.object(execute, "site_name", return_value="test"), \
                mock.patch.object(execute, "load_site", return_value=self.site), \
                mock.patch.object(cli, "here", return_value=self.node), \
                mock.patch.object(cli.subprocess, "run", return_value=SimpleNamespace(stdout="test idle\n")):
            cli.main(["submit", "--resume", "--dry", str(self.run_dir)])
            self.assertEqual(self.journal.read_text(), '{"point":')
            cli.main(["resume", str(self.run_dir)])
        self.assertEqual(self.calls, [0, 1, 2])
        self.assertEqual(self.journal.with_suffix(".jsonl.tail").read_text(), '{"point":\n')

    def test_ope_bound_needs_an_optimum(self):
        self.reason = "found dual feasible solution"
        self.assertEqual(self.scan(), ("unfinished", 0, 1))
        line = optimum(0, "0", reason=self.reason)
        self.assertTrue(scan.complete(line, "feasibility"))
        self.assertFalse(scan.complete({**line, "reason": "dual feasible jump detected"}, "feasibility"))
        self.assertFalse(scan.complete({**line, "dual": "NaN"}, "feasibility"))
