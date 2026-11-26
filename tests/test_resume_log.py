"""Skydive resume and submit after a stop while writing solves.jsonl."""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import benchrun, cli, execute, inputs, skydive  # noqa: E402

EXAMPLE = ROOT / "examples" / "ising"
STEPS = json.loads((ROOT / "tests" / "reference" / "ising-l11" / "bt-steps.json").read_text())["steps"]
STEP = skydive.Run.step


class ResumeLog(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        image = self.tmp / "image.sif"
        image.write_bytes(b"image")
        self.site = replace(execute.load_site("lab", ROOT / "tests" / "fixtures"), launcher="slurm", sif=str(image),
                            scratch=str(self.tmp / "scratch"), runs=str(self.tmp / "site-runs"))
        self.node = execute.Node("nodea-1", "amd1", 128, 1000)
        self.calls = []
        self.enterContext(mock.patch.object(skydive.Run, "step", autospec=True, side_effect=self.step))
        self.enterContext(mock.patch.object(cli, "here", return_value=self.node))
        self.enterContext(mock.patch.object(cli, "start_lines", return_value=[]))

    def run_dir(self, name, infinitesimal="1e-20"):
        d = self.tmp / name
        d.mkdir()
        for filename in ("model.json", "spectrum.toml", "objective.toml"):
            shutil.copy(EXAMPLE / filename, d / filename)
        input_text = (EXAMPLE / "run.toml").read_text().replace('infinitesimal  = "1e-20"',
                                                             f'infinitesimal  = "{infinitesimal}"')
        (d / "run.toml").write_text(input_text.replace("= 300", "= 2") +
                                    '\n[exec]\nsite = "lab"\n')
        return d

    def step(self, r, n, x, state, procs):
        sdir = r.scratch / f"step_{n}"
        sdir.mkdir(parents=True)  # the interrupted call's directory must have been cleared
        g = execute.generation(r.ck) if (r.ck / "checkpoint.json").exists() else 0
        rank = (r.ck / f"checkpoint_{g}_0").read_text() if g else None
        self.calls.append((n, x, state, procs, g, rank))
        r.ck.mkdir(exist_ok=True)
        (r.ck / "checkpoint.json").write_text(json.dumps({"current": g + 1, "backup": g}))
        (r.ck / f"checkpoint_{g + 1}_0").write_text(f"step {n} at {x}")
        (r.ck / "block_timings").write_text("1\n")
        r.keep_generation(1, state["precision"])
        dive = execute.Dive("stepped", **{k: v for k, v in STEPS[n - 1].items() if k not in ("step", "x")})
        return dive, 1, {}, sdir, None

    def loop(self, d):
        p = inputs.load(d / "run.toml")
        r = skydive.Run(p, self.site, self.node, d)
        s = skydive.start_state(p)
        with contextlib.redirect_stdout(io.StringIO()):
            r.loop(s["x"], s["n"], s["bfgs"], s["boundary_on"], s["procs"])

    def invoke(self, *args, launcher="slurm"):
        with mock.patch.object(execute, "load_site", return_value=replace(self.site, launcher=launcher)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main([str(a) for a in args])
        return out.getvalue()

    def submit_dry(self, d, launcher="slurm"):
        with mock.patch.object(cli.subprocess, "run", return_value=SimpleNamespace(stdout=f"{self.node.host} idle\n")) as run:
            out = self.invoke("submit", "--resume", "--dry", d, launcher=launcher)
        self.assertEqual(run.call_count, 1 if launcher == "slurm" else 0)  # sinfo only
        return out

    def test_resume_at_record_boundary(self):
        d = self.run_dir("continuous")
        self.loop(d)
        full_log = (d / "solves.jsonl").read_bytes()
        full_calls = self.calls[:]
        for tail, step, committed in (("missing", 1, 0), ("empty", 1, 0), ("torn", 1, 0),
                                      ("torn", 2, 1), ("no-newline", 1, 1)):
            with self.subTest(tail=tail, step=step):
                d = self.run_dir(f"{tail}-{step}")
                log = d / "solves.jsonl"
                ck = d / "checkpoint"
                record = skydive.Run.record

                def cut(r, line, **kw):
                    if line["step"] != step:
                        return record(r, line, **kw)
                    if tail != "missing":
                        raw = json.dumps(line).encode()
                        with log.open("ab") as f:
                            f.write(raw if tail == "no-newline" else raw[:50] if tail == "torn" else b"")
                    raise InterruptedError("stopped at the record")

                with mock.patch.object(skydive.Run, "record", cut), self.assertRaises(InterruptedError):
                    self.loop(d)
                if tail == "missing":
                    # The solver published the first checkpoint, just before the driver kept it.
                    shutil.rmtree(ck / "kept")
                before = log.read_bytes() if log.exists() else None
                plan = self.submit_dry(d)
                self.assertEqual("the checkpoint's own nodes" in plan, bool(committed))
                self.assertEqual(log.read_bytes() if log.exists() else None, before)
                self.assertEqual(execute.generation(ck), step)
                self.assertEqual(set(p.name for p in (ck / "kept").glob("*")),
                                 set() if tail == "missing" else {str(k) for k in range(1, step + 1)})
                self.calls.clear()
                self.invoke("resume", d)
                self.assertEqual(self.calls, full_calls[committed:])
                self.assertEqual(log.read_bytes(), full_log)
                self.assertEqual(execute.kept_for(ck, 2).name, "2")

    def test_bad_complete_line_fails(self):
        d = self.run_dir("bad-log")
        log = d / "solves.jsonl"
        good = (json.dumps({**STEPS[0], "node": self.node.host, "procs": 1, "verdict": "stepped"}) + "\n").encode()
        for raw, number in ((b'{"step":\n' + good, 1), (good + b'{"step":\n', 2)):
            log.write_bytes(raw)
            for args in (("resume",), ("submit", "--resume", "--dry")):
                for launcher in ("slurm", "local") if args[0] == "submit" else ("slurm",):
                    with self.subTest(line=number, args=args, launcher=launcher), \
                            self.assertRaisesRegex(SystemExit, rf"solves\.jsonl:{number}: invalid JSON"):
                        if args[0] == "resume":
                            self.invoke(*args, d, launcher=launcher)
                        else:
                            self.submit_dry(d, launcher=launcher)
                    self.assertEqual(log.read_bytes(), raw)
        self.assertEqual(self.calls, [])

    def test_local_dry_does_not_write(self):
        d = self.run_dir("local")
        log = d / "solves.jsonl"
        log.write_bytes(b'{"step":')
        self.assertIn(f" resume {d}", self.submit_dry(d, launcher="local"))
        self.assertFalse(Path(self.site.runs).exists())
        self.assertEqual(log.read_bytes(), b'{"step":')

    def use_solver_outputs(self):
        self.solved = []
        self.reason = None

        def make_pmps(r, n, x, bits):
            sdir, logs = r.work / f"step_{n}", r.dir / "steps" / str(n)
            sdir.mkdir(parents=True)
            logs.mkdir(parents=True, exist_ok=True)
            part, nsv = sdir / "continuum_rep1+_l0_d3_mat_ab.json", sdir / "pmp.nsv"
            part.write_text("{}")
            nsv.write_text(f"{part}\0")
            return sdir, logs, {"c": nsv}

        def solve(site, node, procs, center, neighbors, out, ck, solver, dynamical, state, log, **kw):
            n = int(out.parent.name.removeprefix("step_"))
            g = execute.generation(ck) if (ck / "checkpoint.json").exists() else 0
            self.solved.append((n, g, state["total_iterations"]))
            ck.mkdir(exist_ok=True)
            (ck / "checkpoint.json").write_text(json.dumps({"current": g + 1, "backup": g}))
            (ck / f"checkpoint_{g + 1}_0").write_text(f"step {n}")
            (ck / "block_timings").write_text("1\n")
            ref = STEPS[min(n, len(STEPS)) - 1]
            reason = self.reason or ref["reason"]
            out.mkdir()
            (out / "out.txt").write_text(f"terminateReason = {reason}\nprimalObjective = -1e-9\n"
                                        "dualObjective = -2e-9\ndualityGap = 1e-9\n")
            (out / "skydiving_out.txt").write_text(f"NavigatorValue = {ref['navigator']}\n"
                                                  f"dualStepSize = {ref['alpha_d']}\n")
            for filename, values, cols in (("externalParamStep.txt", ref["ext_step"], 1),
                                            ("gradient.txt", ref["gradient"], 1),
                                            ("hessBFGS.txt", sum(ref["hessian"], []), 3)):
                (out / filename).write_text(f"3 {cols}\n" + " ".join(values) + "\n")
            (out / "iterations.txt").write_text(str(ref["iterations"]))
            (out / "y.txt").write_text("1 1\n1\n")
            (out / "x_0.txt").write_text("1 1\n2\n")
            return 0

        self.enterContext(mock.patch.object(skydive.Run, "step", STEP))
        self.enterContext(mock.patch.object(skydive.Run, "make_pmps", make_pmps))
        self.enterContext(mock.patch.object(skydive.Run, "build_sdps",
                                            return_value={k: Path(k) for k in ("c", "plus_0", "plus_1", "plus_2")}))
        self.enterContext(mock.patch.object(execute, "sdp_size", return_value=(100, 10)))
        self.enterContext(mock.patch.object(execute, "job_seconds_left", return_value=3600))
        self.enterContext(mock.patch.object(skydive.bench, "solver_procs", return_value=(1, "test")))
        self.enterContext(mock.patch.object(execute, "run_dynamical_sdp", solve))

    def interrupt_append(self, d, step, through_resume=False, complete_json=False):
        record = skydive.Run.record
        log = d / "solves.jsonl"

        def cut(r, line, **kw):
            if line["step"] != step:
                return record(r, line, **kw)
            raw = json.dumps(line).encode()
            with log.open("ab") as f:
                f.write(raw if complete_json else raw[:50])
            raise InterruptedError("stopped at the record")

        with mock.patch.object(skydive.Run, "record", cut), self.assertRaises(InterruptedError):
            if through_resume:
                self.invoke("resume", d)
            else:
                self.loop(d)

    def test_completed_solve_is_recorded_once(self):
        self.use_solver_outputs()
        reference = self.run_dir("complete-reference")
        self.loop(reference)
        expected = [{k: v for k, v in r.items() if k != "seconds"} for r in cli.records(reference)]
        for step in (1, 2):
            with self.subTest(step=step):
                d = self.run_dir(f"ready-{step}")
                self.interrupt_append(d, step)
                log = d / "solves.jsonl"
                before = log.read_bytes()
                ck = d / "checkpoint"
                receipt = ck / "kept" / str(step) / "solve.json"
                raw = receipt.read_bytes()
                self.assertIn(f"record {step} has a completed solve", self.submit_dry(d))
                self.assertEqual((log.read_bytes(), receipt.read_bytes()), (before, raw))
                self.solved.clear()
                self.interrupt_append(d, step, through_resume=True)
                self.assertEqual(self.solved, [])
                self.invoke("resume", d)
                self.assertEqual(self.solved, [(2, 1, STEPS[0]["iterations"])] if step == 1 else [])
                rows = [json.loads(l) for l in log.read_bytes().splitlines()]
                self.assertEqual([{k: v for k, v in r.items() if k != "seconds"} for r in rows], expected)
                self.assertEqual(execute.generation(ck), 2)
                before = log.read_bytes()
                self.invoke("resume", d)
                self.assertEqual(log.read_bytes(), before)

    def test_complete_json_already_counts_with_a_receipt(self):
        self.use_solver_outputs()
        d = self.run_dir("recorded")
        self.interrupt_append(d, 1, complete_json=True)
        self.assertNotIn("has a completed solve", self.submit_dry(d))
        self.solved.clear()
        self.invoke("resume", d)
        self.assertEqual(self.solved, [(2, 1, STEPS[0]["iterations"])])
        self.assertEqual([l["step"] for l in cli.records(d)], [1, 2])

    def test_unproven_solve_is_done_again(self):
        self.use_solver_outputs()
        for damage in ("coordinate", "state", "hessian", "generation", "rank", "aborted"):
            with self.subTest(damage=damage):
                d = self.run_dir(damage)
                self.reason = "maxIterations exceeded" if damage == "aborted" else None
                self.interrupt_append(d, 1)
                kept = d / "checkpoint" / "kept" / "1"
                path = kept / "solve.json"
                if damage == "aborted":
                    self.assertFalse(path.exists())
                else:
                    saved = json.loads(path.read_text())
                    if damage == "coordinate":
                        saved["call"]["x"][0] += "00000000000000000001"
                    elif damage == "state":
                        saved["call"]["state"]["gap_upper_limit"] = "0.2"
                    elif damage == "hessian":
                        saved["dive"]["hessian"][0].pop()
                    elif damage == "generation":
                        saved["generation"] += 1
                    else:
                        (kept / "checkpoint_1_0").unlink()
                    path.write_text(json.dumps(saved))
                self.assertNotIn("has a completed solve", self.submit_dry(d))
                self.solved.clear()
                self.reason = None
                self.invoke("resume", d)
                self.assertEqual(self.solved, [(1, 0, 0), (2, 1, STEPS[0]["iterations"])])

    def test_recover_an_optimal_solve_and_finish(self):
        self.use_solver_outputs()
        d = self.run_dir("optimal")
        with (d / "run.toml").open("a") as f:
            f.write("\n[efm]\nlow = false\nhigh = false\n")
        self.reason = "found primal-dual optimal solution"
        self.interrupt_append(d, 1)
        self.solved.clear()
        self.invoke("resume", d)
        self.assertEqual(self.solved, [])
        result = json.loads((d / "result.json").read_text())
        self.assertEqual((result["status"], result["reason"], result["x"]), ("converged", "allowed", STEPS[0]["x"]))
        self.assertTrue((d / "endpoint" / "out" / "out.txt").is_file())

    def test_wide_optimum_only_recovers_at_the_saved_infinitesimal(self):
        self.use_solver_outputs()
        self.reason = "found primal-dual optimal solution"
        for resumed_step in ("1e-40", "2e-40", "1e-25"):
            with self.subTest(infinitesimal=resumed_step):
                run = self.run_dir(resumed_step, "1e-40")
                config = run / "run.toml"
                text = config.read_text() + "\n[efm]\nlow = false\nhigh = false\n"
                config.write_text(text)
                self.interrupt_append(run, 1)
                self.solved.clear()
                config.write_text(text.replace('infinitesimal  = "1e-40"', f'infinitesimal = "{resumed_step}"'))
                output = self.invoke("resume", run)
                self.assertEqual("recover the completed solve" in output, resumed_step == "1e-40")
                self.assertEqual(self.solved, [] if resumed_step == "1e-40" else [(1, 0, 0)])

    def test_unmarked_historical_solves_cannot_resume_with_wide(self):
        for verdict in ("stepped", "optimal"):
            with self.subTest(verdict=verdict):
                run = self.run_dir(verdict, "1e-40")
                line = {**STEPS[0], "verdict": verdict, "node": self.node.host, "procs": 1}
                (run / "solves.jsonl").write_text(json.dumps(line) + "\n")
                (run / "result.json").write_text(json.dumps({"x": line["x"], "status": "converged" if verdict == "optimal"
                                                            else "unfinished"}))
                kept = run / "checkpoint"
                kept.mkdir()
                (kept / "checkpoint.json").write_text('{"current":1,"backup":0}\n')
                before = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
                for command in (("resume",), ("submit", "--resume", "--dry")):
                    with self.assertRaisesRegex(SystemExit, "lack generator provenance.*start a new run"):
                        self.invoke(*command, run)
                self.assertEqual({path: path.read_bytes() for path in run.rglob("*") if path.is_file()}, before)
                self.assertEqual(self.calls, [])

    def test_wide_pending_receipt_must_name_the_mode(self):
        self.use_solver_outputs()
        run = self.run_dir("old-receipt", "1e-40")
        self.interrupt_append(run, 1)
        path = run / "checkpoint" / "kept" / "1" / "solve.json"
        saved = json.loads(path.read_text())
        self.assertIs(saved["call"].pop("wide_scalar"), True)
        path.write_text(json.dumps(saved))
        self.solved.clear()
        self.assertNotIn("recover the completed solve", self.invoke("resume", run))
        self.assertEqual(self.solved, [(1, 0, 0), (2, 1, STEPS[0]["iterations"])])

    def test_wide_hot_resume_uses_the_previous_accepted_record(self):
        self.use_solver_outputs()
        run = self.run_dir("wide-hot", "1e-40")
        self.interrupt_append(run, 2)
        self.assertIs(cli.records(run)[0]["wide_scalar"], True)
        config = run / "run.toml"
        config.write_text(config.read_text().replace('infinitesimal  = "1e-40"', 'infinitesimal  = "2e-40"'))
        self.solved.clear()
        self.assertNotIn("recover the completed solve", self.invoke("resume", run))
        self.assertEqual(self.solved, [(2, 1, STEPS[0]["iterations"])])

    def test_wide_without_a_wrapper_fails_run_resume_and_bench(self):
        config = self.run_dir("input", "1e-40") / "run.toml"
        missing = SimpleNamespace(poll=lambda: 127, wait=lambda: 127)
        with mock.patch.object(skydive.Run, "step", STEP), \
                mock.patch.object(execute, "start", return_value=missing) as start, \
                mock.patch.object(benchrun, "machine", return_value="test node"), \
                mock.patch.object(benchrun, "NodeRise", return_value=contextlib.nullcontext()):
            self.invoke("run", config)
            run, = Path(self.site.runs).iterdir()
            for action in ("run", "resume"):
                if action == "resume":
                    self.invoke("resume", run)
                result = json.loads((run / "result.json").read_text())
                self.assertEqual(result["status"], "failed")
                self.assertIn("wide scalar generator /opt/bootlab/bin/generator-wide exit 127", result["reason"])
                self.assertEqual(result["versions"]["generator"], "/opt/bootlab/bin/generator-wide")
            with self.assertRaisesRegex(SystemExit, "bench: wide scalar generator .* exit 127"):
                self.invoke("bench", "run", config)
        self.assertEqual(start.call_count, 3)
        for call in start.call_args_list:
            cmd, _ = call.args
            self.assertEqual(cmd[cmd.index(self.site.sif) + 1:-1], ["/opt/bootlab/bin/generator-wide", "pmp"])
            self.assertIn("wide", Path(cmd[-1]).parts)

    def test_recorded_optimum_and_retained_endpoint(self):
        self.use_solver_outputs()
        self.reason = "found primal-dual optimal solution"
        for cut in ("record", "endpoint", "finish", "missing-x", "missing-y", "short-pmp", "other-pmp", "no-receipt", "short-result"):
            with self.subTest(cut=cut):
                d = self.run_dir(cut)
                with (d / "run.toml").open("a") as f:
                    f.write("\n[efm]\nlow = false\nhigh = false\n")
                if cut in ("endpoint", "finish"):
                    method = "efm_at_end" if cut == "endpoint" else "finish"
                    with mock.patch.object(skydive.Run, method, side_effect=InterruptedError), self.assertRaises(InterruptedError):
                        self.loop(d)
                    shutil.rmtree(Path(self.site.scratch) / d.name)
                else:
                    self.interrupt_append(d, 1, complete_json=True)
                step = Path(self.site.scratch) / d.name / "step_1"
                if cut.startswith("missing-"):
                    (step / "out" / ("x_0.txt" if cut == "missing-x" else "y.txt")).unlink()
                if cut == "short-pmp":
                    next(step.glob("*.json")).write_bytes(b"{")
                if cut == "other-pmp":
                    part = next(step.glob("*.json"))
                    stamp = part.stat().st_mtime_ns + 1000000000
                    part.write_bytes(b"[]")
                    os.utime(part, ns=(stamp, stamp))
                if cut == "no-receipt":
                    (d / "checkpoint" / "kept" / "1" / "solve.json").unlink()
                if cut == "short-result":
                    (d / "result.json").write_text("{")
                before = (d / "solves.jsonl").read_bytes()
                self.solved.clear()
                self.invoke("resume", d)
                self.assertEqual(len(cli.records(d)), 1)
                self.assertEqual(json.loads((d / "result.json").read_text())["status"], "converged")
                if cut in ("missing-x", "missing-y", "short-pmp", "other-pmp", "no-receipt"):
                    self.assertEqual(self.solved, [(1, 0, 0)])
                else:
                    self.assertEqual(self.solved, [])
                    self.assertEqual((d / "solves.jsonl").read_bytes(), before)

    def test_finish_keeps_only_the_registered_spectra(self):
        self.use_solver_outputs()
        self.reason = "found primal-dual optimal solution"
        refs = [{"stage": "high-1024bits", "solve": {"x": STEPS[0]["x"], "precision": 1024}}]
        for spectra in (refs, []):
            d = self.run_dir(f"registered-{len(spectra)}")
            with mock.patch.object(skydive.Run, "efm_at_end", return_value=spectra), \
                    mock.patch.object(skydive.Run, "finish", side_effect=InterruptedError), self.assertRaises(InterruptedError):
                self.loop(d)
            shutil.rmtree(Path(self.site.scratch) / d.name)
            self.solved.clear()
            with mock.patch.object(skydive.Run, "efm_at_end", side_effect=AssertionError):
                self.invoke("resume", d)
            self.assertEqual(self.solved, [])
            self.assertEqual(json.loads((d / "result.json").read_text())["endpoint_efm"], spectra)

    def test_short_bfgs_is_not_a_step(self):
        self.use_solver_outputs()
        for middle in (False, True):
            d = self.run_dir(f"short-{middle}")
            self.loop(d)
            log = d / "solves.jsonl"
            rows = cli.records(d)
            rows[0]["hessian"][-1].pop()
            log.write_text("".join(json.dumps(row) + "\n" for row in rows[:2 if middle else 1]))
            before = log.read_bytes()
            self.solved.clear()
            if middle:
                for command in (lambda: self.invoke("resume", d), lambda: self.submit_dry(d)):
                    with self.assertRaisesRegex(SystemExit, r"solves.jsonl:1: incomplete physical"):
                        command()
                    self.assertEqual(log.read_bytes(), before)
                self.assertEqual(self.solved, [])
            else:
                self.assertIn("record 1 has a completed solve", self.submit_dry(d))
                self.assertEqual(log.read_bytes(), before)
                self.invoke("resume", d)
                self.assertEqual(self.solved, [(2, 1, STEPS[0]["iterations"])])
                self.assertEqual(cli.records(d)[0]["hessian"], STEPS[0]["hessian"])

    def test_missing_jump_source_leaves_the_torn_log_and_checkpoint(self):
        d = self.run_dir("retry")
        self.loop(d)
        ck, log = d / "checkpoint", d / "solves.jsonl"
        last = cli.last_record(d)
        retry = {**last, "step": 3, "jump_retry": {"m": 4, "step": 2, "record": 2}}
        with log.open("a") as f:
            f.write(json.dumps(retry) + '\n{"step":')
        shutil.rmtree(ck / "kept" / "2")
        before = log.read_bytes()
        files = {p.relative_to(ck): p.read_bytes() for p in ck.rglob("*") if p.is_file()}
        for command in (lambda: self.invoke("resume", d), lambda: self.submit_dry(d)):
            with self.assertRaisesRegex(SystemExit, "jump retry needs the checkpoint for record 2"):
                command()
            self.assertEqual(log.read_bytes(), before)
            self.assertEqual({p.relative_to(ck): p.read_bytes() for p in ck.rglob("*") if p.is_file()}, files)

    def test_completed_jump_retry_uses_its_source(self):
        self.use_solver_outputs()
        d = self.run_dir("ready-retry")
        self.loop(d)
        last = cli.last_record(d)
        retry = {**last, "step": 3, "jump_retry": {"m": 1, "step": 2, "record": 2}}
        with (d / "solves.jsonl").open("a") as f:
            f.write(json.dumps(retry) + "\n")
        toml = d / "run.toml"
        toml.write_text(toml.read_text().replace("= 2\n", "= 4\n"))
        self.interrupt_append(d, 4, through_resume=True)
        ck = d / "checkpoint"
        source = ck / "kept" / "2"
        kept_rank = (source / "checkpoint_2_0").read_bytes()
        self.assertEqual(self.solved[-1], (4, 2, last["iterations"]))
        self.assertIn("record 4 has a completed solve", self.submit_dry(d))
        self.solved.clear()
        self.invoke("resume", d)
        self.assertEqual(self.solved, [])
        self.assertEqual((source / "checkpoint_2_0").read_bytes(), kept_rank)
        self.assertEqual(execute.generation(ck), 3)
        self.assertEqual([r["step"] for r in cli.records(d)], [1, 2, 3, 4])
