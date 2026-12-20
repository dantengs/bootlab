"""Synthetic one-rank solve, interrupted after the receipt and before the journal append."""
import json
import shutil
from unittest import mock

from test_solver_backends import RecordedSkydiveCase
from registry_replay import stub_sdp_build
from bootlab import cli, dual_mu_deploy as deploy, execute, inputs, precision, run_identity, skydive


class DualMuRecovery(RecordedSkydiveCase):
    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch("bootlab.dual_mu_deploy.verify_binary"))  # synthetic solver
        self.site.dual_mu_solver = "custom"
        card = self.problem.run_toml
        for path in self.problem.run["inputs"].values():
            shutil.copyfile(card.parent / path, self.root / path)
        text = card.read_text().replace("[skydive]", """[skydive]
dual_mu = true
dual_mu_high_gap = "1e-10"
dual_mu_low_gap = "1e-50"
mixed_precision = true
gap_threshold_tighten = false""")
        text = text.replace("[solver]", '[solver]\ndualityGapThreshold = "1e-60"')
        text = text.replace("[dynamical]", '[dynamical]\ncenteringRThreshold = "1e-55"')
        self.card = self.root / "run.toml"
        self.card.write_text(text)

    def driver(self):
        problem = inputs.load(self.card)
        problem.run["skydive"]["max_steps"] = 1
        return skydive.Run(problem, self.site, self.node, self.root, self.root / "scratch")

    def solve(self, site, node, procs, center, neighbors, out, ck, solver, dynamical, state, log, program=None):
        self.assertEqual((program, solver["precision"], state["gap_upper_limit"]), ("custom", 768, "1e-3"))
        self.assertEqual((dynamical["finiteDualityGapTarget"], dynamical["dualCacheLowGap"]), ("1e-10", "1e-50"))
        log.with_suffix(".out").write_text("""dual-cache save_seconds=0.1 mu_high=1e-11
dual-cache mu_low=1e-51
dual-cache raw_dp 0.0001 0 0
dual-cache restore_seconds=0.1
dual-cache after mu=1e-11 R=1e-20
""")
        out.mkdir(parents=True)
        (out / "out.txt").write_text("""terminateReason = "met criteria to update sdp input files";
primalObjective = 0.2000000001;
dualObjective = 0.2;
dualityGap = 1e-10;
primalError = 1e-24;
dualError = 1e-24;
""")
        (out / "skydiving_out.txt").write_text("""NavigatorValue = 0.2;
primalStepSize = 1;
dualStepSize = 1;
beta = 1;
findMinimumQ = 1;
climbedQ = 0;
""")
        (out / "externalParamStep.txt").write_text("3 1\n0.0001 0 0\n")
        (out / "gradient.txt").write_text("3 1\n-1 0 0\n")
        (out / "hessBFGS.txt").write_text("3 3\n1 0 0\n0 1 0\n0 0 1\n")
        (out / "iterations.txt").write_text("5\n")
        ck.mkdir(exist_ok=True)
        (ck / "checkpoint.json").write_text('{"current":1,"backup":0}')
        (ck / "checkpoint_1_0").write_bytes(bytes(16))  # Empty Elemental block.
        (ck / "block_timings").write_text("1\n")
        return 0

    def test_pending_receipt_cannot_be_credited_to_an_upgraded_kernel(self):
        run = self.driver()
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3600), \
                mock.patch.object(execute, "run_dynamical_sdp", self.solve), \
                mock.patch.object(skydive.journal, "append_record", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                run.loop(**{**skydive.start_state(run.p), "procs": 1})
        saved = run.ck_store.record_path(1) / "solve.json"
        receipt = saved.read_bytes()
        with mock.patch.object(deploy, "REVISION", "a" * 40), mock.patch.object(deploy, "SHA256", "b" * 64):
            self.assertIsNone(skydive.completed_dive(self.driver().p, self.root, [], node=self.node))
        self.assertEqual(saved.read_bytes(), receipt)
        self.assertIsNotNone(skydive.completed_dive(run.p, self.root, [], node=self.node))

    def test_committed_rows_reject_same_profile_upgrade_before_resume(self):
        run = self.driver()
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3600), \
                mock.patch.object(execute, "run_dynamical_sdp", self.solve):
            run.loop(**{**skydive.start_state(run.p), "procs": 1})
        journal = self.root / "solves.jsonl"
        before = journal.read_bytes()
        for field, value in (("REVISION", "d" * 40), ("SHA256", "e" * 64)):
            with self.subTest(field=field), mock.patch.object(deploy, field, value):
                with self.assertRaisesRegex(SystemExit, "solver"):
                    skydive.read_records(self.root, problem=self.driver().p)
        self.assertEqual(before, journal.read_bytes())
        row, = skydive.read_records(self.root, problem=run.p)
        self.assertEqual((row["dual_mu_revision"], row["dual_mu_sha256"]), deploy.pin())

    def test_kernel_identity_includes_lead_paired_and_single_stages(self):
        problem = inputs.load(self.problem.run_toml, fresh=True)
        opts = problem.run["skydive"]
        for profile, beta, prefix in (("optimized", 0, "OPTIMIZED_"), ("batched", 0, "OPTIMIZED_"),
                                      ("reference", 0, "OPTIMIZED_"), ("legacy", 0, ""), ("legacy", 1, "BETA_")):
            opts.update(dual_mu_profile=profile, dual_mu_beta_mode=beta)
            identity = skydive.solve_inputs(problem)
            with self.subTest(profile=profile, beta=beta):
                with mock.patch.object(deploy, prefix + "SHA256", "a" * 64):
                    self.assertNotEqual(identity, skydive.solve_inputs(problem))
                for targets in ({"stage": "lead"}, {"high_gap": "1e-10", "low_gap": "1e-12"}, {"stage": "single"}):
                    bfgs = dict(skydive.start_state(problem)["bfgs"], dual_targets=targets)
                    state = skydive.call_state(problem, bfgs, False, "1e-15")
                    self.assertEqual((state["dual_mu_revision"], state["dual_mu_sha256"]),
                                     deploy.pin(beta, optimized=profile != "legacy"))

    def test_legacy_committed_dual_row_preserves_version_evidence_during_resume(self):
        run = self.driver()
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3600), \
                mock.patch.object(execute, "run_dynamical_sdp", self.solve):
            run.loop(**{**skydive.start_state(run.p), "procs": 1})
        row, = skydive.read_records(self.root)
        for key in ("dual_mu_kernel", "dual_mu_revision", "dual_mu_sha256"):
            row.pop(key, None)
        result = self.root / "result.json"
        original = result.read_bytes()
        for bad in (b"{", b'{"versions":{}}', original.replace(deploy.SHA256.encode(), b"b" * 64)):
            result.write_bytes(bad)
            with self.assertRaisesRegex(SystemExit, "solver"):
                run_identity.bind(run.p, self.root, [row])
        result.write_bytes(original)
        run_identity.bind(run.p, self.root, [row])
        result.unlink()  # cmd_resume removes the old summary before entering Run.loop.
        run_identity.bind(run.p, self.root, [row])
        with mock.patch.object(deploy, "REVISION", "b" * 40), self.assertRaisesRegex(SystemExit, "solver"):
            run_identity.verify(run.p, self.root, [row])

    def test_legacy_dual_identity_survives_abort_and_retracted_optimum(self):
        run = self.driver()
        result = self.root / "result.json"
        run_identity.bind(run.p, self.root, [])
        result.write_text(json.dumps({"versions": run.versions()}))
        step = {"step": 1, "verdict": "stepped", "solver_mode": {"mode": "dual_mu"}}
        aborted = {"step": 2, "verdict": "aborted", "reason": "interrupted"}
        with mock.patch.object(deploy, "SHA256", "c" * 64):
            with self.assertRaisesRegex(SystemExit, "solver"):
                run_identity.verify(run.p, self.root, [step, aborted])
        optimal = dict(step, step=2, verdict="optimal")
        run_identity.bind(run.p, self.root, [step, optimal])
        result.unlink()
        run_identity.verify(run.p, self.root, [step, optimal])
        run_identity.verify(run.p, self.root, [step])
        with self.assertRaisesRegex(SystemExit, "solver"):
            run_identity.verify(run.p, self.root, [dict(step, step=42)])

    def test_legacy_single_finish_still_binds_previous_adaptive_solver(self):
        run = self.adaptive_driver()
        run_identity.bind(run.p, self.root, [])
        step = {"step": 1, "verdict": "stepped", "dual_feedback": {"next": {"stage": "single"}}}
        optimal = {"step": 2, "verdict": "optimal"}
        result = self.root / "result.json"
        result.write_text(json.dumps({"versions": run.versions()}))
        run_identity.bind(run.p, self.root, [step, optimal])
        result.unlink()
        run_identity.bind(run.p, self.root, [step])

    def test_injected_backend_cannot_claim_an_unverified_program(self):
        from bootlab.dual_mu_backend import DualMuBackend
        from bootlab.solver_backends import SdpbCpuBackend
        from bootlab.solver_modes import DualMu, mode_settings
        p = self.driver().p
        opts = p.run["skydive"]
        cpu = SdpbCpuBackend(self.site, self.node, "old-program", mode_settings(opts))
        custom = DualMuBackend(cpu, DualMu.configured(opts))
        with self.assertRaisesRegex(ValueError, "pinned"):
            skydive.Run(p, self.site, self.node, self.root, self.root / "scratch", backend=custom)

    def test_pinned_program_is_fixed_before_lazy_backend_construction(self):
        run = self.driver()
        run.dynamical_sdp = "other"
        with self.assertRaisesRegex(ValueError, "pinned"):
            _ = run.backend
        run = self.driver()
        run.backend.solver.program = "other"
        with self.assertRaisesRegex(ValueError, "pinned"):
            run._check_kernel()
        run = self.driver()
        run.opts.update(dual_mu_adaptive=True, dual_mu_stable_centering=True, dual_mu_beta_mode=1)
        with self.assertRaisesRegex(ValueError, "pinned"):
            _ = run.backend

    def test_receipt_recovery_preserves_the_precision_input_and_commits_once(self):
        run = self.driver()
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3600), \
                mock.patch.object(execute, "run_dynamical_sdp", self.solve), \
                mock.patch.object(skydive.journal, "append_record", side_effect=InterruptedError) as append:
            with self.assertRaises(InterruptedError):
                run.loop(**{**skydive.start_state(run.p), "procs": 1})
        self.assertEqual(skydive.read_records(self.root), [])
        pending = append.call_args.args[1]
        self.assertEqual((pending["precision"], pending["precision_next"]), (768, 768))

        original = self.card.read_text()
        self.card.write_text(original.replace("1e-50", "1e-49"))
        self.assertIsNone(skydive.completed_dive(self.driver().p, self.root, [], node=self.node))
        self.site.beta_scan_solvers = ["custom"]
        self.card.write_text(original.replace("[dynamical]", "[dynamical]\nbetaPrune = true"))
        self.assertIsNone(skydive.completed_dive(self.driver().p, self.root, [], node=self.node))
        self.card.write_text(original)
        resumed = self.driver()
        completed = skydive.completed_dive(resumed.p, self.root, [], node=self.node)
        self.assertIsNotNone(completed)
        self.assertEqual(completed["generation"], 1)
        resumed.ck_store.restore(resumed.ck_store.record_path(1))
        state = completed["state"]
        with mock.patch.dict(completed["dive"], ext_step=["-1", "0", "0"]):
            with self.assertRaisesRegex(execute.SolverFormatError, "record digest"):
                resumed.loop(state["x"], state["n"], state["bfgs"], state["boundary_on"], state["procs"],
                             resume=True, completed=completed)
        self.assertEqual(skydive.read_records(self.root), [])
        resumed = self.driver()
        with mock.patch.object(resumed, "step", side_effect=AssertionError("repeated solver call")), \
                mock.patch.object(precision, "decide", wraps=precision.decide) as decide:
            resumed.loop(state["x"], state["n"], state["bfgs"], state["boundary_on"], state["procs"],
                         resume=True, completed=completed)
        # The high-state gap alone would size a new call at 512 bits.
        self.assertEqual(decide.call_args.kwargs["sizing_gap"], "1e-50")
        self.assertEqual(skydive.read_records(self.root, problem=resumed.p), [pending])

    def test_hot_single_finish_after_dual_uses_the_same_bfgs_state(self):
        self.site.node_types = {self.node.node_type: {"hosts": [self.node.host]}}
        self.enterContext(mock.patch.object(execute, "job_seconds_left", return_value=3600))
        self.site.beta_scan_solvers = ["custom", self.site.dynamical_sdp]
        card = self.card.read_text().replace("[dynamical]", """[dynamical]
betaRefineSteps = 4
betaScanFloor = "0.01"
betaPrune = "False"
betaRefineThreshold = true""")
        self.card.write_text(card)
        dual = self.driver()
        with stub_sdp_build(dual), mock.patch.object(execute, "run_dynamical_sdp", side_effect=self.solve) as launch:
            dual.loop(**{**skydive.start_state(dual.p), "procs": 1})
        dyn = launch.call_args.args[8]
        self.assertEqual((dyn["betaRefineSteps"], dyn["betaPrune"]), (4, "False"))
        self.card.write_text(card.replace("dual_mu = true", "dual_mu = false"))
        single = self.driver()
        rows = skydive.read_records(self.root, problem=single.p)
        self.assertEqual(rows[0]["solver_mode"]["mode"], "dual_mu")
        self.assertTrue(cli.place_checkpoint(single, self.root, 1, lines=rows))
        resume = skydive.resume_state(single.p, self.root, True, lines=rows)
        self.assertEqual((resume["n"], resume["x"]["deltaSig"]), (1, "0.5191"))
        state = skydive.call_state(single.p, resume["bfgs"], resume["boundary_on"], "1e-60")
        self.assertFalse(state["first_call"])
        self.assertNotIn("solver_mode", state)
        solver, dyn = single.solver_options(state["precision"], state["gap_threshold"])
        sdps = {name: single.work / name for name in single.points(resume["x"])}
        single.work.mkdir(exist_ok=True, parents=True)
        with mock.patch.object(execute, "launch", side_effect=InterruptedError) as launch:
            with self.assertRaises(InterruptedError):
                single.solve(resume["x"], state, sdps, 1, solver, dyn, single.work / "out", self.root, 0)
        argv = launch.call_args.args[2]
        self.assertEqual(argv[0], self.site.dynamical_sdp)
        self.assertNotIn("--dualCacheLowGap", argv)
        for flag, value in (("betaPrune", "False"), ("betaRefineThreshold", "True"), ("betaRefineSteps", "4"),
                            ("finiteDualityGapTarget", "0"), ("totalIterationCount", 5)):
            self.assertEqual(argv[argv.index("--" + flag) + 1], value)
        for flag, values in (("prevExternalStep", rows[0]["ext_step"]), ("prevGradientBFGS", rows[0]["gradient"]),
                             ("prevHessianBFGS", skydive.flat_hessian(rows[0]["hessian"], 3))):
            start = argv.index("--" + flag) + 1
            self.assertEqual(argv[start:start + len(values)], values)
        self.assertEqual(single.ck_store.current_generation(), 1)

    def adaptive_driver(self):
        self.card.write_text(self.card.read_text().replace("dual_mu = true", "dual_mu = true\ndual_mu_adaptive = true"))
        return self.driver()

    def solve_adaptive(self, *args, **kwargs):
        code = self.solve(*args, **kwargs)
        with args[10].with_suffix(".out").open("a") as stream:
            stream.write("finite-mu low_state primal=9e-51 dual=-1e-51 trace=1e-50 primal_error=0 dual_error=0\n")
        return code

    def test_pending_low_interval_recovers_then_switches_on_the_same_generation(self):
        run = self.adaptive_driver()
        self.enterContext(mock.patch.object(execute, "job_seconds_left", return_value=3600))
        with stub_sdp_build(run), mock.patch.object(execute, "run_dynamical_sdp", self.solve_adaptive), \
                mock.patch.object(skydive.journal, "append_record", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                run.loop(**{**skydive.start_state(run.p), "procs": 1})
        run = self.driver()
        done = skydive.completed_dive(run.p, self.root, [], node=self.node)
        self.assertEqual(done["low_state"]["trace"], "1e-50")
        run.ck_store.restore(run.ck_store.record_path(1))
        st = done["state"]
        def recover():
            run.loop(st["x"], st["n"], st["bfgs"], st["boundary_on"], st["procs"], resume=True, completed=done)
        with mock.patch.dict(done["low_state"], dual="-2e-51"):
            with self.assertRaisesRegex(execute.SolverFormatError, "record digest"):
                recover()
        with mock.patch.object(run, "step", side_effect=AssertionError("unexpected re-solve")):
            recover()
        rows = skydive.read_records(self.root, problem=run.p)
        self.assertEqual(rows[0]["dual_feedback"]["next"], {"stage": "single"})
        resume = skydive.resume_state(run.p, self.root, True, lines=rows)
        state = skydive.call_state(run.p, resume["bfgs"], False, "1e-60")
        self.assertNotIn("solver_mode", state)
        self.assertEqual(state["prev_step"], rows[0]["ext_step"])
        self.assertEqual(state["total_iterations"], 5)
        self.assertFalse(state["first_call"])
        solver, dyn = run.solver_options(state["precision"], state["gap_threshold"])
        sdps = {name: run.work / name for name in run.points(resume["x"])}
        run.work.mkdir(exist_ok=True, parents=True)
        with mock.patch.object(execute, "launch", side_effect=InterruptedError) as launch:
            with self.assertRaises(InterruptedError):
                run.solve(resume["x"], state, sdps, 1, solver, dyn, run.work / "out", self.root, 0)
        argv = launch.call_args.args[2]
        self.assertNotIn("--dualCacheLowGap", argv)
        self.assertEqual(argv[argv.index("--finiteDualityGapTarget")+1], "0")
        self.assertEqual(run.ck_store.current_generation(), 1)

    def test_fixed_history_can_enable_adaptive_targets(self):
        run = self.driver()
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3600), \
                mock.patch.object(execute, "run_dynamical_sdp", self.solve):
            run.loop(**{**skydive.start_state(run.p), "procs": 1})
        adaptive = self.adaptive_driver()
        state = skydive.resume_state(adaptive.p, self.root, True)
        call = skydive.call_state(adaptive.p, state["bfgs"], False, "1e-60")
        self.assertEqual(call["dual_targets"], {"high_gap": "1e-10", "low_gap": "1e-50"})

    def test_beta_mode_part_of_receipt_and_recovered_row(self):
        self.adaptive_driver()
        stable_card = self.card.read_text().replace("[skydive]", "[skydive]\ndual_mu_stable_centering = true")
        self.card.write_text(stable_card.replace("[skydive]", "[skydive]\ndual_mu_beta_mode = 1"))
        self.site.dual_mu_beta_solver = "custom"
        run = self.driver()

        def solve(*args, **kwargs):
            self.assertEqual(args[8]["dualBetaMode"], 1)
            code = self.solve_adaptive(*args, **kwargs)
            log = args[10].with_suffix(".out")
            log.write_text(log.read_text().replace("dual-cache raw_dp 0.0001 0 0\ndual-cache restore_seconds=0.1",
                """dual-beta model g=-1,0,0 H=1,0,0,0,1,0,0,0,1 navigator=1 mu=1e-51 logdet=0
dual-cache restore_seconds=0.1
dual-beta candidate beta=1 alpha=1 score=0.000099995 upper=0.000099995 raw_dp=0.0001,0,0
dual-beta candidate beta=0.5 alpha=skip score=skip upper=0 raw_dp=-1,0,0
dual-beta candidate beta=0.25 alpha=skip score=skip upper=0 raw_dp=-2,0,0
dual-beta winner beta=1 alpha=1 score=0.000099995 responses=1
dual-cache raw_dp 0.0001 0 0"""))
            return code

        self.enterContext(mock.patch.object(execute, "job_seconds_left", return_value=3600))
        with stub_sdp_build(run), mock.patch.object(execute, "run_dynamical_sdp", solve), \
                mock.patch.object(skydive.journal, "append_record", side_effect=InterruptedError), \
                self.assertRaises(InterruptedError):
            run.loop(**{**skydive.start_state(run.p), "procs": 1})
        self.card.write_text(stable_card)
        legacy = self.driver()
        self.assertIsNone(skydive.completed_dive(legacy.p, self.root, [], node=self.node))
        done = skydive.completed_dive(run.p, self.root, [], node=self.node)
        self.assertEqual(done["call"]["state"]["dual_mu_beta_mode"], 1)
        run.ck_store.restore(run.ck_store.record_path(1))
        s = done["state"]
        with mock.patch.object(run, "step", side_effect=AssertionError("unexpected solve")):
            run.loop(s["x"], s["n"], s["bfgs"], s["boundary_on"], s["procs"], resume=True, completed=done)
        row, = skydive.read_records(self.root, problem=run.p)
        self.assertEqual(row["dual_mu_beta_mode"], 1)
        self.assertEqual(row["beta"], "1")
        self.assertEqual(skydive.resume_state(legacy.p, self.root, True)["bfgs"]["dual_targets"],
                         row["dual_feedback"]["next"])

    def test_stable_resume_honors_the_committed_policy_and_rejects_a_different_pending_call(self):
        self.adaptive_driver()
        legacy = self.card.read_text()
        self.card.write_text(legacy.replace("[skydive]", "[skydive]\ndual_mu_stable_centering = true"))
        stable = self.driver()

        def solve(*args, **kwargs):
            self.assertIs(args[8]["stableDualCentering"], True)
            code = self.solve(*args, **kwargs)
            with args[10].with_suffix(".out").open("a") as stream:
                stream.write("finite-mu low_state primal=0.02 dual=0.02 trace=1e-50 primal_error=0 dual_error=0\n")
            return code

        self.enterContext(mock.patch.object(execute, "job_seconds_left", return_value=3600))
        with stub_sdp_build(stable), mock.patch.object(execute, "run_dynamical_sdp", solve), \
                mock.patch.object(skydive.journal, "append_record", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                stable.loop(**{**skydive.start_state(stable.p), "procs": 1})
        self.card.write_text(legacy)
        old = self.driver()
        self.assertIsNone(skydive.completed_dive(old.p, self.root, [], node=self.node))
        done = skydive.completed_dive(stable.p, self.root, [], node=self.node)
        stable.ck_store.restore(stable.ck_store.record_path(1))
        st = done["state"]
        with mock.patch.object(stable, "step", side_effect=AssertionError("unexpected solve")):
            stable.loop(st["x"], st["n"], st["bfgs"], st["boundary_on"], st["procs"], resume=True, completed=done)
        row, = skydive.read_records(self.root, problem=stable.p)
        self.assertTrue(row["dual_mu_stable_centering"])
        self.assertEqual(float(row["dual_feedback"]["next"]["low_gap"]), 1e-50)
        # Without a receipt the accepted row identifies the rule to replay.
        (stable.ck_store.record_path(1) / "solve.json").unlink()
        ck = skydive.resume_state(old.p, self.root, True, lines=[row])
        self.assertEqual(ck["bfgs"]["dual_targets"], row["dual_feedback"]["next"])
        old_row = row.copy()
        del old_row["dual_mu_stable_centering"]
        with self.assertRaisesRegex(execute.SolverFormatError, "feedback disagrees"):
            skydive.resume_state(stable.p, self.root, True, lines=[old_row])
        old_next = {"high_gap": "0.0000000001", "low_gap": "0.000000000001"}
        old_row["dual_feedback"] = dict(old_row["dual_feedback"], next=old_next)
        ck = skydive.resume_state(stable.p, self.root, True, lines=[old_row])
        self.assertEqual(ck["bfgs"]["dual_targets"], old_next)

    def test_committed_feedback_is_checked_before_resume_without_truncation(self):
        run = self.adaptive_driver()
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3600), \
                mock.patch.object(execute, "run_dynamical_sdp", self.solve_adaptive):
            run.loop(**{**skydive.start_state(run.p), "procs": 1})
        row, = skydive.read_records(self.root, problem=run.p)
        self.assertTrue(row["dual_mu_adaptive"])
        journal = self.root / "solves.jsonl"
        journal.write_text(json.dumps(dict(row, gradient=["1", "0", "0"])) + "\n")
        before = journal.read_bytes()
        with self.assertRaisesRegex(execute.SolverFormatError, "record digest"):
            skydive.read_records(self.root, problem=run.p, repair_tail=True)
        self.assertEqual(before, journal.read_bytes())

        # No retained receipt. Reconstruct the previous decision from accepted rows only.
        (run.ck_store.record_path(1) / "solve.json").unlink()
        update = row["dual_feedback"]
        single = {"next": {"stage": "single"}}
        missing = dict(row)
        del missing["dual_feedback"]
        for bad in (missing, dict(row, dual_feedback=single),
                    dict(row, dual_feedback=dict(update, next={"high_gap": "1e-4", "low_gap": "1e-6"})),
                    dict(row, dual_feedback=dict(update, low_state=dict(update["low_state"], trace="1e-10")))):
            with self.assertRaisesRegex(execute.SolverFormatError, "adaptive source"):
                skydive.resume_state(run.p, self.root, False, lines=[bad])
        tail = dict(row, step=2, dual_feedback=single)
        del tail["solver_mode"]
        restored = skydive.resume_state(run.p, self.root, True, lines=[row, tail])
        self.assertEqual(restored["bfgs"]["dual_targets"], single["next"])
        del tail["dual_feedback"]
        with self.assertRaisesRegex(execute.SolverFormatError, "adaptive source"):
            skydive.resume_state(run.p, self.root, True, lines=[row, tail])
