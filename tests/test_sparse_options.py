"""Synthetic deployment and call contracts for the optional sparse grid reader."""
import hashlib
import json
import shutil
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from registry_replay import stub_sdp_build
from test_dual_mu_replay import dual_case
from test_solver_backends import RecordedSkydiveCase, STEP
from bootlab import cli, dual_mu_deploy as deploy, execute, inputs, sitegen, skydive, skydive_journal, solver_io
from bootlab.replay_backend import recorded_request
from bootlab.solver_modes import option_errors, preflight_program


class SparseOptions(RecordedSkydiveCase):
    def setUp(self):
        super().setUp()
        self.opts = self.problem.run["skydive"]
        self.opts.update(dual_mu=False, sparse_perturbations=True)
        self.site.sparse_solver = "sparse-solver"

    def driver(self, **kw):
        return skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch", **kw)

    def paired(self):
        self.opts.update(dual_mu=True, dual_mu_adaptive=True, dual_mu_stable_centering=True,
                         dual_mu_profile="optimized", dual_mu_start_upper="1e-6", gap_threshold_tighten=False)
        self.problem.run["solver"]["dualityGapThreshold"] = "1e-15"

    def test_fresh_saved_and_explicit_single_cards(self):
        card = shutil.copytree(self.problem.run_toml.parent, self.root / "ising") / "run.toml"
        original = card.read_text()
        self.assertNotIn("sparse_perturbations", inputs.load(card, fresh=True).run["skydive"])
        card.write_text(original.replace("[skydive]", "[skydive]\nsparse_perturbations = true"))
        p = inputs.load(card, fresh=True)
        self.assertEqual(p.run["skydive"]["dual_mu_profile"], "optimized")
        self.site.runs = str(self.root / "runs")
        resumed = inputs.load(cli._new_run_dir(p, self.site) / "run.toml")
        self.assertEqual(skydive.solve_inputs(resumed), skydive.solve_inputs(p))
        card.write_text(original.replace("[skydive]", "[skydive]\nsparse_perturbations = true\ndual_mu = false"))
        self.assertFalse(inputs.load(card, fresh=True).run["skydive"]["dual_mu"])

    def test_conflicts_and_owned_flags(self):
        for paired in (False, True):
            if paired:
                self.paired()
            self.assertEqual(option_errors(self.problem.run), [])
            self.assertTrue(option_errors(self.problem.run, builtin=True))
            for setting in (dict(sparse_perturbations=1), dict(sparse_perturbations="true"),
                            dict(sparse_solver="other"), dict(mixed_precision=True), dict(large_steps=True),
                            dict(dual_mu_solver="legacy"), dict(dual_mu_profile="legacy"),
                            dict(dual_mu_profile="reference"), dict(dual_mu_beta_mode=1)):
                with mock.patch.dict(self.opts, setting):
                    self.assertTrue(option_errors(self.problem.run), setting)
            for section in ("solver", "dynamical"):
                for flag in ("sparsePerturbations", "sparseP", "sparseP=1", "paramFile"):
                    with mock.patch.dict(self.problem.run[section], {flag: "x"}):
                        self.assertTrue(option_errors(self.problem.run), flag)
            with mock.patch.object(self.node, "hosts", ["a", "b"]), self.assertRaisesRegex(ValueError, "one node"):
                self.driver()
        self.opts.pop("dual_mu_profile")
        self.assertTrue(option_errors(self.problem.run))
        self.assertTrue(option_errors({"dynamical": {"sparseP=1": 1}}))

    def test_arguments_across_stages_and_disabled_call(self):
        request = self.local_request(STEP)
        with mock.patch.object(deploy, "verify_binary"), \
                mock.patch.object(execute, "launch", side_effect=InterruptedError) as launch:
            def check(run, req, profile=None):
                with self.assertRaises(InterruptedError):
                    run.backend.solve(req)
                argv = launch.call_args.args[2]
                self.assertEqual(argv[0], "sparse-solver")
                self.assertEqual(argv.count("--sparsePerturbations"), 1)
                self.assertEqual(str(argv[argv.index("--sparsePerturbations") + 1]), "1")
                if profile is None:
                    self.assertNotIn("--dualMuProfile", argv)
                else:
                    self.assertEqual(argv[argv.index("--dualMuProfile") + 1], profile)
                self.assertEqual(run.versions()["dual_mu_sha256"], deploy.SPARSE_SHA256)
                self.assertTrue(run.versions()["sparse_perturbations"])

            check(self.driver(), request)
            with mock.patch.dict(self.opts, sparse_perturbations=False):
                with self.assertRaises(InterruptedError):
                    self.driver().backend.solve(request)
                self.assertNotIn("--sparsePerturbations", launch.call_args.args[2])
            self.paired()
            req = replace(request, gap_upper_limit="1e-3", dual_targets=dict(high_gap="1e-10", low_gap="1e-12"))
            for profile in ("optimized", "batched"):
                self.opts["dual_mu_profile"] = profile
                run = self.driver()
                check(run, req, profile)
                for stage in ("lead", "single"):
                    check(run, replace(req, dual_targets={"stage": stage}))
                check(run, replace(req, step="efm"))
                with self.assertRaisesRegex(execute.StepFailed, "private"):
                    run.backend.solve(replace(req, dynamical={"sparseP": "0"}))
            self.assertNotIn("sparsePerturbations", request.dynamical)

    def test_replay_matches_the_backend_owned_sparse_option(self):
        # Synthetic variants of a recorded single-mu command. No live solver.
        request = self.local_request(STEP)
        case = shutil.copytree(STEP, self.root / "recorded")
        command = case / "dynamical_sdp.cmd"
        original = command.read_text()
        replay = self.driver(backend="replay", replay_case=case, from_receipt=True).backend
        for flag in ("", "--sparsePerturbations 0 ", "--sparsePerturbations 1 --sparsePerturbations 1 "):
            command.write_text(original.replace("--dualityGapUpperLimit", flag + "--dualityGapUpperLimit"))
            with self.assertRaisesRegex(ValueError, "dynamical|sparsePerturbations"):
                replay.solve(request)
        command.write_text(original.replace("--dualityGapUpperLimit", "--sparsePerturbations 1 --dualityGapUpperLimit"))
        self.assertEqual(replay.solve(request).dive.verdict, "stepped")
        self.assertNotIn("sparsePerturbations", request.dynamical)
        with self.assertRaisesRegex(execute.StepFailed, "private"):
            replay.solve(replace(request, dynamical={"sparseP": 1}))
        self.opts["sparse_perturbations"] = False
        with self.assertRaisesRegex(ValueError, "dynamical"):
            self.driver(backend="replay", replay_case=case, from_receipt=True).backend.solve(request)
        for flag in ("--sparsePerturbations 1", "--sparsePerturbations=1", "--sparseP 1", "--sparseP=1"):
            for changed in (original.rstrip() + " " + flag, original.replace("--sdpDir", flag + " --sdpDir")):
                command.write_text(changed + "\n")
                with self.assertRaisesRegex(ValueError, "misplaced"):
                    self.driver(backend="replay", replay_case=case, from_receipt=True).backend.solve(request)

    def test_replay_rejects_hidden_dual_parameters(self):
        self.opts["sparse_perturbations"] = False
        request = self.local_request(STEP)
        case = shutil.copytree(STEP, self.root / "recorded")
        command = case / "dynamical_sdp.cmd"
        original = command.read_text().strip()
        replay = self.driver(backend="replay", replay_case=case, from_receipt=True).backend
        for flag in ("--dualMuProfile batched", "--dualBetaMode 2", "--dualCacheLowGap 1e-16",
                     "--dualCacheDirectory /tmp/x", "--dualSeedDirectory /tmp/y", "--dualHandoffThreshold 1e-8",
                     "--betaScanMin 0.25", "--betaScanStep=0.2", "--betaScanMax 0.75",
                     "--betaClimbing 1", "--paramFile /unused", "--paramF=/unused",
                     "--numExternalParams 1", "--dualErrorThreshold 1e-5", "--dualityGapUpperLimit 1e-15",
                     "--stableDualCentering True", "--freezeOnNegative True", "--dualMuP=optimized",
                     "--dualCacheL 1e-16", "--finiteDualityGapTarget 1e-4", "--maxClimbingSteps 0"):
            with self.subTest(flag=flag):
                for text in (original + " " + flag, original.replace("--sdpDir", flag + " --sdpDir")):
                    command.write_text(text)
                    with self.assertRaises(ValueError):
                        replay.solve(request)
        command.write_text(original)
        self.assertEqual(replay.solve(request).dive.verdict, "stepped")

    def test_solver_section_cannot_declare_a_managed_prefix_as_a_native_flag(self):
        self.opts["sparse_perturbations"] = False
        case = shutil.copytree(STEP, self.root / "recorded")
        command = case / "dynamical_sdp.cmd"
        original = command.read_text()
        for key in ("dualMuP", "dualCacheL", "paramF", "centeringRTh", "paramFile=/tmp/file"):
            with self.subTest(key=key):
                command.write_text(original.replace("--numExternalParams", f"--{key} 1 --numExternalParams"))
                with self.assertRaises(ValueError):
                    recorded_request(case)
        for key in ("paramFile", "paramF", "paramFile=/tmp/file"):
            with mock.patch.dict(self.problem.run["solver"], {key: "/tmp/file"}):
                self.assertTrue(option_errors(self.problem.run))

    def test_replay_requires_a_real_exit_code_and_one_termination(self):
        self.opts["sparse_perturbations"] = False
        request = self.local_request(STEP)
        case = shutil.copytree(STEP, self.root / "recorded")
        replay = self.driver(backend="replay", replay_case=case, from_receipt=True).backend
        launch = case / "call.json"
        original = json.loads(launch.read_text())
        for code in (False, 0.0, "0", None):
            launch.write_text(json.dumps({**original, "exit_code": code}))
            with self.subTest(code=code), self.assertRaises(ValueError):
                replay.solve(request)
        launch.write_text(json.dumps(original))
        out = case / "out/out.txt"
        out.write_text('terminateReason = "maxIterations exceeded";\n' + out.read_text())
        with self.assertRaises(execute.SolverFormatError):
            replay.solve(request)

    def test_replay_rejects_collapsed_or_misplaced_profile(self):
        case = dual_case(self.root / "recorded", 785, 1, "0.519", None, None, 0, 100)
        command = case / "dynamical_sdp.cmd"
        original = command.read_text()
        for anchor, flags in (("--numExternalParams", "--dualMuProfile optimized"),
                              ("--dualityGapUpperLimit", "--dualMuProfile batched --dualMuProfile optimized"),
                              ("--dualityGapUpperLimit", "--dualMuProfile=optimized"),
                              ("--dualityGapUpperLimit", "--dualMuP optimized"),
                              ("--dualityGapUpperLimit", "--dualSeedDirectory")):
            with self.subTest(flags=flags):
                command.write_text(original.replace(anchor, flags + " " + anchor))
                with self.assertRaises(ValueError):
                    recorded_request(case)

    def test_single_mu_centering_once_live_and_replay(self):
        self.problem.run["solver"]["centeringRThreshold"] = "1e-22"
        request = self.local_request(STEP)
        request.solver["centeringRThreshold"] = "1e-22"
        case = shutil.copytree(STEP, self.root / "recorded")
        command = case / "dynamical_sdp.cmd"
        original = command.read_text().replace("--numExternalParams 3 --centeringRThreshold 1e-20",
                                               "--centeringRThreshold 1e-22 --numExternalParams 3")
        for sparse in (False, True):
            with self.subTest(sparse=sparse), mock.patch.dict(self.opts, sparse_perturbations=sparse):
                self.assertEqual(option_errors(self.problem.run), [])
                with mock.patch.object(deploy, "verify_binary"), \
                        mock.patch.object(execute, "launch", side_effect=InterruptedError) as launch:
                    with self.assertRaises(InterruptedError):
                        self.driver().backend.solve(request)
                argv = launch.call_args.args[2]
                self.assertEqual([argv[i + 1] for i, key in enumerate(argv) if key == "--centeringRThreshold"], ["1e-22"])
                self.assertEqual(request.dynamical["centeringRThreshold"], "1e-20")
                flag = "--sparsePerturbations 1 " if sparse else ""
                command.write_text(original.replace("--dualityGapUpperLimit", flag + "--dualityGapUpperLimit"))
                replay = self.driver(backend="replay", replay_case=case, from_receipt=True).backend
                self.assertEqual(replay.solve(request).dive.verdict, "stepped")
                with mock.patch.dict(request.dynamical, centeringRThreshold="1e-19"), \
                        self.assertRaisesRegex(execute.StepFailed, "only one section"):
                    replay.solve(request)
                with mock.patch.dict(self.problem.run["dynamical"], centeringRThreshold="1e-19"):
                    with self.assertRaisesRegex(ValueError, "only one section"):
                        self.driver()

    def test_single_mu_rejects_threshold_aliases(self):
        self.opts["sparse_perturbations"] = False
        for section in ("solver", "dynamical"):
            for key in ("centeringRTh", "centeringRThreshold=1e-18", "centeringRTh=1e-18"):
                with self.subTest(section=section, key=key), mock.patch.dict(self.problem.run[section], {key: "1e-22"}):
                    self.assertTrue(option_errors(self.problem.run))
                    from bootlab.solver_io import resolve_centering
                    with self.assertRaises(execute.StepFailed):
                        resolve_centering(self.problem.run["solver"], self.problem.run["dynamical"])

    def test_single_mu_centering_rejects_two_explicit_sections(self):
        card = shutil.copytree(self.problem.run_toml.parent, self.root / "ising") / "run.toml"
        text = card.read_text().replace("[skydive]", "[skydive]\ndual_mu = false")
        text = text.replace("[solver]", '[solver]\ncenteringRThreshold = "1e-22"')
        card.write_text(text.replace("[dynamical]", '[dynamical]\ncenteringRThreshold = "1e-20"'))
        with self.assertRaisesRegex(SystemExit, "only one section"):
            inputs.load(card, fresh=True)

    def test_direct_command_resolves_centering(self):
        self.opts["sparse_perturbations"] = False
        self.problem.run["solver"]["centeringRThreshold"] = "1e-22"
        with mock.patch.object(execute, "job_seconds_left", return_value=3600):
            solver, dyn = self.driver().solver_options(785, "1e-15")
        state = skydive.call_state(self.problem, skydive.start_state(self.problem)["bfgs"], False, "1e-15")
        argv = solver_io.dynamical_argv("solver", "c", "nsv", "out", "ck", solver, dyn, state)
        self.assertEqual([argv[i + 1] for i, key in enumerate(argv) if key == "--centeringRThreshold"], ["1e-22"])
        dyn["centeringRThreshold"] = "1e-24"
        with self.assertRaisesRegex(execute.StepFailed, "only one section"):
            solver_io.dynamical_argv("solver", "c", "nsv", "out", "ck", solver, dyn, state)

    def test_paired_replay_orders_sparse_after_profile_and_seed(self):
        self.paired()
        del self.opts["dual_mu_start_upper"]
        self.opts.update(max_steps=1, dual_mu_warm_low=True)
        self.problem.run["solver"]["dualityGapThreshold"] = "1e-20"
        for name in self.problem.run["inputs"].values():
            shutil.copyfile(self.problem.run_toml.parent / name, self.root / name)
        case = dual_case(self.root / "recorded", 785, 1, "0.519", None, None, 0, 100)
        receipt = case / "solve.json"
        record = json.loads(receipt.read_text())
        record["call"]["state"]["dual_targets"] = {"high_gap": "1e-10", "low_gap": "1e-12"}
        receipt.write_text(json.dumps(record))
        command = case / "dynamical_sdp.cmd"
        command.write_text(command.read_text().replace(
            "--dualityGapUpperLimit",
            "--stableDualCentering True --dualMuProfile optimized --dualSeedDirectory /unused "
            "--sparsePerturbations 1 --dualityGapUpperLimit"))
        with (case / "dynamical_sdp.out").open("a") as log:
            log.write("finite-mu low_state primal=0.2 dual=0.2 trace=1e-12 primal_error=0 dual_error=0\n")
        run = self.driver(backend="replay", replay_case=case)
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3409):
            run.loop(**{**skydive.start_state(self.problem), "procs": 128})
        row, = skydive.read_records(self.root)
        self.assertEqual(row["sparse_solver_sha256"], deploy.SPARSE_SHA256)
        self.assertEqual(row["dual_mu_profile"], "optimized")

    def test_recovery_rejects_a_changed_reader(self):
        active = skydive.solve_inputs(self.problem)
        state = skydive.call_state(self.problem, skydive.start_state(self.problem)["bfgs"], False, "1e-15")
        self.assertEqual(state["sparse_solver_sha256"], deploy.SPARSE_SHA256)
        row = {"sparse_solver_sha256": deploy.SPARSE_SHA256}
        with mock.patch.object(deploy, "SPARSE_SHA256", "changed"):
            self.assertNotEqual(active, skydive.solve_inputs(self.problem))
            with self.assertRaisesRegex(SystemExit, "sparse_perturbations"):
                skydive_journal.resume_state(self.problem, self.root, True, lines=[row])
        with self.assertRaisesRegex(SystemExit, "sparse_perturbations"):
            skydive_journal.resume_state(self.problem, self.root, True, lines=[{}])
        replay = self.driver(backend="replay", replay_case=STEP).backend
        with mock.patch.dict(self.opts, sparse_perturbations=False):
            self.assertNotEqual(active, skydive.solve_inputs(self.problem))
            with self.assertRaisesRegex(SystemExit, "sparse_perturbations"):
                skydive_journal.resume_state(self.problem, self.root, True, lines=[row])
            with self.assertRaisesRegex(ValueError, "sparse_perturbations"):
                self.driver(backend=replay)

    def test_pinned_program_and_image_flag(self):
        self.site.sparse_solver = None
        with self.assertRaisesRegex(SystemExit, "sparse_solver"):
            self.driver()
        self.assertIn("/rc", sitegen._site_paths({"sparse_solver": "/rc/solver"}, [])["binds"])
        program = self.root / "solver"
        program.write_bytes(b"synthetic")
        program.chmod(0o755)
        self.site.sparse_solver = str(program)
        self.site.binds = [str(self.root)]
        with self.assertRaisesRegex(SystemExit, deploy.SPARSE_REVISION):
            preflight_program(self.problem, self.site)
        digest = hashlib.sha256(program.read_bytes()).hexdigest()
        prefix = f"SDPB v{deploy.SPARSE_REVISION}\n" + " ".join("--" + flag for flag in deploy.FLAGS)
        for suffix in ("--sparsePerturbationsOld", "--sparsePerturbations"):
            with mock.patch.object(deploy, "SPARSE_SHA256", digest), \
                    mock.patch.object(execute, "load_site", return_value=self.site), \
                    mock.patch.object(deploy.subprocess, "run", side_effect=[
                        SimpleNamespace(stdout=digest),
                        SimpleNamespace(stdout=prefix + " --dualMuProfile " + suffix)]) as calls:
                if suffix.endswith("Old"):
                    with self.assertRaisesRegex(SystemExit, "sparsePerturbations"):
                        preflight_program(self.problem, self.site, probe=True)
                else:
                    cli.main(["check-dual-mu", "--site", "lab", "--sparse"])
                self.assertEqual(calls.call_args.args[0][-2:], [str(program), "--help"])
