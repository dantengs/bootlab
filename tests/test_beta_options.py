"""New beta flags are opt-in per executable, including after a change of mode."""
import shutil
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from bootlab import builtin, cli, execute, inputs, skydive
from bootlab.replay_backend import ReplayBackend
from bootlab.solver_modes import option_errors
from test_solver_backends import OPTIMUM, STEP, RecordedSkydiveCase


class BetaOptions(RecordedSkydiveCase):
    def setUp(self):
        super().setUp()
        self.card = self.problem.run
        self.opts = self.card["skydive"]
        self.dyn = self.card["dynamical"]
        self.dyn.update(betaRefineSteps=4, betaRefineThreshold=True, betaScanFloor="0.01", betaPrune=False)
        self.card["solver"]["dualityGapThreshold"] = "1e-15"
        self.enterContext(mock.patch("bootlab.dual_mu_deploy.verify_binary"))  # synthetic solver
        self.site.dual_mu_solver = "dual"

    def driver(self, cls=skydive.Run, **kwargs):
        return cls(self.problem, self.site, self.node, self.root, self.root / "scratch", **kwargs)

    def test_exact_types_bounds_and_cli_conflicts(self):
        for dual in (True, False):
            self.opts["dual_mu"] = dual
            self.assertEqual(option_errors(self.card), [])
            for key, value in (("betaRefineSteps", True), ("betaRefineSteps", -1), ("betaRefineSteps", "4.0"),
                               ("betaRefineSteps", 2**31), ("betaPrune", 1), ("betaRefineThreshold", "no"),
                               ("betaScanFloor", "NaN"), ("betaScanFloor", "-0.01"), ("betaScanFloor", 0.01),
                               ("betaScanFloor", "0.1000000000000000000000001"), ("betaScanStep", "0"),
                               ("betaScanMax", "0.07"), ("betaRefineS", 4), ("betaPrune=True", 1)):
                with self.subTest(dual=dual, key=key, value=value), mock.patch.dict(self.dyn, {key: value}):
                    self.assertTrue(option_errors(self.card))
            with mock.patch.dict(self.dyn, betaScanMin="0.3", betaScanMax="0.3", betaScanFloor="0.3",
                                 betaPrune="True", betaRefineThreshold="False", betaRefineSteps="4"):
                self.assertEqual(option_errors(self.card), [])
            with mock.patch.dict(self.card["solver"], betaRefineSteps=4):
                self.assertIn("[dynamical]", " ".join(option_errors(self.card)))
            with mock.patch.dict(self.card["solver"], betaScanMin="0.01"):
                self.assertIn("[dynamical]", " ".join(option_errors(self.card)))
            self.assertTrue(option_errors(self.card, generated={"betaPrune": True}))
            self.assertTrue(option_errors({**self.card, "scan": {}}))

    def test_live_preflight_and_selected_generator(self):
        self.card["exec"] = {"site": "lab"}
        with mock.patch.object(inputs, "load", return_value=self.problem), \
                mock.patch.object(execute, "load_site", return_value=self.site), \
                mock.patch.object(cli, "here", side_effect=AssertionError("reserved resources")):
            with self.assertRaisesRegex(SystemExit, "beta_scan_solvers"):
                cli.cmd_run(SimpleNamespace(run_toml=self.problem.run_toml))
            with self.assertRaisesRegex(SystemExit, "beta_scan_solvers"):
                cli.cmd_resume(SimpleNamespace(run_dir=self.root))
            with self.assertRaisesRegex(SystemExit, "beta_scan_solvers"):
                cli.cmd_submit(SimpleNamespace(resume=False, target=self.problem.run_toml))
        self.site.beta_scan_solvers = [self.site.dynamical_sdp]
        self.assertEqual(self.driver().backend.program, self.site.dynamical_sdp)
        self.problem.model.update(format="bootlab-builtin/1", generator="g")
        self.site.generators["g"] = dict(pmp2sdp="pmp", dynamical_sdp="other", dual_mu_solver="custom")
        with self.assertRaisesRegex(SystemExit, "other"):
            self.driver(builtin.Skydive)
        self.opts["dual_mu"] = True
        self.site.beta_scan_solvers = "custom"  # A string must not permit substring matches.
        with self.assertRaisesRegex(SystemExit, "custom"):
            self.driver(builtin.Skydive)
        self.site.beta_scan_solvers = ["custom"]
        self.assertEqual(self.driver(builtin.Skydive).backend.solver.program, "custom")

    def test_direct_options_checked_before_launch(self):
        request = self.local_request(STEP)
        self.dyn.clear()
        backend = self.driver().backend
        request.dynamical["betaPrune"] = False
        with mock.patch.object(execute, "launch", side_effect=AssertionError("launched old binary")), \
                self.assertRaisesRegex(SystemExit, "beta_scan_solvers"):
            backend.solve(request)
        self.assertFalse((request.out_dir.parent / "new_sdp_dirs.nsv").exists())

    def test_single_point_and_finite_gap_keep_the_requested_target(self):
        self.site.beta_scan_solvers = [self.site.dynamical_sdp]
        request = self.local_request(STEP)
        backend = self.driver().backend
        for fixed in (dict(betaScanMin="0.35", betaScanMax="0.35"), dict(finiteDualityGapTarget="1e-10")):
            dyn = {**request.dynamical, **self.dyn, **fixed}
            with self.subTest(fixed=fixed), mock.patch.object(execute, "launch", side_effect=InterruptedError) as start:
                with self.assertRaises(InterruptedError):
                    backend.solve(replace(request, dynamical=dyn))
                argv = start.call_args.args[2]
                self.assertNotIn("--dualCacheLowGap", argv)
                for key, value in fixed.items():
                    self.assertEqual(argv.count("--" + key), 1)
                    self.assertEqual(argv[argv.index("--" + key) + 1], value)

    def test_replay_compares_ordered_flags_without_live_program(self):
        # Synthesized argv extension of an archived optimum, never a new certificate.
        self.dyn.clear()
        self.use_optimum_card()
        request = self.local_request(OPTIMUM)
        case = self.root / "recorded"
        shutil.copytree(OPTIMUM, case)
        cmd = case / "dynamical_sdp.cmd"
        cmd.write_text(cmd.read_text().replace("--dualityGapUpperLimit", "--betaPrune False --dualityGapUpperLimit"))
        replay = self.driver(backend="replay", replay_case=case).backend
        request.dynamical["betaPrune"] = False
        self.assertEqual(replay.solve(request).dive.verdict, "optimal")
        request.dynamical["betaPrune"] = True
        with self.assertRaisesRegex(ValueError, "dynamical"):
            replay.solve(request)

    def test_new_flags_do_not_weaken_optimum_checks(self):
        # Real 785-bit optimum files and a simulated launch at the same tolerances.
        req = self.local_request(OPTIMUM)
        req = replace(req, dynamical={**req.dynamical, **self.dyn}, gap_upper_limit="1e-3")
        self.site.beta_scan_solvers = ["dual"]
        self.opts["dual_mu"] = True
        run = self.driver()
        shutil.copytree(OPTIMUM / "out", req.out_dir)
        with mock.patch.object(execute, "launch") as launch:
            launch.return_value.wait.return_value = 0
            result = run.backend.solve(req)
            argv = launch.call_args.args[2]
            for key, expected in dict(betaRefineSteps="4", betaPrune="False", betaRefineThreshold="True",
                                      betaScanFloor="0.01", finiteDualityGapTarget="1e-10",
                                      dualCacheLowGap="1e-12").items():
                self.assertEqual(argv.count("--" + key), 1)
                self.assertEqual(argv[argv.index("--" + key) + 1], expected)
            self.assertEqual(run.optimal(result.dive, False, "1e-15"), ("converged", "allowed"))
            self.assertEqual(run.optimal(result.dive, False, "1e-16")[0], "stopped")
            with self.assertRaisesRegex(execute.SolverFormatError, "primalError"):
                run.backend.solve(replace(req, solver={**req.solver, "primalErrorThreshold": "1e-999"}))
