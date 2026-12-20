"""Synthetic checks for low-center proposals. No solver or site files are changed."""
import hashlib
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from test_solver_backends import RecordedSkydiveCase, STEP
from bootlab import cli, dual_mu_deploy as deploy, execute, sitegen, skydive
from bootlab.dual_mu_backend import check_hop
from bootlab.errors import SolverFormatError, StepFailed
from bootlab.solver_io import Dive
from bootlab.solver_modes import DualMu, option_errors, preflight_program


class DualBeta(RecordedSkydiveCase):
    def setUp(self):
        super().setUp()
        self.opts = self.problem.run["skydive"]
        self.opts.update(dual_mu=True, dual_mu_adaptive=True, dual_mu_stable_centering=True,
                         dual_mu_beta_mode=1, dual_mu_start_upper="1e-6", gap_threshold_tighten=False)
        self.problem.run["solver"]["dualityGapThreshold"] = "1e-15"
        self.site.dual_mu_solver = "legacy"
        self.site.dual_mu_beta_solver = "proposals"

    def driver(self, **kw):
        return skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch", **kw)

    def test_mode_and_private_flags(self):
        self.assertEqual(option_errors(self.problem.run), [])
        for value in (-1, 3, False, True, "1", 1.0):
            with mock.patch.dict(self.opts, dual_mu_beta_mode=value):
                self.assertTrue(option_errors(self.problem.run))
        for key in ("dual_mu", "dual_mu_adaptive", "dual_mu_stable_centering"):
            with mock.patch.dict(self.opts, {key: False}):
                self.assertTrue(option_errors(self.problem.run))
        for key in ("dualBetaMode", "dualBeta", "dualB=1"):
            for section in ("solver", "dynamical"):
                with mock.patch.dict(self.problem.run[section], {key: 2}):
                    self.assertTrue(option_errors(self.problem.run))
                    self.assertTrue(option_errors({section: {key: 1}}))
            self.assertTrue(option_errors(self.problem.run, generated={key: 1}))

    def test_same_program_all_phases_but_flag_only_when_paired(self):
        req = replace(self.local_request(STEP), gap_upper_limit="1e-3",
                      dual_targets=dict(high_gap="1e-10", low_gap="1e-12"))
        with mock.patch.object(deploy, "verify_binary"):
            for mode in (0, 1, 2):
                self.opts["dual_mu_beta_mode"] = mode
                run = self.driver()
                self.assertEqual(run.versions()["dual_mu_sha256"], deploy.pin(mode)[1])
                with mock.patch.object(execute, "launch", side_effect=InterruptedError) as start:
                    for call in (req, replace(req, step="efm"), replace(req, dual_targets={"stage": "lead"}),
                                 replace(req, dual_targets={"stage": "single"})):
                        with self.assertRaises(InterruptedError):
                            run.backend.solve(call)
                        argv = start.call_args.args[2]
                        self.assertEqual(argv[0], "proposals" if mode else "legacy")
                        if mode and call is req:
                            self.assertEqual(argv.count("--dualBetaMode"), 1)
                            self.assertEqual(argv[argv.index("--dualBetaMode") + 1], str(mode))
                        else:
                            self.assertNotIn("--dualBetaMode", argv)
                    with self.assertRaisesRegex(StepFailed, "private"):
                        run.backend.solve(replace(req, dynamical={"dualBeta": 2}))

    def test_no_implicit_fallback_and_no_live_preflight_on_replay(self):
        self.site.dual_mu_beta_solver = None
        with self.assertRaisesRegex(SystemExit, "dual_mu_beta_solver"):
            self.driver()
        replay = self.driver(backend="replay", replay_case=STEP)
        self.assertEqual(replay.backend.mode.beta_mode, 1)
        self.assertTrue(replay.backend.capabilities.replay)
        self.assertIn("/beta", sitegen._site_paths({"dual_mu_beta_solver": "/beta/solver"}, [])["binds"])

    def test_deployment_requires_matching_program_and_flag(self):
        file = self.root / "beta"
        file.write_bytes(b"synthetic binary")
        file.chmod(0o755)
        site = self.site
        site.dual_mu_beta_solver, site.binds = str(file), [str(self.root)]
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        with self.assertRaisesRegex(SystemExit, "SHA256"):
            preflight_program(self.problem, site)
        help_text = f"SDPB v{deploy.BETA_REVISION}\n" + " ".join("--" + flag for flag in deploy.FLAGS)
        for last in ("--dualBetaModeOld", "--dualBetaMode"):
            with mock.patch.object(deploy, "BETA_SHA256", digest), \
                    mock.patch.object(execute, "load_site", return_value=site), \
                    mock.patch.object(deploy.subprocess, "run", side_effect=[
                        SimpleNamespace(stdout=digest), SimpleNamespace(stdout=help_text + " " + last)]) as run:
                if last.endswith("Old"):
                    with self.assertRaisesRegex(SystemExit, "dualBetaMode"):
                        preflight_program(self.problem, site, probe=True)
                else:
                    cli.main(["check-dual-mu", "--site", "lab", "--beta-proposals"])
                self.assertEqual(run.call_args.args[0][-2:], [str(file), "--help"])

    def test_selected_direction_and_pruning_are_checked(self):
        mode = DualMu.configured(self.opts)
        dive = Dive("stepped", "", ext_step=["0.5", "-1"], alpha_p="0.25", alpha_d="0.25",
                    beta="1", find_minimum=True, climbed=False)
        log = self.root / "solver.out"
        valid = """dual-cache save_seconds=0 mu_high=5.00000e-12
dual-beta model g=-1,0 H=0,0,0,0 navigator=0.5 mu=5e-14 logdet=0
dual-cache mu_low=5.00000e-14
dual-cache restore_seconds=0
dual-beta candidate beta=1 alpha=0.4 score=0.4 upper=1 raw_dp=1,-4
dual-beta candidate beta=0.5 alpha=0.25 score=0.5 upper=2 raw_dp=2,-4
dual-beta candidate beta=0.25 alpha=skip score=skip upper=0 raw_dp=0,-4
dual-beta winner beta=0.5 alpha=0.25 score=0.5 responses=2
dual-cache raw_dp 2 -4
dual-cache after mu=4.99e-12 R=1e-15
"""
        log.write_text(valid)
        check_hop(log, dive, 512, mode, "1e-20")
        for value in (0, 2):
            with self.assertRaises(SolverFormatError):
                check_hop(log, dive, 512, replace(mode, beta_mode=value), "1e-20")
        for old, new in (("upper=0", "upper=1"), ("raw_dp=2", "raw_dp=1"), ("responses=2", "responses=3"),
                         ("winner beta=0.5", "winner beta=1"), ("score=0.4", "score=0.5")):
            log.write_text(valid.replace(old, new))
            with self.subTest(old=old), self.assertRaisesRegex(SolverFormatError, "dual-beta"):
                check_hop(log, dive, 512, mode, "1e-20")
        log.write_text(valid.replace("alpha=skip score=skip", "alpha=1 score=0").replace("responses=2", "responses=3"))
        check_hop(log, dive, 512, replace(mode, beta_mode=2), "1e-20")
        log.write_text(log.read_text().replace("alpha=1 score=0 upper=0 raw_dp=0,-4",
                                               "alpha=0.3 score=0.9 upper=3 raw_dp=3,-4"))
        with self.assertRaisesRegex(SolverFormatError, "better dual-beta"):
            check_hop(log, dive, 512, replace(mode, beta_mode=2), "1e-20")
