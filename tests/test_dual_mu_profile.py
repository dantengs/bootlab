"""Driver, recovery identity and deployment of the pinned paired solver. Synthetic calls only."""
import hashlib
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from test_solver_backends import RecordedSkydiveCase, STEP
from bootlab import cli, dual_mu_deploy as deploy, execute, sitegen, skydive
from bootlab.errors import StepFailed
from bootlab.solver_modes import option_errors, preflight_program


class DualProfile(RecordedSkydiveCase):
    def setUp(self):
        super().setUp()
        self.opts = self.problem.run["skydive"]
        self.opts.update(dual_mu=True, dual_mu_adaptive=True, dual_mu_stable_centering=True,
                         dual_mu_profile="optimized", dual_mu_start_upper="1e-6", gap_threshold_tighten=False)
        self.problem.run["solver"]["dualityGapThreshold"] = "1e-15"
        self.site.dual_mu_solver = "legacy"
        self.site.dual_mu_optimized_solver = "optimized-solver"

    def driver(self, **kw):
        return skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch", **kw)

    def test_mode_validation_and_driver_owned_flags(self):
        self.assertEqual(option_errors(self.problem.run), [])
        for value in (1, False, [], "fast", "Optimized", "batched "):
            with mock.patch.dict(self.opts, dual_mu_profile=value):
                self.assertTrue(option_errors(self.problem.run))
        for setting in (dict(dual_mu=False), dict(dual_mu_stable_centering=False), dict(dual_mu_beta_mode=1),
                        dict(dual_mu_beta_mode=2), dict(dual_mu_optimized_solver="card")):
            with mock.patch.dict(self.opts, setting):
                self.assertTrue(option_errors(self.problem.run))
        with mock.patch.dict(self.opts, dual_mu_profile="legacy", dual_mu_beta_mode=1):
            self.assertEqual(option_errors(self.problem.run), [])
        for flag in ("dualMuProfile", "dualMuPro", "dualMuP=reference"):
            for section in ("solver", "dynamical"):
                with mock.patch.dict(self.problem.run[section], {flag: "batched"}):
                    self.assertTrue(option_errors(self.problem.run))
                    self.assertTrue(option_errors({section: {flag: "reference"}}))
            self.assertTrue(option_errors(self.problem.run, generated={flag: "batched"}))
        del self.opts["dual_mu_start_upper"]
        self.assertTrue(option_errors(self.problem.run))

    def test_distinct_identity_and_only_paired_calls_get_profile(self):
        req = replace(self.local_request(STEP), gap_upper_limit="1e-3",
                      dual_targets=dict(high_gap="1e-10", low_gap="1e-12"))
        identities = set()
        with mock.patch.object(deploy, "verify_binary"), \
                mock.patch.object(execute, "launch", side_effect=InterruptedError) as start:
            for profile in ("optimized", "batched", "reference", "legacy", None):
                if profile is None:
                    del self.opts["dual_mu_profile"]
                else:
                    self.opts["dual_mu_profile"] = profile
                identities.add(skydive.solve_inputs(self.problem))
                run = self.driver()
                selected = profile if profile != "legacy" else None
                self.assertEqual(run.backend.capabilities.dual_mu_profile, selected)
                self.assertEqual(run.versions().get("dual_mu_profile"), selected)
                self.assertEqual(run.versions()["dual_mu_sha256"], deploy.pin(optimized=bool(selected))[1])
                for call in (req, replace(req, step="efm"), replace(req, dual_targets={"stage": "lead"}),
                             replace(req, dual_targets={"stage": "single"})):
                    with self.assertRaises(InterruptedError):
                        run.backend.solve(call)
                    argv = start.call_args.args[2]
                    self.assertEqual(argv[0], "optimized-solver" if selected else "legacy")
                    self.assertNotIn("--dualBetaMode", argv)
                    if selected and call is req:
                        self.assertEqual(argv.count("--dualMuProfile"), 1)
                        self.assertEqual(argv[argv.index("--dualMuProfile") + 1], profile)
                    else:
                        self.assertNotIn("--dualMuProfile", argv)
                with self.assertRaisesRegex(StepFailed, "private"):
                    run.backend.solve(replace(req, dynamical={"dualMuProf": "reference"}))
        self.assertEqual(len(identities), 5)

    def test_missing_pin_fails_live_but_replay_uses_no_binary(self):
        self.site.dual_mu_optimized_solver = None
        with self.assertRaisesRegex(SystemExit, "dual_mu_optimized_solver"):
            self.driver()
        replay = self.driver(backend="replay", replay_case=STEP)
        self.assertTrue(replay.backend.capabilities.replay)
        self.assertEqual(replay.backend.capabilities.dual_mu_profile, "optimized")
        self.assertIn("/rc", sitegen._site_paths({"dual_mu_optimized_solver": "/rc/solver"}, [])["binds"])
        with mock.patch.dict(self.opts, dual_mu_profile="reference"), self.assertRaisesRegex(ValueError, "profile"):
            self.driver(backend=replay.backend)

    def test_cli_probe_exact_pin_and_profile_flag(self):
        file = self.root / "optimized"
        file.write_bytes(b"synthetic binary")
        file.chmod(0o755)
        site = self.site
        site.dual_mu_optimized_solver, site.binds = str(file), [str(self.root)]
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        with self.assertRaisesRegex(SystemExit, deploy.OPTIMIZED_REVISION):
            preflight_program(self.problem, site)
        help_text = f"SDPB v{deploy.OPTIMIZED_REVISION}\n" + " ".join("--" + flag for flag in deploy.FLAGS)
        for last in ("--dualMuProfileOld", "--dualMuProfile"):
            with mock.patch.object(deploy, "OPTIMIZED_SHA256", digest), \
                    mock.patch.object(execute, "load_site", return_value=site), \
                    mock.patch.object(deploy.subprocess, "run", side_effect=[
                        SimpleNamespace(stdout=digest), SimpleNamespace(stdout=help_text + " " + last)]) as run:
                if last.endswith("Old"):
                    with self.assertRaisesRegex(SystemExit, "dualMuProfile"):
                        preflight_program(self.problem, site, probe=True)
                else:
                    cli.main(["check-dual-mu", "--site", "lab", "--optimized"])
                self.assertEqual(run.call_args.args[0][-2:], [str(file), "--help"])
