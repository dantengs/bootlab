"""Deployment boundary for standalone single μ and registered beta-capable solvers."""
import hashlib
import json
import os
from types import SimpleNamespace
from unittest import mock

from test_solver_backends import RecordedSkydiveCase
from bootlab import dual_mu_deploy as deploy, inputs, run_identity, sitegen, skydive
from bootlab.solver_modes import preflight_program


class MuCompatibility(RecordedSkydiveCase):
    def setUp(self):
        super().setUp()
        self.binary = self.root / "solver_3.0sky"
        self.binary.write_bytes(b"synthetic solver")
        self.binary.chmod(0o755)
        self.site.binds = [str(self.root)]
        self.site.generators = {}
        self.site.dynamical_sdp = str(self.binary)
        self.site.dynamical_sdp_sha256 = hashlib.sha256(self.binary.read_bytes()).hexdigest()

    def test_old_literal_and_explicit_single_keep_pin_without_dual_options(self):
        for explicit in (False, True):
            if explicit:
                self.problem.run["skydive"]["dual_mu"] = False
            run = skydive.Run(self.problem, self.site, self.node, self.root)
            self.assertEqual(run.backend.capabilities.mode, "single_mu")
            self.assertEqual(run.backend.program, str(self.binary))
            self.assertEqual(run.versions()["dynamical_sdp_sha256"], self.site.dynamical_sdp_sha256)
            self.assertNotIn("dual_mu_revision", run.versions())
        self.binary.write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            preflight_program(self.problem, self.site)

    def test_no_silent_switch_on_fresh_defaults_or_generator_override(self):
        fresh = inputs.load(self.problem.run_toml, fresh=True)
        with self.assertRaisesRegex(SystemExit, "dual_mu = false"):
            preflight_program(fresh, self.site)
        self.site.generators = {"g": {"dynamical_sdp": "another"}}
        with self.assertRaisesRegex(ValueError, "generator"):
            preflight_program(self.problem, self.site)
        self.site.generators.clear()
        self.site.binds = []
        with self.assertRaisesRegex(ValueError, "binds"):
            preflight_program(self.problem, self.site)

    def test_image_digest_and_registered_beta_capability(self):
        self.site.beta_scan_solvers = [str(self.binary)]
        self.problem.run["dynamical"] = {"betaRefineSteps": 4}
        help_text = "--betaRefineSteps --betaRefineThreshold --betaPrune --betaScanFloor"
        def probe(digest, flags):
            result = [SimpleNamespace(stdout=digest), SimpleNamespace(stdout=flags)]
            with mock.patch.object(deploy.subprocess, "run", side_effect=result):
                return preflight_program(self.problem, self.site, probe=True)
        with self.assertRaisesRegex(SystemExit, "mismatch"):
            probe("wrong", help_text)
        with self.assertRaisesRegex(SystemExit, "betaScanFloor"):
            probe(self.site.dynamical_sdp_sha256, help_text + "Old")
        self.assertEqual(probe(self.site.dynamical_sdp_sha256, help_text), str(self.binary))

    def test_generated_site_preserves_exact_names(self):
        programs = ["/kernels/opt/solver_3.0sky", "/kernels/sparse/solver_3.0sky"]
        paths = sitegen._site_paths(dict(beta_scan_solvers=programs), [])
        self.assertEqual(paths["beta_scan_solvers"], programs)
        for bad in (programs[0], [None], [" "]):
            with self.assertRaisesRegex(SystemExit, "beta_scan_solvers"):
                sitegen._site_paths(dict(beta_scan_solvers=bad), [])

    def test_hand_site_and_restart_preserve_standalone_pin(self):
        config = dict(dynamical_sdp=str(self.binary), dynamical_sdp_sha256=self.site.dynamical_sdp_sha256)
        paths = sitegen._site_paths(config, [])
        self.assertEqual(paths.pop("binds"), [str(self.root)])
        self.assertEqual(paths, config)
        (self.root/"checkpoint").mkdir()
        (self.root/"checkpoint/block_timings").write_text("1 2 3")  # preloaded layout, no solver state
        run_identity.single_solver(self.site, self.root, bind=True)
        run_identity.single_solver(self.site, self.root, bind=True)
        for other in (None, "a"*64):
            self.site.dynamical_sdp_sha256 = other
            with self.assertRaisesRegex(SystemExit, "pin"):
                run_identity.single_solver(self.site, self.root)

    def test_p7_result_without_marker_requires_matching_digest(self):
        (self.root/"result.json").write_text("{")
        with self.assertRaisesRegex(SystemExit, "pin"):
            run_identity.single_solver(self.site, self.root)
        (self.root/"result.json").write_text(
            '{"versions":{"dynamical_sdp_sha256":"' + self.site.dynamical_sdp_sha256 + '"}}')
        run_identity.single_solver(self.site, self.root)
        self.site.dynamical_sdp_sha256 = None
        with self.assertRaisesRegex(SystemExit, "pin"):
            run_identity.single_solver(self.site, self.root)

    def test_sdpx_mode_bound_to_marker_and_result(self):
        switches = {"BOOTLAB_OPT_QWINDOW": "1", "BOOTLAB_SDPX_DOT": "1"}
        self.site.env = {**switches, "UNRELATED": "private value"}
        run = skydive.Run(self.problem, self.site, self.node, self.root)
        versions = run.versions()
        self.assertIn("sdpx_switches_sha256", versions)
        self.assertNotIn("private value", json.dumps(versions))
        run_identity.single_solver(self.site, self.root, bind=True)
        marker = self.root / ".single-solver.sha256"
        self.assertNotEqual(marker.read_text().strip(), self.site.dynamical_sdp_sha256)
        for source in ("marker", "result"):
            if source == "result":
                marker.unlink()
                (self.root / "result.json").write_text(json.dumps({"versions": versions}))
            with self.subTest(source=source):
                self.site.env = {"BOOTLAB_SDPX_DOT": 1, "BOOTLAB_OPT_QWINDOW": "1", "OMP_NUM_THREADS": "2"}
                run_identity.single_solver(self.site, self.root)
                for new in ({}, {"BOOTLAB_SDPX_DOT": "1"}, dict(switches, BOOTLAB_OPT_QWINDOW="0"),
                            dict(switches, BOOTLAB_STEP_REFINE="1")):
                    self.site.env = new
                    with self.assertRaisesRegex(SystemExit, "pin"):
                        run_identity.single_solver(self.site, self.root)

    def test_legacy_pin_cannot_acquire_a_mode(self):
        run_identity.single_solver(self.site, self.root, bind=True)
        marker = self.root / ".single-solver.sha256"
        self.assertEqual(marker.read_text(), self.site.dynamical_sdp_sha256 + "\n")
        self.site.env = {"BOOTLAB_PC_MPI": "1"}
        with self.assertRaisesRegex(SystemExit, "pin"):
            run_identity.single_solver(self.site, self.root)

    def test_no_inherited_switch_or_container_override(self):
        for key in ("BOOTLAB_OPT_SKIP", "APPTAINERENV_BOOTLAB_SCHUR_Q", "SINGULARITYENV_BOOTLAB_X_IFMA"):
            with self.subTest(key=key), mock.patch.dict(os.environ, {key: "1"}):
                self.site.env_unset = []
                with self.assertRaisesRegex(ValueError, key):
                    deploy.verify_single(self.site)
                self.site.env_unset = [key]
                deploy.verify_single(self.site)
        self.site.env = {"APPTAINERENV_BOOTLAB_SDPX_STEP": "1"}
        with self.assertRaisesRegex(ValueError, "override"):
            deploy.verify_single(self.site)

    def test_sdpx_preflight_checks_container_values(self):
        self.site.env = {"BOOTLAB_OPT_QWIDE": "1", "BOOTLAB_PAIR_IFMA": "0"}
        def check(output):
            answers = [SimpleNamespace(stdout=value) for value in (self.site.dynamical_sdp_sha256, output, "")]
            with mock.patch.object(deploy.subprocess, "run", side_effect=answers):
                return preflight_program(self.problem, self.site, probe=True)
        self.assertEqual(check("1\n0\n"), str(self.binary))
        with self.assertRaisesRegex(SystemExit, "switches"):
            check("0\n0\n")
