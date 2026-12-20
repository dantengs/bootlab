"""Fresh defaults, literal recovery and deployment checks without a cluster."""
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bootlab import cli, dual_mu_deploy as deploy, execute, inputs, skydive
from bootlab.skydive_journal import solve_inputs
from bootlab.solver_modes import preflight_program


ROOT = Path(__file__).resolve().parents[1]


class DefaultSearch(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.card = shutil.copytree(ROOT / "examples" / "ising", self.root / "source") / "run.toml"
        self.text = self.card.read_text()
        self.site = execute.load_site("lab", ROOT / "tests" / "fixtures")
        self.site.runs = str(self.root / "runs")

    def test_default_is_written_once_and_literal_legacy_card_is_unchanged(self):
        old = inputs.load(self.card)
        p = inputs.load(self.card, fresh=True)
        self.assertNotIn("dual_mu", old.run["skydive"])
        self.assertNotIn("dualityGapThreshold", old.run["solver"])
        self.assertEqual(p.run["solver"]["dualityGapThreshold"], "1e-15")
        opts = p.run["skydive"]
        self.assertEqual(opts["dual_mu_profile"], "optimized")
        for k in ("dual_mu", "dual_mu_adaptive", "dual_mu_stable_centering", "dual_mu_low_handoff",
                  "dual_mu_warm_low", "dual_mu_relative_entry"):
            self.assertIs(opts[k], True, k)
        self.assertFalse(opts["gap_threshold_tighten"])
        self.assertEqual([opts[k] for k in ("dual_mu_start_upper", "dual_mu_seed_max_shift", "dual_mu_handoff_factor")],
                         ["1e-6", "10", "1"])
        saved = cli._new_run_dir(p, self.site)
        resumed = inputs.load(saved / "run.toml")
        self.assertEqual(resumed.run, p.run)
        self.assertEqual(solve_inputs(resumed), solve_inputs(p))
        self.assertNotEqual(solve_inputs(old), solve_inputs(p))
        self.assertEqual(self.card.read_text(), self.text)

    def test_profile_inference_respects_explicit_kernel_staged_resume_and_opt_out(self):
        for profile in ("legacy", "batched", "reference"):
            self.card.write_text(self.text.replace("[skydive]", f'[skydive]\ndual_mu_profile = "{profile}"'))
            self.assertEqual(inputs.load(self.card, fresh=True).run["skydive"]["dual_mu_profile"], profile)
        staged = """[skydive]
dual_mu = true
dual_mu_adaptive = true
dual_mu_stable_centering = true
dual_mu_start_upper = "1e-6"
gap_threshold_tighten = false
"""
        base = self.text.replace("[solver]", '[solver]\ndualityGapThreshold = "1e-15"')
        for setting in ("", 'dual_mu_solver = "legacy"', "dual_mu_beta_mode = 1", "dual_mu_beta_mode = 2"):
            self.card.write_text(base.replace("[skydive]", staged + setting))
            literal = inputs.load(self.card)
            self.assertNotIn("dual_mu_profile", literal.run["skydive"])
            new = inputs.load(self.card, fresh=True)
            if setting:
                self.assertEqual(new.run, literal.run)
            else:
                self.assertEqual(new.run["skydive"]["dual_mu_profile"], "optimized")
                self.assertNotEqual(solve_inputs(new), solve_inputs(literal))
        self.card.write_text(base.replace("[skydive]", staged.replace('dual_mu_start_upper = "1e-6"', "")))
        self.assertNotIn("dual_mu_profile", inputs.load(self.card, fresh=True).run["skydive"])

    def test_threshold_and_cap_validated_after_selection(self):
        self.card.write_text(self.text.replace('= "0.1"', '= "1e-14"'))
        self.assertTrue(inputs.load(self.card, fresh=True).run["skydive"]["dual_mu"])
        self.card.write_text(self.text.replace('= "0.1"', '= "1e-15"'))
        with self.assertRaisesRegex(SystemExit, "gap_upper_limit"):
            inputs.load(self.card, fresh=True)
        self.card.write_text(self.text.replace("[solver]", '[solver]\ndualityGapThreshold = "1e-23"'))
        run = inputs.load(self.card, fresh=True).run
        self.assertTrue(run["skydive"]["dual_mu"])
        self.assertEqual(run["solver"]["dualityGapThreshold"], "1e-23")

    def test_standalone_setting_cannot_disable_preflight(self):
        self.card.write_text(self.text.replace("[skydive]", '[skydive]\ndual_mu_start_uper = "1e-5"'))
        with self.assertRaisesRegex(SystemExit, "dual_mu_start_uper"):
            inputs.load(self.card, fresh=True)
        self.card.write_text(self.text.replace("[skydive]", '[skydive]\ndual_mu_solver = "wrong"'))
        self.site.dual_mu_solver = "correct"
        with self.assertRaisesRegex(SystemExit, "differs"):
            preflight_program(inputs.load(self.card, fresh=True), self.site)

    def test_single_control_uses_pinned_solver_only_for_new_option(self):
        self.site.dual_mu_solver = "pinned"
        problem = inputs.load(self.card)
        problem.run["skydive"]["dual_mu"] = False
        self.assertIsNone(preflight_program(problem, self.site))
        problem.run["dynamical"]["freezeOnNegative"] = True
        with mock.patch.object(deploy, "verify_binary") as check:
            run = skydive.Run(problem, self.site, execute.Node("node", "amd1", 24, 56000),
                              self.root, self.root / "tmp")
        check.assert_called_once_with(self.site, "pinned")
        self.assertEqual(run.backend.program, "pinned")
        self.assertEqual(run.backend.capabilities.mode, "single_mu")

    def test_explicit_or_incompatible_inputs_stay_literal(self):
        for section, setting in [
                ("skydive", "dual_mu = false"), ("skydive", "mixed_precision = true"),
                ("skydive", "large_steps = true"), ("skydive", "gap_threshold_tighten = true"),
                ("dynamical", 'findBoundaryDirection = "1 0 0"'), ("dynamical", "freezeOnNegative = true"),
                ("solver", 'dualityGapThreshold = "1e-12"'), ("dynamical", 'finiteDualityGapTarget = "1e-9"')]:
            with self.subTest(setting=setting):
                marker = f"[{section}]"
                self.card.write_text(self.text.replace(marker, marker + "\n" + setting, 1))
                self.assertEqual(inputs.load(self.card, fresh=True).run, inputs.load(self.card).run)
        for card in ("run-feasibility.toml", "run-dual-mu.toml"):
            path = self.card.with_name(card)
            self.assertEqual(inputs.load(path, fresh=True).run, inputs.load(path).run)
        for key, replacement in [("stop_on_negative = false", "stop_on_negative = true"),
                                 ("objective.toml", "objective-feasibility.toml")]:
            self.card.write_text(self.text.replace(key, replacement))
            self.assertEqual(inputs.load(self.card, fresh=True).run, inputs.load(self.card).run)

    def test_new_run_and_submit_fail_before_directory_or_queue_but_legacy_resume_is_literal(self):
        with mock.patch.object(execute, "load_site", return_value=self.site), \
                mock.patch.object(execute, "site_name", return_value="lab"), \
                mock.patch.object(cli, "here", side_effect=RuntimeError("single-mu allocation")), \
                mock.patch.object(cli.subprocess, "run", side_effect=AssertionError("queued")):
            for cmd in ("run", "submit"):
                with self.assertRaisesRegex(SystemExit, "dual_mu_optimized_solver"):
                    cli.main([cmd, str(self.card)])
            self.assertFalse(Path(self.site.runs).exists())
            with self.assertRaisesRegex(RuntimeError, "single-mu allocation"):
                cli.main(["resume", str(self.card.parent)])
            self.card.write_text(self.text.replace("[skydive]", "[skydive]\ndual_mu = false"))
            with self.assertRaisesRegex(RuntimeError, "single-mu allocation"):
                cli.main(["run", str(self.card)])

    def test_cli_snapshots_resolved_paths_and_loads_the_selected_backend(self):
        card = self.root / "from_parent.toml"
        card.write_text(self.text.replace('= "model.json"', '= "source/model.json"')
                        .replace('= "spectrum.toml"', '= "source/spectrum.toml"')
                        .replace('= "objective.toml"', '= "source/objective.toml"'))
        self.site.dual_mu_optimized_solver = "test-solver"
        node = execute.Node("node", "amd1", 24, 56000)

        def check(problem, site, node, run_dir):
            bound = skydive.Run(problem, site, node, run_dir, self.root / "tmp")
            self.assertEqual(bound.dynamical_sdp, "test-solver")
            self.assertTrue(bound.backend.mode.relative_entry)
            self.assertEqual(bound.versions()["dual_mu_sha256"], deploy.OPTIMIZED_SHA256)
            self.assertEqual(bound.versions()["dual_mu_profile"], "optimized")
            self.assertEqual(problem.run["inputs"]["model"], "model.json")
            self.assertEqual(solve_inputs(problem), solve_inputs(inputs.load(card, fresh=True)))
            raise RuntimeError("checked")

        with mock.patch.object(execute, "load_site", return_value=self.site), \
                mock.patch.object(execute, "site_name", return_value="lab"), \
                mock.patch.object(cli, "here", return_value=node), mock.patch.object(cli, "make_run", check), \
                mock.patch.object(deploy, "verify_binary"), mock.patch.object(deploy, "probe_image") as probe, \
                self.assertRaisesRegex(RuntimeError, "checked"):
            cli.main(["run", str(card)])
        probe.assert_called_once_with(self.site, "test-solver", optimized=True)


class Deployment(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.root / "external"
        self.file.write_bytes(b"synthetic ELF")
        self.file.chmod(0o755)
        self.site = SimpleNamespace(binds=[str(self.root)], dual_mu_solver=str(self.file), sif="test.sif")
        self.p = inputs.load(ROOT / "examples/ising/run.toml", fresh=True)
        self.p.run["skydive"].pop("dual_mu_profile")  # existing staged card, pinned to the original kernel

    def test_real_pin_does_not_accept_a_renamed_or_unbound_solver(self):
        with self.assertRaisesRegex(SystemExit, deploy.REVISION):
            preflight_program(self.p, self.site)
        self.site.binds.clear()
        with self.assertRaisesRegex(SystemExit, "binds"):
            preflight_program(self.p, self.site)
        self.file.unlink()
        with self.assertRaisesRegex(SystemExit, "missing"):
            preflight_program(self.p, self.site)

    def test_host_and_container_agree_before_solver_help(self):
        digest = hashlib.sha256(self.file.read_bytes()).hexdigest()
        help_text = f"Elemental precision = 512\nSDPB v{deploy.REVISION}\n" + " ".join("--" + f for f in deploy.FLAGS)
        for value, text, error in [(digest, help_text, None), ("0"*64, help_text, "SHA256"),
                                    (digest, help_text.replace(deploy.REVISION, "old"), "report SDPB"),
                                    (digest, help_text.replace("--freezeOnNegative", "--freezeOnNegativeOld"),
                                     "freezeOnNegative")]:
            with self.subTest(error=error), mock.patch.object(deploy, "SHA256", digest), \
                    mock.patch.object(deploy.subprocess, "run", side_effect=[
                        SimpleNamespace(stdout=f"{value}  {self.file}"), SimpleNamespace(stdout=text)]) as run:
                self.assertEqual(preflight_program(self.p, self.site), str(self.file))
                run.assert_not_called()
                if error:
                    with self.assertRaisesRegex(SystemExit, error):
                        preflight_program(self.p, self.site, probe=True)
                else:
                    self.assertEqual(preflight_program(self.p, self.site, probe=True), str(self.file))
                self.assertEqual(run.call_count, 1 if value != digest else 2)
                self.assertEqual(run.call_args_list[0].args[0], [
                    "apptainer", "exec", "--bind", str(self.root), "test.sif", "sha256sum", str(self.file)])

    def test_changed_binary_on_resume_rejected_before_checkpoint(self):
        saved = cli._new_run_dir(self.p, SimpleNamespace(runs=self.root / "runs"))
        with mock.patch.object(execute, "load_site", return_value=self.site), \
                mock.patch.object(execute, "site_name", return_value="lab"), \
                mock.patch.object(cli, "here", side_effect=AssertionError("allocation")):
            for args in (["resume"], ["submit", "--resume"]):
                with self.assertRaisesRegex(SystemExit, "SHA256"):
                    cli.main([*args, str(saved)])
        self.assertFalse((saved / "checkpoint").exists())
