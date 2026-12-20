"""Run-card checks for the staged Ising search, without a solver or a site."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bootlab import backend_registry, builtin, inputs, skydive_state


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# Same controller and stopping parameters as the Lambda 11 example.
STAGED = """dual_mu = true
dual_mu_adaptive = true
dual_mu_stable_centering = true
dual_mu_start_upper = "1e-6"
dual_mu_low_handoff = true
dual_mu_warm_low = true
dual_mu_seed_max_shift = "10"
dual_mu_handoff_factor = "1"
dual_mu_relative_entry = true"""


class DualMuInputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = shutil.copytree(EXAMPLES / "ising", Path(temp.name) / "ising")

    def load(self, controls=STAGED, *, cap="0.1", first_only=False, objective="objective.toml", dyn=""):
        card = self.root / "test.toml"
        card.write_text(f"""format = "bootlab-run/1"
name = "ising-l11"
[inputs]
model = "model.json"
spectrum = "spectrum.toml"
objective = "{objective}"
[numerics]
lambda = 11
[coords]
names = ["deltaSig", "deltaEps", "theta"]
[skydive]
{controls}
gap_upper_limit = "{cap}"
gap_upper_limit_track = "off"
gap_upper_limit_first_only = {str(first_only).lower()}
gap_threshold_tighten = false
stop_on_negative = false
start = ["0.519", "1.4", "0.956"]
box_min = ["0.517", "1.2", "0.90"]
box_max = ["0.530", "1.5", "0.99"]
max_steps = 10000
[solver]
dualityGapThreshold = "1e-15"
[dynamical]
{dyn}
""")
        return inputs.load(card)

    def test_lead_checks_the_actual_first_call_including_equality(self):
        p = self.load()
        state = skydive_state.call_state(p, {"first_call": True}, False, "1e-15")
        self.assertEqual(state["dual_targets"], {"stage": "lead"})
        self.assertEqual(state["gap_upper_limit"], "0.1")
        for cap in ("1e-16", "1e-15"):
            with self.subTest(cap=cap), self.assertRaisesRegex(SystemExit, "gap_upper_limit"):
                self.load(cap=cap, first_only=True)
        self.load(cap="1.00000000000000000001e-15")
        self.load(cap="0")  # disabled cap

    def test_adaptive_tail_checks_the_cap_even_for_a_cold_restart(self):
        adaptive = "dual_mu = true\ndual_mu_adaptive = true"
        with self.assertRaisesRegex(SystemExit, "gap_upper_limit"):
            self.load(adaptive, cap="1e-16")
        with self.assertRaisesRegex(SystemExit, "gap_upper_limit"):
            self.load(adaptive, cap="1e-16", first_only=True)
        p = self.load(adaptive, cap="1e-14", first_only=True)
        tail = {"dual_targets": {"stage": "single"}}
        self.assertEqual(skydive_state.call_state(p, tail, False, "1e-15")["gap_upper_limit"], "0")
        tail["first_call"] = True
        self.assertEqual(skydive_state.call_state(p, tail, False, "1e-15")["gap_upper_limit"], "1e-14")
        p.run["skydive"]["gap_upper_limit"] = "1e-16"
        self.assertTrue(inputs.check_gap_limit(p.run))
        self.assertTrue(builtin.check_skydive(p.run, {"kind": "ope_bound"}))

    def test_fixed_dual_entry_keeps_its_own_limit(self):
        p = self.load("dual_mu = true", cap="1e-16")
        state = skydive_state.call_state(p, {"first_call": True}, False, "1e-15")
        self.assertEqual(state["gap_upper_limit"], "1e-3")

    def test_empty_objective_cannot_enable_sign_based_modes(self):
        objective = "objective-feasibility.toml"
        with self.assertRaisesRegex(SystemExit, "staged dual_mu requires a navigator"):
            self.load(objective=objective)
        for value in ("true", '"true"', '"True"'):
            with self.subTest(value=value), self.assertRaisesRegex(SystemExit, "freezeOnNegative requires a navigator"):
                self.load("dual_mu = false", objective=objective, dyn=f"freezeOnNegative = {value}")
        self.load("dual_mu = false", objective=objective, dyn="freezeOnNegative = false")
        self.load("dual_mu = false", dyn="freezeOnNegative = true")

    def test_navigator_name_alone_is_insufficient(self):
        model = self.root / "model.json"
        data = json.loads(model.read_text())
        data["objectives"]["navigator"] = data["objectives"]["feasibility"]
        model.write_text(json.dumps(data))
        with self.assertRaisesRegex(SystemExit, "navigator"):
            self.load()

    def test_python_edits_are_rechecked_before_backend_binding(self):
        p = self.load()
        run = SimpleNamespace(p=p)
        p.objective["kind"] = "feasibility"
        with self.assertRaisesRegex(ValueError, "navigator"):
            backend_registry.bind_backend(run, None, {})
        p.objective["kind"] = "navigator"
        p.run["skydive"]["gap_upper_limit"] = "1e-15"
        with self.assertRaisesRegex(ValueError, "gap_upper_limit"):
            backend_registry.bind_backend(run, None, {})

    def test_freeze_requires_a_minimization_run(self):
        with self.assertRaisesRegex(SystemExit, "freezeOnNegative"):
            self.load("dual_mu = false", dyn='freezeOnNegative = true\nfindBoundaryDirection = "1 0 0"')
        card = self.root / "run-feasibility.toml"
        with card.open("a") as f:
            f.write("\n[dynamical]\nfreezeOnNegative = true\n")
        with self.assertRaisesRegex(SystemExit, "freezeOnNegative"):
            inputs.load(card)

    def test_normalization_checked_after_overrides(self):
        with (self.root / "objective.toml").open("a") as f:
            f.write('\n[sigma]\ncoeff = "-1"\n')
        with self.assertRaisesRegex(SystemExit, "navigator"):
            self.load()

    def test_gff_requires_negative_exchange_normalization(self):
        for name in ("model.json", "objective.toml"):
            shutil.copyfile(EXAMPLES / "ising-gff" / name, self.root / name)
        p = self.load()
        target = p.model["objectives"]["navigator_gff"]
        target["normalization"][0]["coeff"] = "1"
        self.assertTrue(inputs.skydive_mode_errors(p))
        target["normalization"] = []
        self.assertTrue(inputs.skydive_mode_errors(p))
