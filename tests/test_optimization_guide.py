"""Exercise published settings through the actual driver, without running a solver."""
import re
import tomllib
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from bootlab import dual_mu_deploy, inputs, solver_modes
from bootlab.skydive_journal import solve_inputs

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "zh"


def example(name, section):
    blocks = re.findall(r"^```toml\n(.*?)^```", (DOCS / name).read_text(encoding="utf8"), re.M | re.S)
    block, = (b for b in blocks if b.startswith("[" + section + "]"))
    return tomllib.loads(block)


class OptimizationGuide(unittest.TestCase):
    def setUp(self):
        self.problem = inputs.load(ROOT / "examples/ising/run.toml", fresh=True)
        self.guide = (DOCS / "optimization.md").read_text(encoding="utf8")

    def test_published_defaults_and_live_policy_agree(self):
        defaults = example("hybrid-mu.md", "skydive")
        live = self.problem.run
        for section, table in defaults.items():
            for key, value in table.items():
                if key not in {"dual_mu_high_gap", "dual_mu_low_gap"}:
                    self.assertEqual(live[section][key], value, key)
        # The two implicit trace defaults are resolved by DualMu.configured.
        self.assertEqual(solver_modes.DualMu.configured(live["skydive"]),
                         solver_modes.DualMu.configured(defaults["skydive"]))

    def test_documented_scan_needs_a_registered_solver(self):
        dyn = example("optimization.md", "dynamical")["dynamical"]
        self.assertEqual(set(dyn), solver_modes._BETA)
        self.assertEqual(solver_modes.beta_option_errors({}, dyn), [])
        with self.assertRaises(SystemExit):
            solver_modes.require_beta_program(SimpleNamespace(), "trial", dyn)
        solver_modes.require_beta_program(SimpleNamespace(beta_scan_solvers=["trial"]), "trial", dyn)

    def test_modes_do_not_share_solver_identity_or_undocumented_pins(self):
        program = SimpleNamespace(dual_mu_solver="paired", dual_mu_beta_solver="proposals",
                                  dual_mu_optimized_solver="optimized")
        states = set()
        for mode in (0, 1, 2):
            p = deepcopy(self.problem)
            p.run["skydive"].pop("dual_mu_profile")
            if mode:
                p.run["skydive"]["dual_mu_beta_mode"] = mode
            self.assertEqual(solver_modes.option_errors(p.run), [])
            self.assertEqual(solver_modes.dual_program(p, program), "proposals" if mode else "paired")
            self.assertIn(dual_mu_deploy.pin(mode)[0][:7], self.guide)
            states.add(solve_inputs(p))
        self.assertEqual(len(states), 3)
        self.assertEqual(solver_modes.dual_program(self.problem, program), "optimized")
        self.assertIn(dual_mu_deploy.OPTIMIZED_REVISION[:7], self.guide)
        self.assertNotIn(solve_inputs(self.problem), states)

    def test_guide_links_survive_packaging(self):
        self.assertIn("docs/zh/optimization.md", (ROOT/"README.zh-CN.md").read_text(encoding="utf8"))
        paths = re.findall(r"\]\(([^)#]+)(?:#[^)]+)?\)", self.guide)
        self.assertTrue(paths)
        for path in paths:
            if "://" not in path:
                self.assertTrue((DOCS / path).is_file(), path)
