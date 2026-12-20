import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from bootlab import inputs


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "ising" / "run-feasibility.toml"


class FeasibilityInputs(unittest.TestCase):
    def example_copy(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return shutil.copytree(EXAMPLE.parent, Path(temp.name) / "ising") / EXAMPLE.name

    def test_example_loads(self):
        p = inputs.load(EXAMPLE)
        inputs.require_run(p)
        self.assertEqual(p.run["feasibility"]["points"][0], ["0.5181", "1.4126", "0.956"])

    def test_rejects_invalid_and_unsupported_inputs(self):
        p = inputs.load(EXAMPLE)
        cases = [
            (lambda r: r.update(name="../other"), "single directory"),
            (lambda r: r.update(name=r"..\other"), "single directory"),
            (lambda r: r.update(name=""), "single directory"),
            (lambda r: r["feasibility"].update(points=[[0.5, "1", "2"]]), "finite decimals"),
            (lambda r: r["feasibility"].update(points=[["1/3", "1", "2"]]), "finite decimals"),
            (lambda r: r["feasibility"].update(points=[["1"]]), "3 coordinates"),
            (lambda r: r["feasibility"].update(points=[]), "nonempty"),
            (lambda r: r["feasibility"].update(grid={}), "unknown key"),
            (lambda r: r["feasibility"].update(sdpb_version="3.1"), "sdpb_version"),
            (lambda r: r["feasibility"].update(sdpb_version=["3.0sky"]), "sdpb_version"),
            (lambda r: r["point"].update(decide="sign"), "requires objective"),
            (lambda r: r["point"].update(warm_start="nearest"), "only"),
            (lambda r: r["slots"].update(count=2), "must be 1"),
            (lambda r: r.update(skydive={}), "choose only one"),
            (lambda r: r.update(files={}), "not supported"),
            (lambda r: r.update(solver={"initialCheckpointDir": "/other"}), "driver-managed"),
            (lambda r: r.update(solver={"paramFile": "/other"}), "driver-managed"),
        ]
        for change, expected in cases:
            with self.subTest(expected=expected):
                run = copy.deepcopy(p.run)
                change(run)
                self.assertIn(expected, "\n".join(inputs.check_feasibility(run, p.coords, p.objective["kind"])))

    def test_objective_semantics_are_checked(self):
        p = inputs.load(EXAMPLE)
        model = copy.deepcopy(p.model)
        model["objectives"]["feasibility"]["objective"] = [{"fixed": "identity"}]
        self.assertIn("empty objective", "\n".join(inputs.check_feasibility(p.run, p.coords, "feasibility", model)))
        run = copy.deepcopy(p.run)
        run["point"]["decide"] = "sign"
        model["objectives"]["navigator"]["objective"] = []
        self.assertIn("Sigma navigator", "\n".join(inputs.check_feasibility(run, p.coords, "navigator", model)))

    def test_only_one_algorithm(self):
        card = self.example_copy()
        for algorithm in ("bisection", "delaunay", "navigator", "ope"):
            card.write_text(EXAMPLE.read_text() + f"\n[{algorithm}]\n")
            with self.subTest(algorithm=algorithm), self.assertRaisesRegex(SystemExit, "choose only one"):
                inputs.load(card)

    def test_exact_model_and_numerics(self):
        card = self.example_copy()
        for entry in ("lambda = 11.0", "lambda = 11\nblock_precision = 64.5", "lambda = 11\nspins = []",
                      "lambda = 11\nspins = [0, 0]", "lambda = 11\nspins = [0, true]"):
            card.write_text(EXAMPLE.read_text().replace("lambda = 11", entry))
            with self.subTest(entry=entry), self.assertRaisesRegex(SystemExit, "numerics"):
                inputs.load(card)
        card.write_text(EXAMPLE.read_text())
        model = card.parent / "model.json"
        model.write_text(model.read_text().replace('"dimension": 3', '"dimension": 3.00000000000000000001'))
        with self.assertRaisesRegex(SystemExit, "exact decimal"):
            inputs.load(card)

    def test_solver_options_are_plain_and_typed(self):
        card = self.example_copy()
        base = EXAMPLE.read_text() + "\n[solver]\n"
        for option in ('"initialCheckpointDir=/tmp/other" = true', 'initialCheck = "/tmp/other"',
                       'i = "/tmp/other"', 'writeSolution = "--paramFile=/other"', 'verbosity = ["1"]',
                       'findPrimalFeasible = "false"', 'maxIterations = false', 'maxRuntime = 0', 'minDualStep = "NaN"'):
            card.write_text(base + option)
            with self.subTest(option=option), self.assertRaisesRegex(SystemExit, r"\[solver\]"):
                inputs.load(card)
        card.write_text(base + 'dualityGapThreshold = "1e-20"\nmaxIterations = 1\n'
                        'detectPrimalFeasibleJump = true\nmaxSharedMemory = "2GB"\nwriteSolution = "y,x"')
        self.assertEqual(inputs.load(card).run["solver"]["dualityGapThreshold"], "1e-20")

    def test_duplicate_names_cannot_overwrite_a_coordinate(self):
        card = self.example_copy()
        model_path = card.parent / "model.json"
        model = json.loads(model_path.read_text())
        model["externals"][1]["delta"] = "deltaSig"
        model_path.write_text(json.dumps(model))
        card.write_text(EXAMPLE.read_text().replace("deltaEps", "deltaSig"))
        with self.assertRaisesRegex(SystemExit, "unique"):
            inputs.load(card)

    def test_sign_requires_positive_sigma_and_samples_in_continuum(self):
        card = self.example_copy()
        card.write_text(EXAMPLE.read_text().replace("objective-feasibility", "objective").replace('"jump"', '"sign"'))
        text = card.read_text()
        card.write_text(text + "\n[solver]\ndetectDualFeasibleJump = true\n")
        with self.assertRaisesRegex(SystemExit, "conflicts with sign"):
            inputs.load(card)
        card.write_text(text)
        objective = card.parent / "objective.toml"
        base = objective.read_text() + "\n[sigma]\n"
        for key, value in (("coeff", "-1"), ("coeff", "0"), ("step", "0"), ("step", "bad"),
                           ("width", "-2"), ("shift", "-1"), ("step", "1/0")):
            objective.write_text(base + f'{key} = "{value}"')
            with self.subTest(key=key, value=value), self.assertRaisesRegex(SystemExit, f"sigma[.]{key}"):
                inputs.load(card)
        objective.write_text(base + 'shift = "0"\nwidth = "0"\nstep = "3/10"\ncoeff = "2"')
        self.assertEqual(inputs.load(card).model["objectives"]["navigator"]["sigma"]["coeff"], "2")

    def test_spectrum_is_checked_at_every_point_before_execution(self):
        card = self.example_copy()
        spectrum = card.parent / "spectrum.toml"
        text = spectrum.read_text()
        for expr in ("0.0009 / (0.519 - deltaSig)", "1/3"):
            spectrum.write_text(text.replace('"3"', f'"{expr}"', 1))
            index = 1 if "deltaSig" in expr else 0
            with self.subTest(expr=expr), self.assertRaisesRegex(SystemExit, rf"points\[{index}\] invalid spectrum"):
                inputs.load(card)


if __name__ == "__main__":
    unittest.main()
