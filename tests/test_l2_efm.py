"""Unit coverage for the analytic EFM checks using manufactured solver output."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.l2 import efm as l2_efm
from bootlab import efm


@unittest.skipIf(efm.mpmath is None, "mpmath not available")
class L2EFM(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        l2_efm.write_pmp(self.root / "pmp")
        solution = self.root / "out"
        solution.mkdir()
        (solution / "out.txt").write_text('terminateReason = "found primal-dual optimal solution";\n'
                                          "primalObjective = 5;\ndualObjective = 5;\ndualityGap = 0;\n"
                                          "primalError = 0;\ndualError = 0;\nSolver runtime = 0;\n")
        (solution / "y.txt").write_text("2 1\n2.5\n-0.5\n")
        mp = efm.mpmath.mp
        with mp.workdps(90):
            pts = efm.sample_points(3)
            for i, zero in enumerate((1, 2)):
                values = []
                for j, node in enumerate(pts):
                    # A unit point measure: exact interpolation coefficients divided by the sample scaling.
                    lagrange = mp.fprod((zero - p) / (node - p) for k, p in enumerate(pts) if k != j)
                    values.append(lagrange * (1 + node) * mp.power(2, node))
                (solution / f"x_{i}.txt").write_text("3 1\n" + "".join(f"{mp.nstr(x, 80)}\n" for x in values))
        dest = self.root / "efm"
        dest.mkdir()
        (dest / "minima.json").write_text(json.dumps([{"zeros": [{"zero": str(z)}]} for z in (1, 2)]))

    def test_saved_analysis_and_table(self):
        result = l2_efm.analyse_saved(self.root)
        self.assertEqual(result["class"], "final")
        self.assertEqual(result["expected_weights"], {"c1": "1", "c2": "0.75"})
        self.assertEqual(set(result["stages_ns"]), {"read", "analyse", "table", "verify"})
        self.assertGreater(result["markdown_bytes"], 0)
        self.assertFalse((self.root / "efm" / "spectrum.json").exists())

    def test_rejects_incomplete_candidates_and_wrong_weights(self):
        pmp_dir, out = self.root / "pmp", self.root / "out"
        candidates = [["1"], ["2"]]
        analysis = efm.analyse(pmp_dir, out, candidates, workers=1, log=lambda _: None)
        table = efm.tables(analysis, l2_efm.MODEL, {})
        residual = analysis["primal_check"]
        l2_efm.verify(candidates, table, residual)
        with self.assertRaisesRegex(ValueError, "c2: expected one spectrum candidate"):
            l2_efm.verify([["1"], []], table, residual)
        wrong = deepcopy(table)
        wrong["rows_by_z"][efm.Z_DEFAULT[-1]][1]["M"][0][0] = "0.5"
        with self.assertRaisesRegex(ValueError, "c2 spectral weight"):
            l2_efm.verify(candidates, wrong, residual)


if __name__ == "__main__":
    unittest.main()
