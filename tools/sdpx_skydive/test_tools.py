"""Small, independent fixtures for the audit and rank-mean timers."""
import json
from decimal import Decimal as D, localcontext
from pathlib import Path
import re
import tempfile
import unittest

import audit
import register
import timing


class Checks(unittest.TestCase):
    def test_all_tuning_switches_are_pinned(self):
        source = Path(__file__).with_name("tuning.hxx").read_text(encoding="utf-8")
        names = re.findall(r'(?:flag|number)\("(BOOTLAB_OPT_[A-Z]+)"', source)
        self.assertCountEqual(names, register.TUNING)

    def test_scalar_objective_offset_and_signs(self):
        with tempfile.TemporaryDirectory() as directory, localcontext() as context:
            context.prec = 185
            root = Path(directory)
            (root / "control.json").write_text('{"num_blocks":1}')
            (root / "objectives.json").write_text('{"constant":"-5","b":["1"]}')
            (root / "block_info_0.json").write_text('{"dim":1,"num_points":1}')
            (root / "block_data_0.json").write_text(json.dumps(dict(
                c=["3"], B=[["1"]], bilinear_bases_even=[["1"]], bilinear_bases_odd=[])))
            (root / "out.txt").write_text('terminateReason = "found primal-dual optimal solution";\n'
                                           'primalObjective = -2;\ndualObjective = -2.000000000000000001;\n')
            for tag, value in (("x_0", "1"), ("y", "2.999999999999999999"),
                               ("X_matrix_0", "1"), ("Y_matrix_0", "1e-18")):
                (root / f"{tag}.txt").write_text(f"1 1\n{value}\n")
            result = audit.audit(root, root)
            for key in ("eq_inf", "slack_inf", "dual_inf", "objective_deviation"):
                self.assertEqual(result[key], 0)
            self.assertEqual(result["abs_gap"], D("1e-18"))
            self.assertEqual(result["abs_trace"], result["abs_gap"])
            (root / "Y_matrix_0.txt").write_text("1 1\n-1\n")
            with self.assertRaisesRegex(ValueError, "nonpositive"):
                audit.audit(root, root)

    def test_off_diagonal_factor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "X_matrix_0.txt").write_text("2 2\n2 1\n1 3\n")
            (root / "Y_matrix_0.txt").write_text("2 2\n7 2\n2 8\n")
            data = dict(bilinear_bases_even=[["1"]], bilinear_bases_odd=[])
            residual, adjoint, trace, pivots = audit.gram_residuals(data, 2, 1, list(map(D, [2, 2, 3])), root, 0)
            self.assertEqual(residual, 0)
            self.assertEqual(adjoint, [7, 2, 8])
            self.assertEqual(trace, 42)
            self.assertEqual(len(pivots), 1)

    def test_stage_accounting(self):
        mean = dict.fromkeys(timing.STAGES, 0.0)
        mean.update(total=1.0, predictor=0.75, corrector=0.25)
        row = dict(ranks=4, iterations=20, mean_s=mean, sum_s={k: v*4 for k, v in mean.items()})
        for key in ("mean_s", "sum_s"):
            row["detail_" + key] = {
                name: dict(dict.fromkeys(timing.DETAILS, 0.0), q_solve=row[key][name])
                for name in timing.PARENTS
            }
        report = timing.summarize(row)
        self.assertEqual(report["stages"]["total"]["ms_per_iter"], 50)
        self.assertEqual(report["details"]["predictor"]["q_solve"]["share_pct"], 75)
        self.assertEqual(report["details"]["corrector"]["q_solve"]["parent_share_pct"], 100)
        row["detail_sum_s"]["corrector"]["remainder"] = 1
        with self.assertRaisesRegex(ValueError, "sum"):
            timing.summarize(row)


if __name__ == "__main__":
    unittest.main()
