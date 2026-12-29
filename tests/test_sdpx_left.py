"""Analytic ellipses and synthetic receipts, independent of the physical O(2) runs."""
from copy import deepcopy
from decimal import Decimal as D, localcontext
import json
import sys
from unittest.mock import patch

from test_sdpx_o2 import TempCase, make_row, make_report
from bootlab import cli, sdpx_left as left, sdpx_navigator as nav, sdpx_o2 as o2


def ellipse(point):
    x = point[0] - D("0.520")
    y = point[1] - D("1.500") - 8*x
    return 250000*x*x + 10000*y*y - 1, (500000*x - 160000*y, 20000*y)


def sample():
    rows = []
    settings = dict(mode="left", vector=False, cutoff=11, point=["0.520", "1.500"], threads=1)

    def evaluate(point, first):
        value, grad = ellipse(point)
        row = make_row()
        row.update(phase="QUERY", tag=str(len(rows)), reused=not first, point=list(map(str, point)),
                   tol_gap="1e-24", tol_feas="1e-31", nav=float(value), objective=str(value),
                   dual_objective=str(value), gradient=list(map(str, grad)))
        row["residuals"].update(primal="1e-32", dual="1e-32", gap_limit="1e-24")
        if not first:
            row.pop("proof")
        rows.append(row)
        assert len(rows) < 50
        return value, grad

    left.search(settings["point"], 11, evaluate)
    report = make_report("oracle", rows)
    report["status"] = "Evaluated"
    return settings, report


class Left(TempCase):
    def test_nonstationary_seed_uses_local_tangent_and_keeps_singlet_free(self):
        h, u, v = left.initial_inverse((D(8), D(4)), D(-5), (D(-3), D(4)))
        # The local normal and tangent have scales 1 and 8, respectively.
        self.assertEqual((4*u-3*h, 4*v-3*u), (D("-0.3"), D("0.4")))
        self.assertEqual((4*h+3*u, 4*u+3*v), (D("25.6"), D("19.2")))
        points = []

        def evaluate(point, first):
            self.assertEqual(first, not points)
            self.assertLess(len(points), 100)
            points.append(point)
            return ellipse(point)

        path = left.search(["0.5205", "1.5049"], 11, evaluate)
        x, y = points[path[-1]]
        self.assertLess(abs(x-D("0.518")), D("1e-16"))
        self.assertLess(abs(y-D("1.484")), D("1e-13"))

    def test_direction_selects_negative_root_and_handles_empty_model(self):
        inverse = D(1), D(0), D(1)
        self.assertEqual(left.direction(inverse, D(-2), (D(0), D(0))), (-2, 0))
        self.assertEqual(left.direction(inverse, D(3), (D(1), D(1))), (-1, -1))
        self.assertEqual(left.direction(inverse, D(0), (D(1), D(0))), (-2, 0))
        with localcontext() as ctx:
            ctx.prec = 80
            root = D("1.2345678901234567890123456789e-60")
            value = root - root*root/2
            result, _ = left.direction(inverse, value, (D(-1), D(0)))
            self.assertLess(abs(result/root-1), D("1e-78"))
        self.assertIsNone(left.update(inverse, (1, 1), (1, -1)))

    def test_interpolation_and_infeasible_seed(self):
        self.assertLess(abs(left.shrink(D(-1), D(4), D(3), D(4))-D("0.25")), D("1e-10"))
        self.assertEqual(left.shrink(D(1), D(-2), D(3), D(6)), D("0.25"))
        with self.assertRaisesRegex(ValueError, "negative navigator"):
            left.search(o2.REFERENCE, 11, lambda p, first: (D(1), (D(1), D(0))))

    def responses(self, report):
        (self.work / "sdpx.out").write_text("".join(json.dumps(row)+"\n" for row in report["history"]))

    def test_free_singlet_and_replay(self):
        cfg, report = sample()
        self.responses(report)
        for side, point in left.endpoints(report["history"][-1]["point"]):
            (self.work / side).mkdir()
            nav.write(self.work / side / "result.json", {"point": point, "side": side})

        def validate(folder, result, **args):
            self.assertTrue(args["strict"] and args["mode"] == "point")
            self.assertEqual(args["point"], result["point"])
            name = result["side"]
            return dict(side="inside" if name == "inside" else "outside",
                        gradient=["-1", "-1" if name == "below" else "1"])

        with patch.object(nav, "validate", side_effect=validate), localcontext() as ctx:
            ctx.prec = 10
            result = left.validate(self.work, report, cfg)
            self.assertEqual(result["status"], "LeftBoundaryEstimate")
            self.assertLess(abs(D(result["point"][0])-D("0.518")), D("1e-16"))
            self.assertLess(abs(D(result["point"][1])-D("1.484")), D("1e-13"))
            self.assertEqual(result["path"][-1], len(report["history"])-1)
            for i, change in [(0, {"warm_start": True}), (0, {"point": ["0.5199", "1.500"]}),
                              (0, {"proof": None}), (1, {"accepted": False}), (1, {"precision": 256}),
                              (1, {"tag": "0"}), (1, {"point": result["point"]}), (-1, {"gradient": ["1", "0"]}),
                              (-1, {"gradient": ["-1", "1"]})]:
                modified = deepcopy(report)
                modified["history"][i].update(change)
                self.responses(modified)
                with self.subTest(i=i, change=change), self.assertRaises(ValueError):
                    left.validate(self.work, modified, cfg)
        self.responses(report)
        with patch.object(nav, "validate", return_value=dict(side="inside")), self.assertRaisesRegex(ValueError, "sign"):
            left.validate(self.work, report, cfg)

    def test_unrecorded_gradient_change_and_unresolved_primal(self):
        cfg, report = sample()
        self.responses(report)
        row = report["history"][-1]
        row["gradient"][0] = "-1e20"
        with self.assertRaisesRegex(ValueError, "replies disagree"):
            left.validate_search(self.work, report, cfg)
        cfg, report = sample()
        row = report["history"][-1]
        row.update(objective="2e-16", objective_offset="1e10")
        with localcontext() as ctx:
            ctx.prec = 185
            gap = abs(D(row["objective"])-D(row["dual_objective"]))
        row["residuals"].update(gap=str(gap), gap_limit="3e-16")
        self.responses(report)
        with self.assertRaisesRegex(ValueError, "both resolve"):
            left.validate_search(self.work, report, cfg)

    def test_normal_signs_alone_cannot_establish_a_minimum(self):
        cfg, report = sample()
        self.responses(report)
        for name, point in left.endpoints(report["history"][-1]["point"]):
            (self.work / name).mkdir()
            nav.write(self.work / name / "result.json", {"point": point})

        def concave(folder, result, **kwargs):
            return dict(side="inside" if folder.name == "inside" else "outside",
                        gradient=["-1", "1" if folder.name == "below" else "-1"])

        with patch.object(nav, "validate", side_effect=concave), self.assertRaisesRegex(ValueError, "curvature"):
            left.validate(self.work, report, cfg)

    def test_reject_ignored_options(self):
        for extra in (["--phi", "0.519"], ["--singlet", "1.51"], ["--outside", "1.62"],
                      ["--vector-only"], ["--wide"], ["--direction", "-1"], ["--strict"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                cli.main(["navigator", "left", *extra, "--program", sys.executable,
                          "--sha256", o2.file_sha256(sys.executable), "--output", str(self.work / "run")])
            self.assertFalse((self.work / "run").exists())
