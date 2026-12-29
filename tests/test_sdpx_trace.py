"""Synthetic receipt and CLI tests. The two tiny points do not model an O(2) spectrum."""
from contextlib import redirect_stdout
from copy import deepcopy
from decimal import Decimal
import io
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from test_sdpx_o2 import make_report, make_row, TempCase, ROOT
from bootlab import cli, sdpx_navigator as nav, sdpx_trace as trace, sdpx_o2 as o2

sys.path.insert(0, str(ROOT / "tools/sdpx_navigator"))
import check_trace


def sample(path=None, gradients=None):
    cfg = dict(mode="trace", threads=1, cutoff=11, vector=False, seed=o2.REFERENCE, prediction="full",
               cheb_nodes=0, direction=1, max_phi=0.535, arc_steps=1)
    rows, roots, proofs = [], [], []
    matrix = trace.chart(11)
    path = path or [[0.519088, 1.51136], [0.518888, 1.51138]]
    cfg.update(seed=list(map(str, path[0])), arc_steps=len(path) - 1)

    def evaluation(point, phase, tag, positive=False):
        row = make_row(positive)
        row.update(phase=phase, tag=tag, point=[str(Decimal.from_float(v)) for v in point],
                   ds=point[0], de=point[1], grad=gradient, gradient=list(map(str, gradient)), reused=bool(rows))
        rows.append(row)
        return row

    for i, point in enumerate(path):
        gradient = gradients[i] if gradients else [1., 10.]
        n, _ = trace.normal(matrix, gradient)
        shift = trace.mv(matrix, [v * 0.0001 for v in n])
        root = evaluation(point, "TRACE", f"{i}_0")
        root.update(objective="1e-11", dual_objective="1e-11", nav=1e-11)
        root.pop("proof")
        roots.append([*point, root["nav"]])
        cert = dict(index=i, certified=True)
        for side, sign in (("inside", -1), ("outside", 1)):
            coord = [x + sign * h for x, h in zip(point, shift)]
            w = evaluation(coord, "CERT", f"{i}_{side}", sign > 0)
            cert[side] = dict(point=coord, nav=w["nav"], accepted=True, proof=w["proof"], replayed=False)
        proofs.append(cert)
    report = make_report("trace", rows)
    report.update(status="StepLimit", closed=False, accepted=False, cached=0, reused=len(rows)-1, nav_tol=1e-8,
                  boundary_pts=roots, certificates=proofs, cruise_precision=512)
    return cfg, report


class Trace(TempCase):
    def test_one_loop_in_either_direction_and_no_second_lap(self):
        matrix = trace.chart(11)
        origin = list(map(float, o2.REFERENCE))
        for direction in (-1, 1):
            points, gradients = [], []
            for i in range(24):
                angle = direction * i * math.tau / 12
                n = [math.cos(angle), math.sin(angle)]
                move = trace.mv(matrix, n)
                points.append([c + v / 2 for c, v in zip(origin, move)])
                gradients.append(trace.mv(matrix, [n[0] / 0.020**2, n[1] / 0.001**2]))
            for length in (12, 24):
                cfg, report = sample(points[:length], gradients[:length])
                cfg.update(direction=direction, arc_steps=None)
                report.update(closed=True, accepted=True, status="Closed")
                if length == 12:
                    summary, _ = trace.validate(report, cfg)
                    self.assertTrue(summary["closed"])
                    self.assertEqual(summary["sign_witnesses"], 24)
                else:
                    with self.assertRaisesRegex(ValueError, "closure criteria"):
                        trace.validate(report, cfg)

    def test_loop_intersections(self):
        points = [(1., 0.), (0., 1.), (-1., 0.), (0., -1.), (0.8, -0.08), (1.1, -0.16), (1., -0.2)]
        with self.assertRaisesRegex(ValueError, "self-intersecting"):
            trace.check_loop(points, [(1., 0.)] * len(points), 1)

    def test_loop_cannot_close_backwards_even_with_one_winding(self):
        points = [(1., 0.), (.5, 1.), (-.5, 1.), (-1., 0.), (-.5, -1.), (.5, -1.), (1.1, .1)]
        with self.assertRaisesRegex(ValueError, "closing chord"):
            trace.check_loop(points, points, 1)

    def test_edge_requires_wide_mode_an_outward_step_and_open_status(self):
        cfg, report = sample([[0.50065, 1.51136], [0.50045, 1.51138]])
        cfg.update(wide=True, arc_steps=None, max_phi=3.)
        report.update(wide=True, status="DomainEdge")
        self.assertIn("--wide", trace.command("sdpx", cfg))
        summary, _ = trace.validate(report, cfg)
        self.assertEqual((summary["status"], summary["closed"]), ("DomainEdge", False))
        for changes in (dict(wide=False), dict(status="WindowExit"), dict(status="Closed", closed=True, accepted=True)):
            with self.assertRaises(ValueError):
                trace.validate(report | changes, cfg)
        _, interior = sample()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            trace.validate(interior | dict(wide=True, status="DomainEdge"), cfg)
        self.assertFalse(trace.approaching_edge([.5001, 1.55], [.5002, 1.55]))
        self.assertTrue(trace.approaching_edge([.7, 2.99], [.7, 2.9998]))
        self.assertTrue(trace.approaching_edge([.7, .705], [.7, .7002]))

    def test_long_steps_require_a_smooth_remote_arc(self):
        cfg = dict(direction=1, wide=True)
        points = [[0.65, 1.56], [0.652, 1.58]]
        prior = [[0., 0.], [10., 0.]]
        trace.check_step(cfg, points, 1, prior, [11., 0.], [0., -1.], [0., -1.])
        for settings, end, n in (({}, [11., 0.], [1., 0.]), ({}, [17., 0.], [0., -1.]),
                                 (dict(wide=False), [11., 0.], [0., -1.])):
            with self.assertRaisesRegex(ValueError, "excessive"):
                trace.check_step(cfg | settings, points, 1, prior, end, [0., -1.], n)

    def test_cli_open_arc_ownership_and_recheck(self):
        cfg, report = sample()
        folder = self.work / "arc"

        def fake(args, log, *, exit_codes):
            self.assertEqual(exit_codes, (0, 2))
            self.assertEqual(args[:-2], trace.command(sys.executable, cfg))
            self.assertIn("--trace-only", args)
            self.assertIn("--certify", args)
            nav.write(Path(args[-1]), report)
            return 2

        with patch.object(o2, "launch", fake), redirect_stdout(io.StringIO()):
            cli.main(["navigator", "trace", "--program", sys.executable, "--sha256", o2.file_sha256(sys.executable),
                      "--output", str(folder), "--prediction", "full", "--arc-steps", "1",
                      "--phi", cfg["seed"][0], "--singlet", cfg["seed"][1]])
        summary = check_trace.check(folder)
        self.assertFalse(summary["closed"])
        self.assertEqual(summary["sign_witnesses"], 4)
        arc = json.loads((folder / "arc.json").read_text())
        self.assertEqual([r["evaluation"] for r in arc["points"]], [0, 3])
        (folder / "result.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed files"):
            check_trace.check(folder)

    def test_no_unsolicited_step_limit_or_false_closure(self):
        cfg, report = sample()
        for settings, changes in (
            (dict(arc_steps=None), {}), (dict(direction=-1), {}), (dict(seed=o2.REFERENCE[::-1]), {}),
            ({}, dict(status="Closed", closed=True, accepted=True)), ({}, dict(status="WindowExit")),
            ({}, dict(status="CorrectionFailed")), ({}, dict(certificates=[])), ({}, dict(iterations=1)),
        ):
            with self.subTest(settings=settings, changes=changes), self.assertRaises(ValueError):
                trace.validate(report | changes, cfg | settings)

    def test_changed_root_or_sign_pair(self):
        cfg, report = sample()
        for change in (lambda r: r["history"][0].update(cruise=True),
                       lambda r: r["history"][3].update(precision=256),
                       lambda r: r["history"][3].update(grad=[2., 20.]),
                       lambda r: r["history"][1].update(point=r["history"][2]["point"]),
                       lambda r: r["history"][1]["proof"].update(upper="1e-6"),
                       lambda r: r["certificates"][0].update(certified=False),
                       lambda r: r["certificates"][0].update(inside=r["certificates"][1]["inside"]),
                       lambda r: r["boundary_pts"][1].__setitem__(2, -1.)):
            invalid = deepcopy(report)
            change(invalid)
            with self.assertRaises(ValueError):
                trace.validate(invalid, cfg)
        # Even internally consistent sign data must lie on this root's normal.
        row = report["history"][1]
        row["de"] += 1e-6
        row["point"][1] = str(Decimal.from_float(row["de"]))
        report["certificates"][0]["inside"]["point"][1] = row["de"]
        with self.assertRaisesRegex(ValueError, "normal offset"):
            trace.validate(report, cfg)

    def test_same_coordinate_fallback(self):
        cfg, report = sample()
        cfg.update(prediction="mixed", cheb_nodes=24)
        rows = report["history"]
        cmd = trace.command("sdpx", cfg)
        self.assertEqual(cmd[cmd.index("--cruise-precision")+1], "256")
        self.assertEqual(cmd[cmd.index("--cheb-nodes")+1], "24")
        for j in (3, 0):
            failed = deepcopy(rows[j])
            failed.update(cruise=True, precision=256, accepted=False)
            failed["attempts"][-1]["accepted"] = False
            rows.insert(j, failed)
        report.update(cruise_precision=256, evaluations=8, iterations=24, reused=6)
        summary, _ = trace.validate(report, cfg)
        self.assertEqual(summary["fallbacks"], 2)
        rows[0]["ds"] += 1e-7
        rows[0]["point"][0] = str(Decimal.from_float(rows[0]["ds"]))
        with self.assertRaisesRegex(ValueError, "fallback"):
            trace.validate(report, cfg)

    def test_wrong_options(self):
        for extra in (["point", "--wide"], ["trace", "--phi", "0.51"], ["trace", "--arc-steps", "0"],
                      ["trace", "--cheb-nodes", "1"], ["trace", "--max-phi", "0.3"], ["point", "--direction", "-1"], ["slice", "--cheb-nodes", "2"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                cli.main(["navigator", *extra, "--program", sys.executable, "--sha256", o2.file_sha256(sys.executable),
                          "--output", str(self.work / "reject")])
        self.assertFalse((self.work / "reject").exists())

    def replay(self):
        cfg, report = sample()
        rows = report["history"]
        rows.extend(deepcopy(rows[1:3]))
        rows[-2]["reused"] = False
        for row in rows[-2:]:
            row["phase"] = "CERT_REPLAY"
        for side in ("inside", "outside"):
            report["certificates"][0][side]["replayed"] = True
        report.update(evaluations=8, iterations=24, reused=6)
        return cfg, report

    def test_recheck_only_failed_pair_without_moving(self):
        cfg, report = self.replay()
        rows = report["history"]
        with self.assertRaisesRegex(ValueError, "unnecessary"):
            trace.validate(report, cfg)
        rows[1]["proof"] = {"certified": False, "side": "unknown", "reason": "primal spectral margin"}
        summary, arc = trace.validate(report, cfg)
        self.assertFalse(summary["closed"])
        self.assertEqual([arc[0][s]["evaluation"] for s in ("inside", "outside")], [6, 7])
        report["certificates"][0]["inside"]["replayed"] = False
        with self.assertRaisesRegex(ValueError, "selection"):
            trace.validate(report, cfg)
        rows[-2]["ds"] += 1e-6
        rows[-2]["point"][0] = str(Decimal.from_float(rows[-2]["ds"]))
        with self.assertRaisesRegex(ValueError, "moved"):
            trace.validate(report, cfg)

    def test_rejected_solve_requires_success_at_identical_coordinates(self):
        cfg, report = self.replay()
        rows = report["history"]

        def reject(row):
            row["accepted"] = row["attempts"][-1]["accepted"] = False
            for k in ("nav", "grad", "gradient", "proof"):
                del row[k]

        reject(rows[1])
        reject(rows[7])
        # The first outside solve survives a failed replay. The replay supplies the inside solve.
        report["certificates"][0]["outside"]["replayed"] = False
        _, arc = trace.validate(report, cfg)
        self.assertEqual([arc[0][s]["evaluation"] for s in ("inside", "outside")], [6, 2])
        rows[6]["warm_start"] = True
        with self.assertRaisesRegex(ValueError, "fresh replay"):
            trace.validate(report, cfg)
        rows[6]["warm_start"] = False
        reject(rows[6])
        report["certificates"][0]["inside"]["replayed"] = False
        with self.assertRaisesRegex(ValueError, "mismatched boundary"):
            trace.validate(report, cfg)

    def test_neither_a_replacement_nor_a_discarded_attempt_may_contradict_a_certified_sign(self):
        for i in (1, 7):
            cfg, report = self.replay()
            rows = report["history"]
            if i == 7:
                rows[1]["proof"] = dict(certified=False, side="unknown")
                report["certificates"][0]["outside"]["replayed"] = False
            opposite = make_row(i == 1)
            for key in ("objective", "dual_objective", "nav", "proof"):
                rows[i][key] = opposite[key]
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, "contradictory certified sign"):
                trace.validate(report, cfg)
