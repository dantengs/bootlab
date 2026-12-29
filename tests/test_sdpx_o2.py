"""Small synthetic contract tests. No SDPX checkout, cluster or solver image is needed."""
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from decimal import localcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bootlab import cli, inputs, sdpx_navigator as nav, sdpx_o2 as o2, sdpx_sampled as sampled
from bootlab import sdpx_skydive, skydive_endpoint, skydive_journal, skydive_step

EXAMPLES = ROOT / "examples" / "o2-sdpx"


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)


class Model(TempCase):
    def test_examples(self):
        for card in EXAMPLES.glob("run*.toml"):
            with self.subTest(card=card):
                p = inputs.load(card, fresh=True)
                self.assertFalse(p.builtin or p.wide_scalar or p.run["skydive"]["dual_mu"])
                self.assertEqual(p.solver_precision(), 512)
                self.assertEqual(p.coords, o2.AXES)
                x = dict(zip(p.coords, o2.REFERENCE))
                pts = skydive_step.points(p.coords, x, p.run["skydive"]["infinitesimal"])
                self.assertEqual(pts["plus_0"]["Delta_phi"], "0.519088000000000000000000000001")
                self.assertEqual(pts["plus_1"]["Delta_s"], "1.511360000000000000000000000001")
                self.assertEqual(inputs.spectrum_warnings(p, x), [])

    def test_no_ignored_model_edits(self):
        shutil.copytree(EXAMPLES, self.work, dirs_exist_ok=True)
        for name, old, new in [
            ("spectrum.toml", 'delta = "3"', 'delta = "4"'),
            ("objective.toml", "navigator", "feasibility"),
            ("model.json", "o2-mixed", "o2-vector"),
            ("run-left.toml", '["Delta_phi", "Delta_s"]', '["Delta_s", "Delta_phi"]'),
            ("run-left.toml", "lambda = 11", "lambda = 19"),
            ("run-left.toml", "solver_precision = 512", "solver_precision = 256"),
            ("run-left.toml", "dual_mu = false", "dual_mu = true"),
            ("run-left.toml", "dual_mu = false", "dual_mu = false\nmixed_precision = true"),
            ("run-left.toml", "low = false", "low = true"),
            ("run-left.toml", '"1.51136"', '"0.519088"'),
            ("run-left.toml", '"1e-30"', "1e-30"),
            ("run-left.toml", '"1e-3"', '"1e-17"'),
        ]:
            with self.subTest(key=old):
                src = (EXAMPLES / name).read_text()
                self.assertIn(old, src)
                (self.work / name).write_text(src.replace(old, new))
                with self.assertRaises(SystemExit):
                    inputs.load(self.work / "run-left.toml")
                (self.work / name).write_text(src)

    def test_site_pin(self):
        site = SimpleNamespace(generators={})
        with self.assertRaises(SystemExit):
            sdpx_skydive.generator(site)
        meta = dict(program=sys.executable, sha256=o2.file_sha256(sys.executable))
        site.generators["sdpx-o2"] = meta
        self.assertEqual(sdpx_skydive.generator(site), meta)
        meta["sha256"] = "0" * 64
        with self.assertRaises(SystemExit):
            sdpx_skydive.generator(site)

    def test_reject_unsupported_points(self):
        for phi, s in (("0.49", "1.5"), ("0.5", "1.1"), ("1.1", "1.1"),
                       ("NaN", "1.52"), ("0.519", "Infinity")):
            with self.assertRaises(ValueError):
                o2.validate_point([phi, s])

    def test_removable_mixed_poles(self):
        for s in ("1.01", "1.51", "2.01", "2.51"):
            o2.validate_point(["0.51", s])
        o2.validate_point(["0.51", "1.51"], vector=True)
        o2.validate_point(["0.51", "1.510000000000000000000000000001"])

    def test_resume_needs_both_pins(self):
        gen = dict(program=sys.executable, sha256=o2.file_sha256(sys.executable))
        site = SimpleNamespace(generators={"sdpx-o2": gen}, scratch=self.work, sif="unused",
                               pmp2sdp="unused", dynamical_sdp="dynamical_sdp")
        problem = inputs.load(EXAMPLES / "run-left.toml")
        def make():
            return sdpx_skydive.Skydive(problem, site, SimpleNamespace(multi=False), self.work)
        pin = make().pin
        (self.work / "solves.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(SystemExit, "basis layout"):
            make()
        nav.write(pin, dict(sha256=gen["sha256"], layout="a" * 64))
        self.assertEqual(make().layout, "a" * 64)
        nav.write(pin, dict(sha256="0" * 64, layout="a" * 64))
        with self.assertRaisesRegex(SystemExit, "generator changed"):
            make()
        pin.unlink()
        with self.assertRaisesRegex(SystemExit, "identity"):
            make()


def problem():
    # Two equality rows, one 2x2 PSD cone and one 1x1 cone. The middle column of A is empty.
    return dict(q=["2", "3", "4"], b=["8", "9", "0", "0", "0", "0"],
                P=dict(m=3, n=3, colptr=[0] * 4, rowval=[], nzval=[]),
                A=dict(m=6, n=3, colptr=[0, 2, 2, 3], rowval=[1, 0, 1], nzval=["0.10000000000000001", "2", "3"]),
                cones=[{"ZeroConeT": 2}, {"PSDTriangleConeT": 2}, {"PSDTriangleConeT": 1}],
                sampled=[dict(column_start=0, row_start=2, dim=1, basis_cols=3, basis_rows=2,
                              basis=list("123456"), weights=["-1"] * 3),
                         dict(column_start=0, row_start=5, dim=1, basis_cols=3, basis_rows=1,
                              basis=list("789"), weights=["-1"] * 3)])


class Conversion(TempCase):
    def test_exact_transpose_and_parities(self):
        dest = self.work / "c"
        data = problem()
        original = sampled.convert(data, "-5e-70", dest)
        read = lambda f: json.loads((dest / f).read_bytes())
        self.assertEqual(read("objectives.json"), dict(constant="-5e-70", b=["8", "9"]))
        self.assertEqual(read("block_info_0.json"), dict(dim=1, num_points=3))
        row = read("block_data_0.json")
        self.assertEqual(row["c"], data["q"])
        self.assertEqual(row["B"], [["2", "0.10000000000000001"], ["0", "0"], ["0", "3"]])
        self.assertEqual(row["bilinear_bases_even"], [list("135"), list("246")])
        self.assertEqual(row["bilinear_bases_odd"], [list("789")])
        data["A"]["nzval"][0] = "1"
        self.assertEqual(sampled.convert(data, "0", self.work / "d"), original)
        data["sampled"][1]["basis"][0] = "11"
        self.assertNotEqual(sampled.convert(data, "0", self.work / "e"), original)

    def test_invalid_inputs(self):
        for idx, change in enumerate((
                lambda d: d["P"].update(nzval=["1"]),
                lambda d: d["b"].__setitem__(3, "1"),
                lambda d: d["A"].update(rowval=[0, 0, 1]),
                lambda d: d["A"].update(rowval=[2, 1, 0]),
                lambda d: d["A"].update(colptr=[0, 3, 1, 3]),
                lambda d: d["A"]["nzval"].__setitem__(1, "NaN"),
                lambda d: d["sampled"][0].update(weights=["1"] * 3),
                lambda d: d["sampled"][1].update(row_start=4),
                lambda d: d["sampled"][0].update(column_start=1),
                lambda d: d["sampled"][0].update(basis=["1"]),
                lambda d: d["sampled"].pop(),
                lambda d: d["cones"][1].update(PSDTriangleConeT=3),
                lambda d: d["q"].__setitem__(2, 4.0))):
            with self.subTest(idx=idx):
                data = problem()
                change(data)
                with self.assertRaises(ValueError):
                    sampled.convert(data, "0", self.work / str(idx))

    def test_changed_neighbour(self):
        paths = {}
        for i, name in enumerate(["c", "plus_0"]):
            root = self.work / name
            root.mkdir()
            paths[name] = root / "sampled.nsv"
            data = problem()
            data["sampled"][0]["basis"][0] = str(i)
            sampled.save(root / "input.json", data)
            sampled.save(self.work / f"{name}.input.json",
                         dict(sha256=o2.file_sha256(root / "input.json"), objective_offset="0"))
        with self.assertRaisesRegex(ValueError, "layout"):
            sampled.build(paths, self.work / "sdp", self.work)
        (self.work / "c" / "input.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed after generation"):
            sampled.build(paths, self.work / "second", self.work)

    def test_endpoint_keeps_sampled_input_and_inventory(self):
        run = SimpleNamespace(dir=self.work, node=SimpleNamespace(others=[]), ck_store=None)
        folder = self.work / "scratch"
        dest, out = folder / "sdp/c", folder / "out"
        sampled.convert(problem(), "0", dest)
        out.mkdir()
        for name in ("x_0.txt", "y.txt"):
            (out / name).write_text("1\n")
        manifest = folder / "sampled.nsv"
        manifest.write_text("".join(f"{p}\0" for p in dest.glob("*.json")))
        before = skydive_journal.optimal_assets(manifest, out)
        self.assertIsNotNone(before)
        skydive_endpoint.keep_endpoint(run, manifest, out, 512)
        shutil.rmtree(folder)
        end = run.dir / "endpoint"
        self.assertFalse((end / "pmp").exists())
        self.assertEqual(skydive_journal.optimal_assets(end / "sdp/sampled.nsv", end / "out"), before)
        self.assertEqual((end / "sdp/precision").read_text(), "512\n")


def make_row(positive=False, s="1.51136"):
    proof = (dict(side="outside", lower="0.1", certified=True, test="dual_gram") if positive else
             dict(side="inside", upper="-0.1", certified=True, scaled_min_margin="0.1", test="primal_gram"))
    value = "0.2" if positive else "-0.2"
    residuals = dict(primal="1e-25", dual="1e-25", gap="0", complementarity="0", gap_limit="1e-16")
    attempt = dict(accepted=True, status="Solved", residuals=residuals, iterations=3)
    return dict(point=["0.519088", s], accepted=True, status="Solved", cached=False, cruise=False, sampled=67,
                warm_start=False, attempts=[attempt], iterations=3, objective=value, dual_objective=value,
                nav=float(value), precision=512, gradient=["-1", "0"], proof=proof,
                objective_offset="2", tol_gap="1e-16", tol_feas="1e-24", phase="POINT", tag="base",
                residuals=residuals)


def make_report(mode, rows):
    return dict(schema="sdpx.benchmark.v1", benchmark="pmp_o2_3d", fields="phi,s", variant="navigator",
                axes=o2.AXES, sigma_anchor=[0.515, 1.508], accepted=True, precision=512, k_max=14, l_max=12,
                threads=1, evaluations=len(rows), iterations=3*len(rows), mode=mode, n=1, m=1, history=rows,
                solve_s=1, **{"lambda": 11})


class Navigator(TempCase):
    def test_cold_comparison_is_independent_of_caller_precision(self):
        for precision in (8, 28, 190):
            with self.subTest(precision=precision), localcontext() as ctx:
                ctx.prec = precision
                value = o2.cold_difference("1.234567891234567891234567891234e-18", "0", "x")
                self.assertEqual(value, "1.234567891234567891234567891E-18")
                o2.cold_difference("9.99999999999999999999999999999e-16", "0", "x")
                with self.assertRaisesRegex(ValueError, "cold comparison failed"):
                    o2.cold_difference("1.000000000000001", "1", "x")

    def test_all_evaluations_use_the_requested_block_count(self):
        for cutoff, counts in ((11, (67, 41)), (19, (127, 77)), (27, (157, 95))):
            for vector, sampled in zip((False, True), counts):
                report = make_report("trace", [make_row(), make_row()])
                k_max, l_max = o2.CUTOFFS[cutoff]
                report.update({"lambda": cutoff}, k_max=k_max, l_max=l_max, fields="phi" if vector else "phi,s")
                for row in report["history"]:
                    row["sampled"] = sampled
                o2.check_model(report, cutoff, vector)
                report["history"][-1]["sampled"] -= 2
                with self.assertRaisesRegex(ValueError, "sampled block count"):
                    o2.check_model(report, cutoff, vector)

    def test_auxiliary_candidate_keeps_the_mixed_model(self):
        row = make_row(True)
        row["sampled"] = 67
        row["proof"].update(test="bernstein_pmp", support="phi", blocks=34, components=63,
                            initial=dict(certified=False), subintervals=503, candidate_iterations=108,
                            functional=["0.25"] * 63 + ["0"] * 84)
        self.assertEqual(nav.sign(row), "outside")
        stricter = row["proof"] | dict(candidate_initial=dict(certified=False, candidate_iterations=50),
                                        candidate_tolerances=["1e-20", "1e-20", "1e-28"])
        self.assertEqual(nav.sign(row | dict(proof=stricter)), "outside")
        for change in (dict(candidate_tolerances=["1e-20", "1e-16", "1e-28"]), dict(candidate_tolerances=[]),
                       dict(candidate_initial=None), dict(candidate_iterations=50),
                       dict(candidate_initial=dict(certified=True, candidate_iterations=50))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                nav.sign(row | dict(proof=stricter | change))
        for change in (dict(components=62), dict(blocks=33), dict(functional=["0"] * 147),
                       dict(functional=["1"] * 147), dict(candidate_iterations=-1), dict(initial=None),
                       dict(functional=["1"] * 63), dict(support="s"), dict(initial=dict(certified=True))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                nav.sign(row | dict(proof=row["proof"] | change))
        with self.assertRaises(ValueError):
            nav.check_row(row, "1e-16", "1e-24", True)
        inside = make_row()
        inside["proof"].update(initial=dict(certified=False), trace_penalty="1e-32", candidate_iterations=213)
        self.assertEqual(nav.sign(inside), "inside")
        inside["proof"]["upper"] = "0"
        with self.assertRaises(ValueError):
            nav.sign(inside)

    def test_relative_gap_uses_both_unshifted_objectives(self):
        row = make_row(True)
        row.update(objective="7.8", dual_objective="7.8000000000000005", nav=float("7.8000000000000005"),
                   objective_offset="-0.2")
        row["residuals"].update(gap="5e-16", gap_limit="8e-16")
        nav.check_row(row, "1e-16", "1e-24", False)
        for key, value in (("gap", "0"), ("gap_limit", "8.0000000000000005e-16")):
            bad = deepcopy(row)
            bad["residuals"][key] = value
            with self.assertRaises(ValueError):
                nav.check_row(bad, "1e-16", "1e-24", False)
        with self.assertRaises(ValueError):
            nav.check_row(row | dict(objective_offset="7.8"), "1e-16", "1e-24", False)

    def test_reject_bad_witness_or_residual(self):
        for change in (dict(accepted=False), dict(precision=256), dict(cruise=True), dict(cached=True),
                       dict(objective="1"), dict(tol_gap="1e-4"), dict(gradient=["NaN", "0"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                nav.check_row(make_row() | change, "1e-16", "1e-24", False)
        for key, value in (("gap", "1e-14"), ("primal", "-1e-19"), ("dual", "NaN"),
                           ("gap_limit", "1"), ("complementarity", "1e-10")):
            row = make_row()
            row["residuals"][key] = value
            with self.assertRaises(ValueError):
                nav.check_row(row, "1e-16", "1e-24", False)
        for key, value in (("upper", "0"), ("scaled_min_margin", "-1"), ("side", "outside"), ("certified", False),
                           ("lower", "0"), ("test", "unverified")):
            row = make_row(key == "lower")
            row["proof"][key] = value
            with self.assertRaises(ValueError):
                nav.sign(row)

    def test_recompute_gradient(self):
        base = make_row()
        g = dict(analytic=["-1", "0"], centered=["-1", "0"], relative_error="0", cached=False,
                 optimized=dict(accepted=True, step="1e-8", centered=["-1", "0"], relative_error="0"))
        base.update(phase="CHECK", gradient_check=g)
        rows = [base] + [dict(phase="OPTIMUM", point=[p, s], dual_objective=v) for p, s, v in (
            ("0.51908801", "1.51136", "-0.20000001"), ("0.51908799", "1.51136", "-0.19999999"),
            ("0.519088", "1.51136001", "-0.2"), ("0.519088", "1.51135999", "-0.2"))]
        self.assertEqual(nav.check_gradient(rows, 11)["optimized_error"], "0")
        with self.assertRaisesRegex(ValueError, "stencil point"):
            nav.check_gradient([base, rows[2], rows[1], *rows[3:]], 11)
        with self.assertRaisesRegex(ValueError, "solved objectives"):
            nav.check_gradient([*rows[:4], rows[4] | dict(dual_objective="-0.3")], 11)
        g["optimized"]["relative_error"] = "1e-9"
        with self.assertRaisesRegex(ValueError, "gradient check"):
            nav.check_gradient(rows, 11)

    def test_lower_slice_and_incomplete_pair(self):
        rows = [make_row(), make_row(True, "1.49"), make_row(False, "1.5000005"), make_row(True, "1.5")]
        for r in rows[-2:]:
            r["phase"] = "CERT"
        report = make_report("slice", rows)
        cert = dict(certified=True)
        for key, r in zip(("inside", "outside"), rows[-2:]):
            cert[key] = dict(accepted=True, point=list(map(float, r["point"])), nav=r["nav"], proof=r["proof"])
        report.update(status="Bracketed", closed=False, certificates=[cert])
        settings = dict(mode="slice", cutoff=11, threads=1, vector=False, point=o2.REFERENCE, outside="1.49", strict=False)
        result = nav.validate(self.work, report, **settings)
        self.assertEqual([r["side"] for r in result["bracket"]], ["outside", "inside"])
        for change in ({"phase": "SLICE"}, {"point": ["0.52", "1.5"]}, {"point": ["0.519088", "1.49"]},
                       {"proof": None}, {"proof": make_row()["proof"]}):
            broken = deepcopy(report)
            broken["history"][-1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                nav.validate(self.work, broken, **settings)
        cert["inside"]["point"][1] = 1.49
        with self.assertRaisesRegex(ValueError, "certificate disagrees"):
            nav.validate(self.work, report, **settings)

    def test_slice_witness_replay_is_cold_strict_and_fixed(self):
        rows = [make_row(), make_row(True, "1.49"), make_row(False, "1.5000005"), make_row(True, "1.5")]
        cert = dict(certified=True)
        for side, first in zip(("inside", "outside"), rows[-2:]):
            first.update(phase="CERT", tag="0_" + side)
            retry = deepcopy(first)
            retry.update(phase="CERT_REPLAY", tol_gap="1e-20", tol_feas="1e-28", reused=False)
            retry["residuals"].update(primal="1e-30", dual="1e-30", gap_limit="1e-20")
            rows.append(retry)
            cert[side] = dict(accepted=True, replayed=True, point=list(map(float, retry["point"])),
                              nav=retry["nav"], proof=retry["proof"])
        rows[2]["proof"] = dict(certified=False, reason="primal spectral margin")
        report = make_report("slice", rows)
        report.update(status="Bracketed", closed=False, certificates=[cert])
        settings = dict(mode="slice", cutoff=11, threads=1, vector=False, point=o2.REFERENCE, outside="1.49", strict=False)
        result = nav.validate(self.work, report, **settings)
        self.assertEqual(result["evaluations"], 6)
        self.assertEqual([r["side"] for r in result["bracket"]], ["outside", "inside"])
        for i, change in ((2, {"proof": make_row()["proof"]}), (2, {"accepted": False}), (2, {"cached": True}),
                          (3, {"phase": "SLICE"}), (3, {"point": ["0.519088", "1.5000001"]}),
                          (3, {"proof": make_row()["proof"]}), (3, {"proof": None}), (4, {"warm_start": True}),
                          (4, {"tol_gap": "1e-16"}), (5, {"reused": True}), (5, {"tol_feas": "1e-24"}),
                          (5, {"tag": "0_inside"}), (5, {"phase": "CERT"})):
            broken = deepcopy(report)
            broken["history"][i].update(change)
            with self.subTest(index=i, change=change), self.assertRaises(ValueError):
                nav.validate(self.work, broken, **settings)
        cert["inside"]["replayed"] = False
        with self.assertRaisesRegex(ValueError, "certificate disagrees"):
            nav.validate(self.work, report, **settings)

    def test_cli_rejects_ignored_options(self):
        for options in (["center", "--phi", "0.518"], ["profile", "--outside", "1.5"],
                        ["panels", "--vector-only"], ["slice", "--outside", "1.51136"],
                        ["panels", "--lambda", "27"], ["check", "--strict"], ["point", "--threads", "0"]):
            with self.subTest(mode=options), self.assertRaises(SystemExit):
                cli.main(["navigator", *options, *self.common()])
            self.assertFalse((self.work / "run").exists())

    def common(self):
        return ["--output", str(self.work / "run"), "--program", sys.executable,
                "--sha256", o2.file_sha256(sys.executable)]

    @staticmethod
    def fake(args, log):
        path = log.parent
        export = path / "input.sdpxb"
        export.write_bytes(b"mock")
        row = make_row()
        report = make_report("point", [row])
        report.update(status="Solved", bound="navigator", proof=row["proof"])
        meta = {key: report[key] for key in ("benchmark", "bound", "variant", "lambda", "precision")}
        meta.update(schema="sdpx.benchmark.input.v1", vector_only=False, value_factor=1, value_offset=0,
                    point=row["point"], objective_offset="2", sha256=o2.file_sha256(export))
        nav.write(path / "input.sdpxb.bench.json", meta)
        nav.write(path / "result.json", report)
        nav.write(path / "solution.json", dict(x=["1"], s=["1"], z=["0"]))

    def test_nested_point_writes_a_receipt_without_an_extra_json_document(self):
        folder = self.work / "nested"
        opts = SimpleNamespace(mode="point", program=sys.executable, sha256=o2.file_sha256(sys.executable),
                               threads=1, cutoff=11, vector_only=False, site=None, output=folder,
                               phi=None, singlet=None, outside=None, strict=False)
        with patch.object(o2, "launch", side_effect=self.fake), redirect_stdout(io.StringIO()) as output:
            nav.run(opts, quiet=True)
        self.assertEqual(output.getvalue(), "")
        self.assertTrue(json.loads((folder / "run.json").read_bytes())["verified"])

    def test_cli_receipt_and_cold_solution(self):
        folder = self.work / "run"
        with patch.object(o2, "launch", side_effect=self.fake) as launch, redirect_stdout(io.StringIO()):
            cli.main(["navigator", "point", *self.common()])
            args = launch.call_args.args[0]
            self.assertTrue({"--solve", "--certify", "--no-cascade", "--export", "--point"} <= set(args))
            receipt = json.loads((folder / "run.json").read_bytes())
            self.assertTrue(receipt["verified"])
            self.assertEqual(receipt["summary"]["side"], "inside")
            self.assertEqual(receipt["files"]["solution.json"], o2.file_sha256(folder / "solution.json"))
            with self.assertRaises(SystemExit):
                cli.main(["navigator", "point", *self.common()])
            launch.assert_called_once()
        result = json.loads((folder / "result.json").read_bytes())
        nav.write(folder / "solution.json", dict(x=["1"], s=["1"], z=["1"]))
        with self.assertRaisesRegex(ValueError, "complementarity"):
            nav.validate(folder, result, **receipt["settings"])
        (folder / "input.sdpxb").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "export"):
            nav.validate(folder, result, **receipt["settings"])

    def test_wrong_point_retains_failure(self):
        with patch.object(o2, "launch", side_effect=self.fake), self.assertRaises(SystemExit):
            cli.main(["navigator", "point", "--phi", "0.52", *self.common()])
        self.assertFalse(json.loads((self.work / "run/run.json").read_bytes())["verified"])

    def test_registered_site(self):
        gen = dict(program=sys.executable, sha256=o2.file_sha256(sys.executable))
        site = SimpleNamespace(generators={"sdpx-o2": gen})
        with patch("bootlab.execute.load_site", return_value=site), patch.object(o2, "launch", side_effect=self.fake), \
             redirect_stdout(io.StringIO()):
            cli.main(["navigator", "point", "--site", "registered", "--output", str(self.work / "run")])
        receipt = json.loads((self.work / "run/run.json").read_bytes())
        self.assertEqual(receipt["sha256"], gen["sha256"])
        self.assertTrue(receipt["verified"])

    def test_host_environment(self):
        with patch.dict("os.environ", SLURM_NTASKS="24", OPENBLAS_NUM_THREADS="24"), \
             patch.object(o2.subprocess, "Popen") as popen:
            popen.return_value.__enter__.return_value.wait.return_value = 0
            o2.launch(["example"], self.work / "host")
            env = popen.call_args.kwargs["env"]
            self.assertEqual(env["SLURM_NTASKS"], "1")
            self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")


if __name__ == "__main__":
    unittest.main()
