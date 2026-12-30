"""The EFM's arithmetic and command on small made-up solves, without a cluster:
python -m unittest tests.test_efm (from the repository root)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import cli, efm, execute, inputs, skydive  # noqa: E402
from bootlab.efm import mp, mpf  # noqa: E402


@unittest.skipIf(efm.mpmath is None, "mpmath not available")
class Pieces(unittest.TestCase):
    def setUp(self):
        mp.dps = 60

    def test_sample_points(self):
        """pmp2sdp's rescaled Laguerre points."""
        pts = efm.sample_points(3)
        c = -64 * 3 * mp.log(3 - 2 * mp.sqrt(2))
        self.assertEqual(len(pts), 3)
        for k, p in enumerate(pts):
            self.assertLess(abs(p - mp.pi ** 2 * (4 * k - 1) ** 2 / c), mpf(10) ** -55)

    def test_take_out(self):
        n = [mpf(1), mpf(-3), mpf(2)]
        self.assertEqual(efm.take_out(n), 1)
        self.assertEqual(efm.reshuffled([mpf(2), mpf(6), mpf(1)], n, 1), [mpf(-2), mpf(4), mpf(5)])

    def test_det(self):
        """det [[x, 1], [1, x]] = x^2 - 1."""
        m = [[[mpf(0), mpf(1)], [mpf(1)]], [[mpf(1)], [mpf(0), mpf(1)]]]
        self.assertEqual(efm.trim(efm.det(m)), [mpf(-1), mpf(0), mpf(1)])

    def test_c1(self):
        """3d: |c1| = l!/(2l-1)!!, sign (-1)^l; 2d: (-1/2)^l 2/(delta_l0 + 1)."""
        for spin, v in ((0, 1), (1, -1), (2, mpf(2) / 3), (3, -mpf(6) / 15), (4, mpf(24) / 105)):
            self.assertLess(abs(efm.c1_factor(3, spin) - v), mpf(10) ** -50)
        self.assertEqual(efm.c1_factor(2, 0), 1)
        self.assertEqual(efm.c1_factor(2, 2), mpf(1) / 2)

    def test_shift(self):
        lab = {"spin": 4, "delta": "1.0e-6", "relative_to_unitarity": True}
        self.assertEqual(efm.shift_of(lab, 3), mpf(5) + mpf("1e-6"))
        lab = {"spin": 0, "delta": "0.0", "relative_to_unitarity": True}
        self.assertEqual(efm.shift_of(lab, 3), mpf("0.5"))
        lab = {"spin": 2, "delta": "3.0", "relative_to_unitarity": False}
        self.assertEqual(efm.shift_of(lab, 3), 3)

    def test_classes(self):
        self.assertEqual(efm.gap_class(mpf("2e-31")), "final")
        self.assertEqual(efm.gap_class(mpf("1e-25")), "provisional")
        self.assertEqual(efm.gap_class(mpf("1e-15")), "candidates only")
        g = mpf("1e-25")
        self.assertEqual(efm.root_class(mpf("1e-12"), g, 1), "real")
        self.assertEqual(efm.root_class(mpf("1e-3"), g, 1), "spurious")
        self.assertEqual(efm.root_class(mpf("1e-8"), g, 1), "uncertain")

    def test_reliability(self):
        """Each zero's own d/d'': the dimension reliable below 1e-7, the OPE below 1e-12, doubtful to 1e-11."""
        self.assertEqual(efm.reliability(mpf("1e-15")), ("reliable", "reliable"))
        self.assertEqual(efm.reliability(mpf("5e-12")), ("reliable", "doubtful"))
        self.assertEqual(efm.reliability(mpf("3e-10")), ("reliable", "not usable"))
        self.assertEqual(efm.reliability(mpf("2e-6")), ("doubtful", "not usable"))
        self.assertEqual(efm.reliability(None), ("reliable", "reliable"))

    def test_fit_rank_two(self):
        """A zero carrying a rank-2 matrix: the whole matrix comes back, both components kept."""
        pts = efm.sample_points(6)
        a = mpf("0.7")
        A = [[mpf(2), mpf("0.5")], [mpf("0.5"), mpf(1)]]
        pairs = [(0, 0), (0, 1), (1, 1)]
        L = efm.lagrange_at(pts, [a])
        scaled = [[L[k, 0] * A[r][s] * (1 if r == s else 2) for k in range(6)] for r, s in pairs]
        norm = mp.sqrt(sum(v ** 2 for row in scaled for v in row))
        f = efm.fit([a], pts, scaled, 2, pairs, norm, mpf("1e6"))
        root = f["roots"][0]
        self.assertEqual(root["rank"], 2)
        for r in range(2):
            for s in range(2):
                self.assertLess(abs(mpf(root["fit_matrix"][r][s]) - A[r][s]), mpf(10) ** -25)
        self.assertLess(mpf(f["err_spectrum"]), mpf("1e-50"))

    def test_fixed_support_uses_the_dual_kernel(self):
        """At the fixed dimension only the first direction is supported, even though the second has larger weight."""
        pairs = [(0, 0), (0, 1), (1, 1)]
        f = efm.fit([0], [0], [[1], [0], [2]], 2, pairs, 3, 1e6, (mp.diag([0, 1]), 0))
        root = f["roots"][0]
        self.assertEqual(root["fit_matrix"], [["1.0", "0.0"], ["0.0", "2.0"]])
        self.assertEqual(root["dual_pairings"], ["2.0", "0.0"])
        self.assertEqual(root["component_status"], ["incompatible dual slack", "kept"])
        self.assertEqual(root["components"], [["1.0", "0.0"]])
        self.assertEqual(root["rank"], 1)
        self.assertEqual((f["err_full"], f["err_spectrum"]), ("0.0", "2.0"))

    def test_noise_rejected_from_spectrum_residual(self):
        pairs = [(0, 0), (0, 1), (1, 1)]
        scaled = [[2, 0], [0, 0], [1, mpf("1e-4")]]
        fit = efm.fit([0], [0, 1], scaled, 2, pairs, mp.norm(mp.matrix(scaled)), 1e6)
        self.assertEqual(fit["roots"][0]["component_status"], ["kept", "below significance threshold"])
        self.assertEqual(mpf(fit["err_full"]), mpf("1e-4"))
        self.assertTrue(mp.almosteq(mpf(fit["err_spectrum"]), mp.sqrt(1 + mpf("1e-8"))))


class Options(unittest.TestCase):
    def test_defaults_and_checks(self):
        run = {"numerics": {"lambda": 11}}
        o = inputs.efm_options(run)
        self.assertEqual((o["low"], o["high"], o["precision"], o["gap"]), (True, False, None, "1e-30"))
        self.assertEqual(inputs.check_efm(run), [])
        bad = {"numerics": {"lambda": 11}, "efm": {"low": "yes", "precision": 2048, "gap": 1e-30, "z": [], "x": 1}}
        errs = "\n".join(inputs.check_efm(bad))
        for word in ("unknown", "low", "precision", "gap", "z"):
            self.assertIn(word, errs)
        ok = {"numerics": {"lambda": 11, "block_preset": "upstream"}, "efm": {"high": True, "precision": 768,
                                                                              "gap": "1e-40", "z": ["1e-10"]}}
        self.assertEqual(inputs.check_efm(ok), [])


class Manual(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.dir / "manual"
        out, pmp = self.dir / "endpoint" / "out", self.dir / "endpoint" / "pmp"
        out.mkdir(parents=True)
        pmp.mkdir()
        self.out = out
        (out / "out.txt").write_text('terminateReason = "found primal-dual optimal solution";\n'
                                     "primalError = 1e-40;\ndualError = 1e-40;\n"
                                     "primalObjective = 0;\ndualObjective = -1e-40;\ndualityGap = 1e-40;\n")
        (out / "y.txt").write_text("0 1\n")
        part = pmp / "objective.json"
        part.write_text('{"objective": ["0"], "normalization": ["1"]}')
        (pmp / "pmp.nsv").write_text(f"{part}\0")
        site = SimpleNamespace(node_types={}, mem_gb=None, driver_reserve_mb=0)
        node = execute.Node("h", "h", 4, 1000, launcher="local")
        from bootlab import run_identity
        problem = inputs.load(ROOT / "examples" / "ising" / "run.toml")
        run_identity.bind(problem, self.dir, [])
        self.enterContext(mock.patch.object(inputs, "load", return_value=problem))
        self.enterContext(mock.patch.object(execute, "load_site", return_value=site))
        self.enterContext(mock.patch.object(execute, "apply_env"))
        self.enterContext(mock.patch.object(execute, "site_launcher", return_value=("local", "test")))
        self.enterContext(mock.patch.object(execute.Node, "here", return_value=node))
        self.argv = ["efm", "run", str(self.dir), "--site", "lab", "--out", str(self.dest)]

    def test_spectrum_exit_1(self):
        with mock.patch.object(efm, "check_available"), mock.patch.object(execute, "launch") as launch:
            launch.return_value.wait.return_value = 1
            with self.assertRaisesRegex(SystemExit, r"efm: the spectrum program failed \(exit 1\).*spectrum.err"):
                cli.main(self.argv)
        launch.assert_called_once()
        self.assertFalse((self.dest / "spectrum.json").exists())

    def test_unsupported_sampling_rejected_before_spectrum(self):
        pmp = self.dir / "endpoint" / "pmp"
        for field in ("prefactor", "reducedPrefactor"):
            (pmp / "objective.json").write_text(json.dumps({"objective": ["0"], "normalization": ["1"],
                "PositiveMatrixWithPrefactorArray": [{field: {}}]}))
            with mock.patch.object(efm, "check_available"), mock.patch.object(execute, "launch") as launch:
                with self.assertRaisesRegex(SystemExit, "sampling is unsupported"):
                    cli.main(self.argv[:-1] + [str(self.dest / field)])
                launch.assert_not_called()

    def test_missing_mpmath_before_continue(self):
        with mock.patch.object(efm, "mpmath", None), mock.patch.object(skydive, "continue_endpoint") as continued:
            with self.assertRaisesRegex(SystemExit, "requires mpmath"):
                cli.main(self.argv + ["--continue-to", "1e-40"])
        continued.assert_not_called()
        self.assertFalse(self.dest.exists())

    @unittest.skipIf(efm.mpmath is None, "mpmath not available")
    def test_spectrum_requires_primal_dual_optimal(self):
        (self.out / "out.txt").write_text('terminateReason = "found primal feasible solution";\n')
        with mock.patch.object(execute, "launch") as launch:
            with self.assertRaisesRegex(SystemExit, "requires a primal-dual optimal solution.*found primal feasible"):
                cli.main(self.argv)
        launch.assert_not_called()
        self.assertFalse((self.dest / "spectrum.json").exists())

    def test_explicit_manual_solve_does_not_inherit_a_different_points_coordinates(self):
        (self.dir / "result.json").write_text(json.dumps({"status": "converged", "coords": ["a"], "x": ["0.5191"]}))
        out = self.dir / "other-out"
        out.mkdir()
        (out / "out.txt").touch()
        pmp = self.dir / "other-pmp"
        pmp.mkdir()
        (pmp / "pmp.nsv").touch()
        with mock.patch.object(efm, "check_available"), mock.patch.object(efm, "run") as analysed:
            cli.main(self.argv + ["--solution", str(out), "--pmp", str(pmp)])
        self.assertEqual(analysed.call_args.args[2:7], (pmp, out, self.dest, {}, {}))


@unittest.skipIf(efm.mpmath is None, "mpmath not available")
class OneBlock(unittest.TestCase):
    """A whole PMP of one 1x1 block, N = 2, normalization (1, 0): alpha . P' = p0 + y p1 = (x - a)^2, the
    primal values those of amplitude mu at a."""

    def test_spectrum_succeeds(self):
        mp.dps = 80
        a, y, mu = mpf("0.8"), mpf("0.3"), mpf("0.25")
        p1 = [mpf(0), mpf(1)]                               # x
        p0 = [a * a, -2 * a - y, mpf(1)]                    # (x - a)^2 - y x
        dr = {"base": "0.5", "constant": "1", "poles": ["-1"]}
        chi = efm.damped(dr)
        pts = efm.sample_points(3)
        L = efm.lagrange_at(pts, [a])
        xs = [mu * L[k, 0] / chi(pts[k]) for k in range(3)]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "pmp" / "parts").mkdir(parents=True)
            (d / "out").mkdir()
            parts = {"obj": {"objective": ["0", "-0.2"]}, "norm": {"normalization": ["1", "0"]},
                     "continuum_c_l0_d1.0_mat_x": {"PositiveMatrixWithPrefactorArray": [
                         {"DampedRational": dr, "polynomials": [[[[str(v) for v in p0], [str(v) for v in p1]]]]}]}}
            names = []
            for name, body in parts.items():
                f = d / "pmp" / "parts" / f"{name}.json"
                f.write_text(json.dumps(body))
                names.append(str(f))
            (d / "pmp" / "pmp.nsv").write_text("".join(n + "\0" for n in names))
            (d / "pmp" / "labels.json").write_text(json.dumps([{"part": "continuum_c_l0_d1.0_mat_x.json",
                                                                 "kind": "continuum", "channel": "c", "spin": 0,
                                                                 "delta": "1.0", "relative_to_unitarity": False}]))
            (d / "pmp" / "precision").write_text("320\n")
            (d / "out" / "out.txt").write_text('terminateReason = "found primal-dual optimal solution";\n'
                                               "primalError = 1e-40;\ndualError = 1e-40;\n"
                                               "primalObjective = 0;\ndualObjective = -1e-40;\ndualityGap = 1e-40;\n")
            (d / "out" / "y.txt").write_text(f"1 1\n{mp.nstr(y, 70)}\n")
            (d / "out" / "x_0.txt").write_text("3 1\n" + "".join(mp.nstr(v, 70) + "\n" for v in xs))
            def spectrum(site, node, argv, procs, cpus, mem_mb, mpi, log, hosts):
                argv[argv.index("-o") + 1].write_text(json.dumps([{"zeros": [{"zero": str(a)}, {"zero": "2.5"}]}]))
                return SimpleNamespace(wait=lambda: 0)

            site = SimpleNamespace(driver_reserve_mb=0)
            node = execute.Node("h", "h", 1, 1000)
            model = {"dimension": 3, "channels": [{"name": "c", "basis": ["s s"]}]}
            call = {"record": 2, "center_nsv": str(d / "pmp" / "pmp.nsv"), "precision": 320, "gap": "1e-40",
                    "reason": "found primal-dual optimal solution"}
            for field, value in [("gap", "1e-41"), ("precision", 512), ("reason", "found primal feasible solution")]:
                with self.subTest(field=field), mock.patch.object(execute, "launch") as launch:
                    with self.assertRaisesRegex(ValueError, "expected .* got"):
                        efm.run(site, node, d / "pmp", d / "out", d / "wrong", model, {}, call={**call, field: value})
                    launch.assert_not_called()
                    self.assertFalse((d / "wrong" / "spectrum.json").exists())
            with mock.patch.object(execute, "launch", side_effect=spectrum) as launch:
                t = efm.run(site, node, d / "pmp", d / "out", d / "efm", model, {}, call=call)
            launch.assert_called_once()
            saved = json.loads((d / "efm" / "spectrum.json").read_text())
            self.assertEqual(saved["rows"], t["rows"])
            self.assertTrue((d / "efm" / "spectrum.md").is_file())

            # Identical supports share the fit, but each threshold owns its reported components.
            block = efm.read_pmp(d / "pmp")["blocks"][0]
            shared = dict(dps=80, n=[1, 0], i0=0, y=[y], z=efm.Z_DEFAULT, rank_factor=efm.RANK_FACTOR)
            with mock.patch.object(efm, "fit", wraps=efm.fit) as fit:
                fits = efm.analyse_block((0, block, d / "out/x_0.txt", [a], shared))["fits"]
            fit.assert_called_once()
            first, second, _ = fits.values()
            self.assertEqual(first, second)
            self.assertIsNot(first["roots"][0]["components"], second["roots"][0]["components"])
        rows = t["rows"]
        self.assertEqual(len(rows), 1)
        self.assertLess(abs(mpf(rows[0]["delta"]) - (1 + a)), mpf(10) ** -15)
        # a continuum part: its written base is divided by 4 (bootstrap-bounds), the block 4^x chi P
        self.assertLess(abs(mpf(rows[0]["M"][0][0]) - mu / (chi(a) * 4 ** a)), mpf(10) ** -15)
        self.assertEqual(t["class"], "final")
        self.assertTrue(t["thresholds_agree"])
        # the primal equation of component 1: sum x s p1(x_k) = mu a = 0.2 = |b'_1|; one of the two signs holds
        meta = saved["meta"]
        self.assertLess(min(mpf(meta["primal check (-b')"]), mpf(meta["primal check (+b')"])), mpf(10) ** -15)

    def test_primal_cancellation_across_workers(self):
        big = str(10 ** 45 + 1)
        neg = str(-(10 ** 45))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "pmp" / "parts").mkdir(parents=True)
            (d / "out").mkdir()
            dr = {"base": "1", "constant": "1", "poles": []}
            parts = {
                "obj": {"objective": ["0", "-1"]},
                "norm": {"normalization": ["1", "0"]},
                "b0": {"PositiveMatrixWithPrefactorArray": [{"DampedRational": dr, "polynomials": [[[["1"], [big]]]]}]},
                "b1": {"PositiveMatrixWithPrefactorArray": [{"DampedRational": dr, "polynomials": [[[["1"], [neg]]]]}]},
            }
            names = []
            for name, body in parts.items():
                f = d / "pmp" / "parts" / f"{name}.json"
                f.write_text(json.dumps(body))
                names.append(str(f))
            (d / "pmp" / "pmp.nsv").write_text("".join(n + "\0" for n in names))
            (d / "pmp" / "precision").write_text("320\n")
            (d / "out" / "out.txt").write_text('terminateReason = "found primal-dual optimal solution";\n'
                                               "primalError = 1e-40;\ndualError = 1e-40;\n"
                                               "primalObjective = 0;\ndualObjective = -1e-40;\ndualityGap = 1e-40;\n")
            (d / "out" / "y.txt").write_text("1 1\n0\n")
            for idx in (0, 1):
                (d / "out" / f"x_{idx}.txt").write_text("1 1\n1\n")
            res = efm.analyse(d / "pmp", d / "out", [[], []], workers=2, log=lambda _: None)
        self.assertLess(mpf(res["primal_check"]), mpf("1e-25"))
        self.assertEqual(mpf(res["primal_check_other_sign"]), 2)


@unittest.skipIf(efm.mpmath is None, "mpmath not available")
class BlockSupport(unittest.TestCase):
    def setUp(self):
        mp.dps = 80

    def spectrum(self, blocks, prefactor="1", gap="1e-40", model=None, coords=None, bits=320):
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pmp, out, dest = d / "pmp", d / "out", d / "efm"
        for path in (pmp, out, dest):
            path.mkdir()
        obj, norm = pmp / "obj.json", pmp / "norm.json"
        obj.write_text('{"objective": ["0", "0"]}')
        norm.write_text('{"normalization": ["1", "0"]}')
        parts = [obj, norm]
        dr = {"base": "1", "constant": prefactor, "poles": []}
        for j, (name, Q, A, x) in enumerate(blocks):
            part = pmp / f"{name}_mat_test.json"
            P = [[[list(map(str, p)), ["0"]] for p in row] for row in Q]
            part.write_text(json.dumps({"PositiveMatrixWithPrefactorArray": [{"DampedRational": dr, "polynomials": P}]}))
            parts.append(part)
            pts = efm.sample_points(max(len(p) for row in Q for p in row))
            L = efm.lagrange_at(pts, [x])
            xs = [(1 if r == s else 2) * A[r][s] * L[k, 0]
                  for s in range(len(Q)) for r in range(s + 1) for k in range(len(pts))]
            (out / f"x_{j}.txt").write_text(f"{len(xs)} 1\n" + "".join(f"{v}\n" for v in xs))
        (pmp / "pmp.nsv").write_text("".join(f"{part}\0" for part in parts))
        (pmp / "precision").write_text(f"{bits}\n")
        (out / "out.txt").write_text('terminateReason = "found primal-dual optimal solution";\n'
                                     "primalError = 1e-40;\ndualError = 1e-40;\n"
                                     f"primalObjective = 0;\ndualObjective = -{gap};\ndualityGap = {gap};\n")
        (out / "y.txt").write_text("1 1\n0\n")
        (dest / "minima.json").write_text(json.dumps([{"zeros": []} for _ in blocks]))

        efm.run(None, SimpleNamespace(cores=1), pmp, out, dest, model or {}, coords or {}, log=lambda _: None)
        return json.loads((dest / "spectrum.json").read_text()), (dest / "spectrum.md").read_text()

    def test_fixed_and_ward_use_all_retained_components(self):
        dual = [[[0], [0], [0]], [[0], [1], [0]], [[0], [0], [0]]]
        weight = [[2, 0, 1], [0, 9, 0], [1, 0, 2]]
        blocks = [(name, dual, weight, 0) for name in ("isolated_fixed_mixed", "isolated_stress_l2_d3.0")]
        model = {"channels": [{"name": "stress", "basis": ["a a", "b b", "c c"]}],
                 "externals": [{"name": name, "delta": name} for name in "abc"]}
        t, _ = self.spectrum(blocks, prefactor="2", model=model, coords=dict.fromkeys("abc", 1))
        expected = mp.matrix([[2, 0, 1], [0, 0, 0], [1, 0, 2]])
        fixed, = t["fixed"][0]["roots"]
        self.assertEqual(mp.matrix(fixed["matrix"]), expected)
        self.assertNotIn("fit_matrix", fixed)
        vectors = mp.matrix(fixed["components"])
        self.assertLess(mp.norm(vectors.T * vectors - expected), mpf("1e-28"))
        for rows in t["rows_by_z"].values():
            stress, = rows
            self.assertEqual((stress["rank"], stress["flags"], stress["eigenvalues"]),
                             (2, ["rank>1"], ["3.0", "1.0", "0.0"]))
            for suffix, matrix in (("", expected), ("_c1", expected * 3 / 2)):
                vectors = mp.matrix(stress["lambda" + suffix])
                self.assertEqual(mp.matrix(stress["M" + suffix]), matrix)
                self.assertLess(mp.norm(vectors.T * vectors - matrix), mpf("1e-18"))
        self.assertEqual(t["stress"][0]["ratios"], {"a a": "3.0", "b b": "0.0", "c c": "3.0"})
        self.assertEqual(t["stress"][0]["ward_c"], "1.0")
        fit = t["blocks"][1]["fits"][efm.Z_DEFAULT[0]]
        self.assertEqual(fit["roots"][0]["fit_eigenvalues"], ["18.0", "6.0", "2.0"])
        self.assertEqual(mpf(fit["err_spectrum"]), 18)

    def test_fixed_boundary_and_unlocalized(self):
        """Synthetic fixed scalar with tiny positive dual slack and a near-unit weight."""
        blocks = [
            ("isolated_fixed_external", [[["1e-36"]]], [[mpf("1.000125")]], 0),
            ("isolated_unused_l0_d1.0", [[[1], [0]], [[0], [2]]], [[0, 0], [0, 0]], 0),
            ("continuum_c_l0_d3.0", [[[0, 1]]], [[mpf("0.75")]], 0),
            ("continuum_c_l0_d5.0", [[[0], [0]], [[0], [1, 1]]], [[1, 0], [0, 0]], mpf("0.2")),
            ("continuum_c_l0_d6.0", [[[0, 0, 1]]], [[mpf("0.5")]], 0),
            ("continuum_c_l0_d7.0", [[[1]]], [[0]], 0),
        ]
        t, markdown = self.spectrum(blocks, gap="1e-31")
        fixed, = t["fixed"]
        self.assertEqual(fixed["roots"][0]["matrix"], [["1.000125"]])
        for rows in t["rows_by_z"].values():
            self.assertEqual([(r["delta"], r["flags"], r["M"]) for r in rows],
                             [("3.0", ["x=0"], [["0.75"]]), ("6.0", ["x=0"], [["0.5"]])])
        self.assertEqual(t["unlocalized"], [{"j": 3, "part": "continuum_c_l0_d5.0_mat_test.json"}])
        self.assertIn("Unlocalized continuum candidates", markdown)

        fits = [b["fits"][efm.Z_DEFAULT[0]] for b in t["blocks"]]
        unused = fits[1]["roots"][0]
        self.assertEqual((unused["status"], unused["rank"], unused["components"]), ("no positive amplitude", 0, []))
        trial = fits[3]["roots"][0]
        self.assertEqual((trial["status"], trial["x"], trial["trial_x"], trial["rank"]), ("unlocalized", None, "0.0", 1))
        self.assertAlmostEqual(float(trial["fit_matrix"][0][0]), 0.4424081791)
        self.assertAlmostEqual(float(fits[3]["err_full"]), 0.504921, places=6)
        self.assertGreater(mpf(fits[3]["err_spectrum"]), mpf(fits[3]["err_full"]))
        self.assertEqual(fits[5]["roots"][0]["status"], "constant nonzero determinant")


if __name__ == "__main__":
    unittest.main()
