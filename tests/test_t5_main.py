"""Turn 5 counterexamples. All edits and simulated interruptions use isolated Ising copies."""
import json
import shutil
import sys
import tempfile
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import cli, execute, inputs, jump, precision, regress, report, skydive
from bootlab.solver_io import dynamical_argv


class RunFiles(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "run.toml"
        for name in ("model.json", "spectrum.toml", "objective.toml", "run.toml"):
            shutil.copyfile(regress.EXAMPLE / name, self.root / name)
        self.p = inputs.load(self.path)
        self.site = execute.load_site("lab", ROOT / "tests" / "fixtures")
        self.node = execute.Node("localhost", "test", 4, 1000, launcher="local")
        self.run_job = skydive.Run(self.p, self.site, self.node, self.root, self.root / "scratch")
        self.log = self.root / "solves.jsonl"
        self.row = dict(json.loads(regress.REFERENCE.read_text())["steps"][0],
                        node="n", procs=1, verdict="stepped", precision=785)

    def legacy_result(self):
        (self.root / "result.json").write_text(json.dumps(dict(
            status="unfinished", inputs=self.run_job.inputs_sha(), coords=self.p.coords)))

    def test_identity_published_before_first_journal_append(self):
        from bootlab import run_identity
        with mock.patch.object(skydive.journal, "append_record", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.run_job.record(self.row)
        self.assertTrue((self.root / ".physics.json").is_file())
        self.assertFalse(self.log.exists())
        self.p.model["dimension"] = 4
        with self.assertRaisesRegex(SystemExit, "physical inputs"):
            run_identity.verify(self.p, self.root, [])

    def test_changed_model_refused_before_resume_and_manual_endpoint_efm(self):
        self.run_job.record(self.row)
        model = self.root / "model.json"
        model.write_text(json.dumps({**self.p.model, "dimension": 4}))
        for rel in ("endpoint/out/out.txt", "endpoint/pmp/pmp.nsv"):
            path = self.root / rel
            path.parent.mkdir(parents=True)
            path.touch()
        self.log.write_bytes(self.log.read_bytes() + b'{"x":')
        before = self.log.read_bytes()
        with mock.patch.object(execute, "site_name", return_value="lab"), \
                mock.patch.object(execute, "load_site", return_value=self.site), \
                mock.patch.object(cli, "here", return_value=self.node), \
                mock.patch.object(execute, "local_lock"), mock.patch("bootlab.efm.check_available"):
            for args in (["resume", str(self.root)], ["submit", "--resume", "--dry", str(self.root)],
                         ["efm", "run", str(self.root), "--out", str(self.root / "export")]):
                with self.subTest(args=args), self.assertRaisesRegex(SystemExit, "physical inputs"):
                    cli.main(args)
        self.assertEqual(self.log.read_bytes(), before)
        self.assertFalse((self.root / "export").exists())

    def test_model_redirect_cannot_override_the_generator_snapshot(self):
        from bootlab import run_identity
        self.run_job.record(self.row)
        original = self.log.read_bytes()
        model = self.root / "model.json"
        shutil.copyfile(model, self.root / "original.json")
        self.path.write_text(self.path.read_text().replace("model.json", "original.json"))
        model.write_text(json.dumps({**self.p.model, "dimension": 4}))
        with self.assertRaisesRegex(SystemExit, "generator"):
            run_identity.verify(inputs.load(self.path), self.root, [self.row])
        with self.assertRaisesRegex(SystemExit, "generator"):
            self.run_job.record(self.row)
        with self.assertRaisesRegex(SystemExit, "generator"):
            cli.place_checkpoint(self.run_job, self.root, 1)
        self.assertEqual(self.log.read_bytes(), original)
        outside = inputs.load(regress.EXAMPLE / "run.toml")
        run = skydive.Run(outside, self.site, self.node, self.root)
        with self.assertRaisesRegex(SystemExit, "generator"):
            run.make_pmps(1, skydive.start_state(outside)["x"], 785)

    def test_manual_endpoint_rejects_the_wrong_result_point(self):
        from bootlab import run_identity
        row = dict(self.row, verdict="optimal", reason="found primal-dual optimal solution")
        self.run_job.record(row)
        result = dict(status="converged", coords=self.p.coords, x=row["x"], gap=row["gap"], steps=row["step"])
        path = self.root / "result.json"
        path.write_text(json.dumps(result))
        self.assertEqual(run_identity.endpoint_point(self.p, self.root, [row]), dict(zip(self.p.coords, row["x"])))
        path.write_text(json.dumps(dict(result, x=["9", "8", "7"])))
        with self.assertRaisesRegex(SystemExit, "last optimal"):
            run_identity.endpoint_point(self.p, self.root, [row])

    def test_resume_torn_json_object_in_wide_and_normal_mode(self):
        for wide in (False, True):
            self.p.run["skydive"]["infinitesimal"] = "1e-35" if wide else "1e-20"
            row = dict(self.row, wide_scalar=wide)
            for tail in ({"verdict": "stepped", "x": []}, {"reason": "step", "node": "n", "x": ["0"]}):
                self.log.write_text(json.dumps(row) + "\n" + json.dumps(tail))
                self.assertEqual(skydive.read_records(self.root, problem=self.p), [row])

    def test_archive_and_summary_require_an_intact_spectrum_at_the_full_point(self):
        self.p.fixed_coords = {"z": "0.1", "a": "0.2"}
        self.run_job.record(self.row)
        result = dict(status="converged", coords=self.p.coords, x=self.row["x"])
        solve = dict(coords=self.p.coords + ["z", "a"], x=result["x"] + ["0.1", "0.2"], precision=785, gap="1e-40")
        refs = result["endpoint_efm"] = [dict(stage="high", solve=solve)]
        doc = {"meta": {**refs[0], "precision (bits)": 785}, "rows": [], "class": "final",
               "gap": "1e-40", "thresholds_agree": True}
        path = self.root / "efm/high/spectrum.json"
        path.parent.mkdir(parents=True)
        for data in ({"meta": doc["meta"]}, dict(doc, rows=[{}]), {**doc, "class": "incomplete"},
                     dict(doc, gap="1e-39"), doc):
            path.write_text(json.dumps(data))
            self.assertEqual(skydive.journal.spectra_present(self.root, refs), data is doc)
            summary = "\n".join(cli.efm_summary(self.root, result=result))
            self.assertEqual("Lowest zeros" in summary, data is doc)

    def test_legacy_receipt_binds_fixed_values(self):
        from bootlab import run_identity
        self.p.fixed_coords = {"a": "0.25"}
        self.legacy_result()
        kept = self.root / "checkpoint/kept/1"
        kept.mkdir(parents=True)
        (kept / "solve.json").write_text(json.dumps({
            "call": {"inputs": skydive.solve_inputs(self.p), "coords": self.p.coords}}))
        run_identity.verify(self.p, self.root, [self.row])
        self.p.fixed_coords["a"] = "0.26"
        with self.assertRaisesRegex(SystemExit, "legacy physical"):
            run_identity.verify(self.p, self.root, [self.row])

    def test_legacy_logged_card_detects_fixed_coordinate_change(self):
        from bootlab import run_identity
        self.legacy_result()
        text = self.path.read_text() + '\n[coords.fixed]\na = "0.25"\n'
        self.path.write_text(text)
        cli.log_run_toml(self.run_job, self.root)
        self.p.fixed_coords = {"a": "0.25"}
        run_identity.verify(self.p, self.root, [self.row])
        self.p.fixed_coords = {}
        with self.assertRaisesRegex(SystemExit, "fixed values"):
            run_identity.verify(self.p, self.root, [self.row])

    def test_legacy_string_precision_and_incomplete_tail(self):
        from bootlab import run_identity
        self.p.numerics.update(solver_precision="800")
        self.legacy_result()
        self.p.numerics.update(solver_precision=900)
        valid = (json.dumps(dict(self.row, precision=800)) + "\n").encode()
        self.log.write_bytes(valid + b'{"verdict":"stepped","x":[]}\n')
        rows = skydive.read_records(self.root, problem=self.p)
        self.assertEqual(len(rows), 1)
        run_identity.verify(self.p, self.root, rows)
        self.p.numerics.update({"lambda": 19})
        with self.assertRaisesRegex(SystemExit, "numerical problem"):
            run_identity.verify(self.p, self.root, rows)
        self.assertNotEqual(self.log.read_bytes(), valid)

    def test_legacy_receipt_and_original_card_allow_strategy_and_precision_changes(self):
        from bootlab import run_identity
        self.path.write_text(self.path.read_text().replace("[numerics]", '[numerics]\nsolver_precision = "800"'))
        self.p = inputs.load(self.path)
        cli.log_run_toml(self.run_job, self.root)
        kept = self.root / "checkpoint/kept/1"
        kept.mkdir(parents=True)
        (kept / "solve.json").write_text(json.dumps({
            "call": {"inputs": skydive.solve_inputs(self.p), "coords": self.p.coords}}))
        self.p.numerics.update(solver_precision=900)
        self.p.run["skydive"]["mixed_precision"] = True
        run_identity.verify(self.p, self.root, [dict(self.row, precision=800)])

    def test_policy_switch_never_truncates_a_legacy_record(self):
        raw = (json.dumps(self.row) + "\n").encode()
        for flag in ("mixed_precision", "large_steps"):
            self.log.write_bytes(raw)
            self.p.run["skydive"][flag] = True
            self.assertEqual(skydive.read_records(self.root, problem=self.p, repair_tail=True), [self.row])
            self.assertEqual(self.log.read_bytes(), raw)
            self.p.run["skydive"][flag] = False

    def test_boundary_direction_report_and_argv_agree(self):
        for section, value in (("solver", ["-1", "0", "0"]), ("dynamical", "-1 0 0")):
            with self.subTest(section=section):
                self.p.run.setdefault(section, {})["findBoundaryDirection"] = value
                state = skydive.call_state(self.p, skydive.start_state(self.p)["bfgs"], False, "1e-6")
                self.assertEqual(state["boundary_direction"], ["-1", "0", "0"])
                opts, dyn = self.run_job.solver_options(785, "1e-6")
                argv = dynamical_argv("solver", "c", "nsv", "out", "ck", opts, dyn, state)
                self.assertEqual(argv.count("--findBoundaryDirection"), 1)
                i = argv.index("--findBoundaryDirection")
                self.assertEqual(argv[i + 1:i + 4], ["-1", "0", "0"])
                summary = report.summary_md("r", self.p.run, [], None, "not finished")
                self.assertIn("- boundary direction: -deltaSig", summary)
                del self.p.run[section]["findBoundaryDirection"]
        self.p.run["solver"]["findBoundaryDirection"] = "-1/2 -0.25 0"
        self.assertEqual(inputs.boundary_direction(self.p.run), ["-0.5", "-0.25", "0"])
        self.assertEqual(report.direction_text(self.p.coords, inputs.boundary_direction(self.p.run)),
                         "-0.5 deltaSig -0.25 deltaEps")
        self.p.run["solver"]["findBoundaryDirection"] = "-1/3 0 0"
        self.assertTrue(inputs.check_run_numbers(self.p.run, self.p.coords))

    def test_skydive_settings_and_inspection_cards(self):
        opts = self.p.run["skydive"]
        for k in ("box_min", "box_max", "start", "max_steps", "gap_upper_limit"):
            value = opts.pop(k)
            self.assertTrue(any(k in msg for msg in inputs.check_run_numbers(self.p.run, self.p.coords)))
            opts[k] = value
        for v in ("3", -1, 0, True):
            opts["max_steps"] = v
            self.assertTrue(any("max_steps" in msg for msg in inputs.check_run_numbers(self.p.run, self.p.coords)))
        opts["max_steps"] = 3
        for v in ("NaN", "-1", "0"):
            run = {**self.p.run, "solver": {"dualityGapThreshold": v}}
            self.assertTrue(any("dualityGapThreshold" in msg for msg in inputs.check_run_numbers(run, self.p.coords)))
        opts["gap_upper_limit"] = "-1"
        self.assertTrue(any("gap_upper_limit" in msg for msg in inputs.check_run_numbers(self.p.run, self.p.coords)))
        del self.p.run["skydive"]
        self.assertFalse(inputs.check_run_numbers(self.p.run, self.p.coords))
        with mock.patch.object(inputs, "load", return_value=self.p), mock.patch.object(cli, "_new_run_dir") as make:
            with self.assertRaisesRegex(SystemExit, "skydive"):
                cli.main(["run", str(self.path)])
            make.assert_not_called()

    def test_regression_threshold_before_print_rounding(self):
        ref = json.loads(regress.REFERENCE.read_text())["steps"]
        for rel, expected in (("1e-130", True), ("1.10e-130", False), ("0.99e-130", True)):
            rows = [dict(r, verdict="stepped") for r in ref]
            with localcontext() as ctx:
                ctx.prec = 500
                rows[0]["navigator"] = str(Decimal(ref[0]["navigator"]) * (1 - Decimal(rel)))
            self.log.write_text("".join(json.dumps(r) + "\n" for r in rows))
            passed, _, data = regress.check(self.root)
            self.assertEqual(passed, expected, rel)
            json.dumps(data, allow_nan=False)
        for value in ("NaN", "Infinity", "-Infinity"):
            self.assertIn("non-finite", regress.digits(value, "1"))
            rows[0]["navigator"] = value
            self.log.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertFalse(regress.check(self.root)[0])
        rows = [dict(r, verdict="stepped") for r in ref]
        rows[-1]["verdict"] = "aborted"
        self.log.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertFalse(regress.check(self.root)[0])
        self.assertIn("invalid number", regress.digits([0, [3], -1], "0.3"))


class DriverGuards(unittest.TestCase):
    def test_dry_run_never_executes(self):
        for args in (["regress", "run", "card", "--dry", "--wait"], ["regress", "--dry", "--wait"],
                     ["regress", "run", "card", "--dry"], ["bench", "run", "card", "--dry"],
                     ["efm", "run", "dir", "--dry"]):
            with self.subTest(args=args), mock.patch.object(cli, "cmd_run") as run, \
                    mock.patch.object(inputs, "load") as load, mock.patch.object(execute, "load_site") as site:
                with self.assertRaisesRegex(SystemExit, "--dry"):
                    cli.main(args)
                for fn in (run, site, load):
                    fn.assert_not_called()

    def test_unknown_flags_and_degenerate_directions(self):
        line = dict(verdict="stepped", step=1, alpha_d="0.1", ext_step=["1"], find_minimum=None, navigator="1",
                    climbed=False, jump=8)
        for old, new in ((None, True), (True, None)):
            prev = dict(line, find_minimum=old)
            rec = dict(line, find_minimum=new)
            proposal = jump.decide(rec, [prev])
            self.assertNotIn("jump_retry", proposal)
            self.assertEqual(proposal["jump_cooldown"], 0)
            self.assertIsNone(precision.health(rec, [prev]))
        for bad in (None, "0", "-1", "NaN", "Infinity"):
            self.assertEqual(jump.decide(dict(line, alpha_d=bad), [line])["jump"], 1)
        self.assertEqual(jump.decide(dict(line, ext_step=["0"]), [line])["jump"], 1)
        self.assertAlmostEqual(jump.cosine([1e-320], [1e-320]), 1)
        self.assertAlmostEqual(jump.cosine([1e300], [-1e300]), -1)
        flip = jump.decide(dict(line, navigator="-1e-500"), [dict(line, navigator="1e-500")])
        self.assertEqual(flip["jump_cooldown"], jump.FOREVER)
