"""Adapter contracts and command-level errors. No solver binary is needed."""
from contextlib import redirect_stdout
from copy import deepcopy
from decimal import Decimal as D, localcontext
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from bootlab import cli, navigator, navigator_models as models
from bootlab.builtin import file_sha256


class Command(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.output = self.base / "result"
        self.program = Path(sys.executable).resolve()
        self.digest = file_sha256(self.program)
        self.common = ["--program", str(self.program), "--sha256", self.digest]

    def card(self, name, start=None):
        source = ROOT / "examples" / name / "navigate.toml"
        return models.CardModel(source, "test" if name.startswith("ising") else None,
                                self.program, self.digest, 1, self.base, start or {})

    def test_load_actual_polynomial_cards(self):
        with patch.object(models.execute, "load_site", return_value=SimpleNamespace(
                sif=self.program, generator="scalar")), patch.object(cli, "here", return_value=SimpleNamespace(
                    multi=False, cores=4)):
            for name, axes, method in (("ising", ["deltaSig", "deltaEps", "theta"], "envelope"),
                                       ("ising-gap", ["deltaSig", "deltaEps", "theta", "gapEven"], "envelope"),
                                       ("ising-gff", ["deltaSig", "deltaEps"], "difference")):
                m = self.card(name, {"deltaSig": "0.518"})
                self.assertEqual(list(m.axes), axes)
                self.assertEqual(m.has_gradient, method == "envelope")
                self.assertEqual(m.axes["deltaSig"].start, D("0.518"))
                self.assertEqual(m.identity["sdpx"]["gradient"], method)
                self.assertTrue(m.contains({k: v.start for k, v in m.axes.items()}))
                self.assertLessEqual(D(m.identity["solver"]["inner_gap"]), D(m.identity["solver"]["gap"]))
                if name == "ising-gap":
                    p = {k: v.start for k, v in m.axes.items()}
                    p["gapEven"] += D("0.01")
                    req = models.pmp.request_data(m.backend.problem, m.backend.model_file, {"c": p})["points"][0]
                    self.assertEqual(len(req["coords"]), 3)
                    self.assertEqual(str(req["spectrum"]["gaps"][0]["gap"]), "3.01")
                m.check()
            self.assertEqual(m.identity["fixed"], {"theta": "0.96926"})
            self.assertEqual(m.identity["objective"], "navigator_gff")

    def test_generator_and_effective_model_must_stay_fixed(self):
        image = self.base/"generator.sif"
        image.write_bytes(b"v1")
        site = SimpleNamespace(sif=image, generator="scalar")
        with patch.object(models.execute, "load_site", return_value=site), \
                patch.object(cli, "here", return_value=SimpleNamespace(multi=False, cores=4)):
            m = self.card("ising")
            new_image = self.base/"other.sif"
            new_image.write_bytes(b"v2")
            new_image.replace(image)
            with self.assertRaisesRegex(ValueError, "image changed"):
                m.check()
            m = self.card("ising")
            m.backend.model_file.write_text("{}")
            with self.assertRaisesRegex(ValueError, "effective model changed"):
                m.check()

    def test_native_card_reuses_fixed_physics_checks(self):
        m = self.card("o2-sdpx")
        self.assertEqual(m.identity["anchor"], ["0.515", "1.508"])
        self.assertFalse(m.contains({"Delta_phi": D("0.5"), "Delta_s": D(1)}))
        folder = shutil.copytree(ROOT/"examples/o2-sdpx", self.base/"cards")
        path = folder/"spectrum.toml"
        path.write_text(path.read_text().replace('"3"', '"2"'))
        with self.assertRaisesRegex(SystemExit, "fixed mixed model"):
            models.CardModel(folder/"navigate.toml", None, self.program, self.digest, 1, self.base, {})

    def test_bad_input_and_output_reuse_fail_before_solving(self):
        source = ROOT/"examples/o2-sdpx/navigate.toml"
        cmd = ["navigate", "point", str(source), "--output", str(self.output)]
        with patch("subprocess.run", side_effect=AssertionError("unexpected solver")):
            with self.assertRaisesRegex(SystemExit, "pinned"):
                cli.main(cmd+self.common[:-1]+["0"*64])
            self.assertTrue((self.output/"failure.json").is_file())
            self.assertFalse((self.output/"result.json").exists())
            with self.assertRaisesRegex(SystemExit, "new directory"):
                cli.main(cmd+self.common)
            for key, flags in (("axes", ["--start", "typo=1"]), ("duplicate", ["--start", "a=1", "a=2"]),
                               ("role", ["--maximize"]), ("modifier", ["--step", "0.5"])):
                out = self.base/key
                with self.assertRaises(SystemExit):
                    cli.main(cmd[:-1]+[str(out)]+self.common+flags)
                self.assertTrue((out/"failure.json").is_file())
                self.assertFalse((out/"result.json").exists())

    def test_program_identity_and_exact_inputs(self):
        path = shutil.copytree(ROOT/"examples/ising", self.base/"cards")/"navigate.toml"
        path.write_text(path.read_text().replace('step = "1e-9"', 'step = 1e-9'))
        with self.assertRaisesRegex(ValueError, "quoted"):
            models.CardModel(path, "test", self.program, self.digest, 1, self.base, {})

    def test_reverify_without_executing_a_saved_command(self):
        calls = []
        def analytic(m, pts, *, gradient, cold, witness):
            calls.append((cold, len(pts)))
            m.calls += 1
            return [navigator.Sample(p, p["Delta_phi"]**2+p["Delta_s"], D(0), "Solved",
                                     dict(fixture=True), {"Delta_phi": 2*p["Delta_phi"],
                                                          "Delta_s": D(1)} if gradient else None) for p in pts]
        source = str(ROOT/"examples/o2-sdpx/navigate.toml")
        first = ["navigate", "point", source, "--output", str(self.output)]
        second = ["navigate", "verify", source, "--source", str(self.output), "--output"]
        with patch.object(models.CardModel, "evaluate", analytic), redirect_stdout(StringIO()):
            cli.main(first+self.common)
            cli.main(second+[str(self.base/"again")]+self.common)
            r = json.loads((self.base/"again/result.json").read_text())
            self.assertTrue(r["verification_only"])
            self.assertEqual(r["search_evaluations"], 0)
            self.assertEqual(calls, [(False, 1), (True, 9), (True, 9)])
            saved = json.loads((self.output/"result.json").read_text())
            # A missing candidate list must never let verify launch a search.
            (self.output/"result.json").write_text(json.dumps(saved | {"candidates": None}))
            before = len(calls)
            with self.assertRaisesRegex(SystemExit, "candidate"):
                cli.main(second+[str(self.base/"missing")]+self.common)
            self.assertEqual(len(calls), before)
            saved["candidates"][0]["point"]["Delta_s"] = "1.8"
            (self.output/"result.json").write_text(json.dumps(saved))
            with self.assertRaisesRegex(SystemExit, "disagrees|wrong point"):
                cli.main(second+[str(self.base/"forged")]+self.common)
            self.assertFalse((self.base/"forged/result.json").exists())
            (self.output/"history.jsonl").write_text("truncated")
            with self.assertRaisesRegex(SystemExit, "modified"):
                cli.main(second+[str(self.base/"changed")]+self.common)

    def test_archive_worker_logs_and_propagate_generator_failure(self):
        site = models.execute.Site("test", "image", ["/existing"], "g", "", "", "", "", 1, self.base)
        for failed in (False, True):
            d = self.base/str(failed)
            data = d/"pmp"
            data.mkdir(parents=True)
            req = data/"request.json"
            req.write_text("{}")
            mounted = []
            def generate(used, node, request, log):
                self.assertEqual(used.binds[0], "/existing")
                self.assertEqual((request, log), (req, d/"generate"))
                for bind in used.binds[1:]:
                    src, target = map(Path, bind.split(":"))
                    self.assertEqual(target, data/src.name)
                    self.assertTrue(src.is_dir() and target.is_dir())
                    mounted.append(src)
                    (src/"sample.log").write_text(src.name)
                if failed:
                    raise models.execute.StepFailed("generator failed")
            with patch.object(models.pmp, "generate", side_effect=generate) as run:
                if failed:
                    with self.assertRaisesRegex(models.execute.StepFailed, "generator failed"):
                        models._generate(site, None, req, d/"generate")
                else:
                    models._generate(site, None, req, d/"generate")
                run.assert_called_once()
            self.assertEqual(site.binds, ["/existing"])
            self.assertEqual({p.name for p in mounted}, {"timing", "workers"})
            self.assertTrue(all(not p.exists() for p in mounted))
            with tarfile.open(d/"generate.tar.gz") as archive:
                for p in mounted:
                    self.assertEqual(archive.extractfile(p.name+"/sample.log").read(), p.name.encode())

    def test_generator_rejects_ambiguous_mount_paths(self):
        site = SimpleNamespace(binds=[])
        for name in ("a,b", "a:b"):
            with self.assertRaisesRegex(ValueError, "Apptainer"):
                models._generate(site, None, self.base/name/"request.json", self.base/"generate")

    def test_envelope_requires_identifiable_cone_order(self):
        def layout(*names):
            path = self.base/"pmp.nsv"
            path.write_bytes(b"\0".join((n+"_mat_hash.json").encode() for n in names))
            return models._layout(path)
        a, b = "continuum_r_l0_d3", "continuum_r_l2_d4"
        self.assertEqual(layout(a, b), layout(a+".1", b))
        self.assertNotEqual(layout(a, b), layout(b, a))
        first, second = "isolated_r_l0_d1", "isolated_r_l0_d2"
        self.assertNotEqual(layout(first, second), layout(second, first))

    def test_original_equations_and_part_hash_are_required(self):
        part = self.base/"matrix.json"
        part.write_text("{}")
        manifest = self.base/"pmp.nsv"
        manifest.write_bytes(str(part).encode()+b"\0")
        req = dict(precision=512, threads=2, max_iter=100, gap="1e-20", feasibility="1e-28", inner_gap="1e-25")
        r = dict(primal="0", dual="0", primal_abs="0", dual_abs="0", gap="0", gap_limit="1e-20",
                 complementarity="1e-22")
        attempt = dict(accepted=True, status="Solved", gap="1e-25", feasibility="1e-29", residuals=r, iterations=15)
        info = dict(req, manifest=str(manifest), pmp_sha256=models._digest(manifest), blocks=3,
                    variables=4, rows=8, objective_offset="1")
        ok = dict(status="Solved", accepted=True, objective="-0.1", dual_objective="-0.1", residuals=r,
                  input=info, attempts=[attempt])
        with localcontext() as ctx:
            ctx.prec = 185
            self.assertEqual(models._audit(ok, req, manifest), (D("-0.1"), D("1e-22")))
            for key, val in (("primal_abs", "1e-27"), ("dual_abs", "-1"), ("gap", "1e-29"),
                             ("complementarity", "1.01e-20"), ("primal", "NaN")):
                row = deepcopy(ok)
                row["residuals"][key] = val
                with self.assertRaises(ValueError):
                    models._audit(row, req, manifest)
            retry = deepcopy(ok)
            retry["attempts"][0].update(accepted=False, residuals=r | {"complementarity": "2e-20"})
            retry["attempts"].append(attempt | {"feasibility": "1e-33", "gap": "1e-29"})
            self.assertEqual(models._audit(retry, req, manifest), (D("-0.1"), D("1e-22")))
            retry["attempts"][1]["gap"] = "1e-24"
            with self.assertRaisesRegex(ValueError, "retry"):
                models._audit(retry, req, manifest)
            part.write_text("modified")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                models._audit(ok, req, manifest)
