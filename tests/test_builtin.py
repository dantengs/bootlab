"""Built-in models and the scan (docs/en/interfaces.md, section 19), without a cluster:
python -m unittest discover -s tests (from the repository root)."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import builtin, inputs, scan  # noqa: E402

EXAMPLE = ROOT / "tests" / "fixtures" / "runs" / "builtin-demo"


def variant(edit_files: dict):
    """A copy of tests/fixtures/runs/builtin-demo with files replaced or edited: name -> new text, or (old, new) to replace."""
    d = Path(tempfile.mkdtemp())
    for f in EXAMPLE.iterdir():
        shutil.copy(f, d / f.name)
    for name, change in edit_files.items():
        p = d / name
        if isinstance(change, tuple):
            text = p.read_text()
            assert change[0] in text, (name, change[0])
            p.write_text(text.replace(*change))
        else:
            p.write_text(change)
    return d / "run.toml"


class Load(unittest.TestCase):
    def test_example(self):
        p = inputs.load(EXAMPLE / "run.toml")
        self.assertEqual(p.coords, ["x"])
        self.assertEqual(p.model_coords, [])
        self.assertEqual(p.spins, list(range(41)))
        self.assertEqual(p.gap_spins, [[2]])

    def errors_of(self, edit):
        with self.assertRaises(SystemExit) as e:
            inputs.load(variant(edit))
        return str(e.exception)

    def test_errors(self):
        cases = [
            ({"spectrum.toml": ('channel = "P+"', 'channel = "rep1+"')}, "there is no channel 'rep1+'"),
            ({"objective.toml": ('kind      = "ope_bound"', 'kind = "navigator"')}, "kind 'navigator' is not among"),
            ({"objective.toml": ('["1", "x"]', '["1"]')}, "lambda needs 2 entries"),
            ({"objective.toml": ('direction = "upper"', '')}, "ope_bound needs direction"),
            ({"objective.toml": ('["1", "x"]', '[1.0, "x"]')}, "write lambda[0] as a string"),
            ({"run.toml": ('points = [["0"], ["-1"], ["1"]]', 'points = [[0.5]]')}, "points[0]"),
            ({"run.toml": ('points = [["0"], ["-1"], ["1"]]', 'points = [["0", "1"]]')}, "needs 1 values"),
            ({"run.toml": ('names = ["x"]', 'names = ["y"]')}, "coords.names is ['y']"),
            ({"run.toml": ("num_poles       = 20\n", "")}, "missing num_poles"),
            ({"run.toml": ("max_spin        = 40\n", "max_spin = 40\nblock_preset = \"hyperion\"\n")},
             "unknown block_preset"),
        ]
        for edit, msg in cases:
            with self.subTest(msg=msg):
                self.assertIn(msg, self.errors_of(edit))

    def test_scan_needs_builtin(self):
        """[scan] with a bt-model/2 model is an error."""
        d = Path(tempfile.mkdtemp())
        for f in (ROOT / "examples" / "ising").iterdir():
            shutil.copy(f, d / f.name)
        p = d / "run.toml"
        p.write_text(p.read_text() + '\n[scan]\npoints = [["0.518", "1.41", "0.97"]]\n')
        with self.assertRaises(SystemExit) as e:
            inputs.load(p)
        self.assertIn("[scan] is for built-in models", str(e.exception))


class Request(unittest.TestCase):
    def test_legacy_dumps_preserves_exact_numbers(self):
        value = builtin.Num("-1.0000000000000000000000000001")
        self.assertEqual(builtin.dumps(value), str(value))

    def test_request(self):
        """The bound, upstream's SimpleBoundParams, each point's spectrum with resolved spins and its objective,
        numbers as bare exact JSON numbers."""
        p = inputs.load(variant({"spectrum.toml": ('delta   = "3.5"', 'delta   = "x + 4.5"')}))
        with tempfile.TemporaryDirectory() as d:
            text = builtin.write_request(p, {"p": {"x": "-1.0000000000000000000000000001"}}, Path(d), Path("/b"), 256).read_text()
        self.assertIn("-1.0000000000000000000000000001", text)
        self.assertIn('"gap": 3.4999999999999999999999999999\n', text)   # x + 4.5, exact, as a number
        req = json.loads(text)
        self.assertEqual(req["bound"], "DemoBound")
        self.assertEqual(req["numerics"], {"nmax": 6, "order": 60, "numPoles": 20, "maxSpin": 40, "precision": 768})
        self.assertEqual(req["cores"], 256)
        pt = req["points"][0]
        self.assertEqual(pt["name"], "p")
        self.assertEqual(pt["coords"], [])
        self.assertEqual(pt["spectrum"]["gaps"], [{"channel": "P+", "spins": [2], "gap": 3.5}])
        self.assertEqual(pt["spectrum"]["isolated"], [])
        self.assertEqual(pt["spectrum"]["twistGap"], 0)
        self.assertEqual(pt["objective"]["kind"], "ope_bound")
        self.assertEqual(pt["objective"]["direction"], "upper")
        self.assertEqual(len(pt["objective"]["lambda"]), 2)

    def test_feasibility(self):
        p = inputs.load(variant({"objective.toml": 'format = "bootlab-objective/1"\nkind = "feasibility"\n',
                                 "run.toml": ('names = ["x"]\n\n[scan]\npoints = [["0"], ["-1"], ["1"]]',
                                              'names = []\n\n[scan]\npoints = [[]]')}))
        self.assertEqual(p.coords, [])
        with tempfile.TemporaryDirectory() as d:
            req = json.loads(builtin.write_request(p, {"p": {}}, Path(d), Path("/b"), 8).read_text())
        self.assertEqual(req["points"][0]["objective"], {"kind": "feasibility"})


class GeneratorEnv(unittest.TestCase):
    def test_env(self):
        """The generator's own variables with {root} as the install root; the memory and no node-local paths."""
        env = builtin.generator_env({"env": {"HYP_SITE_DIR": "{root}/gen/current/site", "CUR_ROOT": "/c"}},
                                    1000, Path("/l"))
        self.assertEqual(env["HYP_SITE_DIR"], str(ROOT) + "/gen/current/site")
        self.assertEqual((env["CUR_ROOT"], env["CUR_MEM_MB"], env["CUR_LOCAL_PATHS"]), ("/c", "1000", ""))
        self.assertEqual(env["CUR_LOCAL_DIR"], str(Path("/l")))
        self.assertEqual(env["HYP_DATA_DIR"], str(Path("/l") / "hyp-data"))     # none given: under local_dir
        self.assertEqual(builtin.generator_env({"env": {"HYP_DATA_DIR": "/d"}}, 1, Path("/l"))["HYP_DATA_DIR"], "/d")
        self.assertNotIn("CUR_ROOT", builtin.generator_env({}, 1, Path("/l")).keys() - os.environ.keys())

    def test_container(self):
        """container = true: the generator runs in the site's image; left out, on the host."""
        from types import SimpleNamespace
        from unittest import mock
        site = SimpleNamespace(driver_reserve_mb=0, binds=["/b"], sif="/i.sif")
        node = SimpleNamespace(mem_mb=1000, cores=8, solo=lambda: None)
        for gen, image in (({"program": "/opt/g", "container": True}, True), ({"program": "/h/g", "env": {}}, False)):
            with mock.patch.object(builtin.execute, "start") as start:
                start.return_value.wait.return_value = 0
                builtin.generate(site, gen, node, Path("/r.json"), Path("/l"), Path("/log"))
            cmd = start.call_args[0][0]
            self.assertEqual("/i.sif" in cmd, image)
            self.assertEqual(cmd[-3:], [gen["program"], "pmp", str(Path("/r.json"))])

    def test_versions(self):
        """result.json's versions: the image's sha256; a host generator's own, none for one in the image (its
        path is not on the host)."""
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            sif, host = Path(d) / "i.sif", Path(d) / "gen"
            sif.write_bytes(b"image")
            host.write_bytes(b"generator")
            for gen in ({"program": "/opt/bootlab/gen/current/bin/generator", "container": True},
                        {"program": str(host)}):
                s = scan.Scan.__new__(scan.Scan)
                s.site, s.gen = SimpleNamespace(sif=str(sif)), gen
                v = s.versions()
                self.assertEqual(v["sif_sha256"], hashlib.sha256(b"image").hexdigest())
                if gen.get("container"):
                    self.assertEqual(v["generator_in"], "image")
                    self.assertNotIn("generator_sha256", v)
                else:
                    self.assertEqual(v["generator_sha256"], hashlib.sha256(b"generator").hexdigest())

    def test_versions_explicit_binary(self):
        """Explicit binary config hashes the underlying binary for both Scan and Skydive."""
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            sif = Path(d) / "i.sif"
            wrapper = Path(d) / "wrapper.sh"
            real_bin = Path(d) / "real-gen"
            sif.write_bytes(b"image")
            wrapper.write_bytes(b"#!/bin/sh\nexec /somewhere \"$@\"\n")
            real_bin.write_bytes(b"ELF-real-binary")
            gen = {"program": str(wrapper), "binary": str(real_bin), "pmp2sdp": "pmp2sdp", "sdpb": "sdpb"}
            s = scan.Scan.__new__(scan.Scan)
            s.site, s.gen = SimpleNamespace(sif=str(sif)), gen
            v = s.versions()
            self.assertEqual(v["generator"], str(wrapper))
            self.assertEqual(v["generator_sha256"], hashlib.sha256(wrapper.read_bytes()).hexdigest())
            self.assertEqual(v["generator_binary"], str(real_bin))
            self.assertEqual(v["generator_binary_sha256"], hashlib.sha256(b"ELF-real-binary").hexdigest())
            self.assertNotIn("generator_is_script", v)

            r = builtin.Skydive.__new__(builtin.Skydive)
            r.site = SimpleNamespace(sif=str(sif), generator=str(wrapper), generator_wide="/w",
                                     generator_distribution={})
            r.sif_sha256 = v["sif_sha256"]
            r.wide = False
            r.pmp2sdp = "pmp2sdp_3.1.0"
            r.dynamical_sdp = "dynamical_sdp_3.0sky"
            r.gen = gen
            sv = r.versions()
            self.assertEqual(sv["generator_binary"], str(real_bin))
            self.assertEqual(sv["generator_binary_sha256"], v["generator_binary_sha256"])
            self.assertEqual((sv["pmp2sdp"], sv["dynamical_sdp"]), ("pmp2sdp_3.1.0", "dynamical_sdp_3.0sky"))

    def test_versions_wrapper_script(self):
        """#! wrapper scripts set generator_is_script and resolve simple exec targets without running them."""
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sif = root / "i.sif"
            sif.write_bytes(b"image")
            real_dir = root / "gen" / "bin"
            real_dir.mkdir(parents=True)
            real_bin = real_dir / "stress-tensors-3d-exec"
            real_bin.write_bytes(b"binary-payload-v1")
            sentinel = root / "executed.marker"

            # 1. work=$(cd "$(dirname "$0")" && pwd) + CUR_ROOT + exec "$CUR_ROOT/..."
            scripts_dir = root / "scripts"
            scripts_dir.mkdir()
            wrapper_var = scripts_dir / "gen-var.sh"
            wrapper_var.write_text(
                f"#!/bin/sh\n"
                f"touch {sentinel.as_posix()}\n"
                f'work=$(cd "$(dirname "$0")" && pwd)\n'
                f'CUR_ROOT="$work/../gen"\n'
                f'exec "$CUR_ROOT/bin/stress-tensors-3d-exec" "$@"\n',
                encoding="utf-8",
            )
            wrapper_var.chmod(0o755)
            v = builtin.generator_versions({"program": str(wrapper_var)})
            self.assertTrue(v["generator_is_script"])
            self.assertEqual(v["generator_sha256"], hashlib.sha256(wrapper_var.read_bytes()).hexdigest())
            self.assertEqual(Path(v["generator_binary"]).resolve(), real_bin.resolve())
            self.assertEqual(v["generator_binary_sha256"], hashlib.sha256(b"binary-payload-v1").hexdigest())
            self.assertFalse(sentinel.exists())

            # 2. Literal exec path
            wrapper_lit = root / "gen-lit.sh"
            wrapper_lit.write_text(f"#!/bin/sh\nexec {real_bin.as_posix()} \"$@\"\n", encoding="utf-8")
            s = scan.Scan.__new__(scan.Scan)
            s.site, s.gen = SimpleNamespace(sif=str(sif)), {"program": str(wrapper_lit)}
            sv = s.versions()
            self.assertTrue(sv["generator_is_script"])
            self.assertEqual(Path(sv["generator_binary"]).resolve(), real_bin.resolve())
            self.assertEqual(sv["generator_binary_sha256"], hashlib.sha256(b"binary-payload-v1").hexdigest())

            # 3. Unresolvable / dynamic exec still records generator_is_script cleanly
            wrapper_dyn = root / "gen-dyn.sh"
            wrapper_dyn.write_text("#!/bin/sh\nexec \"$UNKNOWN_DIR/bin/gen\" \"$@\"\n", encoding="utf-8")
            dv = builtin.generator_versions({"program": str(wrapper_dyn)})
            self.assertTrue(dv["generator_is_script"])
            self.assertEqual(dv["generator_sha256"], hashlib.sha256(wrapper_dyn.read_bytes()).hexdigest())
            self.assertNotIn("generator_binary", dv)
            self.assertNotIn("generator_binary_sha256", dv)


class SolverArgs(unittest.TestCase):
    def test_merge(self):
        argv = ["--precision", "768", "--maxRuntime", "9223372036", "--dualityGapThreshold", "1.0e-30",
                "--writeSolution", "x,y", "--detectPrimalFeasibleJump", "--maxIterations", "500"]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "sdpb.args.json"
            f.write_text(json.dumps(argv))
            overrides = {"dualityGapThreshold": "1e-20", "detectPrimalFeasibleJump": False, "findDualFeasible": True}
            out = scan.solver_args(f, overrides, 3600)
            self.assertEqual(scan.solver_args(f, {**overrides, "precision": 785}, 3600, 785),
                             ["--precision", "785", *out[2:]])
        self.assertEqual(out, ["--precision", "768", "--maxRuntime", "3600", "--dualityGapThreshold", "1e-20",
                               "--writeSolution", "x,y", "--maxIterations", "500", "--findDualFeasible"])

    def test_options(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "sdpb.args.json"
            f.write_text(json.dumps(["--precision", "768", "--detectPrimalFeasibleJump", "--writeSolution", "z"]))
            self.assertEqual(builtin.solver_options(f),
                             {"precision": "768", "detectPrimalFeasibleJump": True, "writeSolution": "z"})


SKYDIVE = EXAMPLE / "skydive.toml"
# what the generator writes for a built-in bound: the bound's options
BOUND_ARGS = ["--precision", "768", "--checkpointInterval", "3600", "--maxRuntime", "72000", "--dualityGapThreshold",
              "1.0e-30", "--primalErrorThreshold", "1.0e-30", "--dualErrorThreshold", "1.0e-30",
              "--initialMatrixScalePrimal", "1.0e20", "--initialMatrixScaleDual", "1.0e20",
              "--feasibleCenteringParameter", "0.1", "--infeasibleCenteringParameter", "0.3", "--stepLengthReduction",
              "0.7", "--maxComplementarity", "1.0e100", "--maxIterations", "1000", "--verbosity", "1",
              "--writeSolution", "z"]


def skydive_variant(edit: str, new: str = ""):
    """tests/fixtures/runs/builtin-demo with skydive.toml as its run.toml, one text replaced (edit -> new) or appended (edit "")."""
    text = SKYDIVE.read_text()
    return variant({"run.toml": text.replace(edit, new) if edit else text + new})


class SkydiveLoad(unittest.TestCase):
    def test_example(self):
        p = inputs.load(SKYDIVE)
        self.assertTrue(p.builtin)
        self.assertEqual((p.coords, p.solver_precision()), (["x"], 768))

    def test_infinitesimal_stays_at_the_old_floor(self):
        p = inputs.load(skydive_variant('[skydive]', '[skydive]\ninfinitesimal = "1e-25"'))
        self.assertFalse(p.wide_scalar)
        with self.assertRaisesRegex(SystemExit, "infinitesimal 1e-40 is below 1e-25"):
            inputs.load(skydive_variant('[skydive]', '[skydive]\ninfinitesimal = "1e-40"'))

    def test_errors(self):
        cases = [
            (skydive_variant("", '\n[scan]\npoints = [["0"]]\n'), "either [scan]"),
            (skydive_variant('[skydive]', '[skydive]\nfind_boundary_direction = ["1"]'), "no boundary at N = 0"),
            (skydive_variant('[skydive]', '[skydive]\nstop_on_negative = true'), "stop_on_negative"),
            (skydive_variant('[solver]', '[solver]\ndualityGapThreshold = "0.1"'), "not above [solver]"),
        ]
        for path, msg in cases:
            with self.subTest(msg=msg):
                with self.assertRaises(SystemExit) as e:
                    inputs.load(path)
                self.assertIn(msg, str(e.exception))

    def test_mixed_precision_request(self):
        """At and above full precision the bound keeps its block_precision. A lower call can lower it."""
        p = inputs.load(skydive_variant('[solver]', '[solver]\nprecision = 785'))
        with tempfile.TemporaryDirectory() as d:
            for block_bits in (768, 1024):
                p.numerics["block_precision"] = block_bits
                for bits, want in ((512, 512), (785, block_bits), (896, block_bits), (None, block_bits)):
                    args = builtin.write_request(p, {"c": {"x": "0.5"}}, Path(d), Path("/b"), 8, bits)
                    self.assertEqual(json.loads(args.read_text())["numerics"]["precision"], want)

    def test_feasibility_has_no_objective(self):
        path = skydive_variant("")
        (path.parent / "objective.toml").write_text('format = "bootlab-objective/1"\nkind = "feasibility"\n')
        (path.parent / "run.toml").write_text(path.read_text().replace('names = ["x"]', "names = []")
                                              .replace('["0.5"]', "[]").replace('["-2"]', "[]").replace('["2"]', "[]"))
        with self.assertRaises(SystemExit) as e:
            inputs.load(path)
        self.assertIn("has none (use ope_bound)", str(e.exception))


class SkydiveStep(unittest.TestCase):
    """A built-in model's step with its programs replaced: the card's generator, the generator's pmp2sdp, the
    site's dynamical_sdp (or the generator's), and the bound's own solver options under [solver]."""

    def setUp(self):
        from types import SimpleNamespace
        self.tmp = Path(tempfile.mkdtemp())
        self.gen = {"program": str(self.tmp / "gen"), "pmp2sdp": "pmp2sdp_3.1.0", "sdpb": "sdpb_3.1.0"}
        (self.tmp / "gen").write_bytes(b"generator")
        self.site = SimpleNamespace(scratch=str(self.tmp / "scratch"), generator="/opt/bootlab/bin/generator",
                                    sif="s", pmp2sdp="pmp2sdp_3.0sky", dynamical_sdp="dynamical_sdp_3.0sky",
                                    driver_reserve_mb=0, bench_dir=str(self.tmp / "bench"),
                                    generators={"current": self.gen})
        self.dir = self.tmp / "run"
        self.dir.mkdir()

    def step(self, args=BOUND_ARGS, solver=None):
        from unittest import mock
        from bootlab import execute, skydive
        p = inputs.load(SKYDIVE)
        if solver:
            p.run["solver"] = solver
        bits = p.solver_precision()
        r = builtin.Skydive(p, self.site, execute.Node("h-1", "h", 8, 100000), self.dir)
        seen = {}

        def generate(site, gen, node, request, local_dir, log, stall_s=None):
            seen["generator"] = gen["program"]
            seen["generated"] = seen.get("generated", 0) + 1
            seen["points"] = json.loads(request.read_text(), parse_float=str)["points"]
            for pt in seen["points"]:
                d = request.parent / pt["name"]
                d.mkdir()
                (d / "part.json").write_text("{}")
                (d / "pmp.nsv").write_text(f"{d / 'part.json'}\0")
                (d / "sdpb.args.json").write_text(json.dumps(args))
            log.parent.mkdir(parents=True, exist_ok=True)

        def build_sdps(site, node, lists, sdp_root, precision, log_dir, instances, procs, program=None):
            seen.setdefault("pmp2sdp", set()).add((program, precision))
            return ({n: sdp_root / n for n in lists},
                    [{"names": list(lists), "held_mb": 1000, "cgroup_peak_mb": 1000, "node_mb": 1000}])

        class Stop(Exception):
            pass

        def run_dynamical_sdp(site, node, procs, center, neighbors, out, ck, solver_, dynamical, state, log,
                              program=None):
            seen.update(solver=solver_, dynamical=dynamical, program=program, neighbors=len(neighbors))
            raise Stop

        with mock.patch.object(builtin, "generate", generate), \
                mock.patch.object(skydive.execute, "build_sdps", build_sdps), \
                mock.patch.object(skydive.execute, "run_dynamical_sdp", run_dynamical_sdp), \
                mock.patch.object(skydive.execute, "sdp_size", lambda sdp: (116, 61)), \
                mock.patch.object(skydive.execute, "job_seconds_left", lambda: 10 ** 6):
            seen["threshold"] = r.threshold_setting(0, {"x": "0.5"}, bits)    # step 1 made ahead
            with self.assertRaises(Stop):
                r.step(1, {"x": "0.5"}, {"gap_threshold": "1e-30", "precision": bits, "total_iterations": 0,
                                         "gap_upper_limit": "0.1", "box_min": ["-2"], "box_max": ["2"]}, 128)
            self.assertEqual(seen["generated"], 1)          # the PMPs made ahead are the step's
        return r, seen

    def test_programs_and_options(self):
        r, seen = self.step(solver={"precision": 785, "maxIterations": 500})
        self.assertEqual(seen["generator"], self.gen["program"])
        self.assertEqual(seen["threshold"], "1.0e-30")      # the bound's
        self.assertEqual([pt["name"] for pt in seen["points"]], ["c", "plus_0"])
        self.assertEqual(seen["points"][1]["objective"]["lambda"][1], "0.50000000000000000001")
        self.assertEqual(seen["pmp2sdp"], {("pmp2sdp_3.1.0", 785)})
        self.assertEqual((seen["program"], seen["neighbors"]), ("dynamical_sdp_3.0sky", 1))
        s = seen["solver"]
        self.assertEqual((str(s["precision"]), s["feasibleCenteringParameter"], s["writeSolution"],
                          s["initialMatrixScaleDual"], s["maxIterations"], s["dualityGapThreshold"]),
                         ("785", "0.1", "z", "1.0e20", 500, "1e-30"))
        self.assertEqual(s["maxRuntime"], 10 ** 6 - 900)
        self.assertNotIn("procGranularity", s)          # bt's Skydive defaults are not used
        self.assertEqual(seen["dynamical"]["externalParamInfinitestimal"], "1e-20")
        self.assertEqual((self.dir / "steps" / "1" / "sdpb.args.json").read_text(), json.dumps(BOUND_ARGS))

    def test_generated_gap_threshold_checked_before_conversion(self):
        from bootlab import execute
        args = list(BOUND_ARGS)
        args[args.index("--dualityGapThreshold") + 1] = "0.2"
        with self.assertRaisesRegex(execute.StepFailed, "gap_upper_limit"):
            self.step(args=args)

    def test_parts_kept_between_steps(self):
        """At the same precision the scheduler reuses parts that are independent of x. At another precision the
        same point needs fresh parts and block tables."""
        from unittest import mock
        from bootlab import execute
        r = builtin.Skydive(inputs.load(SKYDIVE), self.site, execute.Node("h-1", "h", 8, 100000), self.dir)
        written = []
        blocks = []

        def generate(site, gen, node, request, local_dir, log, stall_s=None):
            req = json.loads(request.read_text(), parse_float=str)
            blocks.append(req["blocks"])
            parts = Path(req["out"]) / "json"
            parts.mkdir(parents=True, exist_ok=True)
            for pt in req["points"]:
                names = [f"constraint_{i}.json" for i in range(3)] + [f"objective_{pt['objective']['lambda'][1]}.json"]
                for name in names:
                    if not (parts / name).exists():
                        (parts / name).write_text("{}")
                        written.append(name)
                d = Path(req["out"]) / pt["name"]
                d.mkdir(exist_ok=True)
                (d / "pmp.nsv").write_text("".join(f"{parts / n}\0" for n in names))
                args = ["--precision", str(req["numerics"]["precision"]), *BOUND_ARGS[2:]]
                (d / "sdpb.args.json").write_text(json.dumps(args))
            log.parent.mkdir(parents=True, exist_ok=True)

        with mock.patch.object(builtin, "generate", generate):
            r.make_pmps(1, {"x": "0.5"}, 768)
            self.assertEqual(len(written), 5)               # 3 constraints, 2 objectives (c, plus_0)
            written.clear()
            _, _, lists = r.make_pmps(2, {"x": "0.49"}, 768)
            self.assertEqual(sorted(written), ["objective_0.49.json", "objective_0.49000000000000000001.json"])
            written.clear()
            _, _, low = r.make_pmps(3, {"x": "0.49"}, 512)
        self.assertEqual(len(written), 5)
        self.assertEqual([Path(d).name for d in blocks], ["p768", "p768", "p512"])
        self.assertEqual(lists["c"], r.pmp_dir / "p768" / "c" / "pmp.nsv")
        self.assertIn(str(r.pmp_dir / "p768" / "json" / "constraint_0.json"), lists["c"].read_text())
        self.assertIn(str(r.pmp_dir / "p512" / "json" / "constraint_0.json"), low["c"].read_text())

    def test_generator_names_its_solver(self):
        self.gen["dynamical_sdp"] = "dynamical_sdp_3.1"
        self.assertEqual(self.step()[1]["program"], "dynamical_sdp_3.1")

    def test_precision_not_the_bounds(self):
        from bootlab import execute
        args = list(BOUND_ARGS)
        args[1] = "1024"
        with self.assertRaises(execute.StepFailed) as e:
            self.step(args)
        # made ahead by threshold_setting, raised at the step (the loop records it as a failed step)
        self.assertIn("solver precision 1024 is not 768", str(e.exception))

    def test_loop_ends_at_the_optimum(self):
        """Two steps with made-up dives: the gap threshold is the bound's (1.0e-30 as written: 1e-3 |N| is above
        it), the limit stays 0.1 (|N| about 4.4), and optimal with both objectives negative is the bound's
        optimum, not "allowed"."""
        from unittest import mock
        from bootlab import execute, skydive
        p = inputs.load(SKYDIVE)
        for name in ("model.json", "spectrum.toml", "objective.toml"):
            shutil.copy(EXAMPLE / name, self.dir / name)
        r = builtin.Skydive(p, self.site, execute.Node("h-1", "h", 8, 100000), self.dir)
        dives = [execute.Dive("stepped", "met criteria to update sdp input files", primal="-4.42", dual="-4.49",
                              gap="0.008", navigator="-4.435", ext_step=["-0.004"], gradient=["1.27"],
                              hessian=[["300"]], iterations=198, alpha_p="0.5", alpha_d="0.5", beta="0.3",
                              climbed=False, find_minimum=True),
                 execute.Dive("optimal", "found primal-dual optimal solution", primal="-4.4841", dual="-4.4841",
                              gap="1e-31", iterations=260)]
        seen = []

        def make_pmps(n, x, bits):
            r.bound_solver = builtin.solver_options_from(BOUND_ARGS)
            return None

        def step(n, x, st, procs):
            seen.append(dict(st))
            sdir = r.scratch / f"step_{n}"
            (sdir / "out").mkdir(parents=True)
            (sdir / "out" / "out.txt").write_text("out")
            nsv = sdir / "pmp" / "c" / "pmp.nsv"
            nsv.parent.mkdir(parents=True)
            (nsv.parent / "part.json").write_text("{}")
            nsv.write_text(f"{nsv.parent / 'part.json'}\0")
            (self.dir / "steps" / str(n)).mkdir(parents=True, exist_ok=True)
            return dives[n - 1], 128, {}, sdir, nsv

        s = skydive.start_state(p)
        with mock.patch.object(r, "make_pmps", make_pmps), mock.patch.object(r, "step", step):
            r.loop(s["x"], s["n"], s["bfgs"], s["boundary_on"], s["procs"])
        result = json.loads((self.dir / "result.json").read_text())
        self.assertEqual((result["status"], result["reason"], result["x"]), ("converged", "optimum", ["0.496"]))
        self.assertEqual([st["gap_threshold"] for st in seen], ["1.0e-30", "1.0e-30"])
        self.assertEqual([st["gap_upper_limit"] for st in seen], ["0.1", "0.1"])
        self.assertEqual(result["versions"]["pmp2sdp"], "pmp2sdp_3.1.0")
        self.assertEqual(result["versions"]["generator_sha256"], hashlib.sha256(b"generator").hexdigest())


if __name__ == "__main__":
    unittest.main()
