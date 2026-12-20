"""Tests that need no cluster: python -m unittest discover -s tests (from the repository root)."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"   # tools/make_test_fixture.py
sys.path.insert(0, str(ROOT / "src"))

from bootlab import bench, execute, inputs, pmp, skydive  # noqa: E402
from bootlab.numbers import Expr, Num, decimal_text, dumps, frac  # noqa: E402

EXAMPLE = ROOT / "examples" / "ising" / "run.toml"
POINT = {"deltaSig": "0.519", "deltaEps": "1.4", "theta": "0.956"}


class Numbers(unittest.TestCase):
    def test_decimal(self):
        self.assertEqual(decimal_text(Fraction(1, 2)), "0.5")
        self.assertEqual(decimal_text(frac("0.518149") + frac("1e-40")), "0.5181490000000000000000000000000000000001")
        self.assertEqual(decimal_text(Fraction(-3, 40)), "-0.075")
        self.assertEqual(decimal_text(Fraction(7)), "7")
        with self.assertRaises(ValueError):
            decimal_text(Fraction(1, 3))

    def test_expr(self):
        e = Expr("deltaEps + 2*(1/5) - -deltaSig/2")
        self.assertEqual(e.names, ["deltaEps", "deltaSig"])
        self.assertEqual(e.value({"deltaEps": frac("1.4"), "deltaSig": frac("0.5")}), frac("2.05"))
        for text, expected in (("1 + x", 1), ("1 - x", 1), ("1 * x", 0)):
            self.assertEqual(Expr(text).value({"x": frac("0")}), expected)
        with self.assertRaises(ZeroDivisionError):
            Expr("1 / x").value({"x": frac("0")})
        with self.assertRaises(ValueError):
            Expr("sqrt(2)")

    def test_dumps_keeps_digits(self):
        digits = "0.51814900000000000000000000000000000000000000000000001"
        text = dumps({"x": Num(digits), "s": "1.0"})
        self.assertIn(f'"x": {digits}', text)
        self.assertIn('"s": "1.0"', text)


class Inputs(unittest.TestCase):
    def test_load_example(self):
        p = inputs.load(EXAMPLE)
        self.assertEqual(p.model_coords, ["deltaSig", "deltaEps", "theta"])
        self.assertEqual(p.coords, p.model_coords)
        self.assertEqual(p.spins, list(range(21)) + [49, 52])
        self.assertEqual(p.solver_precision(), 785)

    def test_full_solver_precision(self):
        path = self._with_spectrum((EXAMPLE.parent / "spectrum.toml").read_text())
        text = path.read_text()
        legacy = text.replace("[solver]\n", '[solver]\nprecision = "896"\n')
        canonical = text.replace("[numerics]\n", "[numerics]\nsolver_precision = 896\n")
        both = legacy.replace("[numerics]\n", "[numerics]\nsolver_precision = 896\n")
        for card in (legacy, canonical, both):
            path.write_text(card)
            self.assertEqual(inputs.load(path).solver_precision(), 896)

        path.write_text(both.replace('precision = "896"', 'precision = 785'))
        with self.assertRaisesRegex(SystemExit, r"\[numerics\] solver_precision.*\[solver\] precision.*disagree"):
            inputs.load(path)
        path.write_text(legacy.replace("[dynamical]\n", "[dynamical]\nprecision = 896\n"))
        with self.assertRaisesRegex(SystemExit, r"\[dynamical\] precision belongs in \[solver\]"):
            inputs.load(path)

    def test_spectrum_at_point(self):
        p = inputs.load(EXAMPLE)
        s = inputs.resolve_spectrum(p, POINT)
        self.assertEqual(s["twistGap"], "0")
        self.assertEqual(s["gaps"], [{"channel": "rep1+", "spins": [0], "gap": "3"},
                                     {"channel": "rep2+", "spins": [0], "gap": "3"}])

    def _with_spectrum(self, text, coords=None):
        d = Path(tempfile.mkdtemp())
        for f in ("model.json", "objective.toml"):
            (d / f).write_bytes((EXAMPLE.parent / f).read_bytes())
        (d / "spectrum.toml").write_text(text)
        run = EXAMPLE.read_text()
        if coords:      # the extra coordinate deltaEpsP: its start, box and Hessian guess
            run = run.replace('names = ["deltaSig", "deltaEps", "theta"]', f"names = {json.dumps(coords)}")
            for key, extra in (("start", "3.8"), ("box_min", "3.5"), ("box_max", "4.2"), ("hessian_guess", "100")):
                run = re.sub(rf'^({key}\s*=\s*\[.*)\]', rf'\1, "{extra}"]', run, count=1, flags=re.M)
        (d / "run.toml").write_text(run)
        return d / "run.toml"

    def test_point_parameters(self):
        spec = ('format = "bootlab-spectrum/1"\n[[gap]]\nchannel = "rep1+"\nspins = [0]\ndelta = "deltaEpsP"\n'
                '[[gap]]\nchannel = "rep2+"\nspins = [0]\ndelta = "deltaSig + 2"\n')
        p = inputs.load(self._with_spectrum(spec, ["deltaSig", "deltaEps", "theta", "deltaEpsP"]))
        self.assertEqual(p.coords[-1], "deltaEpsP")
        s = inputs.resolve_spectrum(p, {**POINT, "deltaEpsP": "3.8"})
        self.assertEqual(s["gaps"][0]["gap"], "3.8")
        self.assertEqual(s["gaps"][1]["gap"], "2.519")

    def test_errors(self):
        bad = ('format = "bootlab-spectrum/1"\n[[gap]]\nchannel = "rep2-"\nspins = [0]\ndelta = "3"\n'
               '[[gap]]\nchannel = "nope"\nspins = [0]\ndelta = "3"\n')
        with self.assertRaises(SystemExit) as e:
            inputs.load(self._with_spectrum(bad))
        self.assertIn("rep2- has odd spins", str(e.exception))
        self.assertIn("no channel 'nope'", str(e.exception))
        twice = ('format = "bootlab-spectrum/1"\n[[gap]]\nchannel = "rep1+"\nspins = "all"\nabove_unitarity = "0.1"\n'
                 '[[gap]]\nchannel = "rep1+"\nspins = [0]\ndelta = "3"\n')
        with self.assertRaises(SystemExit) as e:
            inputs.load(self._with_spectrum(twice))
        self.assertIn("set twice", str(e.exception))
        third = 'format = "bootlab-spectrum/1"\n[[gap]]\nchannel = "rep1+"\nspins = [0]\ndelta = "1/3"\n'
        p = inputs.load(self._with_spectrum(third))
        with self.assertRaises(ValueError):
            inputs.resolve_spectrum(p, POINT)

    def test_gap_limit_above_threshold(self):
        """simpleboot's limit 1e-12 with bt's dualityGapThreshold 1e-6 would end the first call as optimal."""
        path = self._with_spectrum((EXAMPLE.parent / "spectrum.toml").read_text())
        run = path.read_text().replace('gap_upper_limit            = "0.1"', 'gap_upper_limit            = "1e-12"')
        path.write_text(run)
        with self.assertRaises(SystemExit) as e:
            inputs.load(path)
        self.assertIn("dualityGapThreshold", str(e.exception))
        path.write_text(run.replace("[solver]\n", '[solver]\ndualityGapThreshold = "1e-20"\n'))
        self.assertEqual(inputs.load(path).run["solver"]["dualityGapThreshold"], "1e-20")

    def test_run_dir_keeps_its_inputs(self):
        """The run directory's run.toml names the run's own copies, whatever paths the original used."""
        from types import SimpleNamespace
        from bootlab import cli
        names = {"model": "model.json", "spectrum": "spectrum.toml", "objective": "objective.toml"}
        with tempfile.TemporaryDirectory() as tmp:
            p = inputs.load(ROOT / "examples" / "ising-l19" / "run.toml")
            d = cli._new_run_dir(p, SimpleNamespace(runs=tmp))
            q = inputs.load(d / "run.toml")
            self.assertEqual(q.run, {**p.run, "inputs": names})
            self.assertEqual((q.numerics["lambda"], q.solver_precision()), (19, 785))
            self.assertEqual((q.model, q.spectrum, q.objective), (p.model, p.spectrum, p.objective))
            self.assertEqual(q.run_toml.read_bytes(), p.run_toml.read_bytes().replace(b'"../ising/', b'"'))
            args = (d / "model.json", {"c": POINT}, d, d / "blocks", 1)
            self.assertEqual(pmp.write_request(p, *args).read_bytes(), pmp.write_request(q, *args).read_bytes())

    def test_run_dir_copies_already_local_toml_verbatim(self):
        from types import SimpleNamespace
        from bootlab import cli
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "run.toml"
            for name in ("model.json", "spectrum.toml", "objective.toml"):
                (source.parent / name).write_bytes((EXAMPLE.parent / name).read_bytes())
            text = EXAMPLE.read_text().replace("[inputs]", "  ['inputs']  # local files")
            source.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
            d = cli._new_run_dir(inputs.load(source), SimpleNamespace(runs=source.parent))
            self.assertEqual((d / "run.toml").read_bytes(), source.read_bytes())

    def test_run_dir_with_quoted_dotted_or_inline_inputs(self):
        from types import SimpleNamespace
        from bootlab import cli
        head, rest = EXAMPLE.read_text().split("[inputs]\n")
        _, rest = rest.split("[numerics]\n", 1)
        names = {"model": "model.json", "spectrum": "spectrum.toml", "objective": "objective.toml"}
        model, objective = "data # inputs/ising.json", "data # inputs/target.toml"
        notes = (f'[notes]\nmodel = "{model}"  # résumé\n'
                 f'description = """\n[inputs]\nobjective = \'{objective}\'\n"""\n'
                 'measurement = 1.234567890123456789\n'
                 'samples = [{ "sample.id" = "🌙", date = 2026-11-18 }]\n'
                 '["notes.other"]\n"model.path" = "unchanged"\n\n')
        with tempfile.TemporaryDirectory() as tmp:
            for form in ("table", "dotted", "inline"):
                with self.subTest(form=form):
                    parent = Path(tmp) / form
                    source = parent / "source"
                    (source / "data # inputs").mkdir(parents=True)
                    spectrum = source / "custom spectrum.toml"
                    for key, path in (("model", source / model), ("spectrum", spectrum),
                                      ("objective", source / objective)):
                        path.write_bytes((EXAMPLE.parent / names[key]).read_bytes())
                    spec = json.dumps(str(spectrum), ensure_ascii=False)
                    if form == "table":
                        text = head + notes + ('   [ "inputs" ] # sources\n'
                                               f"    model = '{model}' # model comment\n"
                                               f'    "spectrum" = {spec}\n'
                                               f'    objective = """\n{objective}"""\n'
                                               '    label = "kept"\n\n')
                    elif form == "dotted":
                        text = head + (f"inputs.model = '{model}' # model comment\n"
                                       f'inputs."spectrum" = {spec}\n'
                                       f"inputs.objective = '{objective}'\ninputs.label = 'kept'\n\n") + notes
                    else:
                        text = head + (f"inputs = {{ model = '{model}', spectrum = {spec}, "
                                       f"objective = '{objective}', label = 'kept' }} # model comment\n\n") + notes
                    path = source / "run.toml"
                    path.write_bytes((text + "[numerics]\n" + rest).replace("\n", "\r\n").encode("utf-8"))
                    original = path.read_bytes()
                    p = inputs.load(path)
                    d = cli._new_run_dir(p, SimpleNamespace(runs=parent / "runs"))
                    self.assertEqual(path.read_bytes(), original)
                    source.rename(parent / "moved")
                    q = inputs.load(d / "run.toml")
                    self.assertEqual(q.run, {**p.run, "inputs": {**p.run["inputs"], **names}})
                    self.assertEqual((q.model, q.spectrum, q.objective), (p.model, p.spectrum, p.objective))

    def test_request(self):
        p = inputs.load(EXAMPLE)
        out = Path(tempfile.mkdtemp())
        r = skydive.Run.__new__(skydive.Run)
        r.p, r.opts = p, p.run["skydive"]
        pts = r.points(POINT)
        self.assertEqual(list(pts), ["c", "plus_0", "plus_1", "plus_2"])
        self.assertEqual(pts["plus_1"]["deltaEps"], "1.40000000000000000001")
        path = pmp.write_request(p, out / "model.json", pts, out, out / "blocks", 128)
        text = path.read_text()
        self.assertIn("1.40000000000000000001", text)       # a bare JSON number with all its digits
        req = json.loads(text)
        self.assertEqual(req["model"], {"name": "data", "file": str(out / "model.json"), "lambda": 11,
                                        "blockPreset": "simpleboot"})
        self.assertEqual(req["objective"], "navigator")
        self.assertEqual(len(req["points"]), 4)


class Bench(unittest.TestCase):
    def test_grid(self):
        self.assertTrue(all(bench.grid_ok(p) for p in (64, 96, 120, 126, 128, 256)))
        self.assertFalse(any(bench.grid_ok(p) for p in (127, 254, 122)))

    def test_choices(self):
        b = bench.load_bench(FIXTURES / "sites" / "lab" / "bench", "amd1")
        self.assertEqual(bench.solver_procs(b, 128, 854, 88)[0], 128)     # ising nmax=18
        self.assertEqual(bench.solver_procs(b, 128, 274, 46)[0], 128)     # ising nmax=10
        self.assertEqual(bench.solver_procs(b, 128, 608, 151)[0], 96)     # the L=11 model: 128 not measured there
        self.assertEqual(bench.solver_procs({"solver": []}, 256, 854, 88)[0], 256)

    def test_same_sdpb_version_first(self):
        """The nearest problem among the program's SDPB version; all rows when that version has none."""
        def row(problem, n, blocks, program, procs, s):
            return {"problem": problem, "N": n, "blocks": blocks, "program": program, "nodes": 1,
                    "procs_per_node": procs, "s_per_iter": s, "source": "test"}
        b = {"solver": [row("big", 2261, 223, "dynamical_sdp RV1B 3.0sky", 256, 20.5),
                        row("big", 2261, 223, "dynamical_sdp RV1B 3.0sky", 128, 30.0),
                        row("small", 116, 61, "sdpb 3.1.0", 128, 0.29), row("small", 116, 61, "sdpb 3.1.0", 256, 0.35)]}
        self.assertEqual(bench.solver_procs(b, 256, 274, 46)[0], 128)                               # nearest of all
        self.assertEqual(bench.solver_procs(b, 256, 274, 46, "dynamical_sdp_RV1B_3.0sky")[0], 256)
        self.assertEqual(bench.solver_procs(b, 256, 274, 46, "sdpb_3.1.0")[0], 128)
        self.assertEqual(bench.solver_procs(b, 256, 274, 46, "sdpb_3.0sky")[0], 256)                # same version
        self.assertEqual(bench.solver_procs(b, 256, 274, 46, "sdpb_9.9")[0], 128)                   # none: all rows

    # Node memory as Node.here() reads it, less site.toml's driver_reserve_mb.
    MEM = {"amd1": 253099 - 4096, "amd2": 376000 - 4096}

    def test_pmp2sdp_procs(self):
        self.assertEqual(bench.pmp2sdp_procs(256, 8), 31)
        self.assertEqual(bench.pmp2sdp_procs(128, 8), 16)
        self.assertEqual(bench.pmp2sdp_procs(128, 4), 31)

    def test_pmp2sdp_at_once(self):
        """k from one instance's measured peak (MB): the L=23 model's 8 points stay 8 at once on both node types
        (25.2 GiB at 16 processes; 28.6 at 32); the L=27 model takes fewer (52.3 GiB at 16;
        on amd2 31 processes not measured, 55.6 at 64 stands in); 0 when not one fits."""
        self.assertEqual(bench.pmp2sdp_at_once(self.MEM["amd1"], 25.2 * 1024), 8)
        self.assertGreaterEqual(bench.pmp2sdp_at_once(self.MEM["amd2"], 28.6 * 1024), 8)
        self.assertEqual(bench.pmp2sdp_at_once(self.MEM["amd1"], 52.3 * 1024), 4)
        self.assertEqual(bench.pmp2sdp_at_once(self.MEM["amd2"], 55.6 * 1024), 5)
        self.assertEqual(bench.pmp2sdp_at_once(40000, 52.3 * 1024), 0)


class SdpWaves(unittest.TestCase):
    """execute.build_sdps with made-up steps: waves of at most `instances`, each step's memory read from a
    made-up cgroup (memory.current, memory.stat, memory.peak, memory.max), and the watchdog."""

    MB = 2 ** 20

    def test_scope_lookup_retries_startup_then_reuses_path(self):
        from types import SimpleNamespace
        from unittest import mock
        site = SimpleNamespace(pmp2sdp="converter", memory_guard="systemd", driver_reserve_mb=0)
        node = execute.Node("h", "local", 1, 1000, launcher="local", cpus=[0])
        proc = mock.Mock()
        proc.poll.side_effect = [None, None] * 3 + [0]
        proc.wait.side_effect = [subprocess.TimeoutExpired("converter", 0.2)] * 2 + [0, 0]
        with mock.patch.object(execute, "launch", return_value=proc), \
                mock.patch.object(execute, "node_used_mb", return_value=200), \
                mock.patch.object(execute, "scope_cgroup", side_effect=[None, Path("scope")]) as lookup, \
                mock.patch.object(execute, "scope_memory", side_effect=[(20, 25, 1000), (40, 45, 1000)]):
            _, (wave,) = execute.build_sdps(site, node, {"c": "c.nsv"}, ROOT, 512, ROOT, 1, 1)
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual(wave["held_mb"], 40)
        self.assertEqual(proc.wait.call_args_list, [mock.call(timeout=execute.SAMPLE_SECONDS)] * 3 + [mock.call()])

    def run_waves(self, count, instances, current_mb, file_mb=300, shmem_mb=100):
        from types import SimpleNamespace
        from unittest import mock
        tmp = Path(tempfile.mkdtemp())
        job = tmp / "job_42"
        job.mkdir()
        (job / "step_batch").mkdir()
        site = SimpleNamespace(pmp2sdp="pmp2sdp", rank_env="r", sif="s", binds=[], driver_reserve_mb=0)
        node = execute.Node("h-1", "h", 128, 10000)
        started, cancelled = [], []

        class Step:
            def __init__(self, polls):
                self.polls = polls

            def poll(self):
                self.polls -= 1
                return None if self.polls > 0 else 0

            def wait(self, timeout=None):
                if timeout is not None and self.polls > 0:
                    raise subprocess.TimeoutExpired("srun", timeout)
                return 0

        def start(cmd, log, env=None):
            d = job / f"step_{len(started)}" / "user"       # where Slurm puts --mem
            d.mkdir(parents=True)
            pid = str(100 + len(started))
            (d / "cgroup.procs").write_text(pid)
            (tmp / pid).mkdir()
            (tmp / pid / "cmdline").write_bytes("\0".join(cmd[cmd.index("pmp2sdp"):]).encode() + b"\0")
            mem = next(int(str(c)[6:-1]) for c in cmd if str(c).startswith("--mem="))
            (d / "memory.current").write_text(str(current_mb * self.MB))
            (d / "memory.stat").write_text(f"anon 1\nfile {file_mb * self.MB}\nshmem {shmem_mb * self.MB}\n")
            (d / "memory.peak").write_text(str((current_mb + 50) * self.MB))
            (d / "memory.max").write_text(str(mem * self.MB))
            started.append((log.name, mem))
            return Step(3)

        def scancel(argv, **kw):
            cancelled.append(argv[1])

        pmps = {f"p{i}": tmp / f"p{i}.nsv" for i in range(count)}
        observe = execute.conversion_step
        with mock.patch.object(execute, "job_cgroup", lambda: job), \
                mock.patch.object(execute, "conversion_step", lambda d, argv: observe(d, argv, proc=tmp)), \
                mock.patch.object(execute, "node_used_mb", lambda: 500.0), \
                mock.patch.object(execute, "start", start), mock.patch.object(execute, "SAMPLE_SECONDS", 0), \
                mock.patch.object(execute.subprocess, "run", scancel), \
                mock.patch.dict("os.environ", {"SLURM_JOB_ID": "42"}):
            try:
                return execute.build_sdps(site, node, pmps, tmp / "sdp", 1024, tmp / "logs", instances, 16), \
                    started, cancelled
            except execute.StepFailed as e:
                return e, started, cancelled

    def test_job_cgroup(self):
        """The directory above the first step_*: Lab's job directory has no job id in its name."""
        self.assertEqual(execute.job_cgroup_of("0::/system.slice/slurmstepd.scope/s0000000000000/step_batch/user/task_0\n"),
                         Path("/sys/fs/cgroup/system.slice/slurmstepd.scope/s0000000000000"))
        self.assertEqual(execute.job_cgroup_of("0::/system.slice/slurmstepd.scope/job_42/step_batch/user/task_0"),
                         Path("/sys/fs/cgroup/system.slice/slurmstepd.scope/job_42"))

    def test_waves_and_held_memory(self):
        """3 SDPs 2 at a time: two waves, --mem 5000 MB a step in the first; held = current - file + shmem."""
        (sdps, waves), started, _ = self.run_waves(3, 2, 1200)
        self.assertEqual(list(sdps), ["p0", "p1", "p2"])
        self.assertEqual([w["names"] for w in waves], [["p0", "p1"], ["p2"]])
        self.assertEqual(started, [("pmp2sdp-p0", 5000), ("pmp2sdp-p1", 5000), ("pmp2sdp-p2", 5000)])
        self.assertEqual((waves[0]["held_mb"], waves[0]["cgroup_peak_mb"], waves[0]["node_mb"]), (1000, 1250, 0))

    def test_watchdog_cancels_the_wave(self):
        """A step holding more than 95% of its --mem: its whole wave is cancelled and the step fails."""
        e, started, cancelled = self.run_waves(2, 2, 5000, file_mb=10, shmem_mb=10)    # 5000 MB held of 5000
        self.assertIsInstance(e, execute.StepFailed)
        self.assertIn("held 5000 MB of its 5000 MB", str(e))
        self.assertEqual(sorted(cancelled), ["42.0", "42.1"])


class Outputs(unittest.TestCase):
    def test_read_dive(self):
        d = Path(tempfile.mkdtemp())
        (d / "out.txt").write_text('terminateReason = "met criteria to update sdp input files";\n'
                                   'primalObjective = -0.0015;\ndualObjective   = -0.0016;\ndualityGap      = 8e-7;\n')
        (d / "skydiving_out.txt").write_text("dualStepSize       = 1;\nprimalStepSize     = 0.5;\n"
                                             "NavigatorValue     = -2.5e-6;\nfindMinimumQ       = 1;\nbeta = 1;\n"
                                             "climbedQ           = 0;\nSolver runtime     = 3;\n")
        (d / "externalParamStep.txt").write_text("3 1\n1e-4\n-2e-4\n3e-3\n")
        (d / "gradient.txt").write_text("3 1\n1\n2\n3\n")
        (d / "hessBFGS.txt").write_text("3 3\n1\n0\n0\n0\n2\n0\n0\n0\n3\n")
        (d / "iterations.txt").write_text("42\n")
        v = execute.read_dive(d, 0)
        self.assertEqual((v.verdict, v.reason, v.navigator), ("stepped", "met criteria to update sdp input files", "-2.5e-6"))
        self.assertEqual(v.ext_step, ["1e-4", "-2e-4", "3e-3"])
        self.assertEqual(v.hessian, [["1", "0", "0"], ["0", "2", "0"], ["0", "0", "3"]])
        self.assertEqual(v.iterations, 42)
        self.assertTrue(v.find_minimum)
        self.assertFalse(v.climbed)
        stdout = d / "dynamical_sdp.out"
        stdout.write_text("ext-step_plus=+1.25e-4 -2.50e-4 3.75e-3 \n")
        self.assertIsNone(execute.read_dive(d, 0, stdout).ext_step_plus)
        (d / "skydiving_out.txt").write_text("dualStepSize = 0.8;\nNavigatorValue = -2.5e-6;\nfindMinimumQ = 0;\n")
        boundary = execute.read_dive(d, 0, stdout)
        self.assertEqual(boundary.ext_step_plus, ["+1.25e-4", "-2.50e-4", "3.75e-3"])
        self.assertEqual(boundary.ext_step, v.ext_step)
        self.assertIsNone(execute.read_dive(d, 1, stdout).ext_step_plus)
        (d / "out.txt").write_text('terminateReason = "found primal-dual optimal solution";\n'
                                   'primalObjective = -1.1154e-11;\ndualObjective   = -1.1155e-11;\n'
                                   'dualityGap      = 8.07e-16;\n')
        (d / "skydiving_out.txt").write_text("NavigatorValue     = 0;\nfindMinimumQ       = 0;\nclimbedQ = 0;\n")
        v = execute.read_dive(d, 0, stdout)
        self.assertEqual((v.verdict, v.navigator, v.primal, v.dual), ("optimal", None, "-1.1154e-11", "-1.1155e-11"))
        self.assertIsNone(v.ext_step_plus)
        (d / "out.txt").write_text('terminateReason = "maxIterations exceeded";\n')
        self.assertEqual(execute.read_dive(d, 0).reason, "unfinished: maxIterations exceeded")
        (d / "out.txt").unlink()
        self.assertEqual(execute.read_dive(d, 139).verdict, "aborted")

    def test_only_the_final_finite_boundary_proposal(self):
        with tempfile.TemporaryDirectory() as folder:
            stdout = Path(folder) / "dynamical_sdp.out"
            self.assertIsNone(execute.read_ext_step_plus(stdout, 3))
            candidates = "ext-step-size = 7e-6\next-step_plus=9 8 7 \n"
            final = "  ext-step_plus= +4.00E-420 -2.75e-19 -0 \n"
            stdout.write_text(candidates + final + "ext-step-size = 6e-6\n")
            self.assertEqual(execute.read_ext_step_plus(stdout, 3), ["+4.00E-420", "-2.75e-19", "-0"])
            for later in ("ext-step_zero=1 2 3", "ext-step=1 2 3", "ext-step_minus=1 2 3", "ext-step_plus=1 2",
                          "ext-step_plus=1 NaN 3", "ext-step_plus=1 Inf 3", "ext-step_plus=1 ? 3"):
                with self.subTest(later=later):
                    stdout.write_text(candidates + final + later + "\n")
                    self.assertIsNone(execute.read_ext_step_plus(stdout, 3))

    def test_resume_state(self):
        p = inputs.load(EXAMPLE)
        d = Path(tempfile.mkdtemp())
        step1 = {"step": 1, "x": ["0.519", "1.4", "0.956"], "verdict": "stepped", "navigator": "1e-3",
                 "primal": "1", "dual": "-1", "gap": "2", "reason": "met criteria to update sdp input files", "node": "amd1",
                 "ext_step": ["1e-4", "-2e-4", "3e-3"], "gradient": ["1", "2", "3"],
                 "hessian": [["1", "0", "0"], ["0", "2", "0"], ["0", "0", "3"]], "iterations": 80,
                 "boundary_on": False, "procs": 128}
        step2 = {"step": 2, "x": ["0.5191", "1.3998", "0.959"], "verdict": "aborted",
                 "reason": "unfinished: maxIterations exceeded", "node": "amd1", "boundary_on": False, "procs": 128}
        (d / "solves.jsonl").write_text(json.dumps(step1) + "\n")
        s = skydive.resume_state(p, d, hot=True)
        self.assertEqual(s["x"], {"deltaSig": "0.5191", "deltaEps": "1.3998", "theta": "0.959"})
        self.assertEqual((s["n"], s["bfgs"]["total_iterations"], s["procs"]), (1, 80, 128))
        (d / "solves.jsonl").write_text(json.dumps(step1) + "\n" + json.dumps(step2) + "\n")
        s = skydive.resume_state(p, d, hot=True)
        self.assertEqual(s["x"]["deltaSig"], "0.5191")
        self.assertEqual(s["n"], 1)                 # step 2 is done again
        self.assertEqual(s["bfgs"]["prev_hessian"], ["1", "0", "0", "0", "2", "0", "0", "0", "3"])


if __name__ == "__main__":
    unittest.main()
