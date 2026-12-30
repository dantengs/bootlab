"""The dynamical_sdp command line of a Skydive step against bt r3.8's, and the loop with made-up steps,
without a cluster: python -m unittest discover -s tests (from the repository root)."""
import json
import os
import shutil
import sys
import tempfile
import subprocess
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"   # tools/make_test_fixture.py
sys.path.insert(0, str(ROOT / "src"))

from bootlab import builtin, cli, efm, execute, inputs, report, skydive  # noqa: E402
from test_precision import marked_rank

EXAMPLE = ROOT / "examples" / "ising" / "run.toml"
LEFT_OUT = object()                # run_loop(track=LEFT_OUT): no gap_upper_limit_track in [skydive]

# What bt r3.8 passed to dynamical_sdp_RV1B_3.0sky at the first step of a reference run (ising-oe, Lambda 11,
# start (0.519, 1.4, 0.956)): SDPB's options as dynamical_sdp printed them, and the options bt's
# getDynamicalSdpArgs adds, with SkydiveBT's upstreamOptions. Paths and maxRuntime left out (bt: 72000 s).
BT_REFERENCE = {
    "precision": "785", "checkpointInterval": "3600", "dualityGapThreshold": "1e-6",
    "primalErrorThreshold": "1e-12", "dualErrorThreshold": "1e-12", "initialMatrixScalePrimal": "1e20",
    "initialMatrixScaleDual": "1e20", "feasibleCenteringParameter": "0.3", "infeasibleCenteringParameter": "0.3",
    "stepLengthReduction": "0.7", "maxComplementarity": "1e100", "maxIterations": "1000", "verbosity": "1",
    "procGranularity": "1", "writeSolution": "y,x",
    "numExternalParams": "3", "externalParamInfinitestimal": "1e-20", "centeringRThreshold": "1e-20",
    "dualityGapUpperLimit": "0.1", "betaScanMin": "0.1", "betaScanMax": "1.01", "betaScanStep": "0.1",
    "stepMinThreshold": "0.1", "stepMaxThreshold": "0.6", "primalDualObjWeight": "0.2", "maxClimbingSteps": "1",
    "betaClimbing": "2", "navigatorWithLogDetX": "False", "gradientWithLogDetX": "True",
    "finiteDualityGapTarget": "0", "totalIterationCount": "0", "BFGSPartialUpdate": "-1",
    "boundingBoxMax": ["0.530", "1.5", "0.99"], "boundingBoxMin": ["0.517", "1.2", "0.95"],
    "useExactHessian": "False", "prevHessianBFGS": ["1000000", "0", "0", "0", "10000", "0", "0", "0", "1000"],
}


def options(argv):
    """--flag value... -> {flag: value or [values]}."""
    out, key = {}, None
    for a in argv:
        if a.startswith("--"):
            key = a[2:]
            out[key] = []
        else:
            out[key].append(a)
    return {k: v[0] if len(v) == 1 else v for k, v in out.items()}


class FirstStep(unittest.TestCase):
    def command_options(self, p, bits, **state_overrides):
        o = p.run["skydive"]
        site = execute.load_site("lab", FIXTURES)
        node = execute.Node("nodea-1", "amd1", 128, 253089)
        state = {"total_iterations": 0, "gap_upper_limit": o["gap_upper_limit"], "boundary_direction": None,
                 "box_min": o["box_min"], "box_max": o["box_max"],
                 "hessian_guess": [o["hessian_guess"][i] if i == j else "0" for i in range(3) for j in range(3)],
                 **state_overrides}
        r = skydive.Run(p, site, node, Path("/o"))
        captured = {}

        class Done:
            def wait(self):
                return 0

        def start(cmd, log, env=None):
            captured["cmd"] = [str(c) for c in cmd]
            return Done()

        with mock.patch.object(execute, "start", start), mock.patch("pathlib.Path.write_text"), \
                mock.patch.object(execute, "job_seconds_left", return_value=4500):
            solver, dynamical = r.solver_options(bits, "1e-6")
            execute.run_dynamical_sdp(site, node, 128, Path("/c"), [Path("/p0"), Path("/p1"), Path("/p2")],
                                      Path("/o/out"), Path("/o/ck"), solver, dynamical, state, Path("/l/d"))
        cmd = captured["cmd"]
        self.assertEqual(cmd.count("--precision"), 1)
        got = options(cmd[cmd.index(site.dynamical_sdp) + 1:])
        for k in ("sdpDir", "newSdpDirs", "outDir", "checkpointDir", "maxRuntime"):
            got.pop(k)
        return got

    def test_command_line_is_bt_r38(self):
        p = inputs.load(EXAMPLE)
        self.assertEqual(self.command_options(p, p.solver_precision()), BT_REFERENCE)

    def test_precision_of_the_call(self):
        p = inputs.load(EXAMPLE)
        p.run["solver"] = {"precision": 785, "maxIterations": 500}
        for bits in (512, 785, 896):
            got = self.command_options(p, bits)
            self.assertEqual((got["precision"], got["maxIterations"]), (str(bits), "500"))

    def test_empty_previous_hessian_uses_guess_or_omits_option(self):
        p = inputs.load(EXAMPLE)
        got = self.command_options(p, p.solver_precision(), prev_step=["1e-4", "0", "0"],
                                   prev_gradient=["1", "2", "3"], prev_hessian=[])
        self.assertEqual(got["prevExternalStep"], ["1e-4", "0", "0"])
        self.assertEqual(got["prevGradientBFGS"], ["1", "2", "3"])
        self.assertEqual(got["prevHessianBFGS"], BT_REFERENCE["prevHessianBFGS"])

        omitted = self.command_options(p, p.solver_precision(), prev_step=["1e-4", "0", "0"],
                                       prev_gradient=["1", "2", "3"], prev_hessian=[], hessian_guess=None)
        self.assertEqual(omitted["prevExternalStep"], ["1e-4", "0", "0"])
        self.assertEqual(omitted["prevGradientBFGS"], ["1", "2", "3"])
        self.assertNotIn("prevHessianBFGS", omitted)

    def test_load_site_expands_generator_distribution_known_hosts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_dir = root / "sites" / "lab"
            shutil.copytree(FIXTURES / "sites" / "lab", site_dir)
            with (site_dir / "site.toml").open("a") as f:
                f.write('\n[generator_distribution]\nprogram = "/bin/gen"\nknown_hosts = "{site}/known_hosts"\n')
            site = execute.load_site("lab", root)
        self.assertEqual(site.generator_distribution["known_hosts"], str(site_dir / "known_hosts"))

    def test_solver_defaults_by_nmax(self):
        self.assertEqual(skydive.solver_defaults(6)["initialMatrixScalePrimal"], "1e20")
        self.assertEqual(skydive.solver_defaults(7)["checkpointInterval"], 1800)
        self.assertEqual(skydive.solver_defaults(14)["maxComplementarity"], "1e130")
        self.assertEqual(skydive.solver_defaults(18)["maxComplementarity"], "1e160")
        self.assertEqual(skydive.solver_defaults(22)["initialMatrixScaleDual"], "1e60")
        self.assertEqual(skydive.solver_defaults(22)["dualityGapThreshold"], "1e-6")


O5_L23 = ROOT / "tests" / "fixtures" / "runs" / "seven" / "run-l23.toml"   # 7 coordinates: 8 points a step
GIB = 1024                                                         # MB


class Pmp2sdpMemoryInStep(unittest.TestCase):
    """A run's first step converts the central SDP alone, measures it, and converts the others k at a time;
    later steps convert k at a time without measuring (docs/en/interfaces.md section 9). build_sdps is made up: it returns
    the held peak it is given, and the solver call stops the step."""

    def steps(self, node, held_mb, n_steps=2, sdp_mem=None, sdp_build=None, bits=None):
        import dataclasses
        tmp = Path(tempfile.mkdtemp())
        site = dataclasses.replace(execute.load_site("lab", FIXTURES), scratch=str(tmp / "scratch"))
        if sdp_build is not None:          # a bench file with these sdp_build rows
            (tmp / "bench").mkdir()
            (tmp / "bench" / f"{node.node_type}.json").write_text(json.dumps({"sdp_build": sdp_build}))
            site = dataclasses.replace(site, bench_dir=tmp / "bench")
        run_dir = tmp / "run"
        run_dir.mkdir()
        p = inputs.load(O5_L23)
        r = skydive.Run(p, site, node, run_dir)
        r.model_file.write_text(json.dumps(p.model))
        r.sdp_mem = sdp_mem
        calls = []

        def generate(site_, node_, request, log, stall_s=None, *, wide=False):
            out = request.parent
            calls.append(json.loads(request.read_text())["model"].get("blockPrecision"))
            for point in json.loads(request.read_text())["points"]:
                d = out / point["name"]
                d.mkdir()
                (d / "part.json").write_text("{}")
                (d / "pmp.nsv").write_text(f"{d / 'part.json'}\0")

        def build_sdps(site_, node_, lists, sdp_root, precision, log_dir, instances, procs, program=None):
            self.assertEqual(program, site.pmp2sdp)       # a bt-model/2 run: the site's pmp2sdp
            calls.append((len(lists), instances, procs))
            return ({name: sdp_root / name for name in lists},
                    [{"names": list(lists), "held_mb": held_mb, "cgroup_peak_mb": held_mb + 2600, "node_mb": held_mb}])

        class Stop(Exception):
            pass

        def solver(*args, **kw):
            raise Stop

        x = dict(zip(p.coords, p.run["skydive"]["start"]))
        state = skydive.call_state(p, skydive.start_state(p)["bfgs"], False, "1e-30")
        with mock.patch.object(skydive.pmp, "generate", generate), \
                mock.patch.object(skydive.execute, "build_sdps", build_sdps), \
                mock.patch.object(skydive.execute, "run_dynamical_sdp", solver), \
                mock.patch.object(skydive.execute, "job_seconds_left", lambda: 10 ** 6):
            for n in range(1, n_steps + 1):
                with self.assertRaises(Stop):
                    r.step(n, x, {**state, "precision": bits or p.solver_precision()}, 128)
        return [c for c in calls if isinstance(c, tuple)], r, (run_dir / "driver.log").read_text(),             [c for c in calls if not isinstance(c, tuple)]

    def test_l23_amd1(self):
        """the 7-coordinate model at L=23 at 25.2 GiB an instance (16 processes): first step 1 + 7, then 8 at once."""
        calls, r, log, _ = self.steps(execute.Node("h-1", "amd1", 128, 253099), 25.2 * GIB)
        self.assertEqual(calls, [(1, 1, 16), (7, 7, 16), (8, 8, 16)])
        self.assertEqual((r.sdp_mem["k"], r.sdp_mem["measured_at_step"]), (8, 1))
        self.assertIn("to measure its memory", log)
        self.assertIn("k = 8", log)

    def test_l23_amd2(self):
        """the 7-coordinate model at L=23 at 28.6 GiB an instance: first step 1 + 7, then 8 at once, 31 processes each."""
        calls, r, _, _ = self.steps(execute.Node("h-1", "amd2", 256, 376000), 28.6 * GIB)
        self.assertEqual(calls, [(1, 1, 31), (7, 7, 31), (8, 8, 31)])

    def test_l27_in_rounds(self):
        """the 7-coordinate model at L=27 at 52.3 GiB (16 processes on amd1): k = 4, so 1 + 4 at a time, then 4 at a time."""
        calls, r, _, _ = self.steps(execute.Node("h-1", "amd1", 128, 253099), 52.3 * GIB)
        self.assertEqual(calls, [(1, 1, 16), (7, 4, 16), (8, 4, 16)])

    def test_not_one_fits(self):
        with self.assertRaises(execute.StepFailed):
            self.steps(execute.Node("h-1", "amd1", 128, 253099), 250 * GIB, n_steps=1)

    def test_fewer_cores_than_points(self):
        calls, r, _, _ = self.steps(execute.Node("h-1", "small", 2, 12288), 512)
        self.assertGreater(r.sdp_mem["k"], 2)
        self.assertEqual(calls, [(1, 1, 1), (7, 2, 1), (8, 2, 1)])

    def test_resume_smaller_memory_allocation(self):
        kept = {"node_type": "amd1", "procs": 16, "peak_mb": 1024, "k": 8, "measured_at_step": 1}
        calls, r, _, _ = self.steps(execute.Node("h-1", "amd1", 128, 4096 + 2500), 1024, sdp_mem=kept)
        self.assertEqual(calls, [(8, 2, 16)] * 2)
        self.assertEqual(r.sdp_mem["k"], 2)
        with self.assertRaises(execute.StepFailed):
            self.steps(execute.Node("h-1", "amd1", 128, 4096 + 500), 1024, sdp_mem=kept)

    def test_unsampled_peak_is_not_a_parallel_capacity(self):
        row = {"model": "seven", "lambda": 23, "precision": 512, "procs": 31, "held_mb": 0}
        calls, r, log, _ = self.steps(execute.Node("h-1", "amd2", 256, 376000), 0, sdp_build=[row], bits=512)
        self.assertEqual(calls, [(1, 1, 31), (7, 1, 31), (8, 1, 31)])
        self.assertIn("no positive pmp2sdp memory sample", log)

    def test_resume_keeps_k_unless_the_node_type_changes(self):
        kept = {"node_type": "amd1", "procs": 16, "peak_mb": 25805, "k": 8, "measured_at_step": 1}
        calls, _, log, _ = self.steps(execute.Node("h-1", "amd1", 128, 253099), 99 * GIB, n_steps=1, sdp_mem=kept)
        self.assertEqual(calls, [(8, 8, 16)])
        self.assertIn("measured at step 1", log)
        calls, r, _, _ = self.steps(execute.Node("h-1", "amd2", 256, 376000), 28.6 * GIB, n_steps=1, sdp_mem=kept)
        self.assertEqual(calls, [(1, 1, 31), (7, 7, 31)])
        self.assertEqual(r.sdp_mem["node_type"], "amd2")

    def test_bench_row_instead_of_measuring(self):
        """A bootlab bench row of this model, Lambda, precision and processes gives k at step 1: no measurement;
        another precision's row does not. The generator works at the call's precision below full."""
        row = {"model": "seven", "lambda": 23, "precision": 512, "procs": 31, "held_mb": 20480,
               "source": "bootlab bench 2026-11-15, test"}
        node = execute.Node("h-1", "amd2", 256, 376000)
        calls, r, log, gen = self.steps(node, 99 * GIB, sdp_build=[row], bits=512)
        self.assertEqual(calls, [(8, 8, 31), (8, 8, 31)])
        self.assertEqual((r.sdp_mem["k"], r.sdp_mem["peak_mb"], r.sdp_mem["precision"]), (15, 20480, 512))
        self.assertNotIn("to measure its memory", log)
        self.assertIn("bench: bootlab bench 2026-11-15, test", log)
        self.assertEqual(gen, [512, 512])
        calls, _, log, gen = self.steps(node, 28.6 * GIB, n_steps=1, sdp_build=[row])
        self.assertEqual(calls, [(1, 1, 31), (7, 7, 31)])
        self.assertEqual(gen, [None])

    def test_resume_state_takes_it_from_solves(self):
        kept = {"node_type": "amd1", "procs": 16, "peak_mb": 25805, "k": 8, "measured_at_step": 1}
        d = Path(tempfile.mkdtemp())
        line = {"step": 1, "x": ["0.519", "1.4", "0.956"], "verdict": "stepped", "navigator": "-1e-3",
                "primal": "1", "dual": "-1", "gap": "2", "reason": "met criteria to update sdp input files", "node": "amd1",
                "ext_step": ["1e-4", "0", "0"], "gradient": ["1", "0", "0"],
                "hessian": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]], "iterations": 100,
                "boundary_on": False, "procs": 128, "pmp2sdp": kept}
        aborted = {"step": 2, "x": ["0.5191", "1.4", "0.956"], "verdict": "aborted", "boundary_on": False,
                   "reason": "unfinished: maxIterations exceeded", "node": "amd1", "procs": 128, "pmp2sdp": None}
        (d / "solves.jsonl").write_text(json.dumps(line) + "\n" + json.dumps(aborted) + "\n")
        self.assertEqual(skydive.resume_state(inputs.load(EXAMPLE), d, True)["pmp2sdp"], kept)


def stepped(n: int, navigator: str = None) -> execute.Dive:
    """A made-up step n that moves deltaSig by 1e-4."""
    return execute.Dive("stepped", "met criteria to update sdp input files", navigator=navigator or f"-{n}e-3",
                        primal="1", dual="-1", gap="2", find_minimum=False,
                        ext_step=["1e-4", "0", "0"], gradient=[str(n), "0", "0"],
                        hessian=[[str(n), "0", "0"], ["0", "1", "0"], ["0", "0", "1"]], iterations=100 * n)


def optimal(primal: str, dual: str, reason: str = execute.PRIMAL_DUAL_OPTIMAL) -> execute.Dive:
    """A made-up optimal dive: no N (docs/en/interfaces.md section 8)."""
    return execute.Dive("optimal", reason, primal=primal, dual=dual,
                        gap=str(abs(float(primal) - float(dual))), ext_step=["0", "0", "0"], iterations=1)


def jumped(n: int, cumulative: int) -> execute.Dive:
    """stepped(n) with alpha_d 0.05 and the cumulative iterations given."""
    d = stepped(n)
    d.alpha_d, d.iterations = "0.05", cumulative
    return d


class BlockTables(unittest.TestCase):
    """Run.prune_blocks after each generator call (made-up generator): the tables of the last two calls and those
    with Delta12 = Delta34 = 0 stay, the others go; a resume's leftovers go after its first call; driver.log says
    how much is kept and removed. Without it a run had filled a 402 GB disk with block tables."""

    def setUp(self):
        import dataclasses
        tmp = Path(tempfile.mkdtemp())
        site = dataclasses.replace(execute.load_site("lab", FIXTURES), scratch=str(tmp / "scratch"))
        (tmp / "run").mkdir()
        self.p = inputs.load(EXAMPLE)
        self.r = skydive.Run(self.p, site, execute.Node("h-1", "amd1", 128, 253099), tmp / "run")
        self.r.model_file.write_text(json.dumps(self.p.model))
        self.x = dict(zip(self.p.coords, self.p.run["skydive"]["start"]))

    @staticmethod
    def table(d12, d34="0", spin=0):
        return f"zzbDerivTable-d3-delta12-{d12}-delta34-{d34}-L0-nmax10-keptPoleOrder14-order60-spin{spin}.json"

    def t(self, d12, bits=None):
        """A table's path under <scratch>/blocks: in its precision's directory."""
        return f"p{bits or self.p.solver_precision()}/{self.table(d12)}"

    def call(self, n, deltas, bits=None):
        """One generator call that needs the tables of these Delta12 (and Delta12 = 0), building the missing."""
        def generate(site_, node_, request, log, stall_s=None, *, wide=False):
            req = json.loads(request.read_text())
            blocks = Path(req["blocks"])
            blocks.mkdir(parents=True, exist_ok=True)
            for d in ["0", *deltas]:
                f = blocks / self.table(d)
                if not f.exists():
                    f.write_text("x" * 100)
            for point in req["points"]:
                (Path(req["out"]) / point["name"]).mkdir(parents=True, exist_ok=True)
                (Path(req["out"]) / point["name"] / "pmp.nsv").write_text("")
        with mock.patch.object(skydive.pmp, "generate", generate):
            self.r.make_pmps(n, self.x, bits or self.p.solver_precision())
        return sorted(skydive.block_tables(self.r.blocks))

    def test_recent_calls_and_zero_deltas_kept(self):
        leftover = self.r.blocks / self.table("-0.25", "0.125")        # a resume's scratch from an earlier job
        leftover.parent.mkdir(parents=True)                            # (blocks/ itself, before p<bits>/)
        leftover.write_text("old")
        self.assertEqual(self.call(1, ["0.1", "-0.1"]), sorted(self.t(d) for d in ("0", "0.1", "-0.1")))
        self.assertFalse(leftover.exists())
        self.call(2, ["0.2", "-0.2"])
        self.assertEqual(self.call(3, ["0.3", "-0.3"]),
                         sorted(self.t(d) for d in ("0", "0.2", "-0.2", "0.3", "-0.3")))
        self.assertEqual(self.call(3, ["0.3", "-0.3"]),           # the same call again: nothing new, nothing lost
                         sorted(self.t(d) for d in ("0", "0.3", "-0.3")))
        log = (self.r.dir / "driver.log").read_text()
        self.assertIn("step 1: block tables 3 files", log)
        self.assertIn("1 files, 0.0 GB removed", log)
        self.assertIn("step 3: block tables 5 files", log)

    def test_each_precision_its_own_tables(self):
        """The same point at 512 bits, then at full precision (the solve after an optimal call): the second call
        builds its own tables (the file name has no precision; one directory would hand it the 512-bit ones)."""
        full = self.p.solver_precision()
        self.call(4, ["0.4"], bits=512)
        self.assertEqual(self.call(4, ["0.4"]), sorted([self.t("0", 512), self.t("0.4", 512), self.t("0"), self.t("0.4")]))
        log = (self.r.dir / "driver.log").read_text().splitlines()
        self.assertIn("(2 made by this call)", log[-1])
        self.assertTrue(all(f.startswith(f"p{full}/") for f in self.r.block_calls[-1]))

    def test_x_independent(self):
        self.assertTrue(skydive.x_independent(self.table("0")))
        self.assertTrue(skydive.x_independent(self.table("0.0", "0e0")))
        self.assertFalse(skydive.x_independent(self.table("0", "0.5")))
        self.assertFalse(skydive.x_independent(self.table("-0.8944759576918505044079432444345")))
        self.assertFalse(skydive.x_independent("lock-zzbDerivTable"))


class GeneratorWatchdog(unittest.TestCase):
    """A generator call whose logs and directories stay unchanged too long ends the run as unfinished (a generator once
    hung silently in its parts stage for 1 h 48 min); the limit is 5 times the run's first call, at least 10 min,
    1 h before a call has been timed."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.log = self.tmp / "steps" / "1" / "generator"

    def proc(self, code):
        return execute.start([sys.executable, "-c", code], self.log)

    def test_exit_wakes_watchdog_and_preserves_code(self):
        p = mock.Mock()
        p.poll.return_value = None
        p.wait.side_effect = [subprocess.TimeoutExpired("generator", 30), 7]
        with mock.patch.object(execute.time, "time", side_effect=[0, 0, 30]):
            self.assertEqual(execute.wait_watched(p, [], 45, "generator", self.log), 7)
        self.assertEqual(p.wait.call_args_list, [mock.call(timeout=30), mock.call(timeout=15)])
        p.terminate.assert_not_called()

    def test_silent_program_ended(self):
        p = self.proc("import sys, time; print('pmp: blocks done at 25 s', file=sys.stderr, flush=True); time.sleep(60)")
        t = time.time()
        with self.assertRaises(execute.Stalled) as e:
            execute.wait_watched(p, [self.log.with_suffix(".err")], 1.0, "generator", self.log, poll=0.2)
        self.assertLess(time.time() - t, 30)
        self.assertIsNotNone(p.poll())                                       # ended
        self.assertIn("generator stalled after", str(e.exception))
        self.assertIn("its last lines: pmp: blocks done at 25 s", str(e.exception))

    def test_busy_program_finishes(self):
        p = self.proc("import sys, time\nfor i in range(6):\n    print(i, file=sys.stderr, flush=True); time.sleep(0.4)")
        self.assertEqual(execute.wait_watched(p, [self.log.with_suffix(".err")], 1.0, "generator", self.log, poll=0.2), 0)

    def test_limit_and_skydive_failure(self):
        import dataclasses
        site = dataclasses.replace(execute.load_site("lab", FIXTURES), scratch=str(self.tmp / "scratch"))
        (self.tmp / "run").mkdir()
        p = inputs.load(EXAMPLE)
        r = skydive.Run(p, site, execute.Node("h-1", "amd1", 128, 253099), self.tmp / "run")
        r.model_file.write_text(json.dumps(p.model))
        self.assertEqual(r.generator_stall_s(), skydive.GENERATOR_STALL_DEFAULT)
        r.gen_first_s = 30
        self.assertEqual(r.generator_stall_s(), skydive.GENERATOR_STALL_FLOOR)
        r.gen_first_s = 400
        self.assertEqual(r.generator_stall_s(), 2000)
        r.gen_first_s = None
        hang = lambda *a, **k: self.proc("import time; time.sleep(60)")
        x = dict(zip(p.coords, p.run["skydive"]["start"]))
        with mock.patch.object(skydive, "GENERATOR_STALL_DEFAULT", 1.0),                 mock.patch.object(execute, "STALL_POLL_SECONDS", 0.2),                 mock.patch.object(skydive.pmp.execute, "launch", hang):
            with self.assertRaises(execute.Stalled) as e:
                r.make_pmps(1, x, p.solver_precision())
        self.assertIn("generator stalled after", str(e.exception))
        self.assertIn("the limit: no call timed yet: the default", str(e.exception))
        self.assertIn("generator watchdog: 1 s without output", (self.tmp / "run" / "driver.log").read_text())

    def test_fixed_watchdog_limit(self):
        p = inputs.load(EXAMPLE)
        p.run["skydive"]["generator_watchdog_timeout"] = "12.5"
        site = execute.load_site("lab", FIXTURES)
        r = skydive.Run(p, site, execute.Node("h-1", "amd1", 128, 253099), self.tmp)
        call = mock.Mock(side_effect=[400, execute.Stalled("generator stalled")])
        r.timed_generator(1, call)
        with self.assertRaisesRegex(execute.Stalled, r"the limit: \[skydive\]\.generator_watchdog_timeout = 12\.5"):
            r.timed_generator(2, call)
        self.assertEqual(call.call_args_list, [mock.call(12.5), mock.call(12.5)])
        log = (self.tmp / "driver.log").read_text()
        self.assertEqual(log.count("generator watchdog: 12.5 s without output"), 1)

    def test_disabled_watchdog_waits_for_both_generators(self):
        site = replace(execute.load_site("lab", FIXTURES), scratch=str(self.tmp / "scratch"),
                       generators={"current": {"program": "gen", "pmp2sdp": "pmp2sdp"}})
        node = execute.Node("h-1", "amd1", 128, 253099)
        generators = ((skydive.Run, EXAMPLE, "launch"),
                      (builtin.Skydive, ROOT / "tests" / "fixtures" / "runs" / "builtin-demo" / "skydive.toml", "start"))
        settings = ({"generator_watchdog": False, "generator_watchdog_timeout": 12},
                    {"generator_watchdog_timeout": 0},
                    {"generator_watchdog_timeout": -1})
        for run_type, example, launcher in generators:
            for opts in settings:
                with self.subTest(model=example.parent.name, options=opts):
                    p = inputs.load(example)
                    p.run["skydive"].update(opts)
                    r = run_type(p, site, node, self.tmp)
                    r.model_file.write_text(json.dumps(p.model))
                    x = dict(zip(p.coords, r.opts["start"]))
                    with mock.patch.object(execute, launcher) as launch, \
                            mock.patch.object(execute, "wait_watched") as watch:
                        proc = launch.return_value
                        proc.wait.return_value = 7
                        with self.assertRaisesRegex(execute.StepFailed, r"generator exit 7\b"):
                            r.make_pmps(1, x, p.solver_precision())
                        proc.wait.assert_called_once_with()
                        watch.assert_not_called()


class Loop(unittest.TestCase):
    """The loop's endings and records, and a resume, with made-up steps in place of the programs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        gen = self.tmp / "generator"
        gen.write_bytes(b"gen")
        self.site = SimpleNamespace(scratch=str(self.tmp / "scratch"), generator=str(gen), sif="s", pmp2sdp="p",
                                    dynamical_sdp="d", driver_reserve_mb=0)
        self.node = execute.Node("h-1", "h", 4, 1000)
        self.dir = self.tmp / "run"
        self.dir.mkdir()
        for name in ("model.json", "spectrum.toml", "objective.toml"):
            (self.dir / name).write_text(name)

    def run_loop(self, dives, max_steps, state=None, first_only=False, track=None, kappa=None, tighten=None,
                 boundary=False, mixed=False, jumps=False, keep=None, by_call=False, when_allowed=False,
                 interrupt=None, efm_settings=None, solve_files=None, stop_on_negative=False, resume=False, full=None):
        """by_call: dives[k] is the (k+1)-th call's, not step k+1's (a step done again takes the next); every call
        notes the generation checkpoint.json named when it began (None: a cold start) and its rank data.
        interrupt: (raw record number, "before" or "after" writing the record)."""
        p = inputs.load(EXAMPLE)
        self.loaded = []
        self.rank_data = []
        p.run["skydive"]["max_steps"] = max_steps
        p.run["skydive"]["stop_on_negative"] = stop_on_negative
        if full is not None:
            p.numerics["solver_precision"] = full
        if keep is not None:
            p.run["skydive"]["keep_checkpoints"] = keep
        if mixed:
            p.run["skydive"]["mixed_precision"] = True
        if jumps:
            p.run["skydive"]["large_steps"] = True
        if boundary:
            p.run["skydive"]["find_boundary_direction"] = ["0", "1", "0"]
            p.run["skydive"]["find_boundary_when_allowed"] = when_allowed
        p.run["skydive"]["gap_upper_limit_first_only"] = first_only
        if tighten is not None:
            p.run["skydive"]["gap_threshold_tighten"] = tighten
        if track is LEFT_OUT:
            del p.run["skydive"]["gap_upper_limit_track"]
        elif track is not None:
            p.run["skydive"]["gap_upper_limit_track"] = track
        if kappa is not None:
            p.run["skydive"]["gap_upper_limit_track_floor"] = kappa
        if efm_settings is not None:
            p.run["efm"] = efm_settings
        r = skydive.Run(p, self.site, self.node, self.dir)
        seen = []

        def step(n, x, st, procs):
            seen.append((n, dict(x), dict(st)))
            g = execute.generation(r.ck) if (r.ck / "checkpoint.json").exists() else None
            self.loaded.append(g)
            self.rank_data.append(tuple((r.ck / f"checkpoint_{g}_{rank}").read_bytes() for rank in range(4))
                                  if g is not None else None)
            (self.dir / "steps" / str(n)).mkdir(parents=True, exist_ok=True)
            dive = dives[len(seen) - 1] if by_call else dives[n - 1]
            if dive is None:
                raise execute.StepFailed("pmp2sdp exit 1")
            if isinstance(dive, BaseException):
                raise dive
            sdir = r.scratch / f"step_{n}"
            (sdir / "out").mkdir(parents=True)
            (sdir / "out" / "out.txt").write_text(f'terminateReason = "{dive.reason}";\n'
                                                 "primalError = 1e-40;\ndualError = 1e-40;\n"
                                                 f"primalObjective = {dive.primal};\ndualObjective = {dive.dual};\n"
                                                 f"dualityGap = {dive.gap};\n")
            (sdir / "out" / "y.txt").write_text("0 1\n")
            part = sdir / "pmp" / "json" / "continuum_rep1+_l0_d3_mat_ab.json"
            part.parent.mkdir(parents=True)
            part.write_text("{}")
            nsv = sdir / "pmp" / "c" / "pmp.nsv"
            nsv.parent.mkdir()
            nsv.write_text(f"{part}\0")
            if solve_files:
                solve_files(nsv, sdir / "out", st["precision"])
            # the solver's checkpoint as dynamical_sdp leaves it (4 ranks), kept as step() keeps it
            r.ck.mkdir(parents=True, exist_ok=True)
            g = (g or 0) + 1
            for rank in range(4):
                f = r.ck / f"checkpoint_{g}_{rank}"
                f.unlink(missing_ok=True)
                f.write_bytes(marked_rank(f"rank {rank}, step {n}: {dive.navigator}, {dive.gradient}", st["precision"]))
            (r.ck / "checkpoint.json").write_text(json.dumps({"current": g, "backup": g - 1}))
            (r.ck / "block_timings").write_text("1\n")
            r.keep_generation(4, st["precision"])
            return dive, 4, dive.seconds, sdir, nsv

        write = r.record

        def record(line, **kw):
            cut = interrupt and r.records() + 1 == interrupt[0]
            if not cut or interrupt[1] == "after":
                write(line, **kw)
            if cut:
                raise InterruptedError("stopped at the record")

        s = state or skydive.start_state(p)
        with mock.patch.object(r, "step", step), mock.patch.object(r, "record", record):
            r.loop(s["x"], s["n"], s["bfgs"], s["boundary_on"], s["procs"], resume=resume)
        return p, seen, json.loads((self.dir / "result.json").read_text())

    def place_resume(self, problem):
        r = skydive.Run(problem, self.site, self.node, self.dir)
        self.assertTrue(cli.place_checkpoint(r, self.dir, cli.last_record(self.dir)["procs"]))
        return skydive.resume_state(problem, self.dir, hot=True)

    def assert_checkpoint(self, n):
        """checkpoint/ (the solver's, in the run directory) at step n's generation, kept for the last record
        as the newest of at most inputs.KEEP_CHECKPOINTS kept/ (keep_checkpoints left out): hard links to its 4
        rank files, checkpoint.json, block_timings and layout.json (one node, 4 processes); no kept/*.new left."""
        ck = self.dir / "checkpoint"
        self.assertEqual(execute.generation(ck), n)
        records = len((self.dir / "solves.jsonl").read_text().splitlines())
        k = execute.kept_for(ck, records)
        names = sorted(int(p.name) for p in (ck / "kept").iterdir())      # int(): no kept/*.new
        self.assertEqual(names[-1], int(k.name))
        self.assertLessEqual(len(names), inputs.KEEP_CHECKPOINTS)
        self.assertEqual(sorted(f.name for f in k.iterdir()),
                         ["block_timings", "checkpoint.json"] + [f"checkpoint_{n}_{r}" for r in range(4)] + ["layout.json"])
        self.assertTrue(os.path.samefile(k / f"checkpoint_{n}_3", ck / f"checkpoint_{n}_3"))
        self.assertEqual(json.loads((k / "layout.json").read_text()),
                         {"nodes": ["h-1"], "node_type": "h", "ppn": 4, "precision": 785,
                          "generation": n, "rank_bytes": [148] * 4})

    def test_converged(self):
        """Optimal with primal and dual both negative: converged, allowed; N null, primal/dual/gap recorded."""
        _, seen, res = self.run_loop([stepped(1), stepped(2), optimal("-1.1e-11", "-1.2e-11")], 10)
        self.assertEqual((res["status"], res["reason"], res["steps"], res["navigator"]),
                         ("converged", "allowed", 3, None))
        self.assertEqual((res["primal"], res["dual"]), ("-1.1e-11", "-1.2e-11"))
        self.assertIsNotNone(res["gap"])
        self.assertEqual(res["x"], ["0.5192", "1.4", "0.956"])
        self.assertEqual(seen[2][2]["prev_hessian"], ["2", "0", "0", "0", "1", "0", "0", "0", "1"])
        self.assertEqual(seen[2][2]["total_iterations"], 200)
        labels = json.loads((self.dir / "endpoint" / "pmp" / "labels.json").read_text())
        self.assertEqual(labels[0]["channel"], "rep1+")
        self.assertTrue((self.dir / "endpoint" / "out" / "out.txt").exists())
        self.assertFalse((self.dir / "checkpoint").exists())
        self.assertFalse((self.tmp / "scratch" / "run").exists())
        self.assertEqual(len((self.dir / "solves.jsonl").read_text().splitlines()), 3)

    def test_excluded(self):
        """Optimal with both objectives positive: converged, excluded, with endpoint/."""
        _, _, res = self.run_loop([stepped(1), optimal("1.15e-6", "5.04e-7")], 10)
        self.assertEqual((res["status"], res["reason"], res["navigator"]), ("converged", "excluded", None))
        self.assertTrue((self.dir / "endpoint" / "pmp" / "labels.json").exists())
        self.assertFalse((self.dir / "checkpoint").exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "uses the Linux file size limit during copy")
    def test_interrupted_copy_preserves_endpoint(self):
        import resource

        run = skydive.Run(inputs.load(EXAMPLE), self.site, self.node, self.dir)
        part, src = self.tmp / "block.json", self.tmp / "pmp.nsv"
        part.write_text("old PMP")
        src.write_text(f"{part}\0")
        out = self.tmp / "out"
        out.mkdir()
        vector = out / "x_0.txt"
        vector.write_bytes(b"old primal solution")
        run.keep_endpoint(src, out, 512)
        end = self.dir / "endpoint"
        old = {p.relative_to(end): p.read_bytes() for p in end.rglob("*") if p.is_file()}
        part.write_text("new PMP")
        vector.write_bytes(b"x" * 32768)
        limit = resource.getrlimit(resource.RLIMIT_FSIZE)
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (4096, limit[1]))
            with self.assertRaises(OSError):
                run.keep_endpoint(src, out, 785)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limit)
        partial = self.dir / "endpoint.new" / "out" / vector.name
        self.assertEqual(partial.stat().st_size, 4096)
        self.assertEqual({p.relative_to(end): p.read_bytes() for p in end.rglob("*") if p.is_file()}, old)
        end.rename(self.dir / "endpoint.previous")
        run.keep_endpoint(src, out, 785)
        self.assertEqual((end / "out" / vector.name).read_bytes(), vector.read_bytes())
        self.assertEqual((end / "pmp" / "precision").read_text(), "785\n")
        self.assertEqual(Path((end / "pmp" / src.name).read_text().strip("\0")).read_text(), "new PMP")
        self.assertFalse((self.dir / "endpoint.previous").exists())

    def efm_calls(self):
        """Run.efm_stage replaced: each call noted with what its files are when it runs (its PMP list or
        directory, its out/, the scratch, result.json), and efm/<name> made as the real one makes it;
        execute.clear (finish's scratch clean) noted in the same list."""
        calls = []

        def stage(r, name, pmp_src, out_dir, bits, x, dive, *, center=None, extra=None):
            calls.append({"name": name, "bits": bits, "pmp": pmp_src.exists(), "out": (out_dir / "out.txt").exists(),
                          "scratch": r.scratch.exists(), "result": (r.dir / "result.json").exists()})
            (r.dir / "efm" / name).mkdir(parents=True, exist_ok=True)
            if extra is not None:
                (r.dir / "efm" / name / "solve.json").write_text(json.dumps(extra))

        clear = execute.clear

        def cleared(site, node, d):
            calls.append({"name": "clear"})
            clear(site, node, d)
        return calls, mock.patch.object(skydive.Run, "efm_stage", stage), \
            mock.patch.object(skydive.execute, "clear", cleared)

    def test_efm_low_before_the_full_precision_solve(self):
        """[efm] low (the default): the EFM of the 512-bit optimal call runs on that call's own PMP list and out/
        (no generator call of its own), before its scratch goes and before certification. The confirmed solve
        gets its own EFM even at the same point."""
        calls, p1, p2 = self.efm_calls()
        with p1, p2:
            _, seen, res = self.run_loop([stepped(1), stepped(2), optimal("-1.1e-11", "-1.2e-11"),
                                          optimal("-1.1e-11", "-1.2e-11")], 10, mixed=True)
        self.assertEqual(res["status"], "converged")
        self.assertEqual(len(seen), 4)
        self.assertEqual([c["name"] for c in calls], ["low-512bits-step3", "low-785bits-step3", "clear"])
        self.assertEqual((calls[0]["bits"], calls[0]["pmp"], calls[0]["out"], calls[0]["result"]),
                         (512, True, True, False))

    def test_efm_low_sees_files_before_the_full_precision_call(self):
        """The 512-bit EFM runs before the 785-bit call starts: when it runs, three calls have been made."""
        calls = []
        n_calls = []

        def stage(r, name, pmp_src, out_dir, bits, x, dive, *, center=None):
            calls.append(name)
            n_calls.append(len(list((r.dir / "steps").iterdir())))
            (r.dir / "efm" / name).mkdir(parents=True, exist_ok=True)
        with mock.patch.object(skydive.Run, "efm_stage", stage):
            self.run_loop([stepped(1), stepped(2), optimal("-1.1e-11", "-1.2e-11"),
                           optimal("-1.1e-11", "-1.2e-11")], 10, mixed=True)
        self.assertEqual(calls, ["low-512bits-step3", "low-785bits-step3"])
        self.assertEqual(n_calls, [3, 4])    # steps/3-512bits and steps/3 after certification

    def test_efm_endpoint_before_finish(self):
        """Without mixed precision the end's own solve is the EFM's: on endpoint/ (kept first), with the scratch
        still there, before result.json and finish's clean."""
        calls, p1, p2 = self.efm_calls()
        with p1, p2:
            _, _, res = self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10)
        self.assertEqual(res["status"], "converged")
        self.assertEqual([c["name"] for c in calls], ["low-785bits-step2", "clear"])
        self.assertEqual((calls[0]["pmp"], calls[0]["out"], calls[0]["scratch"], calls[0]["result"]),
                         (True, True, True, False))
        # the end's call's checkpoint generation kept with endpoint/ (bootlab efm run --continue-to), not the run's
        lay = json.loads((self.dir / "endpoint" / "checkpoint" / "layout.json").read_text())
        self.assertEqual((lay["generation"], lay["ppn"], lay["precision"]), (2, 4, 785))
        self.assertTrue((self.dir / "endpoint" / "checkpoint" / "checkpoint_2_3").exists())
        self.assertFalse((self.dir / "checkpoint").exists())

    def test_efm_spectrum_exit_1_at_low_and_high(self):
        """Both spectrum calls fail while their scratch is live; the full precision Skydive result still stands."""
        (self.dir / "model.json").write_text("{}")
        end = optimal("-1.1e-11", "-1.2e-11")
        def read_pmp(pmp_dir):
            return {"precision": int((pmp_dir / "precision").read_text()), "blocks": [{}],
                    "parts": efm.resolve_pmp_parts(pmp_dir)}

        def spectrum(site, node, argv, procs, cpus, mem_mb, mpi, log, hosts):
            self.assertTrue((argv[argv.index("--solution") + 1] / "out.txt").is_file())
            self.assertTrue(argv[argv.index("-i") + 1].is_file())
            log.with_suffix(".err").write_text("test spectrum failure\n")
            return SimpleNamespace(wait=lambda: 1)

        with mock.patch.object(efm, "check_available"), mock.patch.object(efm, "read_pmp", side_effect=read_pmp), \
                mock.patch.object(execute, "launch", side_effect=spectrum) as launch:
            _, seen, res = self.run_loop([stepped(1), stepped(2), end, end, optimal("-3e-31", "-4e-31")],
                                         10, mixed=True, by_call=True, efm_settings={"high": True, "precision": 1024})
        self.assertEqual((res["status"], res["reason"], res["steps"], res["gap"]), ("converged", "allowed", 3, end.gap))
        self.assertEqual([(n, st["precision"]) for n, _, st in seen[2:]], [(3, 512), (3, 785), ("efm", 1024)])
        self.assertEqual(launch.call_count, 3)
        log = (self.dir / "driver.log").read_text()
        for stage in ("low-512bits-step3", "low-785bits-step3", "high-1024bits"):
            self.assertIn(f"efm {stage}: failed", log)
            self.assertIn(f"{stage}/spectrum.err", log.replace("\\", "/"))
            self.assertTrue((self.dir / "efm" / stage / "spectrum.err").is_file())
            self.assertFalse((self.dir / "efm" / stage / "spectrum.json").exists())
        self.assertIn("the spectrum program failed (exit 1)", log)
        checkpoint = self.dir / "endpoint" / "checkpoint" / "layout.json"
        self.assertEqual(json.loads(checkpoint.read_text())["precision"], 785)
        self.assertFalse((self.tmp / "scratch" / "run").exists())

    def test_efm_high_continue_bad_solver_output(self):
        def solver(site, node, procs, center, neighbors, out, ck, sopt, dopt, st, log, program=None):
            self.assertTrue((out.parent / "out" / "out.txt").is_file())
            out.mkdir()
            (out / "out.txt").write_text('terminateReason = "unrecognized reason";\n')
            return 0

        with mock.patch.object(efm, "check_available"), mock.patch.object(execute, "run_dynamical_sdp", solver), \
                mock.patch.object(execute, "job_seconds_left", return_value=10 ** 6):
            _, _, res = self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10,
                                      efm_settings={"low": False, "high": True})
        self.assertEqual((res["status"], res["steps"]), ("converged", 2))
        self.assertIn("unknown terminateReason 'unrecognized reason'", (self.dir / "driver.log").read_text())
        self.assertFalse((self.tmp / "scratch" / "run").exists())

    def test_efm_high_launch_failure(self):
        launcher = self.tmp / "missing-srun"
        with mock.patch.object(efm, "check_available"), mock.patch.object(execute, "srun_argv", return_value=[launcher]), \
                mock.patch.object(execute, "job_seconds_left", return_value=10 ** 6):
            _, _, res = self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10,
                                      efm_settings={"low": False, "high": True})
        self.assertEqual((res["status"], res["steps"], res["primal"]), ("converged", 2, "-1.1e-11"))
        self.assertIn(str(launcher), (self.dir / "driver.log").read_text())

    def test_efm_high_propagates_program_errors_and_exits(self):
        r = skydive.Run(inputs.load(EXAMPLE), self.site, self.node, self.dir)
        r.efm.update(low=False, high=True)
        end = optimal("-1.1e-11", "-1.2e-11")
        with mock.patch.object(efm, "check_available"):
            for err in (KeyError("precision"), ValueError("bug"), SystemExit("cancelled"), SystemExit(130)):
                with self.subTest(err=err), mock.patch.object(r, "efm_continue", side_effect=err), \
                        self.assertRaises(type(err)) as raised:
                    r.efm_at_end({}, end, {"gap_threshold": "1e-6", "precision": 785}, 4, 2, self.dir, self.dir)
                self.assertIs(raised.exception, err)

    def test_efm_high_checks_mpmath_before_solving(self):
        with mock.patch.object(efm, "mpmath", None), mock.patch.object(skydive.Run, "efm_continue") as continued:
            _, _, res = self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10,
                                      efm_settings={"low": False, "high": True})
        continued.assert_not_called()
        self.assertEqual(res["status"], "converged")
        self.assertIn("requires mpmath", (self.dir / "driver.log").read_text())

    def test_efm_high_interrupt_leaves_scratch(self):
        with mock.patch.object(efm, "check_available"), \
                mock.patch.object(execute, "run_dynamical_sdp", side_effect=KeyboardInterrupt), \
                mock.patch.object(execute, "job_seconds_left", return_value=10 ** 6):
            with self.assertRaises(KeyboardInterrupt):
                self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10,
                              efm_settings={"low": False, "high": True})
        self.assertTrue((self.tmp / "scratch" / "run" / "step_2" / "out" / "out.txt").is_file())

    def test_efm_disabled(self):
        with mock.patch.object(efm, "check_available") as check:
            _, _, res = self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10,
                                      efm_settings={"low": False, "high": False})
        check.assert_not_called()
        self.assertEqual(res["status"], "converged")
        self.assertFalse((self.dir / "efm").exists())

    def test_efm_requires_the_endpoint_to_reach_its_run_gap(self):
        end = replace(optimal("-1.1e-5", "-1.2e-5"), gap="1e-6")
        with mock.patch.object(skydive.Run, "efm_stage") as stage:
            _, _, res = self.run_loop([end], 3)
        stage.assert_not_called()
        self.assertEqual(res["status"], "converged")
        self.assertEqual(res["endpoint_efm"], [])
        self.assertIn("target 1e-6): no EFM", (self.dir / "driver.log").read_text())

    def test_efm_high_skipped_when_not_below_the_run_s_threshold(self):
        """[efm] gap not below the run's own stopping threshold (1e-6 here): no further solve, the low EFM stands,
        a line in driver.log and efm/high-skipped.txt, and the scratch is cleared as always."""
        calls, p1, p2 = self.efm_calls()
        orig = inputs.efm_options

        def no(*a, **k):
            raise AssertionError("solved again")
        with p1, p2, mock.patch.object(skydive.inputs, "efm_options",
                                       lambda run: {**orig(run), "high": True, "gap": "1e-6"}), \
                mock.patch.object(skydive.execute, "run_dynamical_sdp", no), \
                mock.patch.object(skydive.pmp, "generate", no):
            _, seen, res = self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10)
        self.assertEqual(res["status"], "converged")
        self.assertEqual([c["name"] for c in calls], ["low-785bits-step2", "clear"])
        line = "efm: the high-precision gap 1e-6 is not below the run's gap threshold 1e-6, so no further solve"
        self.assertIn(line, (self.dir / "driver.log").read_text())
        self.assertIn(line, (self.dir / "efm" / "high-skipped.txt").read_text())

    def test_efm_high_continues_on_the_step_s_own_sdps(self):
        """No mixed precision, [efm] high with a gap below the one the Skydive stopped at: the end's call goes on
        at the same precision on step 2's own SDPs and checkpoint (no generator, no pmp2sdp), to [efm] gap with
        the gap upper limit below it; then its EFM; the scratch is cleared after both EFMs."""
        calls, p1, p2 = self.efm_calls()
        orig = inputs.efm_options
        solved = []

        def solver(site, node, procs, center, neighbors, out, ck, sopt, dopt, st, log, program=None):
            solved.append({"center": center, "exists": center.parent.parent.exists(),   # step_2's scratch, kept
                           "threshold": sopt["dualityGapThreshold"],
                           "limit": st["gap_upper_limit"], "precision": sopt["precision"], "ck": ck})
            calls.append({"name": "continue"})
            out.mkdir(parents=True, exist_ok=True)
            (out / "out.txt").write_text("primalError = 1e-50;\ndualError = 1e-50;\n")
            return 0

        def no(*a, **k):
            raise AssertionError("generated again")
        with p1, p2, mock.patch.object(efm, "check_available"), mock.patch.object(skydive.inputs, "efm_options",
                                       lambda run: {**orig(run), "high": True, "gap": "1e-40"}), \
                mock.patch.object(skydive.execute, "run_dynamical_sdp", solver), \
                mock.patch.object(skydive.execute, "read_dive", lambda out, code, log=None: optimal("-1e-41", "-2e-41")), \
                mock.patch.object(skydive.pmp, "generate", no), mock.patch.object(skydive.execute, "build_sdps", no), \
                mock.patch.object(skydive.execute, "job_seconds_left", lambda: 10 ** 6):
            _, seen, res = self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10)
        self.assertEqual(res["status"], "converged")
        self.assertEqual(len(seen), 2)                       # the Skydive's own calls; the continuation is not a step
        self.assertEqual([c["name"] for c in calls], ["low-785bits-step2", "continue", "high-785bits", "clear"])
        s = solved[0]
        self.assertEqual((s["center"], s["exists"], s["threshold"], skydive.frac(s["limit"]), s["precision"]),
                         (self.dir.parent / "scratch" / "run" / "step_2" / "sdp" / "c", True, "1e-40",
                          skydive.frac("1e-41"), 785))
        self.assertEqual(json.loads((self.dir / "efm" / "high-785bits" / "solve.json").read_text())["generated"], False)

    def test_efm_high_after_the_certifying_solve(self):
        """[efm] high with mixed precision: the 785-bit call that decides the end keeps the run's threshold (lowered,
        it stepped instead of ending), then it is continued to [efm] gap on its own SDPs and checkpoint,
        nothing generated; its EFM is efm/high-785bits."""
        calls, p1, p2 = self.efm_calls()
        orig = inputs.efm_options
        solved = []

        def solver(site, node, procs, center, neighbors, out, ck, sopt, dopt, st, log, program=None):
            solved.append(sopt["dualityGapThreshold"])
            calls.append({"name": "continue"})
            out.mkdir(parents=True, exist_ok=True)
            (out / "out.txt").write_text("primalError = 1e-50;\ndualError = 1e-50;\n")
            return 0
        with p1, p2, mock.patch.object(efm, "check_available"), mock.patch.object(skydive.inputs, "efm_options",
                                       lambda run: {**orig(run), "high": True, "gap": "1e-40"}), \
                mock.patch.object(skydive.execute, "run_dynamical_sdp", solver), \
                mock.patch.object(skydive.execute, "read_dive", lambda out, code, log=None: optimal("-1e-41", "-2e-41")), \
                mock.patch.object(skydive.execute, "job_seconds_left", lambda: 10 ** 6):
            _, seen, res = self.run_loop([stepped(1), stepped(2), optimal("-1.1e-11", "-1.2e-11"),
                                          optimal("-1.1e-11", "-1.2e-11")], 10, mixed=True)
        self.assertEqual(res["status"], "converged")
        self.assertEqual(len(seen), 4)
        self.assertEqual(seen[3][2]["gap_threshold"], seen[2][2]["gap_threshold"])   # the run's own, not 1e-40
        self.assertEqual(solved, ["1e-40"])
        self.assertEqual([c["name"] for c in calls],
                         ["low-512bits-step3", "low-785bits-step3", "continue", "high-785bits", "clear"])

    def test_mixed_precision_ends_at_full(self):
        """Mixed precision (Ising Lambda 11: 785 bits; gap upper limit 0.1): 512 bits from the start, not lowered
        at the made-up gap 2; an optimal call at 512 bits decides nothing: the same point at 785 bits, with the same
        BFGS state, decides."""
        _, seen, res = self.run_loop([stepped(1), stepped(2), optimal("-1.1e-11", "-1.2e-11"),
                                      optimal("-1.1e-11", "-1.2e-11")], 10, mixed=True)
        self.assertEqual([st["precision"] for _, _, st in seen], [512, 512, 512, 785])
        self.assertEqual(seen[3][1], seen[2][1])
        self.assertEqual(seen[3][2]["prev_hessian"], seen[2][2]["prev_hessian"])
        self.assertEqual((res["status"], res["reason"], res["steps"]), ("converged", "allowed", 3))
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([(l["step"], l["precision"], l["precision_next"]) for l in lines],
                         [(1, 512, 512), (2, 512, 512), (3, 512, 785), (3, 785, 785)])
        self.assertEqual((lines[0].get("first_call"), lines[1].get("first_call"), lines[1]["call_iterations"]),
                         (True, None, 100))
        self.assertIn("optimal at 512 bits", lines[2]["precision_note"])
        self.assertTrue((self.dir / "steps" / "3-512bits").is_dir())

    def run_with_spectra(self, dives, **options):
        """Real EFM arithmetic on a small PMP, one polynomial (t-a)^2 after contracting with y."""
        def solve_files(nsv, out, bits):
            block = Path(nsv.read_text().strip("\0"))
            a = skydive.frac({512: "0.5", 785: "0.8", 1024: "1.2"}[bits])
            obj = block.with_name(f"objective-{bits}.json")
            norm = block.with_name("normalization.json")
            obj.write_text('{"objective": ["0", "-1"]}')
            norm.write_text('{"normalization": ["1", "0"]}')
            p0 = [skydive.decimal_text(a * a - skydive.frac("0.25")), skydive.decimal_text(-2 * a), "1"]
            block.write_text(json.dumps({"PositiveMatrixWithPrefactorArray": [
                {"DampedRational": {"base": "0.5", "constant": "1", "poles": []}, "polynomials": [[[p0, ["1"]]]]}]}))
            nsv.write_text("".join(f"{p}\0" for p in [obj, norm, block]))
            (out / "y.txt").write_text("1 1\n0.25\n")
            with efm.mp.workdps(80):
                pts = efm.sample_points(3)
                weights = efm.lagrange_at(pts, [efm.mpf(skydive.decimal_text(a))])
                (out / "x_0.txt").write_text("3 1\n" + "".join(f"{weights[k, 0] / efm.mpf('0.5') ** t}\n"
                                                               for k, t in enumerate(pts)))

        def candidates(site, node, argv, procs, cpus, mem_mb, mpi, log, hosts):
            argv[argv.index("-o") + 1].write_text('[{"zeros": [{"zero": "1"}]}]')
            return SimpleNamespace(wait=lambda: 0)

        shutil.copy(EXAMPLE, self.dir / "run.toml")
        (self.dir / "model.json").write_text("{}")
        with mock.patch.object(execute, "launch", side_effect=candidates):
            return self.run_loop(dives, 3, mixed=True, by_call=True, solve_files=solve_files, **options)

    @unittest.skipIf(efm.mpmath is None, "mpmath not available")
    def test_full_precision_recalculation_can_step_to_another_endpoint(self):
        end = replace(optimal("-1.1e-11", "-1.2e-11"), gap="1e-12")
        _, seen, res = self.run_with_spectra([end, stepped(1), end])
        self.assertEqual([(x["deltaSig"], s["precision"]) for _, x, s in seen],
                         [("0.519", 512), ("0.519", 785), ("0.5191", 785)])
        self.assertEqual((res["status"], res["x"][0]), ("converged", "0.5191"))
        ref, = res["endpoint_efm"]
        self.assertEqual(ref["solve"]["x"], res["x"])
        cli.write_summary(self.dir)
        md = (self.dir / "summary.md").read_text()
        self.assertIn("spin (endpoint, low-785bits-step2;", md)
        self.assertIn("| rep1+ | 0 | 3.8 |", md)
        self.assertNotIn("| rep1+ | 0 | 3.5 |", md)

    @unittest.skipIf(efm.mpmath is None, "mpmath not available")
    def test_repeat_endpoint_finishing_at_the_same_record(self):
        dive = replace(optimal("-1.1e-11", "-1.2e-11"), gap="1e-12")
        problem, seen, result = self.run_with_spectra([dive, stepped(1), dive])
        run = skydive.Run(problem, self.site, self.node, self.dir)
        step, point, state = seen[-1]
        first, = result["endpoint_efm"]
        stages = self.dir / "efm"
        original = stages / first["stage"]
        saved = (original / "spectrum.json").read_bytes()
        center = Path(first["solve"]["center_nsv"])

        def minima(site, node, argv, *args, **kwargs):
            shutil.copy(original / "minima.json", argv[argv.index("-o") + 1])
            return SimpleNamespace(wait=lambda: 0)

        def spectra():
            return run.efm_at_end(point, dive, state, 4, step, center.parents[2], center)

        with mock.patch.object(execute, "launch", side_effect=minima):
            with mock.patch.object(efm, "markdown", side_effect=OSError("interrupted report")):
                self.assertEqual(spectra(), [])
            retry = f"{first['stage']}-record3"
            self.assertFalse((stages / retry / "spectrum.json").exists())
            for attempt in (2, 3):
                refs = spectra()
                ref, = refs
                self.assertEqual(ref["stage"], f"{retry}-{attempt}")
                self.assertEqual(ref["solve"], first["solve"])
                run.finish("converged", "allowed", point, step, dive=dive, endpoint_efm=refs)
                cli.write_summary(self.dir)
                self.assertIn(f"(endpoint, {ref['stage']};", (self.dir / "summary.md").read_text())
        self.assertEqual((original / "spectrum.json").read_bytes(), saved)

    @unittest.skipIf(efm.mpmath is None, "mpmath not available")
    def test_summary_uses_the_confirmed_solve_and_its_own_stricter_spectrum(self):
        p = inputs.load(EXAMPLE)
        state = skydive.start_state(p)
        x = "0.5190000000000000000000000000001"
        other_x = "0.5190000000000000000000000000002"
        self.assertEqual(float(x), float(other_x))
        state["x"]["deltaSig"] = x
        step = replace(stepped(1), ext_step=[skydive.decimal_text(skydive.frac(other_x) - skydive.frac(x)), "0", "0"])
        low = replace(optimal("-1.1e-11", "-1.2e-11"), gap="1e-12")
        high = optimal("-1e-42", "-2e-42")
        _, _, result = self.run_with_spectra([low, step, low, high], state=state,
                                             efm_settings={"high": True, "precision": 1024, "gap": "1e-40"})

        def summary():
            cli.write_summary(self.dir)
            return (self.dir / "summary.md").read_text()

        stages = self.dir / "efm"
        provisional_path = stages / "low-512bits-step1" / "spectrum.json"
        confirmed_path = stages / "low-785bits-step2" / "spectrum.json"
        strict_path = stages / "high-1024bits" / "spectrum.json"
        provisional, confirmed, strict = [json.loads(f.read_text()) for f in
                                          (provisional_path, confirmed_path, strict_path)]
        for spec, bits, rec, at in [(provisional, 512, 1, x), (confirmed, 785, 3, other_x), (strict, 1024, 3, other_x)]:
            solve = spec["meta"]["solve"]
            self.assertEqual((solve["coords"], solve["x"], solve["precision"], solve["record"], solve["gap"]),
                             (p.coords, [at, "1.4", "0.956"], bits, rec, spec["gap"]))
            self.assertEqual(solve["parts"], Path(solve["pmp_nsv"]).read_text().strip("\0").split("\0"))
            self.assertEqual([Path(f).name for f in solve["out_files"]], ["out.txt", "y.txt", "x_0.txt"])
        self.assertEqual([s["rows"][0]["delta"] for s in (provisional, confirmed, strict)], ["3.5", "3.8", "4.2"])
        source = strict["meta"]["solve"]
        self.assertEqual(Path(confirmed["meta"]["solve"]["center_nsv"]).parent.parent.parent.name, "step_2")
        self.assertNotEqual(Path(source["parts"][0]).name, Path(confirmed["meta"]["solve"]["parts"][0]).name)
        self.assertEqual([r["stage"] for r in result["endpoint_efm"]], ["high-1024bits", "low-785bits-step2"])
        manual = stages / "manual-elsewhere" / "spectrum.json"
        manual.parent.mkdir()
        shutil.copyfile(provisional_path, manual)
        for f in (manual, provisional_path, confirmed_path):
            os.utime(f, (2000000000, 2000000000))
        self.assertIn("spin (endpoint, high-1024bits;", summary())

        for key, value in [("x", [x, "1.4", "0.956"]), ("coords", p.coords[::-1]),
                           ("parts", source["parts"][::-1]), ("pmp_nsv", confirmed["meta"]["solve"]["pmp_nsv"]),
                           ("out_files", provisional["meta"]["solve"]["out_files"]), ("gap", "1e-41")]:
            with self.subTest(key=key):
                wrong = {**strict, "meta": {**strict["meta"], "solve": {**source, key: value}}}
                strict_path.write_text(json.dumps(wrong))
                md = summary()
                self.assertIn("spin (endpoint, low-785bits-step2;", md)
                self.assertNotIn("| rep1+ | 0 | 4.2 |", md)
        confirmed_path.rename(confirmed_path.with_suffix(".saved"))
        md = summary()
        self.assertIn("No EFM spectrum for the confirmed endpoint.", md)
        self.assertIn("- low-512bits-step1", md)
        self.assertNotIn("Lowest zeros", md)

        # A legacy spectrum recorded from the retained endpoint itself has a pair of paths and a gap to check.
        result.pop("endpoint_efm")
        (self.dir / "result.json").write_text(json.dumps(result))
        self.assertNotIn("Lowest zeros", summary())
        confirmed["meta"].pop("solve")
        confirmed_path.write_text(json.dumps(confirmed))
        self.assertIn("spin (endpoint, low-785bits-step2;", summary())
        confirmed["meta"]["pmp"] = provisional["meta"]["pmp"]
        confirmed_path.write_text(json.dumps(confirmed))
        self.assertNotIn("Lowest zeros", summary())

    def left(self, n):
        d = stepped(n)
        d.find_minimum = True
        return d

    def test_enable_mixed_on_resume_checks_the_first_low_calls(self):
        """A fixed-precision history does not turn the first low call into a healthy full call or a return."""
        for first in (True, False):
            with self.subTest(first=first):
                self.setUp()
                p, _, _ = self.run_loop([stepped(1), stepped(2)], 2)
                p.run["skydive"]["mixed_precision"] = True
                n = 3 if first else 4
                dives = ([] if first else [stepped(3)]) + [self.left(n), stepped(n)]
                _, seen, _ = self.run_loop(dives, n, self.place_resume(p), mixed=True, by_call=True, resume=True)
                self.assertEqual(len(seen), len(dives))
                low, full = seen[-2:]
                self.assertEqual((low[0], full[0]), (n, n))
                self.assertEqual((low[2]["precision"], full[2]["precision"]), (512, 785))
                self.assertEqual(low[1], full[1])
                self.assertEqual(self.loaded[-2:], [n - 1, n - 1])
                rows = cli.records(self.dir)
                self.assertEqual([r["precision_state"] for r in rows[-2:]], ["confirm", "high"])
                self.assertEqual(skydive.precision.returns(rows, 785), [])

    def test_resume_confirm_with_a_new_full_precision(self):
        """The same point, previous generation and BFGS, with today's full precision."""
        p = inputs.load(EXAMPLE)
        p.run["skydive"]["mixed_precision"] = True
        with self.assertRaises(InterruptedError):
            self.run_loop([stepped(1), stepped(2), self.left(3)], 3, mixed=True, keep=1, interrupt=(3, "after"))
        before = cli.records(self.dir)
        (self.dir / "steps/3/dynamical_sdp.out").write_text("low")
        p.numerics["solver_precision"] = 1024
        state = self.place_resume(p)
        _, seen, _ = self.run_loop([stepped(3)], 3, state, mixed=True, keep=1, by_call=True, resume=True, full=1024)
        [(n, x, st)] = seen
        self.assertEqual((n, list(x.values())), (3, before[-1]["x"]))
        self.assertEqual(st["precision"], 1024)
        self.assertEqual(st["prev_gradient"], before[1]["gradient"])
        self.assertEqual(self.loaded, [2])
        self.assertEqual(cli.records(self.dir)[:-1], before)
        self.assertEqual((self.dir / "steps/3-512bits/dynamical_sdp.out").read_text(), "low")

    def test_mixed_resume_keeps_full_states_and_caps_old_choices(self):
        p, _, _ = self.run_loop([stepped(1)], 1, mixed=True)
        [row] = cli.records(self.dir)
        for state, bits, full, want in (("locked", 785, 1024, 1024), ("high", 785, 640, 640),
                                        ("low", 768, 640, 640), ("low", 512, 1024, 512),
                                        (None, 785, 1024, 785), (None, 785, 640, 640)):
            saved = dict(row, precision_next=bits, precision_state=state)
            if state is None:
                del saved["precision_state"]
            p.numerics["solver_precision"] = full
            restored = skydive.resume_state(p, self.dir, hot=True, lines=[saved])
            self.assertEqual(restored["bfgs"]["precision"], want)

    def test_repeated_confirmation_keeps_both_low_logs(self):
        logs = self.dir / "steps/3"
        for label in ("first", "second"):
            skydive.journal.append_record(self.dir, dict(step=3, precision=512, precision_state="confirm", verdict="stepped"))
            logs.mkdir(parents=True)
            (logs / "marker").write_text(label)
            skydive.journal.archive_low_logs(self.dir, 3, 512)
            self.assertFalse(logs.exists())
            skydive.journal.append_record(self.dir, dict(step=3, precision=785, verdict="aborted"))
        self.assertEqual((self.dir / "steps/3-512bits/marker").read_text(), "first")
        self.assertEqual((self.dir / "steps/3-512bits-record3/marker").read_text(), "second")

    def test_retry_after_raising_full_precision(self):
        """A second rejection must not restore the previous run's full precision."""
        dives = self.retry_dives()
        dives[1].gap = "0"  # lock at the original full precision before landing
        opts = dict(mixed=True, jumps=True, by_call=True, keep=1)
        p, _, _ = self.run_loop(dives[:3], 3, **opts)
        self.assertEqual(cli.records(self.dir)[1]["precision_state"], "locked")
        p.numerics["solver_precision"] = 1024
        _, seen, _ = self.run_loop(dives[3:5], 5, self.place_resume(p), resume=True, full=1024, **opts)
        self.assertEqual([st["precision"] for _, _, st in seen], [1024, 1024])
        self.assertEqual(self.loaded, [2, 2])

    def test_refine_fixed_optimum_at_new_full_precision(self):
        p = inputs.load(EXAMPLE)
        p.run["skydive"]["mixed_precision"] = True
        p.numerics["solver_precision"] = 1024
        row = dict(step=1, x=p.run["skydive"]["start"], verdict="optimal", precision=785, iterations=77)
        state = skydive.resume_state(p, self.dir, hot=True, lines=[row])
        self.assertEqual(skydive.call_precision(p, state["bfgs"]), 1024)

    def test_mixed_precision_confirmed(self):
        """findMinimumQ changing at 512 bits: step 3 again at 785 bits, at the same point with the same BFGS state,
        from generation 2 (the one before it); it changes there too: the path's, not the precision's; 512 bits again
        from step 4, which starts from the full precision call's step and generation."""
        _, seen, _ = self.run_loop([stepped(1), stepped(2), self.left(3), self.left(3), stepped(4)], 4, mixed=True,
                                   by_call=True)
        self.assertEqual([(n, st["precision"]) for n, _, st in seen], [(1, 512), (2, 512), (3, 512), (3, 785), (4, 512)])
        self.assertEqual(seen[3][1], seen[2][1])
        self.assertEqual(seen[3][2]["prev_hessian"], seen[2][2]["prev_hessian"])
        self.assertEqual(self.loaded, [None, 1, 2, 2, 3])
        self.assertTrue((self.dir / "steps" / "3-512bits").is_dir())
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["precision_state"] for l in lines], ["low", "low", "confirm", "low", "low"])
        self.assertIn("left the allowed region): the same call again at full precision", lines[2]["precision_note"])
        self.assertIn("confirmed at full precision", lines[3]["precision_note"])

    def test_mixed_precision_back_down(self):
        """findMinimumQ changing at 512 bits but not at 785: the precision's; full precision until 3 healthy calls
        at full in a row (the confirming call and steps 4, 5), then 512 bits again: the checkpoint is converted down
        before step 6 (Run.step's match_checkpoint, not called here)."""
        _, seen, _ = self.run_loop([stepped(1), stepped(2), self.left(3), stepped(3), stepped(4), stepped(5),
                                    stepped(6)], 6, mixed=True, by_call=True)
        self.assertEqual([st["precision"] for _, _, st in seen], [512, 512, 512, 785, 785, 785, 512])
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["precision_state"] for l in lines], ["low", "low", "confirm", "high", "high", "low", "low"])
        self.assertIn("back to 512 bits (return 1 of 2)", lines[5]["precision_note"])

    def test_mixed_precision_resume_confirm(self):
        """A job ended after a record in state confirm: the resume does that call again at the same point with the
        state of the step before it, at full precision, from the generation kept for the record before it."""
        from bootlab import cli
        self.run_loop([stepped(1), stepped(2), self.left(3), stepped(3), stepped(4)], 4, mixed=True, by_call=True)
        lines = (self.dir / "solves.jsonl").read_text().splitlines()
        (self.dir / "solves.jsonl").write_text("\n".join(lines[:3]) + "\n")
        s = skydive.resume_state(inputs.load(EXAMPLE), self.dir, hot=True)
        self.assertEqual((s["n"], s["x"]["deltaSig"], s["bfgs"]["precision"]), (2, "0.5192", 785))
        self.assertEqual(s["bfgs"]["prev_hessian"][0], "2")
        self.assertEqual(skydive.resume_checkpoint_record(cli.records(self.dir)), (2, False))

    def test_mixed_precision_aborted(self):
        """Aborted at 512 bits: again at 785; aborted there too: the run ends unfinished (failures end the run)."""
        ab = execute.Dive("aborted", "maxIterations exceeded", call_iterations=7)
        ab2 = execute.Dive("aborted", "maxIterations exceeded", call_iterations=7)
        _, seen, res = self.run_loop([stepped(1), stepped(2), ab, ab2], 4, mixed=True, by_call=True)
        self.assertEqual([st["precision"] for _, _, st in seen], [512, 512, 512, 785])
        self.assertEqual(res["status"], "unfinished")
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["precision_state"] for l in lines], ["low", "low", "confirm", "locked"])

    def test_mixed_precision_off(self):
        """Without mixed_precision: the problem's precision at every call, no precision_next."""
        _, seen, _ = self.run_loop([stepped(1), stepped(2)], 2)
        self.assertEqual([st["precision"] for _, _, st in seen], [785, 785])
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([("precision_next" in l, l["precision"]) for l in lines], [(False, 785), (False, 785)])

    def test_large_steps(self):
        """Large steps (alpha 0.05, a straight path): step 2 sends the next point 8 steps ahead and 8 dx as the BFGS
        step; step 3 took 30 iterations after it (over 13.5): 1 step for 2 calls; then 8 again. The records keep
        the solver's step; a resume goes on 8 steps ahead of the last point."""
        d = [jumped(1, 100), jumped(2, 103), jumped(3, 133), jumped(4, 136), jumped(5, 139), jumped(6, 142)]
        _, seen, res = self.run_loop(d, 6, jumps=True)
        self.assertEqual([s[1]["deltaSig"] for s in seen], ["0.519", "0.5191", "0.5199", "0.52", "0.5201", "0.5209"])
        self.assertEqual(seen[2][2]["prev_step"], ["0.0008", "0", "0"])
        self.assertEqual(seen[3][2]["prev_step"], ["1e-4", "0", "0"])
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["jump"] for l in lines], [1, 8, 1, 1, 8, 8])
        self.assertIn("30 iterations after a step 8 times ahead", lines[2]["jump_note"])
        self.assertEqual([l["ext_step"][0] for l in lines], ["1e-4"] * 6)
        self.assertEqual(res["x"], ["0.5217", "1.4", "0.956"])
        s = skydive.resume_state(inputs.load(EXAMPLE), self.dir, hot=True)
        self.assertEqual((s["x"]["deltaSig"], s["bfgs"]["prev_step"][0]), ("0.5217", "0.0008"))

    def test_large_steps_go_back(self):
        """A jump of 8 that leaves the allowed region (findMinimumQ false to true): back to the point before the
        jump and 4 steps ahead instead, then 2, then 1; the 1-step retry that leaves it too is a normal step and
        the run goes on; each retry loads the generation kept for the step before the jump. A resume on the last
        record goes to the same point."""
        d = [jumped(1, 100), jumped(2, 103), jumped(3, 133), jumped(4, 136), jumped(5, 139), jumped(6, 142),
             jumped(7, 145)]
        for k in (2, 3, 4, 5):
            d[k].find_minimum = True
        _, seen, res = self.run_loop(d, 7, jumps=True)
        self.assertEqual([s[1]["deltaSig"] for s in seen],
                         ["0.519", "0.5191", "0.5199", "0.5195", "0.5193", "0.5192", "0.52"])
        self.assertEqual([s[2]["prev_step"] for s in seen[2:6]],
                         [["0.0008", "0", "0"], ["0.0004", "0", "0"], ["0.0002", "0", "0"], ["1e-4", "0", "0"]])
        self.assertEqual(self.loaded[2:], [2, 2, 2, 2, 3])
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["step"] for l in lines], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([l["jump"] for l in lines], [1, 8, 4, 2, 1, 8, 1])
        self.assertEqual([l.get("jump_retry") for l in lines[2:5]],
                         [{"m": m, "step": 2, "record": 2} for m in (4, 2, 1)])
        self.assertIn("back: m = 8 -> 4 (left the allowed region)", lines[2]["jump_note"])
        self.assertIn("back: m = 4 -> 2", lines[3]["jump_note"])
        self.assertIn("back: m = 2 -> 1", lines[4]["jump_note"])
        self.assertNotIn("jump_retry", lines[5])
        self.assertEqual(res["status"], "unfinished")       # max steps: no stop from the large steps
        self.assertIn("back to the point before the jump: 4 steps ahead of step 2",
                      (self.dir / "driver.log").read_text())
        sj = (self.dir / "solves.jsonl").read_text().splitlines()
        (self.dir / "solves.jsonl").write_text("\n".join(sj[:3]) + "\n")
        s = skydive.resume_state(inputs.load(EXAMPLE), self.dir, hot=True)
        self.assertEqual((s["n"], s["x"]["deltaSig"], s["bfgs"]["prev_step"][0], s["bfgs"]["total_iterations"]),
                         (3, "0.5195", "0.0004", 133))

    def retry_dives(self, prior_confirm=False):
        first, source = jumped(1, 100), jumped(2, 103)
        first.navigator, source.navigator = "1e-3", "2e-3"
        first.find_minimum = source.find_minimum = False
        provisional = jumped(20, 0)
        provisional.find_minimum = True
        provisional.ext_step = ["0", "0", "1e-4"]
        rejected = [jumped(n, 0) for n in (3, 4, 5)]
        for dive in rejected:
            dive.find_minimum = True
            dive.alpha_d = "0"    # a rejected call supplies no direction or BFGS inputs
            dive.seconds = {"dive": 60}
        single, after = jumped(6, 0), jumped(7, 0)
        single.find_minimum, after.find_minimum = True, False
        if prior_confirm:
            dives = [first, provisional, source, *rejected, single, after]
        else:
            confirmed = jumped(60, 0)
            confirmed.find_minimum = True
            dives = [first, source, *rejected, single, confirmed, after]
        total = 97
        for dive in dives:
            total += 11 if dive is provisional else 3
            dive.iterations = total
        return dives

    def test_jump_replay_at_each_record_boundary(self):
        """Resume before and after each rejection is written, and around the one-step retry's record."""
        for keep in (1, 2):
            for prior_confirm in (False, True):
                options = dict(mixed=True, jumps=True, by_call=True, keep=keep, track="1",
                               boundary=True, when_allowed=True)
                dives = self.retry_dives(prior_confirm)
                source = 3 if prior_confirm else 2
                self.setUp()
                p, whole, _ = self.run_loop(dives, 7, **options)
                expected_records = cli.records(self.dir)
                generations, rank_data = self.loaded, self.rank_data
                attempts = whole[source:source + 4]
                self.assertEqual([x["deltaSig"] for _, x, _ in attempts], ["0.5199", "0.5195", "0.5193", "0.5192"])
                self.assertEqual([st["precision"] for _, _, st in attempts], [785 if prior_confirm else 512] * 4)
                self.assertEqual(generations[source:source + 4], [2] * 4)
                self.assertTrue(all(st["boundary_direction"] is None for _, _, st in attempts))
                self.assertEqual([st["prev_gradient"][0] for _, _, st in attempts], ["2"] * 4)
                self.assertEqual([r["jump_retry"] for r in expected_records[source:source + 3]],
                                 [{"m": m, "step": 2, "record": source} for m in (4, 2, 1)])
                self.assertTrue(all("precision_state" not in l for l in expected_records[source:source + 3]))
                if not prior_confirm:     # m = 1 can confirm just like a normal single step
                    self.assertEqual(expected_records[source + 3]["precision_state"], "confirm")
                    self.assertEqual(whole[source + 4][2]["total_iterations"], dives[source + 3].iterations)

                cut_records = [*range(source + 1, source + 5)]
                if prior_confirm:
                    cut_records.append(2)
                for ordinal in cut_records:
                    for edge in ("before", "after"):
                        with self.subTest(keep=keep, prior_confirm=prior_confirm, record=ordinal, edge=edge):
                            self.setUp()
                            with self.assertRaises(InterruptedError):
                                self.run_loop(dives, 7, interrupt=(ordinal, edge), **options)
                            prefix = ordinal - (edge == "before")
                            if generations[prefix] == 2:
                                self.assertTrue((self.dir / "checkpoint" / "kept" / str(source)).is_dir())
                            self.assertEqual(cli.resume_layout(self.dir, self.site)["generation"], generations[prefix])
                            state = self.place_resume(p)
                            _, rest, _ = self.run_loop(dives[prefix:], 7, state, **options)
                            self.assertEqual(rest, whole[prefix:])
                            self.assertEqual(self.loaded, generations[prefix:])
                            self.assertEqual(self.rank_data, rank_data[prefix:])
                            self.assertEqual(cli.records(self.dir), expected_records)

    def test_first_jump_abort_keeps_source_until_landing(self):
        """An unfinished m=8 call can still be rejected after a hot resume."""
        opts = dict(jumps=True, by_call=True, keep=1)
        dives = self.retry_dives()
        abort = execute.Dive("aborted", "maxIterations exceeded", call_iterations=0, seconds={"dive": 60})
        p, _, _ = self.run_loop([*dives[:2], abort], 6, **opts)
        original = self.rank_data[2]
        for last in (3, 4):
            self.assertEqual({f.name for f in (self.dir / "checkpoint/kept").iterdir()}, {"2", str(last)})
            resumed = self.place_resume(p)
            self.assertEqual(resumed["x"]["deltaSig"], "0.5199")
            if last == 3:
                self.run_loop([abort], 6, resumed, **opts)
        self.run_loop(dives[2:6], 6, resumed, **opts)
        self.assertEqual(self.loaded, [4, 2, 2, 2])
        self.assertEqual(self.rank_data[1:], [original] * 3)
        self.assertEqual({f.name for f in (self.dir / "checkpoint/kept").iterdir()}, {"8"})

    def test_unsettled_jump_layout_change_does_not_delete_the_source(self):
        p, _, _ = self.run_loop(self.retry_dives(), 2, jumps=True, by_call=True, keep=1)
        before = self.resume_files()
        other = replace(self.node, node_type="other")
        r = skydive.Run(p, self.site, other, self.dir)
        with self.assertRaisesRegex(SystemExit, "record 2.*layout"):
            cli.place_checkpoint(r, self.dir, 4)
        self.assertEqual(self.resume_files(), before)

    def test_disable_large_steps_finishes_pending_jump_without_new_jumps(self):
        """Turning off proposals cannot bypass the rejection of an already committed move."""
        for cut in (2, 3, 4, 5):
            with self.subTest(cut=cut):
                self.setUp()
                dives = self.retry_dives()
                p, _, _ = self.run_loop(dives[:cut], cut, jumps=True, by_call=True, keep=1)
                old = (self.dir / "solves.jsonl").read_bytes()
                p.run["skydive"]["large_steps"] = False
                state = self.place_resume(p)
                _, seen, _ = self.run_loop(dives[cut:7], 7, state, by_call=True, keep=1)
                self.assertEqual([x["deltaSig"] for _, x, _ in seen],
                                 ["0.5199", "0.5195", "0.5193", "0.5192", "0.5193"][cut - 2:])
                self.assertEqual(self.loaded, [2] * (6 - cut) + [3])
                self.assertTrue((self.dir / "solves.jsonl").read_bytes().startswith(old))
                rows = skydive.read_records(self.dir, problem=p)
                self.assertEqual([r["jump_retry"] for r in rows[2:5]],
                                 [{"m": m, "step": 2, "record": 2} for m in (4, 2, 1)])
                self.assertTrue(all("jump" not in r for r in rows[5:]))

    def test_failed_jump_retry_is_resumed_from_the_source(self):
        options = dict(mixed=True, jumps=True, by_call=True, keep=1, track="1", boundary=True, when_allowed=True)
        dives = self.retry_dives()
        p, whole, _ = self.run_loop(dives, 7, **options)
        generations, rank_data = self.loaded, self.rank_data
        aborted = execute.Dive("aborted", "maxIterations exceeded", call_iterations=11, seconds={"dive": 60})
        for failure in (aborted, execute.StepFailed("pmp2sdp exit 1")):
            for index in (3, 4, 5):    # the retries at m = 4, 2 and 1
                with self.subTest(failure=failure, index=index):
                    self.setUp()
                    _, _, result = self.run_loop([*dives[:index], failure], 7, **options)
                    self.assertEqual(result["status"], "unfinished" if failure is aborted else "failed")
                    records = cli.records(self.dir)
                    self.assertEqual(records[-1]["verdict"], "aborted")
                    self.assertNotIn("precision_state", records[-1])
                    self.assertNotIn("jump_retry", records[-1])
                    spent = 11 if failure is aborted else 0
                    if spent:
                        self.assertEqual(records[-1]["iterations"], dives[index - 1].iterations + spent)
                    state = self.place_resume(p)
                    self.assertEqual((state["n"], state["x"], state["bfgs"]["prev_gradient"]),
                                     (index, whole[index][1], ["2", "0", "0"]))
                    rest = [replace(d, iterations=d.iterations + spent) for d in dives[index:]]
                    _, resumed, _ = self.run_loop(rest, 7, state, **options)
                    self.assertEqual(resumed, [(n, x, {**st, "total_iterations": st["total_iterations"] + spent})
                                               for n, x, st in whole[index:]])
                    self.assertEqual(self.loaded, generations[index:])
                    self.assertEqual(self.rank_data, rank_data[index:])

    def test_legacy_jump_retry_beats_confirm_and_aborted_checkpoint(self):
        options = dict(mixed=True, jumps=True, by_call=True, keep=2, track="1", boundary=True, when_allowed=True)
        dives = self.retry_dives()
        p, _, _ = self.run_loop(dives, 3, **options)
        aborted = execute.Dive("aborted", "maxIterations exceeded", call_iterations=11)
        with self.assertRaises(InterruptedError):    # the abort's kept generation is still on disk
            self.run_loop([aborted], 7, self.place_resume(p), interrupt=(4, "after"), **options)
        ck = self.dir / "checkpoint"
        self.assertEqual(execute.generation(ck), 3)
        lines = cli.records(self.dir)
        lines[2]["jump_retry"].pop("record")
        for line in lines[2:]:
            line.update(precision_state="confirm", precision_next=785)
        (self.dir / "solves.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
        state = self.place_resume(p)
        self.assertEqual(execute.generation(ck), 2)
        self.assertEqual((state["n"] + 1, state["x"]["deltaSig"], state["bfgs"]["precision"]), (4, "0.5195", 512))
        self.assertEqual(state["bfgs"]["total_iterations"], dives[2].iterations + 11)
        source = ck / "kept" / "2"
        source.rename(ck / "aside")     # older and active generations are still there
        before = self.resume_files()
        r = skydive.Run(p, self.site, self.node, self.dir)
        with self.assertRaisesRegex(SystemExit, "checkpoint for record 2"):
            cli.resume_layout(self.dir, self.site)
        with self.assertRaisesRegex(SystemExit, "checkpoint for record 2"):
            cli.place_checkpoint(r, self.dir, 4)
        self.assertEqual(self.resume_files(), before)
        (ck / "aside").rename(source)
        self.assertEqual(self.place_resume(p), state)

    def resume_files(self):
        ck = self.dir / "checkpoint"
        return ((self.dir / "solves.jsonl").read_bytes(),
                {p.relative_to(ck): p.read_bytes() for p in ck.rglob("*") if p.is_file()})

    def test_jump_resume_preserves_records_and_ranks(self):
        with self.assertRaises(InterruptedError):
            self.run_loop(self.retry_dives(), 7, mixed=True, jumps=True, by_call=True, interrupt=(3, "after"))
        p = inputs.load(EXAMPLE)
        r = skydive.Run(p, self.site, self.node, self.dir)
        for node, ppn in ((self.node, 2), (replace(self.node, cores=2), None),
                          (replace(self.node, node_type="other"), None),
                          (replace(self.node, hosts=["h-1", "h-2"]), 4)):
            with self.subTest(node=node, ppn=ppn):
                r.node = node
                before = self.resume_files()
                with self.assertRaisesRegex(SystemExit, "record 2.*layout"):
                    cli.place_checkpoint(r, self.dir, ppn)
                self.assertEqual(self.resume_files(), before)
        r.node = self.node
        rank = r.ck / "kept" / "2" / "checkpoint_2_3"
        rank.rename(rank.with_suffix(".aside"))
        before = self.resume_files()
        with self.assertRaisesRegex(SystemExit, "record 2.*missing checkpoint_2_3"):
            cli.place_checkpoint(r, self.dir, None)
        self.assertEqual(self.resume_files(), before)
        rank.with_suffix(".aside").rename(rank)
        log = self.dir / "solves.jsonl"
        lines = cli.records(self.dir)
        for bad in ({"m": 4, "step": 2, "record": 1}, {"m": 4, "step": 9}):
            log.write_text("".join(json.dumps(l) + "\n" for l in [*lines[:2], {**lines[2], "jump_retry": bad}]))
            before = self.resume_files()
            with self.assertRaisesRegex(SystemExit, "source record"):
                cli.place_checkpoint(r, self.dir, None)
            self.assertEqual(self.resume_files(), before)
        for m in (0, -1, True, 4.0, "4", 8, 2, 999):
            bad = dict(lines[2], jump_retry={"m": m, "step": 2, "record": 2})
            log.write_text("".join(json.dumps(l) + "\n" for l in [*lines[:2], bad]))
            before = self.resume_files()
            with self.assertRaisesRegex(SystemExit, "jump retry"):
                cli.place_checkpoint(r, self.dir, None)
            self.assertEqual(self.resume_files(), before)
        log.write_text("".join(json.dumps(l) + "\n" for l in lines))
        self.assertTrue(cli.place_checkpoint(r, self.dir, None))
        self.assertEqual(execute.generation(r.ck), 2)

    def test_live_jump_without_source_stops_before_record(self):
        keep = skydive.Run.keep_generation
        before = []

        def save(run, ppn, bits):
            keep(run, ppn, bits)
            if run.records() == 2:
                (run.ck / "kept" / "2").rename(run.ck / "aside")
                before.append(self.resume_files())

        with mock.patch.object(skydive.Run, "keep_generation", save), self.assertRaisesRegex(SystemExit, "record 2"):
            self.run_loop(self.retry_dives(), 7, jumps=True, by_call=True)
        self.assertEqual(self.resume_files(), before[0])
        self.assertEqual(len(self.loaded), 3)

    def test_jump_submit_checks_source_and_requested_nodes(self):
        p, _, _ = self.run_loop(self.retry_dives(), 3, jumps=True, by_call=True)
        p.run["exec"] = {"site": "lab"}
        args = SimpleNamespace(target=self.dir, resume=True, dry=False)
        site = replace(execute.load_site("lab", FIXTURES), runs=str(self.tmp), multinode={},
                       node_types={"h": {"hosts": ["h-*"], "physical_cores": 8}})
        before = self.resume_files()
        with mock.patch.object(inputs, "load", return_value=p), mock.patch.object(execute, "load_site", return_value=site), \
                mock.patch.object(execute, "site_launcher", return_value=("slurm", "")) as launcher, \
                mock.patch.object(cli.subprocess, "run", return_value=SimpleNamespace(stdout="h-1 allocated\n")) as run, \
                mock.patch.object(cli, "local_submit") as local:
            for hosts in (["other-1"], ["h-1", "h-2"]):
                p.run["resources"] = {"nodes": hosts}
                with self.assertRaises(SystemExit):
                    cli.cmd_submit(args)
            del p.run["resources"]
            kept = self.dir / "checkpoint" / "kept" / "2"
            kept.rename(kept.with_suffix(".aside"))
            with self.assertRaisesRegex(SystemExit, "record 2"):
                cli.cmd_submit(args)
            launcher.return_value = ("local", "")
            with mock.patch.object(cli, "here", return_value=self.node), self.assertRaisesRegex(SystemExit, "record 2"):
                cli.cmd_submit(args)
            kept.with_suffix(".aside").rename(kept)
            with mock.patch.object(cli, "here", return_value=replace(self.node, node_type="other")), \
                    self.assertRaisesRegex(SystemExit, "record 2.*layout"):
                cli.cmd_submit(args)
            local.assert_not_called()
            self.assertTrue(all(call.args[0][0] == "sinfo" for call in run.call_args_list))
            launcher.return_value = ("slurm", "")
            for hosts in (None, ["h-2"]):
                if hosts:
                    p.run["resources"] = {"nodes": hosts}
                cli.cmd_submit(args)
                cmd = run.call_args.args[0]
                self.assertEqual((cmd[0], cmd[cmd.index("-w") + 1]), ("sbatch", "h-2" if hosts else "h-1"))
        self.assertEqual(self.resume_files(), before)

    def test_jump_retry_optimal_at_low_precision_resumes_full_solve(self):
        """The provisional optimum keeps its checkpoint for the full solve and keeps the jump's source."""
        options = dict(mixed=True, jumps=True, by_call=True, keep=1)
        low, full = optimal("-1", "-2"), optimal("-1", "-2")
        low.iterations, full.iterations = 109, 112
        dives = [*self.retry_dives()[:3], low, full]
        p, whole, _ = self.run_loop(dives, 7, **options)
        generations, rank_data = self.loaded, self.rank_data
        self.setUp()
        with self.assertRaises(InterruptedError):
            self.run_loop(dives, 7, interrupt=(4, "after"), **options)
        self.assertTrue((self.dir / "checkpoint" / "kept" / "2").is_dir())
        path = self.dir / "checkpoint/kept/4/layout.json"
        original = path.read_bytes()
        path.write_text(json.dumps(dict(json.loads(original), precision=785)))
        before = self.resume_files()
        with self.assertRaisesRegex(SystemExit, "invalid checkpoint layout"):
            self.place_resume(p)
        self.assertEqual(self.resume_files(), before)
        path.write_bytes(original)
        _, resumed, _ = self.run_loop([full], 7, self.place_resume(p), **options)
        self.assertEqual(resumed, whole[-1:])
        self.assertEqual((self.loaded, self.rank_data), (generations[-1:], rank_data[-1:]))

    def test_large_steps_box(self):
        """8 steps ahead would leave the box (deltaSig <= 0.530): 1 step."""
        start = skydive.start_state(inputs.load(EXAMPLE))
        start["x"]["deltaSig"] = "0.5295"
        _, seen, _ = self.run_loop([jumped(1, 100), jumped(2, 103), jumped(3, 106)], 3, state=start, jumps=True)
        self.assertEqual([s[1]["deltaSig"] for s in seen], ["0.5295", "0.5296", "0.5297"])

    def test_large_steps_with_mixed_precision(self):
        """Both on: the 30 iterations after the large step do not send mixed precision to full (the large step
        has its own budget, jump.after_jump); 512 bits throughout."""
        d = [jumped(1, 100), jumped(2, 103), jumped(3, 133), jumped(4, 136), jumped(5, 139)]
        _, seen, _ = self.run_loop(d, 5, mixed=True, jumps=True)
        self.assertEqual([s[2]["precision"] for s in seen], [512] * 5)
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["jump"] for l in lines], [1, 8, 1, 1, 8])
        self.assertNotIn("precision_note", lines[2])

    def test_undecided_at_optimal(self):
        """Optimal with objectives of opposite signs: stopped, checkpoint/ kept as for unfinished, no endpoint/;
        a resume does the step again at the same point."""
        _, _, res = self.run_loop([stepped(1), optimal("2e-10", "-1e-9")], 10)
        self.assertEqual((res["status"], res["reason"], res["steps"]), ("stopped", "stopped: N undecided at optimal", 2))
        self.assertEqual((res["primal"], res["dual"], res["navigator"]), ("2e-10", "-1e-9", None))
        self.assert_checkpoint(2)
        self.assertFalse((self.dir / "endpoint").exists())
        s = skydive.resume_state(inputs.load(EXAMPLE), self.dir, hot=True)
        self.assertEqual((s["n"], s["x"]["deltaSig"]), (1, "0.5191"))

    def test_boundary_at_optimal(self):
        """Finding the boundary, optimal with objectives of opposite signs: converged on the boundary, N
        reported as 0 with n_bound = the gap (|N| <= gap), primal, dual, gap kept, endpoint/ kept, summary.md
        saying so."""
        from bootlab import cli
        full_step = ["4.1e-4", "0", "0"]
        _, seen, res = self.run_loop([replace(stepped(1), ext_step_plus=full_step),
                                     optimal("5.806e-21", "-0.708e-21")], 10, boundary=True)
        self.assertTrue(seen[1][2]["boundary_direction"])
        self.assertEqual((res["status"], res["reason"], res["steps"], res["navigator"]),
                         ("converged", "boundary", 2, "0"))
        self.assertEqual((res["primal"], res["dual"]), ("5.806e-21", "-0.708e-21"))
        self.assertEqual(res["n_bound"], res["gap"])
        self.assertEqual(skydive.read_records(self.dir)[0]["ext_step_plus"], full_step)
        self.assertEqual(res["position"], {"last_record": 2, "at_result": True, "moves": [
            {"from_record": 1, "to_record": 2, "from_step": 1, "to_step": 2,
             "ext_step_plus": full_step, "displacement": ["0.0001", "0", "0"]}]})
        self.assertTrue((self.dir / "endpoint" / "pmp" / "labels.json").exists())
        self.assertFalse((self.dir / "checkpoint").exists())
        (self.dir / "run.toml").write_text(EXAMPLE.read_text())
        cli.write_summary(self.dir)
        self.assertIn(f"- result: converged: on the boundary, |N| <= {res['gap']}",
                      (self.dir / "summary.md").read_text())
        self.assertIn("| 1 → 2 | deltaSig | 4.1e-4 | +1.00000000e-4 |", (self.dir / "summary.md").read_text())

    def test_boundary_uses_the_solver_calls_gap_threshold(self):
        # The previous N tightens the setting 1e-6 to 1e-8 on the second call.
        below = "9.999999999999999999999999999999999999999e-9"
        above = "1.000000000000000000000000000000000000001e-8"
        for gap, accepted in ((None, False), ("-1e-9", False), ("1e-8", False), (above, False),
                              ("5e-7", False), (below, True), ("0", True)):
            with self.subTest(gap=gap):
                self.setUp()
                primal = gap if gap and not gap.startswith("-") else "1e-9"
                dive = replace(optimal(primal, "0"), gap=gap, iterations=101)
                _, seen, result = self.run_loop([stepped(1, "-1e-5"), dive], 3, boundary=True)
                self.assertEqual(seen[-1][2]["gap_threshold"], "1.000000e-08")
                self.assertEqual(result["status"], "converged" if accepted else "stopped")
                self.assertEqual((self.dir / "endpoint").exists(), accepted)
                if accepted:
                    self.assertEqual((result["reason"], result["n_bound"]), ("boundary", gap))
                else:
                    self.assertNotIn("n_bound", result)
                    self.assert_checkpoint(2)

    def test_boundary_same_signs_unchanged(self):
        """Finding the boundary, both objectives of one sign: converged, allowed or excluded as before."""
        _, _, res = self.run_loop([stepped(1), optimal("-1.1e-11", "-1.2e-11")], 10, boundary=True)
        self.assertEqual((res["status"], res["reason"], res["navigator"]), ("converged", "allowed", None))
        self.assertNotIn("n_bound", res)
        _, _, res = self.run_loop([stepped(1), optimal("1.15e-6", "5.04e-7")], 10, boundary=True)
        self.assertEqual((res["status"], res["reason"]), ("converged", "excluded"))

    def test_optimal_ending_reasons_and_unilateral_feasibility(self):
        """All 5 OPTIMAL termination reasons: unilateral feasibility certifies only its proven side, and
        feasible jumps never certify navigator sign."""
        for reason in execute.OPTIMAL:
            self.assertEqual(execute.classify(reason), ("optimal", None))

        # Primal-dual optimal preserves allowed / excluded / boundary / undecided.
        self.assertEqual(skydive.optimal_ending("-1e-9", "-2e-9", False, execute.PRIMAL_DUAL_OPTIMAL, "1e-9", "1e-6"),
                         ("converged", "allowed"))
        self.assertEqual(skydive.optimal_ending("2e-9", "1e-9", False, execute.PRIMAL_DUAL_OPTIMAL, "1e-9", "1e-6"),
                         ("converged", "excluded"))
        self.assertEqual(skydive.optimal_ending("1e-8", "-2e-8", True, execute.PRIMAL_DUAL_OPTIMAL, "3e-8", "1e-6"),
                         ("converged", "boundary"))
        optimal_reason = execute.PRIMAL_DUAL_OPTIMAL
        # The boundary requires a strict gap. Ordinary optima allow equality.
        self.assertEqual(skydive.optimal_ending("1e-8", "-2e-8", True, optimal_reason, "3e-8", "3e-8"),
                         ("stopped", "stopped: boundary gap not certified"))
        self.assertEqual(skydive.optimal_ending("4e-8", "1e-8", True, optimal_reason, "3e-8", "3e-8"),
                         ("converged", "excluded"))
        self.assertEqual(skydive.optimal_ending("1e-8", "-2e-8", True, optimal_reason, "3e-8", "3e-8", builtin=True),
                         ("converged", "optimum"))
        for primal, dual, reason, threshold in (("1e-8", "-2e-8", None, "1e-6"),
                                                ("1e-8", "-2e-8", optimal_reason, None),
                                                (None, "-2e-8", optimal_reason, "1e-6"),
                                                ("-2e-8", "1e-8", optimal_reason, "1e-6")):
            self.assertEqual(skydive.optimal_ending(primal, dual, True, reason, "3e-8", threshold)[0], "stopped")
        self.assertEqual(skydive.optimal_ending("1e-8", "-2e-8", False, execute.PRIMAL_DUAL_OPTIMAL, "3e-8", "1e-6"),
                         ("stopped", "stopped: N undecided at optimal"))

        # Primal feasible only: N <= primal. Reviewer counterexample (primal="1", dual="0.2") must stop.
        for boundary in (False, True):
            self.assertEqual(skydive.optimal_ending("1", "0.2", boundary, execute.PRIMAL_FEASIBLE),
                             ("stopped", "stopped: primal feasible only, N not proven excluded"))
            self.assertEqual(skydive.optimal_ending("0", "-0.5", boundary, execute.PRIMAL_FEASIBLE),
                             ("stopped", "stopped: primal feasible only, N not proven excluded"))
            self.assertEqual(skydive.optimal_ending("-1", "0.2", boundary, execute.PRIMAL_FEASIBLE),
                             ("converged", "allowed"))

        # Dual feasible only: N >= dual.
        for boundary in (False, True):
            self.assertEqual(skydive.optimal_ending("-1", "-0.2", boundary, execute.DUAL_FEASIBLE),
                             ("stopped", "stopped: dual feasible only, N not proven allowed"))
            self.assertEqual(skydive.optimal_ending("0.5", "0", boundary, execute.DUAL_FEASIBLE),
                             ("stopped", "stopped: dual feasible only, N not proven allowed"))
            self.assertEqual(skydive.optimal_ending("1", "0.2", boundary, execute.DUAL_FEASIBLE),
                             ("converged", "excluded"))
            self.assertEqual(skydive.optimal_ending("-1", "0.2", boundary, execute.DUAL_FEASIBLE),
                             ("converged", "excluded"))

        # Feasible jumps never certify navigator sign.
        for jump_reason in sorted(execute.FEASIBLE_JUMPS):
            for boundary in (False, True):
                for primal, dual in (("-1", "-0.2"), ("1", "0.2")):
                    self.assertEqual(skydive.optimal_ending(primal, dual, boundary, jump_reason),
                                     ("stopped", f"stopped: {jump_reason} does not certify navigator sign"))

        # Loop integration: reviewer counterexample stops with checkpoint kept and no endpoint/, even at boundary.
        for boundary in (False, True):
            with self.subTest(case="primal_feasible_counterexample", boundary=boundary):
                self.setUp()
                dive = replace(optimal("1", "0.2", execute.PRIMAL_FEASIBLE), iterations=101)
                p, _, res = self.run_loop([stepped(1), dive], 10, boundary=boundary)
                self.assertEqual((res["status"], res["reason"], res["steps"], res["navigator"]),
                                 ("stopped", "stopped: primal feasible only, N not proven excluded", 2, None))
                self.assertEqual(res["solver_reason"], execute.PRIMAL_FEASIBLE)
                self.assertEqual((res["primal"], res["dual"], res["gap"]), ("1", "0.2", "0.8"))
                driver_log = (self.dir / "driver.log").read_text()
                self.assertNotIn("N in [dual, primal]", driver_log)
                self.assertIn("primal feasible only: N <= 1.000e+0", driver_log)
                self.assert_checkpoint(2)
                self.assertFalse((self.dir / "endpoint").exists())
                history = skydive.read_records(self.dir, problem=p)
                run = skydive.Run(p, self.site, self.node, self.dir)
                run.solve_generations = (1, 2)
                run.sdp_mem = history[-1]["pmp2sdp"]
                prev_state = skydive.resume_state(p, self.dir, hot=True, lines=history[:-1])
                threshold = run.threshold_setting(1, prev_state["x"], p.solver_precision())
                call_st = skydive.call_state(p, prev_state["bfgs"], prev_state["boundary_on"], threshold)
                run.save_solve(history[-1], history[:-1], prev_state["x"], call_st, threshold, dive,
                               run.work / "step_2", run.work / "step_2" / "pmp" / "c" / "pmp.nsv")
                recovered = skydive.completed_dive(p, self.dir, history[:-1], node=self.node,
                                                   scratch=self.tmp / "scratch", logged=history[-1])
                self.assertIsNotNone(recovered)

        # Loop integration: proven unilateral cases converge; uncertified dual/jumps stop.
        for reason, primal, dual, want in (
            (execute.PRIMAL_FEASIBLE, "-1", "0.2", ("converged", "allowed")),
            (execute.DUAL_FEASIBLE, "-1", "-0.2", ("stopped", "stopped: dual feasible only, N not proven allowed")),
            (execute.DUAL_FEASIBLE, "1", "0.2", ("converged", "excluded")),
            ("primal feasible jump detected", "-1", "-0.2",
             ("stopped", "stopped: primal feasible jump detected does not certify navigator sign")),
            ("dual feasible jump detected", "1", "0.2",
             ("stopped", "stopped: dual feasible jump detected does not certify navigator sign")),
        ):
            with self.subTest(reason=reason, primal=primal, dual=dual):
                self.setUp()
                _, _, res = self.run_loop([stepped(1), optimal(primal, dual, reason)], 10, boundary=True)
                self.assertEqual((res["status"], res["reason"]), want)
                self.assertEqual(res["solver_reason"], reason)
                if want[0] == "converged":
                    self.assertTrue((self.dir / "endpoint" / "out" / "out.txt").exists())
                    self.assertFalse((self.dir / "checkpoint").exists())
                else:
                    self.assert_checkpoint(2)
                    self.assertFalse((self.dir / "endpoint").exists())

    def test_report_wording_on_unilateral_feasibility_and_jumps(self):
        """end_items() and summary_md() must not print N in [dual, primal] on unilateral or jump terminations."""
        p = inputs.load(EXAMPLE)
        coords = p.coords
        x = ["0.519", "1.4", "0.956"]
        watch = [0, 1, 2]

        cases = [
            # Reviewer's exact reproducer: primal feasible with dual > 0 -> only N <= primal holds.
            (execute.PRIMAL_FEASIBLE, "1", "0.2", "0.8",
             "stopped: primal feasible only, N not proven excluded",
             "primal feasible only: N <= 1.000e+0 (dual 2.000e-1 is not a valid lower bound), gap 8.000e-1",
             "- last solve: primal feasible only: N <= 1.0000000e+0 (dual 2.0000000e-1 is not a valid lower bound), gap 8.0000000e-1",
             False),
            # Dual feasible -> only N >= dual holds.
            (execute.DUAL_FEASIBLE, "-1", "0.2", "1.2",
             "converged: excluded",
             "dual feasible only: N >= 2.000e-1 (primal -1.000e+0 is not a valid upper bound), gap 1.200e+0",
             "- last solve: dual feasible only: N >= 2.0000000e-1 (primal -1.0000000e+0 is not a valid upper bound), gap 1.2000000e+0",
             False),
            # Feasible jumps -> bounds not certified.
            ("primal feasible jump detected", "-1", "-0.2", "0.8",
             "stopped: primal feasible jump detected does not certify navigator sign",
             "primal feasible jump detected: bounds not certified (primal -1.000e+0, dual -2.000e-1), gap 8.000e-1",
             "- last solve: primal feasible jump detected: bounds not certified (primal -1.0000000e+0, dual -2.0000000e-1), gap 8.0000000e-1",
             False),
            ("dual feasible jump detected", "1", "0.2", "0.8",
             "stopped: dual feasible jump detected does not certify navigator sign",
             "dual feasible jump detected: bounds not certified (primal 1.000e+0, dual 2.000e-1), gap 8.000e-1",
             "- last solve: dual feasible jump detected: bounds not certified (primal 1.0000000e+0, dual 2.0000000e-1), gap 8.0000000e-1",
             False),
            # Primal-dual optimal -> preserves N in [dual, primal].
            (execute.PRIMAL_DUAL_OPTIMAL, "-1", "-1.2", "0.2",
             "converged: allowed",
             "N in [dual, primal] = [-1.200e+0, -1.000e+0], gap 2.000e-1",
             "- last solve: N not computed (optimal): N in [dual, primal], primal -1.0000000e+0, dual -1.2000000e+0, gap 2.0000000e-1",
             True),
        ]

        for reason, primal, dual, gap, ending_str, want_end, want_md, expect_interval in cases:
            for source in ("solver_reason", "records_fallback"):
                with self.subTest(reason=reason, source=source):
                    result = {"steps": 2, "x": x, "navigator": None,
                              "primal": primal, "dual": dual, "gap": gap}
                    if source == "solver_reason":
                        result["solver_reason"] = reason
                        records = []
                    else:
                        records = [{"step": 2, "x": x, "verdict": "optimal", "reason": reason, "gap": gap}]

                    end_text = "\n".join(report.end_items(result, records, coords, watch, ending_str))
                    md_text = "\n".join(report.summary_md("ising", p.run, records, result, ending_str))
                    self.assertIn(want_end, end_text)
                    self.assertIn(want_md, md_text)
                    if expect_interval:
                        self.assertIn("N in [dual, primal]", end_text)
                        self.assertIn("N in [dual, primal]", md_text)
                    else:
                        self.assertNotIn("N in [dual, primal]", end_text)
                        self.assertNotIn("N in [dual, primal]", md_text)

        # Run.finish() integration: solver_reason saved for optimal/feasible dives, omitted when dive is None;
        # summary_md via cli.write_summary() reflects the saved solver_reason.
        self.setUp()
        _, _, res = self.run_loop([stepped(1), replace(optimal("1", "0.2", execute.PRIMAL_FEASIBLE), iterations=101)], 10)
        self.assertEqual(res["solver_reason"], execute.PRIMAL_FEASIBLE)
        (self.dir / "run.toml").write_text(EXAMPLE.read_text())
        cli.write_summary(self.dir)
        md = (self.dir / "summary.md").read_text()
        self.assertNotIn("N in [dual, primal]", md)
        self.assertIn("- last solve: primal feasible only: N <= 1.0000000e+0 "
                      "(dual 2.0000000e-1 is not a valid lower bound), gap 8.0000000e-1", md)

        self.setUp()
        _, _, res_max = self.run_loop([stepped(1)], 1)
        self.assertNotIn("solver_reason", res_max)

    def test_builtin_skydive_optimal(self):
        """builtin.Skydive.optimal converges only on found primal-dual optimal solution."""
        site = replace(execute.load_site("lab", FIXTURES), scratch=str(self.tmp / "scratch"),
                       generators={"current": {"program": "gen", "pmp2sdp": "pmp2sdp"}})
        p = inputs.load(ROOT / "tests" / "fixtures" / "runs" / "builtin-demo" / "skydive.toml")
        run = builtin.Skydive(p, site, self.node, self.dir)
        for boundary in (False, True):
            self.assertEqual(run.optimal(optimal("1", "0.2", execute.PRIMAL_DUAL_OPTIMAL), boundary)[0], "stopped")
            self.assertEqual(run.optimal(optimal("2e-9", "1e-9"), boundary, "1e-6"),
                             ("converged", "optimum"))
            for reason in (execute.PRIMAL_FEASIBLE, execute.DUAL_FEASIBLE, *sorted(execute.FEASIBLE_JUMPS)):
                self.assertEqual(run.optimal(optimal("-1", "-0.2", reason), boundary),
                                 ("stopped", f"stopped: {reason}"))

    def test_left_box(self):
        far = stepped(1)
        far.ext_step = ["1", "0", "0"]
        _, _, res = self.run_loop([far], 10)
        self.assertEqual((res["status"], res["reason"], res["x"]),
                         ("stopped", "stopped: left box", ["0.519", "1.4", "0.956"]))
        self.assertEqual((res["navigator"], res["primal"], res["dual"], res["gap"]), ("-1e-3", "1", "-1", "2"))
        self.assertEqual(res["position"], {"last_record": 1, "at_result": True, "moves": []})

    def test_stop_on_negative_reports_the_candidate_without_counting_it(self):
        _, _, res = self.run_loop([stepped(1, "1"), stepped(2, "-1")], 10, stop_on_negative=True)
        self.assertEqual((res["reason"], res["x"][0]), ("stopped: negative navigator", "0.5192"))
        self.assertFalse(res["position"]["at_result"])
        self.assertEqual(res["position"]["last_record"], 2)
        self.assertEqual([move["displacement"] for move in res["position"]["moves"]], [["0.0001", "0", "0"]])

    def test_gap_threshold_rule(self):
        """max(1e-30, min(setting, 1e-3 |N_prev|)): the setting (examples/ising: bt's 1e-6, passed as written)
        at step 1 and while 1e-3 |N_prev| is not below it; then 1e-3 |N_prev|; then the floor."""
        self.assertEqual(skydive.gap_threshold("1e-6", None), "1e-6")
        self.assertEqual(skydive.gap_threshold("1e-6", "-0.06"), "1e-6")
        self.assertEqual(skydive.gap_threshold("1e-6", "1e-3"), "1e-6")
        self.assertEqual(skydive.gap_threshold("1e-6", "-5e-5"), "5.000000e-08")
        self.assertEqual(skydive.gap_threshold("1e-6", "1e-27"), "1e-30")
        self.assertEqual(skydive.gap_threshold("1e-6", "-1e-40"), "1e-30")
        dives = [stepped(1, "-0.06"), stepped(2, "5e-5"), stepped(3, "1e-40"), stepped(4, "2e-9")]
        _, seen, _ = self.run_loop(dives, 4)
        expected = ["1e-6", "1e-6", "5.000000e-08", "1e-30"]
        self.assertEqual([st["gap_threshold"] for _, _, st in seen], expected)
        recorded = [json.loads(l)["gap_threshold"] for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual(recorded, expected)

    def test_gap_threshold_on_resume(self):
        """A hot resume tightens from the last step's N; a cold resume's first call uses the setting."""
        dives = [stepped(1, "-0.06"), stepped(2, "5e-5"), stepped(3, "1e-40"), stepped(4, "2e-9")]
        _, _, _ = self.run_loop(dives, 2)
        p = inputs.load(EXAMPLE)
        lines = (self.dir / "solves.jsonl").read_text()
        _, hot, _ = self.run_loop(dives, 4, skydive.resume_state(p, self.dir, hot=True))
        self.assertEqual([(n, st["gap_threshold"]) for n, _, st in hot], [(3, "5.000000e-08"), (4, "1e-30")])
        (self.dir / "solves.jsonl").write_text(lines)
        _, cold, _ = self.run_loop(dives, 4, skydive.resume_state(p, self.dir, hot=False))
        self.assertEqual([(n, st["gap_threshold"]) for n, _, st in cold], [(3, "1e-6"), (4, "1e-30")])

    def test_gap_threshold_kept(self):
        """gap_threshold_tighten = false (docs/en/interfaces.md section 10): the setting at every step, on a hot resume too; written
        true it is the default's rule."""
        self.assertEqual(skydive.gap_threshold("1e-6", "-5e-5", False), "1e-6")
        self.assertEqual(skydive.gap_threshold("1e-6", "-1e-40", False), "1e-6")
        self.assertEqual(skydive.gap_threshold("1e-6", "-5e-5", True), "5.000000e-08")
        dives = [stepped(1, "-0.06"), stepped(2, "5e-5"), stepped(3, "1e-40"), stepped(4, "2e-9")]
        _, seen, _ = self.run_loop(dives, 2, tighten=False)
        self.assertEqual([st["gap_threshold"] for _, _, st in seen], ["1e-6", "1e-6"])
        p = inputs.load(EXAMPLE)
        _, hot, _ = self.run_loop(dives, 4, skydive.resume_state(p, self.dir, hot=True), tighten=False)
        self.assertEqual([(n, st["gap_threshold"]) for n, _, st in hot], [(3, "1e-6"), (4, "1e-6")])
        recorded = [json.loads(l)["gap_threshold"] for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual(recorded, ["1e-6"] * 4)

    def test_gap_threshold_kept_under_a_tracked_limit(self):
        """With the threshold kept, the tracked limit comes down to it once c |N_prev| and kappa |N_1| are below it:
        that call gets the limit as the rule gives it, and ends optimal in the solver (docs/en/interfaces.md section 10). The
        ending is the usual one for an optimal call."""
        dives = [stepped(1, "-0.06"), stepped(2, "-5e-9"), optimal("2e-10", "-1e-9")]
        _, seen, res = self.run_loop(dives, 10, track="1", kappa="1e-9", tighten=False)
        self.assertEqual([(st["gap_upper_limit"], st["gap_threshold"]) for _, _, st in seen],
                         [("0.1", "1e-6"), ("6.000000e-02", "1e-6"), ("5.000000e-09", "1e-6")])
        self.assertEqual((res["status"], res["reason"], res["steps"]), ("stopped", "stopped: N undecided at optimal", 3))
        _, seen, _ = self.run_loop(dives[:2] + [stepped(3)], 3, track="1", kappa="1e-9")      # tightened: 5e-12
        self.assertEqual((seen[2][2]["gap_upper_limit"], seen[2][2]["gap_threshold"]), ("5.000000e-09", "5.000000e-12"))

    def test_failed_then_resume(self):
        """A failed step ends the run (its line has no boundary_on); a resume does that step again from the
        step before (a resume once stopped at KeyError)."""
        _, _, res = self.run_loop([stepped(1), None], 10)
        self.assertEqual((res["status"], res["steps"]), ("failed", 1))
        self.assertEqual(res["reason"], "failed: pmp2sdp exit 1")
        self.assert_checkpoint(1)
        s = skydive.resume_state(inputs.load(EXAMPLE), self.dir, hot=True)
        self.assertEqual((s["n"], s["x"]["deltaSig"], s["boundary_on"]), (1, "0.5191", False))

    def test_stalled_generator_then_resume(self):
        """A generator that stalled (execute.Stalled) ends the run as unfinished, the checkpoint of the step before
        kept, and a resume does the step again (as after maxRuntime)."""
        stalled = execute.Stalled("generator stalled after 3700 s without output (limit 3600 s); its last lines: x")
        _, _, res = self.run_loop([stepped(1), stalled], 10)
        self.assertEqual((res["status"], res["steps"]), ("unfinished", 1))
        self.assertTrue(res["reason"].startswith("unfinished: generator stalled after 3700 s"))
        last = json.loads((self.dir / "solves.jsonl").read_text().splitlines()[-1])
        self.assertEqual((last["verdict"], last["reason"][:29]), ("aborted", "unfinished: generator stalled"))
        self.assert_checkpoint(1)
        s = skydive.resume_state(inputs.load(EXAMPLE), self.dir, hot=True)
        self.assertEqual(s["n"], 1)

    def test_keep_checkpoints(self):
        """[skydive] keep_checkpoints: 4 steps leave the newest 2 kept/ when left out, 1 or 3 when set."""
        import shutil
        for keep, want in ((None, ["3", "4"]), (1, ["4"]), (3, ["2", "3", "4"])):
            with self.subTest(keep=keep):
                for f in ("solves.jsonl", "result.json"):
                    (self.dir / f).unlink(missing_ok=True)
                shutil.rmtree(self.dir / "checkpoint", ignore_errors=True)
                shutil.rmtree(self.dir / "steps", ignore_errors=True)
                shutil.rmtree(self.tmp / "scratch", ignore_errors=True)
                self.run_loop([stepped(1), stepped(2), stepped(3), stepped(4)], 4, keep=keep)
                self.assertEqual(sorted(p.name for p in (self.dir / "checkpoint" / "kept").iterdir()), want)

    def test_max_steps_then_resume(self):
        """Stopped after 2 steps and resumed: steps 3 and 4 get what they get in a run that is not stopped."""
        dives = [stepped(1), stepped(2), stepped(3), stepped(4)]
        _, whole, _ = self.run_loop(dives, 4)
        (self.dir / "solves.jsonl").unlink()
        import shutil
        shutil.rmtree(self.dir / "checkpoint")
        _, first, res = self.run_loop(dives, 2)
        self.assertEqual((res["status"], res["steps"], res["navigator"]), ("unfinished", 2, None))
        self.assertFalse(res["position"]["at_result"])
        self.assertEqual([(move["from_step"], move["to_step"]) for move in res["position"]["moves"]], [(1, 2)])
        self.assert_checkpoint(2)
        self.assertFalse((self.tmp / "scratch" / "run").exists())     # the checkpoint is the run directory's
        p = inputs.load(EXAMPLE)
        _, rest, res = self.run_loop(dives, 4, skydive.resume_state(p, self.dir, hot=True))
        self.assertEqual(res["steps"], 4)

        def drop(st):
            return {k: v for k, v in st.items() if k != "first_call"}
        self.assertEqual([(n, x, drop(st)) for n, x, st in first + rest], [(n, x, drop(st)) for n, x, st in whole])

    def test_gap_limit_on_resume(self):
        """gap_upper_limit_first_only: a new run passes the limit at its first call and 0 after it; a resume
        from checkpoint/ passes 0 from the start; a resume without one starts the solver from scratch and
        passes the limit at its first call again (docs/en/interfaces.md section 10)."""
        dives = [stepped(1), stepped(2), stepped(3), stepped(4)]
        _, first, _ = self.run_loop(dives, 2, first_only=True)
        self.assertEqual([st["gap_upper_limit"] for _, _, st in first], ["0.1", "0"])
        p = inputs.load(EXAMPLE)
        lines = (self.dir / "solves.jsonl").read_text()
        _, hot, _ = self.run_loop(dives, 4, skydive.resume_state(p, self.dir, hot=True), first_only=True)
        self.assertEqual([(n, st["gap_upper_limit"]) for n, _, st in hot], [(3, "0"), (4, "0")])
        (self.dir / "solves.jsonl").write_text(lines)
        _, cold, _ = self.run_loop(dives, 4, skydive.resume_state(p, self.dir, hot=False), first_only=True)
        self.assertEqual([(n, st["gap_upper_limit"]) for n, _, st in cold], [(3, "0.1"), (4, "0")])
        self.assertEqual(cold[0][2]["prev_step"], hot[0][2]["prev_step"])     # the BFGS state is kept either way


    def test_track_rule(self):
        """gap_upper_limit_track = c (docs/en/interfaces.md section 10): min(setting, max(c |N_prev|, kappa |N_1|, 1000 floor))."""
        f = skydive.tracked_gap_limit
        self.assertEqual(f("1e-12", "1", "0.1", None, None), "1e-12")                # no step behind: the setting
        self.assertEqual(f("1e-12", "1", "0.1", "-5e-14", "-5e-14"), "5.000000e-14") # step 2: |N_prev| = |N_1|
        self.assertEqual(f("1e-12", "2", "0.1", "-5e-14", "-5e-14"), "1.000000e-13") # times c
        self.assertEqual(f("1e-12", "1", "0.1", "4e-14", "5e-14"), "4.000000e-14")   # c |N_prev| > kappa |N_1|
        self.assertEqual(f("1e-12", "1", "0.1", "1e-16", "5e-14"), "5.000000e-15")   # near zero: kappa |N_1|
        self.assertEqual(f("1e-12", "1", "0.5", "1e-16", "5e-14"), "2.500000e-14")   # kappa as set
        self.assertEqual(f("1e-12", "1", "0.1", "1e-16", "-3e-14"), "3.000000e-15")  # dN no longer counts
        self.assertEqual(f("1e-12", "1", "0.1", "1e-40", "1e-40"), "1.000000e-27")   # the floor, 1000 x 1e-30
        self.assertEqual(f("1e-12", "1", "0", "1e-40", "5e-14"), "1.000000e-27")     # kappa 0: c |N_prev| and the floor
        self.assertEqual(f("1e-12", "3", "0.1", "-0.06", "0.02"), "1e-12")           # never above the setting
        self.assertEqual(f("1e-30", "1", "0.1", "1e-40", "1e-40"), "1e-30")          # a setting under the floor

    # Prior to an explicit findMinimumQ=false, tracking still uses kappa |N_1|.
    TRACKED = [replace(stepped(i, value), find_minimum=None)
               for i, value in enumerate(("-0.06", "5e-5", "1e-40", "2e-2", "2e-9"), 1)]
    TRACKED_LIMITS = ["0.1", "6.000000e-02", "6.000000e-03", "6.000000e-03", "2.000000e-02"]

    def test_track_in_the_loop(self):
        """Step 1 the setting (examples/ising: 0.1), step 2 |N_1|, then kappa |N_1| = 0.006 while |N| is below it,
        c |N| again above; each step's limit is passed to the solver and written to solves.jsonl."""
        _, seen, _ = self.run_loop(self.TRACKED, 5, track="1")
        self.assertEqual([st["gap_upper_limit"] for _, _, st in seen], self.TRACKED_LIMITS)
        recorded = [json.loads(l)["gap_upper_limit"] for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual(recorded, self.TRACKED_LIMITS)

    def test_track_floor_set(self):
        """gap_upper_limit_track_floor = kappa in place of 0.1."""
        _, seen, _ = self.run_loop(self.TRACKED, 4, track="1", kappa="0.5")
        self.assertEqual([st["gap_upper_limit"] for _, _, st in seen],
                         ["0.1", "6.000000e-02", "3.000000e-02", "3.000000e-02"])

    def test_track_on_resume(self):
        """A resume takes N_1 from solves.jsonl, hot or cold: hot continues as if not stopped; a cold resume's
        first call gets the setting, the step after it follows N and N_1 again."""
        self.run_loop(self.TRACKED, 3, track="1")
        p = inputs.load(EXAMPLE)
        lines = (self.dir / "solves.jsonl").read_text()
        _, hot, _ = self.run_loop(self.TRACKED, 5, skydive.resume_state(p, self.dir, hot=True), track="1")
        self.assertEqual([(n, st["gap_upper_limit"]) for n, _, st in hot], [(4, "6.000000e-03"), (5, "2.000000e-02")])
        (self.dir / "solves.jsonl").write_text("\n".join(lines.splitlines()[:2]) + "\n")  # after step 2
        s = skydive.resume_state(p, self.dir, hot=False)
        self.assertEqual((s["bfgs"]["prev_navigator"], s["bfgs"]["first_navigator"]), ("5e-5", "-0.06"))
        _, cold, _ = self.run_loop(self.TRACKED, 4, s, track="1")
        self.assertEqual([(n, st["gap_upper_limit"]) for n, _, st in cold], [(3, "0.1"), (4, "6.000000e-03")])
        (self.dir / "solves.jsonl").write_text(lines.splitlines()[0] + "\n")     # after step 1
        s = skydive.resume_state(p, self.dir, hot=True)
        self.assertEqual((s["bfgs"]["prev_navigator"], s["bfgs"]["first_navigator"]), ("-0.06", "-0.06"))
        _, one, _ = self.run_loop(self.TRACKED, 2, s, track="1")
        self.assertEqual([(n, st["gap_upper_limit"]) for n, _, st in one], [(2, "6.000000e-02")])

    def phased(self):
        """N falls while the solver minimizes it (findMinimumQ true at steps 1, 2), step 3 looks for the boundary
        (false from then on)."""
        d = [stepped(1, "0.06"), stepped(2, "5e-5"), stepped(3, "-4e-6"), stepped(4, "-1e-7"), stepped(5, "2e-9")]
        for k, dv in enumerate(d):
            dv.find_minimum = k < 2
        return d

    PHASED_LIMITS = ["0.1", "6.000000e-02", "6.000000e-03", "4.000000e-06", "1.000000e-07"]

    def test_track_reference_by_phase(self):
        """kappa |N_1| until the run's first record with findMinimumQ false (step 3, N_b = -4e-6), no kappa term
        from step 4 on (step 5: |N_prev| = 1e-7 alone): finding_minimum, then travel; the stopping threshold
        (examples/ising: 1e-6) tightened with |N| in both (no early optimal), written to the records. With
        gap_upper_limit_track_floor set by hand, kappa |N_b| from step 4 on (step 5: 0.1 x 4e-6)."""
        _, seen, _ = self.run_loop(self.phased(), 5, track="1")
        self.assertEqual([st["gap_upper_limit"] for _, _, st in seen], self.PHASED_LIMITS)
        self.assertEqual([st["gap_threshold"] for _, _, st in seen],
                         ["1e-6", "1e-6", "5.000000e-08", "4.000000e-09", "1.000000e-10"])
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["gap_limit_reference"] for l in lines], ["N_1"] * 3 + ["none from step 3 (boundary)"] * 2)
        self.assertEqual([l["gap_threshold_tightened"] for l in lines], [True] * 5)
        self.assertEqual([l["gap_phase"] for l in lines], ["finding_minimum"] * 3 + ["travel"] * 2)
        (self.dir / "solves.jsonl").unlink()
        _, seen, _ = self.run_loop(self.phased(), 5, track="1", kappa="0.1")
        self.assertEqual([st["gap_upper_limit"] for _, _, st in seen], self.PHASED_LIMITS[:4] + ["4.000000e-07"])
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["gap_limit_reference"] for l in lines], ["N_1"] * 3 + ["N_b (step 3)"] * 2)

    def test_finish_by_hand(self):
        """gap_threshold_tighten = false (set by hand on a resume to finish): the setting at every call, finish
        from b on (finding_minimum before it)."""
        _, seen, _ = self.run_loop(self.phased(), 5, track="1", tighten=False)
        self.assertEqual([st["gap_threshold"] for _, _, st in seen], ["1e-6"] * 5)
        lines = [json.loads(l) for l in (self.dir / "solves.jsonl").read_text().splitlines()]
        self.assertEqual([l["gap_phase"] for l in lines], ["finding_minimum"] * 3 + ["finish"] * 2)

    def test_track_reference_on_resume(self):
        """A resume finds b again from the records: after step 3 (b = 3) as if not stopped; after step 2 (no record
        with findMinimumQ false yet) N_1; records without findMinimumQ (older ones) count as not looking for the
        boundary."""
        self.run_loop(self.phased(), 3, track="1")
        p = inputs.load(EXAMPLE)
        lines = (self.dir / "solves.jsonl").read_text().splitlines()
        s = skydive.resume_state(p, self.dir, hot=True)
        self.assertEqual((s["bfgs"]["boundary_navigator"], s["bfgs"]["boundary_step"]), ("-4e-6", 3))
        _, hot, _ = self.run_loop(self.phased(), 5, s, track="1")
        self.assertEqual([st["gap_upper_limit"] for _, _, st in hot], self.PHASED_LIMITS[3:])
        (self.dir / "solves.jsonl").write_text("\n".join(lines[:2]) + "\n")
        s = skydive.resume_state(p, self.dir, hot=True)
        self.assertEqual(s["bfgs"]["boundary_navigator"], None)
        old = [json.loads(l) for l in lines]
        for l in old:
            del l["find_minimum"]
        (self.dir / "solves.jsonl").write_text("".join(json.dumps(l) + "\n" for l in old))
        self.assertEqual(skydive.resume_state(p, self.dir, hot=True)["bfgs"]["boundary_navigator"], None)

    def test_track_off_is_bt(self):
        """"off" (examples/ising, bt's settings): bt's fixed limit at every call (first_only false), 0 after the
        first (first_only true)."""
        _, seen, _ = self.run_loop(self.TRACKED, 3)
        self.assertEqual([st["gap_upper_limit"] for _, _, st in seen], ["0.1", "0.1", "0.1"])
        _, seen, _ = self.run_loop(self.TRACKED, 3, first_only=True)
        self.assertEqual([st["gap_upper_limit"] for _, _, st in seen], ["0.1", "0", "0"])

    def test_track_left_out(self):
        """Left out: the limit tracks N with c = 1 and kappa 0.1, as track = "1" does; with
        first_only = true and no c, first_only's limits."""
        _, seen, _ = self.run_loop(self.TRACKED, 5, track=LEFT_OUT)
        self.assertEqual([st["gap_upper_limit"] for _, _, st in seen], self.TRACKED_LIMITS)
        _, seen, _ = self.run_loop(self.TRACKED, 3, first_only=True, track=LEFT_OUT)
        self.assertEqual([st["gap_upper_limit"] for _, _, st in seen], ["0.1", "0", "0"])

    def test_hessian_carried_through_empty_output_and_resume(self):
        d1 = stepped(1)
        d2 = stepped(2)
        d2.hessian = [[], [], []]
        d3 = stepped(3)
        d3.hessian = [[], [], []]
        h1 = ["1", "0", "0", "0", "1", "0", "0", "0", "1"]

        _, seen, res = self.run_loop([d1, d2], 2)
        self.assertEqual(res["status"], "unfinished")
        self.assertEqual(seen[1][2]["prev_hessian"], h1)
        p = inputs.load(EXAMPLE)
        s = skydive.resume_state(p, self.dir, hot=True)
        self.assertEqual((s["bfgs"]["prev_hessian"], s["bfgs"]["prev_gradient"]), (h1, ["2", "0", "0"]))
        _, rest, _ = self.run_loop([d1, d2, d3], 3, s)
        self.assertEqual(rest[0][2]["prev_hessian"], h1)

        # Also across jump_back and resume with pending jump_retry when the jump source has empty Hessian.
        self.setUp()
        j1 = jumped(1, 100)
        j1.find_minimum = False
        j2 = jumped(2, 103)
        j2.find_minimum = False
        j2.hessian = [[], [], []]
        j3 = jumped(3, 106)
        j3.find_minimum = True
        j4 = jumped(4, 109)
        j4.find_minimum = False
        _, jseen, _ = self.run_loop([j1, j2, j3, j4], 4, jumps=True)
        self.assertEqual(jseen[2][2]["prev_hessian"], h1)
        self.assertEqual(jseen[3][2]["prev_hessian"], h1)
        lines = (self.dir / "solves.jsonl").read_text().splitlines()
        (self.dir / "solves.jsonl").write_text("\n".join(lines[:3]) + "\n")
        js = skydive.resume_state(p, self.dir, hot=True)
        self.assertEqual((js["bfgs"]["prev_hessian"], js["bfgs"]["prev_gradient"]), (h1, ["2", "0", "0"]))

    def test_complete_dive_accepts_empty_row_hessian(self):
        d = stepped(1)
        d.hessian = [[], [], []]
        self.assertTrue(skydive.complete_dive(d, 3, 0))
        p = inputs.load(EXAMPLE)
        record = {"step": 1, "x": ["0.519", "1.4", "0.956"], "verdict": "stepped", "reason": d.reason,
                  "navigator": d.navigator, "primal": d.primal, "dual": d.dual, "gap": d.gap,
                  "ext_step": d.ext_step, "gradient": d.gradient, "hessian": d.hessian,
                  "iterations": d.iterations, "procs": 4, "node": "h-1"}
        self.assertTrue(skydive.physical_record(record, p))
        for bad in ([[], ["0", "1", "0"], ["0", "0", "1"]], [[], []], [["1", "0", "0"], ["0", "1", "0"], ["0", "0"]]):
            d_bad = replace(d, hessian=bad)
            self.assertFalse(skydive.complete_dive(d_bad, 3, 0))

        out = self.tmp / "empty_hess"
        out.mkdir()
        (out / "out.txt").write_text('terminateReason = "met criteria to update sdp input files";\n'
                                     'primalObjective = -1;\ndualObjective = -2;\ndualityGap = 1e-6;\n')
        (out / "skydiving_out.txt").write_text("NavigatorValue = -1e-3;\nfindMinimumQ = 1;\n")
        (out / "externalParamStep.txt").write_text("3 1\n1e-4\n0\n0\n")
        (out / "gradient.txt").write_text("3 1\n1\n0\n0\n")
        (out / "hessBFGS.txt").write_text("0 0\n")
        (out / "iterations.txt").write_text("10\n")
        read = execute.read_dive(out, 0)
        self.assertEqual(read.hessian, [[], [], []])
        self.assertTrue(skydive.complete_dive(read, 3, 0))

    def test_read_dive_and_loop_crash_masking_and_sigterm(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out = td / "dive_out"
            out.mkdir()
            (out / "skydiving_out.txt").write_text("NavigatorValue = -1e-3;\nfindMinimumQ = 0;\n")
            (out / "externalParamStep.txt").write_text("3 1\n1e-4\n0\n0\n")
            (out / "gradient.txt").write_text("3 1\n1\n0\n0\n")
            (out / "hessBFGS.txt").write_text("3 3\n1\n0\n0\n0\n1\n0\n0\n0\n1\n")
            (out / "iterations.txt").write_text("12\n")
            stdout = td / "dynamical_sdp.out"
            stdout.write_text("ext-step_plus=1e-4 0 0\n")
            stderr = td / "dynamical_sdp.err"

            # (a) Nonzero exit with stale out.txt + fatal stderr must return failed, ignoring out.txt.
            for reason in ("maxIterations exceeded", "met criteria to update sdp input files"):
                for err_text, tag in (
                    ("Error when computing Schur complement: Matrix is not numerically HPD\nMPI_ABORT was invoked\n",
                     "not numerically HPD"),
                    ("Cholesky decomposition failed\nMPI_ABORT was invoked\n", "Cholesky"),
                ):
                    with self.subTest(reason=reason, tag=tag):
                        (out / "out.txt").write_text(f'terminateReason = "{reason}";\n')
                        stderr.write_text(err_text)
                        d = execute.read_dive(out, 1, stdout, stderr=stderr)
                        self.assertEqual(d.verdict, "aborted")
                        self.assertTrue(d.reason.startswith("failed: dynamical_sdp exit 1"))
                        self.assertIn(tag, d.reason)
                        self.assertEqual(d.ext_step, [])
                        self.assertIsNone(d.ext_step_plus)
                        self.setUp()
                        _, _, res = self.run_loop([d], 5)
                        self.assertEqual((res["status"], res["reason"]), ("failed", d.reason))

            # Fatal stderr overrides even SIGTERM in out.txt.
            (out / "out.txt").write_text('terminateReason = "SIGTERM signal received";\n')
            stderr.write_text("MPI_ABORT was invoked on rank 0\n")
            fatal_sig = execute.read_dive(out, 143, stdout, stderr=stderr)
            self.assertTrue(fatal_sig.reason.startswith("failed: dynamical_sdp exit 143"))

            # (b) Exit 143 + SIGTERM signal received + clean stderr -> unfinished (even without skydiving_out.txt).
            (out / "skydiving_out.txt").unlink()
            stderr.write_text("")
            sig_clean = execute.read_dive(out, 143, stdout, stderr=stderr)
            self.assertEqual((sig_clean.verdict, sig_clean.reason), ("aborted", "unfinished: SIGTERM signal received"))
            self.setUp()
            _, _, res = self.run_loop([sig_clean], 5)
            self.assertEqual((res["status"], res["reason"]), ("unfinished", "unfinished: SIGTERM signal received"))

        # Run.step removes stale out/ before invoking run_dynamical_sdp and passes stderr.
        self.setUp()
        p = inputs.load(EXAMPLE)
        run = skydive.Run(p, self.site, self.node, self.dir)
        sdir = run.work / "step_1"
        (sdir / "out").mkdir(parents=True)
        (sdir / "out" / "out.txt").write_text('terminateReason = "met criteria to update sdp input files";\n')

        def fake_solver(site, node, procs, center, neighbors, out_dir, ck, solver, dynamical, st, log, program=None):
            self.assertFalse(out_dir.exists())
            log.with_suffix(".err").write_text("Cholesky factorization error\n")
            return 1

        st = skydive.call_state(p, skydive.start_state(p)["bfgs"], False, "1e-6")
        sdps = {"c": sdir / "c", **{f"plus_{i}": sdir / f"p{i}" for i in range(len(p.coords))}}
        with mock.patch.object(run, "make_pmps", return_value=(sdir, self.dir / "steps" / "1", {"c": sdir / "c.nsv"})), \
                mock.patch.object(run, "build_sdps", return_value=sdps), \
                mock.patch.object(execute, "job_seconds_left", return_value=4500), \
                mock.patch.object(execute, "run_dynamical_sdp", side_effect=fake_solver), \
                mock.patch.object(run, "keep_generation", return_value=None):
            (self.dir / "steps" / "1").mkdir(parents=True, exist_ok=True)
            dive, _, _, _, _ = run.step(1, skydive.start_state(p)["x"], st, 4)
        self.assertEqual(dive.verdict, "aborted")
        self.assertTrue(dive.reason.startswith("failed: dynamical_sdp exit 1"))
        self.assertIn("Cholesky factorization error", dive.reason)


if __name__ == "__main__":
    unittest.main()
