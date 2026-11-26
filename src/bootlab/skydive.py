"""The Skydive loop, its records and its endings (docs/en/interfaces.md sections 10 and 12).

Each step: the generator writes the PMP of x and of its neighbours x + eps e_i; pmp2sdp builds their SDPs
side by side; one dynamical_sdp call; one line in solves.jsonl. The decisions follow the reference program's (bt r3.8)
Skydive loop: the gap upper limit only for the first
solver call, the boundary direction from the first negative navigator value on (or from the start), and
the endings below. Large steps that leave the allowed region go back and halve the step.
"""
import hashlib
import json
import re
import shutil
import subprocess
import time
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from . import bench, execute, inputs, jump, pmp, precision, report
from .numbers import decimal_text, frac

# Run.generator_stall_s: a generator call whose logs and directories stay unchanged this long ends the run as unfinished
# (execute.wait_watched): FACTOR times the run's first call (its wall time, the block tables built), at least FLOOR;
# DEFAULT before any call has been timed. A generator once hung silently in its parts stage for 1 h 48 min.
GENERATOR_STALL_FACTOR = 5
GENERATOR_STALL_FLOOR = 600
GENERATOR_STALL_DEFAULT = 3600

# Run.prune_blocks: the generator calls whose new block tables are kept, and the key of a table's file name.
BLOCK_CALLS_KEPT = 2
TABLE_DELTAS = re.compile(r"-delta12-(.+?)-delta34-(.+?)-L")


def block_tables(d: Path) -> dict:
    """The files under the block directory d (paths relative to it) and their sizes; {} before it exists."""
    return {str(f.relative_to(d)): f.stat().st_size for f in d.rglob("*") if f.is_file()} if d.exists() else {}


def x_independent(name: str) -> bool:
    """A block table whose Delta12 and Delta34 are both 0 (its file name says so): the same at every point."""
    m = TABLE_DELTAS.search(Path(name).name)
    if not m:
        return False
    try:
        return all(Decimal(v) == 0 for v in m.groups())
    except InvalidOperation:
        return False

# The options of dynamical_sdp that bt r3.8 passes when the parameter file leaves them out: upstream's
# defaultDynamicalConfig (dynamical-sdp, Projects.SkydivingRun). run.toml [dynamical] overrides them.
DYNAMICAL_DEFAULTS = {
    "centeringRThreshold": "1e-20",
    "betaScanMin": "0.1",
    "betaScanMax": "1.01",
    "betaScanStep": "0.1",
    "stepMinThreshold": "0.1",
    "stepMaxThreshold": "0.6",
    "primalDualObjWeight": "0.2",
    "maxClimbingSteps": 1,
    "betaClimbing": "2",
    "navigatorWithLogDetX": False,
    "gradientWithLogDetX": True,
    "finiteDualityGapTarget": "0",
    "BFGSPartialUpdate": -1,
}


# SDPB's options as bt r3.8 passes them to dynamical_sdp (sdpb-haskell getParamArgs passes every one) when
# the parameter file leaves them out. bt's Skydive bound has Hyperion's optimizationParams at its nmax
# (bootstrap-params sdpbParamsNmax over sdpb-haskell defaultParams), with bt's Skydive solver defaults on
# top (SkydiveBT isingSkydiver: dualityGap 1e-6, errors 1e-12, feasible centering 0.3, for every model) and
# writeSolution y,x. The precision is the problem's (Problem.solver_precision, bt's solverPrecisionDefault);
# maxRuntime is set per step from the job's time left (docs/en/interfaces.md section 8), where bt passes 20 h at
# nmax <= 6, 4 h up to 14 and 8 h above. run.toml [solver] overrides the defaults and can set full precision.
# Checked against the parameters dynamical_sdp printed in a reference run (ising-oe, Lambda 11, nmax 6).
SOLVER_COMMON = {
    "dualityGapThreshold": "1e-6",
    "primalErrorThreshold": "1e-12",
    "dualErrorThreshold": "1e-12",
    "feasibleCenteringParameter": "0.3",
    "infeasibleCenteringParameter": "0.3",
    "stepLengthReduction": "0.7",
    "maxIterations": 1000,
    "verbosity": 1,
    "procGranularity": 1,
    "writeSolution": "y,x",
}
# By nmax, upper bounds inclusive: checkpointInterval, initialMatrixScalePrimal = initialMatrixScaleDual,
# maxComplementarity. (sdpbParamsNmax's error and gap thresholds are all replaced by the Skydive defaults.)
SOLVER_BY_NMAX = [
    (6, 3600, "1e20", "1e100"),
    (10, 1800, "1e40", "1e100"),
    (14, 1800, "1e50", "1e130"),
    (18, 1800, "1e50", "1e160"),
    (20, 1800, "1e60", "1e180"),
    (None, 1800, "1e60", "1e200"),
]


# The stopping threshold tightens with |N| (docs/en/interfaces.md section 10): max(floor, min(setting, rho |N_prev|)).
GAP_RHO = Fraction(1, 1000)
GAP_FLOOR = "1e-30"


def gap_threshold(setting: str, n_prev, tighten: bool = True) -> str:
    """dualityGapThreshold for a step: the setting at the first solver call (n_prev None), else
    max(1e-30, min(setting, 1e-3 |N_prev|)). The setting and the floor are passed as written.
    [skydive].gap_threshold_tighten = false (tighten False) keeps the setting at every step: a find-boundary run
    drives N to 0, so 1e-3 |N_prev| stays about 1000 times below the gap and no call ends optimal."""
    if n_prev is None or not tighten:
        return str(setting)
    tight = GAP_RHO * abs(frac(n_prev))
    if tight >= frac(setting):
        return str(setting)
    if tight <= frac(GAP_FLOOR):
        return GAP_FLOOR
    return f"{float(tight):.6e}"


# The gap upper limit following N (docs/en/interfaces.md section 10): on unless [skydive].gap_upper_limit_track = "off"
# or gap_upper_limit_first_only = true (Ising Lambda 19 converged in 84 steps with it).
TRACK_FLOOR = 1000 * Fraction(GAP_FLOOR)
TRACK_KAPPA = "0.1"                # [skydive].gap_upper_limit_track_floor when left out


def tracked_gap_limit(setting: str, c, kappa, n_prev, n_ref) -> str:
    """The gap upper limit of a step after the solver's first call: min(setting, max(c |N_prev|, kappa |N_ref|,
    1000 floor)); the setting (as written) with no step behind, as at the first call. N_ref (boundary_reference):
    N_1, the N of the run's step 1, until the run's first record with findMinimumQ false (b); from b on there is
    no kappa term (kappa "0") unless [skydive].gap_upper_limit_track_floor is set, and then N_ref = N_b. The kappa
    term keeps the limit at the problem's own scale where N crosses zero while the solver minimizes N (with the
    limit at |N| alone the whole run shrank with N and approached zero from above). Once the run looks for the
    boundary a floor tied to any one N is overtaken as |N| goes on falling: after a cold start kappa |N_1| held
    the gap at 2e-15 and 6.2e-15 with N undecided, and kappa |N_b| would at about 8e-17; a finished boundary
    run (kappa 5e-11 by hand) had none in effect. The crossing-from-above case that kappa is for has been seen
    only while the solver minimizes N."""
    if n_prev is None:
        return str(setting)
    limit = max(frac(c) * abs(frac(n_prev)), frac(kappa) * abs(frac(n_ref)), TRACK_FLOOR)
    if limit >= frac(setting):
        return str(setting)
    return f"{float(limit):.6e}"


def boundary_reference(bfgs: dict, kappa_set: bool) -> tuple:
    """(kappa factor N_ref, its name for the records, boundary mode) for the gap upper limit and the stopping
    threshold. Before the run's first record with findMinimumQ false (b: bfgs boundary_navigator, _step): N_1,
    "N_1". From b on: none, "none from step b (boundary)", or with gap_upper_limit_track_floor set by hand
    (kappa_set) N_b, "N_b (step b)"."""
    if bfgs.get("boundary_navigator") is not None:
        if kappa_set:
            return bfgs["boundary_navigator"], f"N_b (step {bfgs['boundary_step']})", True
        return None, f"none from step {bfgs['boundary_step']} (boundary)", True
    return bfgs.get("first_navigator"), "N_1", False


def first_boundary_record(stepped: list):
    """The run's first stepped record with findMinimumQ false (the solver looking for the boundary), or None:
    b of boundary_reference, found again from the records on a resume (records before it have the field too)."""
    return next((l for l in stepped if l.get("find_minimum") is False), None)


# The phases of a run that looks for the boundary (gap_phase in the records; docs/en/interfaces.md section 10):
#   finding_minimum  before b: the floor kappa |N_1|, the threshold tightened with |N| (as set);
#   travel           from b: no floor (the gap follows |N|), the threshold still tightened, so no early optimal;
#   finish           from b with gap_threshold_tighten = false, set by hand on a resume: the next call whose gap is
#                    below the threshold ends optimal.
# Travel at a large gap is not to be trusted (points reached at a gap of 1e-15 with N < 0 were later excluded
# when solved down to 6e-29); at a small gap it is (2e-7 a step at 7e-23); without tightening a run ends
# optimal within a few steps of b. No automatic finish criterion is enabled yet: candidates tried on saved
# records fired too early.


def optimal_ending(primal: str, dual: str, boundary: bool = False) -> tuple:
    """(status, reason) of an optimal dive: N lies in [dual, primal], so its sign is decided when the two
    objectives have the same sign (docs/en/interfaces.md section 10, step 4). With opposite signs |primal|, |dual| and
    |N| are all below the gap (here the gap is |primal - dual|: in one run 5.806e-21 + 0.708e-21 =
    6.514e-21): a run finding the boundary (boundary on at this step) has its point on the boundary to the
    solver's resolution, converged; one minimizing N has not decided N's sign, stopped."""
    p, d = frac(primal), frac(dual)
    if p < 0 and d < 0:
        return "converged", "allowed"
    if p > 0 and d > 0:
        return "converged", "excluded"
    if boundary:
        return "converged", "boundary"
    return "stopped", "stopped: N undecided at optimal"


def reached_gap(reason: str, gap: str, threshold: str) -> bool:
    """A solve ended primal-dual optimal with a gap below its target."""
    if reason != "found primal-dual optimal solution" or gap is None:
        return False
    try:
        return 0 <= frac(gap) < frac(threshold)
    except ValueError:
        return False


def solver_defaults(nmax: int) -> dict:
    ck, scale, comp = next((c, s, m) for top, c, s, m in SOLVER_BY_NMAX if top is None or nmax <= top)
    return {**SOLVER_COMMON, "checkpointInterval": ck, "initialMatrixScalePrimal": scale,
            "initialMatrixScaleDual": scale, "maxComplementarity": comp}


class Run:
    def __init__(self, problem, site, node, run_dir: Path, scratch: Path = None):
        """scratch: the run's directory as execute.choose_scratch chose it; left out, under the site's one
        scratch path (tests, and sites with one)."""
        self.p, self.site, self.node, self.dir = problem, site, node, run_dir
        self.opts = problem.run["skydive"]
        self.efm = inputs.efm_options(problem.run)    # [efm] (docs/en/interfaces.md section 20)
        self.scratch = scratch or Path(site.scratch) / run_dir.name
        self.wide = problem.wide_scalar
        self.work = pmp.work_dir(self.scratch, self.wide)
        self.ck = run_dir / "checkpoint"   # the solver's checkpoint directory, on the runs file system (SPEC 7.3)
        self.blocks = self.work / "blocks"
        self.scratch_info = None    # result.json: where the run's large files were (cli)
        self.model_file = run_dir / "model.json"
        self.started = execute.now()
        self.sdp_mem = None         # pmp2sdp's measured memory and k (build_sdps); a resume sets it
        self.solve_generations = None   # before and after a solve that saved a new generation
        self.sif_sha256 = None      # the image's, worked out once at the start (cli.note_image)
        self.pmp2sdp = site.pmp2sdp           # a built-in model's are its generator's (builtin.Skydive)
        self.dynamical_sdp = site.dynamical_sdp
        self.pmp_ahead_s = 0.0      # a step's PMPs made before it (builtin.Skydive.threshold_setting): their time
        self.block_calls = []       # the block tables each of the last BLOCK_CALLS_KEPT generator calls made (prune_blocks)
        self.gen_first_s = None     # this Run's first generator call, its wall time (generator_stall_s)
        self.stall_logged = object()   # no watchdog setting logged yet
        self.t0 = time.time()       # the end block's "this job"
        self.said = {}              # detail_changed: the last text of each routine line

    # ------------------------------------------------------------ what a built-in model replaces (builtin.Skydive)

    def make_pmps(self, n: int, x: dict, bits: int):
        """Step n's PMPs, of x and its neighbours, in one generator call: (step directory, logs, name -> pmp.nsv)."""
        sdir = self.work / f"step_{n}"
        logs = self.dir / "steps" / str(n)
        pts = self.points(x)
        req = pmp.write_request(self.p, self.model_file, pts, sdir / "pmp", self.blocks / f"p{bits}", self.node.cores,
                                bits)
        if "blockPrecision" in json.loads(req.read_text())["model"] and bits < self.p.solver_precision():
            self.detail_changed("generator", n, f"the generator at {bits} bits too")
        else:
            self.said.pop("generator", None)
        before = block_tables(self.blocks)
        self.timed_generator(n, lambda stall: pmp.generate(self.site, self.node, req, logs / "generator",
                                                           stall_s=stall, wide=self.wide))
        self.prune_blocks(n, before)
        return sdir, logs, pmp.pmp_lists(sdir / "pmp", pts)

    def generator_stall_s(self) -> float | None:
        """Seconds a generator call may leave its logs and directories unchanged. [skydive].generator_watchdog
        false or a nonpositive generator_watchdog_timeout gives None; a positive timeout sets a fixed limit.
        With both settings left out, GENERATOR_STALL_* sets the limit."""
        if self.opts.get("generator_watchdog") is False:
            return None
        custom = self.opts.get("generator_watchdog_timeout")
        if custom is not None:
            seconds = float(custom)
            return seconds if seconds > 0 else None
        if self.gen_first_s is None:
            return GENERATOR_STALL_DEFAULT
        return max(GENERATOR_STALL_FLOOR, GENERATOR_STALL_FACTOR * self.gen_first_s)

    def timed_generator(self, n: int, call):
        """call(stall_s): one generator call, with None for an unmonitored wait. driver.log says the limit
        whenever it changes."""
        stall = self.generator_stall_s()
        if stall is None:
            how = "watchdog disabled"
            msg = f"step {n}: generator watchdog: disabled"
        else:
            custom = self.opts.get("generator_watchdog_timeout")
            if custom is not None:
                how = f"[skydive].generator_watchdog_timeout = {custom}"
                seconds = f"{stall:g}"
            else:
                how = (f"{GENERATOR_STALL_FACTOR} x this run's first call ({self.gen_first_s:.0f} s), at least "
                       f"{GENERATOR_STALL_FLOOR} s" if self.gen_first_s is not None else "no call timed yet: the default")
                seconds = f"{stall:.0f}"
            msg = f"step {n}: generator watchdog: {seconds} s without output ends the run ({how})"
        if stall != self.stall_logged:
            self.detail(msg)
            self.stall_logged = stall
        try:
            wall = call(stall)
        except execute.Stalled as e:
            raise execute.Stalled(f"{e}; the limit: {how}") from None
        if self.gen_first_s is None:
            self.gen_first_s = wall

    def prune_blocks(self, n: int, before: dict):
        """After a generator call: the block tables under self.blocks that neither of the last BLOCK_CALLS_KEPT
        calls made and that depend on x removed, and the directory's size logged. The generator builds a table only
        when its file is missing (scalar-blocks Build.checkCreated), so a removed table that is needed again is
        built again: nothing but time is at stake. A table's key has Delta12 and Delta34 (file name
        zzbDerivTable-d3-delta12-<r>-delta34-<r>-L...) but not the precision: make_pmps gives each precision its own
        directory, blocks/p<bits>, or a call at full precision after one at 512 bits at the same point would read
        the 512-bit tables (so it did in an earlier version). The
        Deltas change with the external dimensions, so the tables of one step are of no use to the next, except
        those with both 0 (pairs of one operator), which every step uses and which are kept. Kept: the last call's
        (a call at the same point and precision again; OPE neighbours share the centre's within a call) and the one
        before (the full precision solve after an optimal call builds its own in its precision's directory). Tables
        there at the run's start (a resume's scratch from an earlier job) are no call's: gone after the first call.
        Without pruning, a larger problem (Lambda 23) had filled a 402 GB local disk in about 60 steps. A built-in model's generator keeps its blocks between steps on purpose (builtin.Skydive.make_pmps):
        not here."""
        now = block_tables(self.blocks)
        self.block_calls = (self.block_calls + [set(now) - set(before)])[-BLOCK_CALLS_KEPT:]
        keep = set().union(*self.block_calls)
        gone = [f for f in now if f not in keep and not x_independent(f)]
        for f in gone:
            (self.blocks / f).unlink()
        gb = lambda fs: round(sum(now[f] for f in fs) / 2 ** 30, 2)
        left = [f for f in now if f not in gone]
        self.detail_changed("blocks", n, f"block tables {len(left)} files, {gb(left)} GB kept ({len(self.block_calls[-1])} "
                                         f"made by this call); {len(gone)} files, {gb(gone)} GB removed")

    def solver_base(self) -> dict:
        """The solver's options under run.toml [solver]: bt's Skydive defaults at the problem's nmax."""
        return solver_defaults((self.p.numerics["lambda"] + 1) // 2)

    def threshold_setting(self, n: int, x: dict, bits: int) -> str:
        """dualityGapThreshold's setting for the steps from n + 1 on (n the steps done, x the next point, bits the
        next call's precision)."""
        return {**self.solver_base(), **self.p.run.get("solver", {})}["dualityGapThreshold"]

    def optimal(self, dive, boundary: bool) -> tuple:
        """(status, reason) of a run whose call ended optimal at full precision."""
        return optimal_ending(dive.primal, dive.dual, boundary)

    def versions(self) -> dict:
        return {"sif": self.site.sif, "sif_sha256": self.sif_sha256,
                "generator": pmp.generator_program(self.site, self.wide),
                "pmp2sdp": self.pmp2sdp, "dynamical_sdp": self.dynamical_sdp}

    # ------------------------------------------------------------ records

    def log(self, msg: str):
        """To the job's output and driver.log (report: the levels)."""
        report.emit(self.dir, msg)

    def detail(self, msg: str):
        """To driver.log only."""
        report.emit(self.dir, f"    {msg}", echo=False)

    def detail_changed(self, key: str, n: int, text: str):
        """A routine line of step n to driver.log when its text differs from the last one of its kind."""
        if self.said.get(key) != text:
            self.said[key] = text
            self.detail(f"step {n}: {text}")

    def event(self, n: int, text: str):
        self.log(f">> step {n}: {text}")

    def warn(self, msg: str):
        self.log(f"!! {msg}")

    def watch(self) -> list:
        return report.watched(self.p.coords, self.opts.get("find_boundary_direction"))

    def show(self, line: dict, before):
        """A record's row in the step table, its x (driver.log) and its events; before: the cumulative iterations
        before its call."""
        it = report.call_iterations(line, {"iterations": before})
        self.log(report.step_row(line, self.watch(), it))
        self.detail(f"x {report.xs(line['x'])}")
        for e in report.events(line):
            self.event(line["step"], e)

    def where(self) -> dict:
        """A record's node: node 0's name; with more than one node also all of them, node 0 first (procs is
        then the processes on each)."""
        return {"node": self.node.host, "nodes": self.node.hosts} if self.node.multi else {"node": self.node.host}

    def records(self) -> int:
        f = self.dir / "solves.jsonl"
        return sum(1 for l in f.read_text().splitlines() if l.strip()) if f.exists() else 0

    def record(self, line: dict, *, preserve_checkpoint: bool = False):
        with open(self.dir / "solves.jsonl", "a+b") as f:
            if f.tell():
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(json.dumps(line).encode() + b"\n")
        if preserve_checkpoint:
            return
        # a record in state confirm: its call is done again from the generation before it, which stays
        execute.prune_kept(self.ck, self.records(),
                           self.p.run.get("skydive", {}).get("keep_checkpoints", inputs.KEEP_CHECKPOINTS)
                           + (line.get("precision_state") == "confirm"))

    def inputs_sha(self) -> dict:
        out = {name: hashlib.sha256((self.dir / name).read_bytes()).hexdigest()
               for name in ("model.json", "spectrum.toml", "objective.toml")}
        out["numerics"] = hashlib.sha256(json.dumps(self.p.numerics, sort_keys=True).encode()).hexdigest()
        return out

    def finish(self, status: str, reason: str, x: dict, steps: int, navigator=None, dive=None, n_bound=None,
               *, endpoint_efm=None):
        """dive: the step whose N (or, at optimal, whose primal, dual and gap) the ending reports; n_bound: on
        the boundary, the bound |N| <= gap (navigator is then "0")."""
        result = {"status": status, "reason": reason, "x": [x[c] for c in self.p.coords], "coords": self.p.coords,
                  "navigator": navigator, "primal": dive.primal if dive else None, "dual": dive.dual if dive else None,
                  "gap": dive.gap if dive else None, "steps": steps, "inputs": self.inputs_sha(),
                  "versions": self.versions(),
                  "start": self.started, "end": execute.now()}
        if n_bound is not None:
            result["n_bound"] = n_bound
        if endpoint_efm is not None:
            result["endpoint_efm"] = endpoint_efm
        if self.scratch_info:
            result["scratch"] = self.scratch_info
        records = read_records(self.dir)
        result["position"] = report.end_position(records, result["x"])
        pending = self.dir / "result.json.new"
        pending.write_text(json.dumps(result, indent=1) + "\n")
        pending.replace(self.dir / "result.json")
        self.log("\n".join(report.end_items(result, records, self.p.coords, self.watch(),
                                            ending(status, reason, n_bound), time.time() - self.t0)))
        execute.clear(self.site, self.node, self.scratch)    # on every node; the checkpoint is in the run's

    # ------------------------------------------------------------ a step

    def points(self, x: dict) -> dict:
        eps = frac(self.opts.get("infinitesimal", inputs.INFINITESIMAL))
        pts = {"c": dict(x)}
        for i, c in enumerate(self.p.coords):
            shifted = dict(x)
            shifted[c] = decimal_text(frac(x[c]) + eps)
            pts[f"plus_{i}"] = shifted
        return pts

    def step(self, n: int, x: dict, state: dict, procs):
        """Step n (from 1). Returns (Dive, procs, seconds)."""
        seconds = {}
        t = time.time()
        bits = state["precision"]
        sdir, logs, lists = self.make_pmps(n, x, bits)
        seconds["pmp"] = round(time.time() - t + self.pmp_ahead_s, 1)
        self.pmp_ahead_s = 0.0

        t = time.time()
        sdps = self.build_sdps(n, lists, sdir / "sdp", logs, bits)
        seconds["sdp"] = round(time.time() - t, 1)
        if self.node.others:         # pmp2sdp ran on node 0; every node reads the SDPs from its own disk (a shared
                                     # scratch: from node 0's, nothing to copy)
            copy = execute.distribute(self.site, self.node, sdir / "sdp")
            seconds["copy"] = copy["seconds"]
            self.detail(f"step {n}: SDPs to {', '.join(self.node.others)}: {copy['files']} files, "
                     f"{copy['bytes']} bytes, {copy['seconds']} s" +
                     (f"; sha256 of all {copy['sha256_same']} files the same on every node" if "sha256_same" in copy else ""))

        if procs is None:
            n_q, blocks = execute.sdp_size(sdps["c"])
            procs, why = bench.solver_procs(bench.load_bench(self.site.bench_dir, self.node.node_type),
                                            self.node.cores, n_q, blocks, self.dynamical_sdp)
            self.detail(f"solver processes {procs}: {why}")

        t = time.time()
        before = check_generation(self.ck)
        self.match_checkpoint(bits)
        loaded = check_generation(self.ck)
        solver, dynamical = self.solver_options(bits, state["gap_threshold"])
        out = sdir / "out"
        shutil.rmtree(out, ignore_errors=True)
        code = execute.run_dynamical_sdp(self.site, self.node, procs, sdps["c"],
                                         [sdps[f"plus_{i}"] for i in range(len(self.p.coords))],
                                         out, self.ck, solver, dynamical, state, logs / "dynamical_sdp",
                                         program=self.dynamical_sdp)
        seconds["dive"] = round(time.time() - t, 1)
        dive = execute.read_dive(out, code, (logs / "dynamical_sdp").with_suffix(".out"),
                                 stderr=(logs / "dynamical_sdp").with_suffix(".err"))
        for f in ("out.txt", "skydiving_out.txt"):
            if (out / f).exists():
                shutil.copy(out / f, logs / f)
        done = self.keep_generation(procs, bits)
        if done:
            seconds["checkpoint"] = done["seconds"]
            if code == 0 and done["generation"] != loaded and int(solver["precision"]) == bits:
                self.solve_generations = before, done["generation"]
        return dive, procs, seconds, sdir, lists["c"]

    def keep_generation(self, procs, bits):
        """The generation the call ended with, kept for its record (execute.keep_generation): a job killed
        later, while the solver saves again, resumes from it (docs/en/interfaces.md section 11). Its layout.json has the call's
        precision: the binary checkpoint is of that precision."""
        return execute.keep_generation(self.ck, self.records() + 1, {"nodes": self.node.all_hosts,
                                                                    "node_type": self.node.node_type, "ppn": procs,
                                                                    "precision": bits})

    def checkpoint_kept(self):
        """(layout.json, precision) of the checkpoint the next call loads: the generation kept for the last record
        (or one restored from it); its precision from layout.json, the problem's when it has none (kept before
        mixed precision). None without a checkpoint (a cold start)."""
        kept = execute.kept_for(self.ck, self.records())
        if kept is None or not (self.ck / "checkpoint.json").exists():
            return None
        lay = json.loads((kept / "layout.json").read_text())
        return lay, lay.get("precision", self.p.solver_precision())

    def match_checkpoint(self, bits: int):
        """Before a call at `bits`: its checkpoint converted when kept at another precision (up, or down when a
        mixed precision run goes back down, precision.decide)."""
        kept = self.checkpoint_kept()
        if kept is None or kept[1] == bits:
            return
        lay, have = kept
        t = time.time()
        g = precision.convert_checkpoint(self.ck, lay, have, bits)
        self.detail(f"checkpoint generation {lay['generation']} from {have} to {bits} bits as generation {g}, "
                    f"{round(time.time() - t, 1)} s")

    def build_sdps(self, n: int, lists: dict, sdp_root: Path, logs: Path, prec: int) -> dict:
        """pmp2sdp for the step's PMPs, as many at a time as the node's memory holds (docs/en/interfaces.md section 9).

        The run's first step, or the first after a resume on another node type or with other processes,
        converts the central point's SDP alone and measures it: its held memory (execute.build_sdps) is the
        peak, and k = bench.pmp2sdp_at_once of it; the other points follow k at a time. Later steps convert k
        at a time without measuring. self.sdp_mem keeps the node type, the processes, the peak, k and the step
        it was measured at, and the precision (a mixed precision run measures again when it rises; a record
        without one: the problem's); solves.jsonl records it with each step and a resume takes it from there.
        A row of bootlab bench for this model, Lambda, precision and processes on this node type
        (bench.sdp_build_row) stands for the measurement: k from its held memory, all points k at a time."""
        per = bench.pmp2sdp_procs(self.node.cores, len(lists))
        mem = self.node.mem_mb - self.site.driver_reserve_mb
        here = (self.node.node_type, per, prec)
        m = self.sdp_mem
        if not (m and (m["node_type"], m["procs"], m.get("precision", self.p.solver_precision())) == here):
            row = bench.sdp_build_row(bench.load_bench(self.site.bench_dir, self.node.node_type),
                                      self.p.model_name, self.p.numerics["lambda"], prec, per)
            if row and bench.pmp2sdp_at_once(mem, row["held_mb"]) >= 1:
                m = self.sdp_mem = {"node_type": self.node.node_type, "procs": per, "precision": prec,
                                    "peak_mb": row["held_mb"], "k": bench.pmp2sdp_at_once(mem, row["held_mb"]),
                                    "bench": row["source"]}
        if m and (m["node_type"], m["procs"], m.get("precision", self.p.solver_precision())) == here:
            at_once = min(m["k"], len(lists))
            how = f"measured at step {m['measured_at_step']}" if "measured_at_step" in m else f"bench: {m['bench']}"
            self.detail_changed("pmp2sdp", n, f"pmp2sdp {len(lists)} SDPs, {at_once} at a time with {per} processes "
                                              f"each (k = {m['k']}: {m['peak_mb']} MB an instance, {how})")
            return execute.build_sdps(self.site, self.node, lists, sdp_root, prec, logs, at_once, per,
                                      program=self.pmp2sdp)[0]
        self.detail(f"step {n}: pmp2sdp the central point's SDP alone with {per} processes, to measure its memory")
        sdps, (w,) = execute.build_sdps(self.site, self.node, {"c": lists["c"]}, sdp_root, prec, logs, 1, per,
                                        program=self.pmp2sdp)
        if w.get("measure"):         # local mode: what the watchdog read
            self.detail(f"step {n}: pmp2sdp's memory measured as {w['measure']}"
                     + (": no smaps_rollup here, RssAnon leaves the shared memory out" if w["measure"] == "rss_anon"
                        else ""))
        if w.get("watchdog") is False:
            self.detail(f"step {n}: the steps' cgroups cannot be read here: no memory watchdog for pmp2sdp, and its "
                        f"memory is the node's MemTotal - MemAvailable rise")
        k = bench.pmp2sdp_at_once(mem, w["held_mb"])
        self.sdp_mem = {"node_type": self.node.node_type, "procs": per, "precision": prec, "peak_mb": w["held_mb"], "k": k,
                        "measured_at_step": n, "cgroup_peak_mb": w["cgroup_peak_mb"], "node_mb": w["node_mb"]}
        self.detail(f"step {n}: the SDP held {w['held_mb']} MB that --mem pressure cannot reclaim (memory.peak "
                    f"{w['cgroup_peak_mb']} MB, the node's MemTotal - MemAvailable +{w['node_mb']} MB); {mem} MB / "
                    f"({w['held_mb']} MB x {bench.SDP_MEMORY_MARGIN}) = k = {k}")
        if k < 1:
            raise execute.StepFailed(f"pmp2sdp: one instance holds {w['held_mb']} MB, more than {mem} MB over "
                                     f"the margin {bench.SDP_MEMORY_MARGIN}")
        rest = {name: nsv for name, nsv in lists.items() if name != "c"}
        if rest:
            at_once = min(k, len(rest))
            self.detail(f"step {n}: pmp2sdp the other {len(rest)} SDPs, {at_once} at a time with {per} processes each")
            sdps.update(execute.build_sdps(self.site, self.node, rest, sdp_root, prec, logs, at_once, per,
                                           program=self.pmp2sdp)[0])
        return sdps

    # ------------------------------------------------------------ the loop

    def save_solve(self, line, history, x, state, threshold, dive, sdir, center):
        if not self.solve_generations or not complete_dive(dive, len(x), state["total_iterations"]):
            return
        before, generation = self.solve_generations
        source = solve_source(self.ck, history)
        if before != (source[1] if source else None):
            return
        assets = None
        if dive.verdict == "optimal":
            if self.node.others and (state["precision"] == self.p.solver_precision() or self.efm["low"]):
                self.gather_solution(sdir / "out")
            assets = optimal_assets(center, sdir / "out")
        call = solve_identity(self.p, self.ck, history, line["step"], x, state, source)
        save_json(self.ck / "kept" / str(call["record"]) / "solve.json",
                  {"call": call, "generation": generation, "threshold": threshold, "pmp": str(center), "assets": assets,
                   "record_sha256": record_digest(line), "dive": asdict(dive), "seconds": line["seconds"], "pmp2sdp": self.sdp_mem})

    def loop(self, x: dict, n: int, bfgs: dict, boundary_on: bool, procs, *, resume: bool = False, completed=None):
        """x: the point of step n + 1; bfgs: total_iterations, prev_step, prev_gradient, prev_hessian,
        prev_navigator (the N of step n), and first_call when step n + 1 is the solver's first call (a new
        run, or a resume without a checkpoint)."""
        o = self.opts
        history = read_records(self.dir, repair_tail=resume, problem=self.p if resume else None)
        recorded = history.pop() if completed and completed["recorded"] else None
        if completed is None and (resume or history) and n < o["max_steps"]:
            # A killed call can leave its outputs in scratch without a record.
            execute.clear(self.site, self.node, self.work / f"step_{n + 1}")
        threshold = (completed["threshold"] if completed else
                     self.threshold_setting(n, x, call_precision(self.p, bfgs)))
        box_min = [frac(v) for v in o["box_min"]]
        box_max = [frac(v) for v in o["box_max"]]
        direction = [str(v) for v in o.get("find_boundary_direction", [])]
        mixed = o.get("mixed_precision", False)
        jumps = o.get("large_steps", False)
        full = self.p.solver_precision()
        generator_fields = {} if self.p.builtin else {"wide_scalar": self.wide}
        self.log(report.step_header(self.p.coords, self.watch()))
        while True:
            if n >= o["max_steps"]:
                self.keep_checkpoint()
                return self.finish("unfinished", "unfinished: max steps", x, n)
            source, retry = jump.origin(history)
            if retry and not (recorded and completed.get("endpoint")):
                execute.jump_layout(self.ck, source, self.node, procs)
            state = call_state(self.p, bfgs, boundary_on, threshold)
            ref_name, tighten, phase = (state[k] for k in ("gap_limit_reference", "gap_threshold_tightened", "gap_phase"))
            # The call at full precision that decides the end keeps the run's threshold: lowered to [efm] gap, with the
            # gap upper limit above it, dynamical_sdp took an external step instead of ending optimal (the
            # certify call at 1e-30 stepped and the run went on a step); [efm] high continues it after (efm_continue).
            self.detail(f"step {n + 1}: gap upper limit {state['gap_upper_limit']} (kappa term: {ref_name}), gap "
                        f"threshold {state['gap_threshold']} ({'tightened with |N|' if tighten else 'not tightened'}), "
                        f"boundary {'on' if state['boundary_direction'] else 'off'}, phase {phase}, "
                        f"{state['precision']} bits")
            where = self.where()
            self.solve_generations = None
            endpoint = completed and completed.get("endpoint")
            spectra = completed.get("endpoint_efm") if completed else None
            try:
                if completed:
                    dive, seconds = execute.Dive(**completed["dive"]), completed["seconds"]
                    hosts = completed["layout"]["nodes"]
                    where = {"node": hosts[0], **({"nodes": hosts} if len(hosts) > 1 else {})}
                    procs, self.sdp_mem = completed["layout"]["ppn"], completed["pmp2sdp"]
                    sdir = self.work / f"step_{n + 1}"
                    center_pmp = Path(completed["pmp"])
                    self.event(n + 1, f"recover the completed solve for record {len(history) + 1}")
                    completed = None
                else:
                    dive, procs, seconds, sdir, center_pmp = self.step(n + 1, x, state, procs)
            except execute.StepFailed as e:
                status = "unfinished" if isinstance(e, execute.Stalled) else "failed"   # stalled: resumable
                if retry:
                    execute.jump_layout(self.ck, source, self.node, procs)
                self.record({"step": n + 1, "x": [x[c] for c in self.p.coords], "verdict": "aborted",
                             "reason": f"{status}: {e}", "procs": procs, **self.where(),
                             "pmp2sdp": self.sdp_mem, "precision": state["precision"], **generator_fields},
                            preserve_checkpoint=retry is not None)
                if retry:
                    self.restore_jump_checkpoint(source, procs)
                self.warn(f"step {n + 1}: {status}: {report.short_numbers(str(e))}")
                return self.finish(status, f"{status}: {e}", x, n)
            iterations, unknown = record_iterations(dive, state["total_iterations"])
            line = {"step": n + 1, "x": [x[c] for c in self.p.coords], "verdict": dive.verdict, "reason": dive.reason,
                    "navigator": dive.navigator, "primal": dive.primal, "dual": dive.dual, "gap": dive.gap,
                    "ext_step": dive.ext_step, "gradient": dive.gradient, "hessian": dive.hessian,
                    "iterations": iterations, **({"iterations_unknown": unknown} if unknown else {}),
                    "alpha_p": dive.alpha_p, "alpha_d": dive.alpha_d, "beta": dive.beta,
                    "climbed": dive.climbed, "find_minimum": dive.find_minimum,
                    "gap_upper_limit": state["gap_upper_limit"], "gap_threshold": state["gap_threshold"],
                    "gap_limit_reference": ref_name, "gap_threshold_tightened": tighten, "gap_phase": phase,
                    "boundary_on": bool(state["boundary_direction"]),
                    "procs": procs, **where, "seconds": seconds, "pmp2sdp": self.sdp_mem,
                    "precision": state["precision"], **generator_fields}
            if dive.ext_step_plus is not None:
                line["ext_step_plus"] = dive.ext_step_plus
            if mixed or jumps:
                line["call_iterations"] = (dive.iterations - state["total_iterations"] if dive.iterations is not None
                                           else dive.call_iterations)
                if state.get("first_call"):
                    line["first_call"] = True
                if jumps and dive.verdict == "stepped":
                    line.update(jump.decide(line, history, o.get("large_steps_sign_cooldown", jump.FOREVER)))
                    if "jump_retry" not in line and line["jump"] > 1 \
                            and not in_box(moved(x, dive.ext_step, line["jump"]), box_min, box_max):
                        line["jump_note"] += f"; {line['jump']} steps ahead would leave the box: 1"
                        line["jump"] = 1
                    self.detail(f"step {n + 1}: large steps: {line['jump_note']}; next point {line['jump']} steps ahead")
            back = line.get("jump_retry")
            aborted_retry = retry is not None and dive.verdict == "aborted"
            if mixed and not (back or aborted_retry):
                line.update(self.precision_fields(line, history, full))
            # Keep the source until an accepted result is written. A resume after this append can
            # restore it even if the driver was stopped before restoring it here.
            low_optimal_retry = retry is not None and dive.verdict == "optimal" and state["precision"] < full
            if (back or retry) and not endpoint:
                execute.jump_layout(self.ck, source, self.node, procs)
            confirming_retry = retry is not None and line.get("precision_state") == "confirm"
            if recorded:
                line = recorded
            else:
                self.save_solve(line, history, x, state, threshold, dive, sdir, center_pmp)
                terminal = dive.verdict == "optimal" and state["precision"] == full
                self.record(line, preserve_checkpoint=bool(back) or aborted_retry or low_optimal_retry
                            or confirming_retry or terminal)
            recorded = None
            history.append(line)
            self.show(line, state["total_iterations"])
            if back:
                x, bfgs, g = self.jump_back(line, bfgs, history)
                self.event(n + 1, f"back to the point before the jump: {back['m']} steps ahead of step "
                                  f"{back['step']}, from its generation {g} (record {back['record']})")
                shutil.rmtree(sdir, ignore_errors=True)
                execute.on_hosts(self.site, self.node, f"rm -rf {sdir}", self.node.others)
                n += 1
                continue
            if line.get("precision_state") == "confirm":
                # the same call again at full precision: the same point and BFGS state, from the generation before it
                hot = self.confirm_at_full(n + 1, line["precision"], sdir, history)
                bfgs = {**bfgs, "precision": full, "first_call": not hot,
                        "total_iterations": iterations if iterations is not None else bfgs["total_iterations"]}
                continue
            if dive.verdict == "aborted":
                if aborted_retry:
                    self.restore_jump_checkpoint(source, procs)
                self.keep_checkpoint()
                status = "failed" if dive.reason.startswith("failed:") else "unfinished"
                return self.finish(status, dive.reason, x, n)
            if dive.verdict == "optimal" and line["precision"] < full:
                if self.efm["low"]:      # this solution is gone once its scratch is (docs/en/interfaces.md section 20)
                    self.efm_stage(f"low-{line['precision']}bits-step{n + 1}", center_pmp, sdir / "out",
                                   line["precision"], x, dive)
                # the run's end is decided at full precision: the same point, the same BFGS state, once more
                logs = self.dir / "steps" / str(n + 1)
                if logs.exists():
                    logs.rename(logs.with_name(f"{n + 1}-{line['precision']}bits"))
                shutil.rmtree(sdir, ignore_errors=True)
                execute.on_hosts(self.site, self.node, f"rm -rf {sdir}", self.node.others)
                bfgs = {**bfgs, "first_call": False, "total_iterations": dive.iterations, "precision": full}
                continue
            if dive.verdict == "optimal":
                status, reason = self.optimal(dive, bool(state["boundary_direction"]))
                if status == "converged":
                    if not endpoint:
                        self.keep_endpoint(center_pmp, sdir / "out", line["precision"])
                    if spectra is None:
                        spectra = self.efm_at_end(x, dive, state, procs, n + 1, sdir, center_pmp)
                        save_json(self.dir / "endpoint" / "finish.json", {"record": record_digest(line), "endpoint_efm": spectra})
                    # a converged run keeps its endpoint and no checkpoint (docs/en/interfaces.md section 12)
                    shutil.rmtree(self.dir / "checkpoint", ignore_errors=True)
                else:
                    self.keep_checkpoint()
                if reason == "boundary":        # N reported as 0, |N| <= the gap
                    return self.finish(status, reason, x, n + 1, "0", dive, n_bound=dive.gap, endpoint_efm=spectra)
                return self.finish(status, reason, x, n + 1, None, dive, endpoint_efm=spectra)
            x_next = moved(x, dive.ext_step, line.get("jump", 1))
            negative = frac(dive.navigator) < 0
            if o.get("stop_on_negative", False) and negative:
                return self.finish("stopped", "stopped: negative navigator", x_next, n + 1, dive.navigator, dive)
            if not in_box(x_next, box_min, box_max):
                return self.finish("stopped", "stopped: left box", x, n + 1, dive.navigator, dive)
            boundary_on = boundary_on or bool(direction and negative)
            b = (bfgs.get("boundary_navigator"), bfgs.get("boundary_step"))
            if b[0] is None and dive.find_minimum is False:
                b = (dive.navigator, n + 1)
                self.event(n + 1, f"findMinimumQ false for the first time (N_b = {report.num(dive.navigator, sign=True)}): "
                                  f"travel from the next step, the gap upper limit without its kappa term (kappa |N_b| "
                                  f"when gap_upper_limit_track_floor is set); the finish is gap_threshold_tighten = false "
                                  f"on a resume")
            bfgs = {**step_bfgs(line, line.get("jump", 1), bfgs.get("prev_hessian")),
                    "total_iterations": dive.iterations, "first_call": False,
                    "first_navigator": bfgs.get("first_navigator", dive.navigator),
                    "boundary_navigator": b[0], "boundary_step": b[1],
                    "precision": line.get("precision_next")}
            shutil.rmtree(sdir, ignore_errors=True)
            execute.on_hosts(self.site, self.node, f"rm -rf {sdir}", self.node.others)
            x, n = x_next, n + 1

    def precision_fields(self, line: dict, history: list, full: int) -> dict:
        """A mixed precision record's precision_state, precision_next and precision_note (precision.decide); line
        has call_iterations and first_call, history the records before it."""
        return precision.decide(line, history, full, self.opts)     # its note: an event of the record (show)

    def restore_jump_checkpoint(self, record: int, procs):
        """Restore the source generation after recording the rejected call."""
        execute.jump_layout(self.ck, record, self.node, procs)
        return execute.restore_generation(self.ck, self.ck / "kept" / str(record))

    def jump_back(self, line: dict, bfgs: dict, history: list) -> tuple:
        """The next retry's point, BFGS state and checkpoint generation, all from the same source record."""
        r = line["jump_retry"]
        ref = history[r["record"] - 1]
        g = self.restore_jump_checkpoint(r["record"], line["procs"])
        x = moved(dict(zip(self.p.coords, ref["x"])), ref["ext_step"], r["m"])
        prev_h = _recover_hessian(history, ref["step"], len(self.p.coords))
        return x, {**bfgs, **step_bfgs(ref, r["m"], prev_h), "total_iterations": line["iterations"],
                   "precision": ref.get("precision_next"), "first_call": False}, g

    def confirm_at_full(self, n: int, bits: int, sdir: Path, history: list) -> bool:
        """Before step n is done again at full precision: its logs moved to steps/<n>-<bits>bits, its scratch
        removed, and the checkpoint set back to the generation kept for the record before it (none: a cold start,
        as the call was)."""
        record, exact = resume_checkpoint_record(history)
        if exact:
            execute.jump_layout(self.ck, record, self.node, history[-1]["procs"])
            before = self.ck / "kept" / str(record)
        else:
            before = execute.kept_for(self.ck, record)
        (self.dir / "steps" / str(n)).rename(self.dir / "steps" / f"{n}-{bits}bits")
        shutil.rmtree(sdir, ignore_errors=True)
        execute.on_hosts(self.site, self.node, f"rm -rf {sdir}", self.node.others)
        if before is None:
            shutil.rmtree(self.ck, ignore_errors=True)
            self.event(n, "again at full precision from scratch (no generation before it)")
        else:
            g = execute.restore_generation(self.ck, before)
            self.event(n, f"again at full precision from generation {g}, kept for record {before.name}")
        return before is not None

    def keep_checkpoint(self):
        """The solver's checkpoint, for a resume to start hot (docs/en/interfaces.md section 11): the run's checkpoint/,
        with the generation of every call kept (keep_generation), so already there."""

    # ------------------------------------------------------------ the EFM (docs/en/interfaces.md section 20)

    def gather_solution(self, out: Path):
        control = out.parent / "sdp" / "c" / "control.json"
        if control.is_file() and all((out / f"x_{i}.txt").is_file() for i in range(json.loads(control.read_text())["num_blocks"])):
            return
        execute.gather(self.site, self.node, out)

    def efm_stage(self, name: str, pmp_src: Path, out_dir: Path, bits: int, x: dict, dive, *, center=None, extra=None):
        """The EFM of one solve into a new directory in efm/. pmp_src is its centre's list in scratch or
        endpoint/pmp. An extra solve keeps solve.json even if it does not reach optimal. A successful analysis
        returns the directory name and the solve it used."""
        record = self.records()
        dest = self.dir / "efm" / name
        if dest.exists():     # a resume can solve the same step again; keep its earlier result and minima
            dest = dest.with_name(f"{name}-record{record}")
            attempt = 2
            while dest.exists():
                dest = dest.with_name(f"{name}-record{record}-{attempt}")
                attempt += 1
        try:
            from . import efm      # mpmath only here (efm.py: the installation's pylib)
            efm.check_available()
            dest.mkdir(parents=True)
            if extra is not None:
                (dest / "solve.json").write_text(json.dumps(extra, indent=1) + "\n")
            if extra is not None and not reached_gap(dive.reason, dive.gap, self.efm["gap"]):
                self.log(f"efm {dest.name}: the solve ended {dive.reason} (gap {dive.gap}, "
                         f"target {self.efm['gap']}): no EFM")
                return
            if pmp_src.is_dir():
                pmp_dir = pmp_src
            else:
                pmp_dir = dest / "pmp"
                pmp_dir.mkdir()
                shutil.copy(pmp_src, pmp_dir / "pmp.nsv")
                (pmp_dir / "precision").write_text(f"{bits}\n")
                pmp.write_labels(pmp_dir)
                if self.node.others:   # x_<block>.txt are written where the blocks' ranks run
                    self.gather_solution(out_dir)
            model = json.loads(self.model_file.read_text()) if self.model_file.exists() else {}
            call = {"record": record, "center_nsv": str(center or pmp_src),
                    "precision": bits, "gap": dive.gap, "reason": dive.reason}
            point = self.p.full_point({c: x[c] for c in self.p.coords})
            t = efm.run(self.site, self.node, pmp_dir, out_dir, dest, model, point, self.efm["z"],
                        self.efm["rank_factor"], stage=dest.name, log=self.log, call=call)
            self.log(f"efm {dest.name}: {len(t['rows'])} zeros, {t['class']}")
            return {"stage": dest.name, "solve": t["meta"]["solve"]}
        except Exception as e:           # noqa: BLE001 - the EFM never ends a run
            self.log(f"efm {dest.name}: failed: {type(e).__name__}: {e}")

    def efm_at_end(self, x: dict, dive, state: dict, procs, n: int, sdir: Path, center: Path):
        """After a converged end (endpoint/ kept; the step's scratch, with its PMP and SDPs, and checkpoint/ still
        there): the EFMs of [efm] (docs/en/interfaces.md section 20), none of which changes the run's end.
        - low: the confirmed solve's own, at the gap where it stopped;
        - high at other bits: a solve with its PMP and SDPs made at those bits (efm_solve);
        - high at full precision, only when [efm] gap is below the run's own stopping threshold (user 2026-11-16;
          else skipped, with a line in driver.log and efm/high-skipped.txt): the end's call (with mixed precision
          the certifying one) continues to it on this step's SDPs and checkpoint, nothing generated (efm_continue).
        The summary uses only the successful endpoint analyses returned here, best first."""
        e = self.efm
        end = self.dir / "endpoint"
        full = state["precision"]
        bits = e["precision"] or full
        spectra = []
        if (e["low"] or e["high"]) and not reached_gap(dive.reason, dive.gap, state["gap_threshold"]):
            self.log(f"efm: the endpoint solve ended {dive.reason} (gap {dive.gap}, target "
                     f"{state['gap_threshold']}): no EFM")
            return spectra
        if e["low"]:
            spectrum = self.efm_stage(f"low-{full}bits-step{n}", end / "pmp", end / "out", full, x, dive, center=center)
            if spectrum is not None:
                spectra.append(spectrum)
        if not e["high"]:
            return spectra
        run_threshold = state["gap_threshold"]
        if bits == full and frac(e["gap"]) >= frac(run_threshold):
            msg = (f"efm: the high-precision gap {e['gap']} is not below the run's gap threshold {run_threshold}, so "
                   f"no further solve")
            self.log(msg)
            (self.dir / "efm").mkdir(exist_ok=True)
            (self.dir / "efm" / "high-skipped.txt").write_text(msg + "\n")
            return spectra
        from . import efm
        try:
            efm.check_available()       # before either extra solve
        except ImportError as err:
            self.log(f"efm high-{bits}bits: {err}")
            return spectra
        try:
            if bits == full and center != end / "pmp" / "pmp.nsv":
                high = self.efm_continue(x, dive, state, procs, n, sdir, center)
            else:
                high = self.efm_solve(x, state, procs, bits)
            if high is not None and bits >= full and frac(high["solve"]["gap"]) <= frac(dive.gap):
                spectra.insert(0, high)
        except (execute.StepFailed, execute.SolverFormatError, OSError, subprocess.CalledProcessError,
                json.JSONDecodeError) as err:
            self.log(f"efm high-{bits}bits: failed: {err}")
        return spectra

    def solver_options(self, bits: int, threshold: str) -> tuple:
        """(SDPB's options, dynamical_sdp's) of a call at `bits` stopping at `threshold`."""
        solver = {**self.solver_base(),
                  **({"maxRuntime": execute.job_seconds_left() - 900} if self.node.launcher != "local" else {}),
                  **self.p.run.get("solver", {}),
                  "precision": bits,
                  "dualityGapThreshold": threshold}
        dynamical = {**DYNAMICAL_DEFAULTS, **self.p.run.get("dynamical", {}),
                     "externalParamInfinitestimal": self.opts.get("infinitesimal", inputs.INFINITESIMAL)}
        return solver, dynamical

    def efm_continue(self, x: dict, dive, state: dict, procs, n: int, sdir: Path, center: Path):
        """The end's call continued at the same point and precision to [efm] gap: the step's own SDPs (in its
        scratch) and the checkpoint the call ended with, the gap upper limit below the new threshold so the solver
        takes plain steps only and ends optimal (docs/en/interfaces.md section 20); no generator, no pmp2sdp.
        Its EFM in efm/high-<bits>bits, its numbers in solve.json there, its logs in steps/<n>-efm."""
        gap, bits = self.efm["gap"], state["precision"]
        name = f"high-{bits}bits"
        logs = self.dir / "steps" / f"{n}-efm"
        logs.mkdir(parents=True, exist_ok=True)
        sdps = {nm: sdir / "sdp" / nm for nm in ["c"] + [f"plus_{i}" for i in range(len(self.p.coords))]}
        st = {**state, "gap_threshold": gap, "gap_upper_limit": decimal_text(frac(gap) / 10),
              "boundary_direction": None, "first_call": False,
              "total_iterations": dive.iterations if dive.iterations is not None else state["total_iterations"]}
        solver, dynamical = self.solver_options(bits, gap)
        out = sdir / "out-efm"
        self.log(f"efm {name}: step {n}'s call continued to gap {gap} on its own SDPs ({bits} bits, nothing "
                 f"generated)")
        t = time.time()
        code = execute.run_dynamical_sdp(self.site, self.node, procs, sdps["c"],
                                         [sdps[f"plus_{i}"] for i in range(len(self.p.coords))],
                                         out, self.ck, solver, dynamical, st, logs / "dynamical_sdp",
                                         program=self.dynamical_sdp)
        seconds = round(time.time() - t, 1)
        d = execute.read_dive(out, code, (logs / "dynamical_sdp").with_suffix(".out"))
        self.log(f"efm {name}: {d.verdict} in {seconds} s, gap {d.gap}")
        return self.efm_stage(name, center, out, bits, x, d, extra={
            "verdict": d.verdict, "reason": d.reason, "primal": d.primal, "dual": d.dual, "gap": d.gap,
            "iterations": (d.iterations - st["total_iterations"]) if d.iterations is not None else None,
            "precision": bits, "seconds": {"dive": seconds}, "generated": False,
            "from": f"step {n}'s SDPs and checkpoint"})

    def efm_solve(self, x: dict, state: dict, procs, bits: int):
        """One more solve at the end point at `bits` to [efm] gap: the gap upper limit below the threshold, so the
        solver ends optimal without an external step (docs/en/interfaces.md section 20), from the run's
        checkpoint converted to `bits`; its EFM in efm/high-<bits>bits, its numbers in solve.json there."""
        gap = self.efm["gap"]
        st = {**state, "precision": bits, "gap_threshold": gap, "boundary_direction": None,
              "gap_upper_limit": decimal_text(frac(gap) / 10)}
        name = f"high-{bits}bits"
        self.log(f"efm {name}: one more solve at the end point, {bits} bits, to gap {gap}")
        dive, _, seconds, sdir, center = self.step("efm", x, st, procs)
        return self.efm_stage(name, center, sdir / "out", bits, x, dive, extra={
            "verdict": dive.verdict, "reason": dive.reason, "primal": dive.primal, "dual": dive.dual,
            "gap": dive.gap, "iterations": dive.iterations, "precision": bits, "seconds": seconds})

    def keep_endpoint(self, center_nsv: Path, out_dir: Path, bits: int):
        """Copy beside the live endpoint. Keep the old copy until the new one is in place."""
        end = self.dir / "endpoint"
        new, previous = self.dir / "endpoint.new", self.dir / "endpoint.previous"
        if previous.exists():
            if end.exists():
                shutil.rmtree(previous)
            else:
                previous.rename(end)
        if new.exists():
            shutil.rmtree(new)
        parts_dir = new / "pmp" / "parts"
        parts_dir.mkdir(parents=True)
        kept = []
        for p in center_nsv.read_text().split("\0"):
            if p:
                shutil.copy2(p, parts_dir / Path(p).name)
                kept.append(str(end / "pmp" / "parts" / Path(p).name))
        (new / "pmp" / "pmp.nsv").write_text("".join(f"{p}\0" for p in kept))
        (new / "pmp" / "precision").write_text(f"{bits}\n")
        pmp.write_labels(new / "pmp")
        if self.node.others:          # x_<block>.txt are written where the blocks' ranks run
            self.gather_solution(out_dir)
        shutil.copytree(out_dir, new / "out")
        # the end's call's checkpoint generation (2026-11-16): `bootlab efm run --continue-to` goes on from it at
        # the same point; 653 MB for 274 blocks of N = 3045 at 1024 bits on 256 ranks, against 5.4 GB of PMP
        kept = execute.kept_for(self.ck, self.records(), exact=True)
        if kept is not None:
            shutil.copytree(kept, new / "checkpoint")
        if end.exists():
            end.rename(previous)
        try:
            new.rename(end)
        finally:
            if not end.exists() and previous.exists():
                previous.rename(end)
        if previous.exists():
            shutil.rmtree(previous)


def continue_endpoint(problem, site, node, run_dir: Path, work: Path, gap: str, log) -> Path:
    """`bootlab efm run --continue-to`: a converged run's end point solved on to `gap` at the same point and
    precision, from endpoint/checkpoint (copied into work/, endpoint/ is left as it is) with plain sdpb (the same
    SDPB 3.0sky as the Skydive's solver): pmp2sdp of endpoint/pmp only (the neighbours are not needed), as many
    processes as the checkpoint was written with. Returns the solver's out directory (work/out)."""
    end = run_dir / "endpoint"
    if not (end / "checkpoint" / "checkpoint.json").exists():
        raise SystemExit(f"{run_dir}: endpoint/ has no checkpoint (a run converged before 2026-11-16 kept none): "
                         "nothing to continue from")
    lay = json.loads((end / "checkpoint" / "layout.json").read_text())
    bits, procs = lay["precision"], lay["ppn"]
    if len(lay.get("nodes", [1])) > 1:
        raise SystemExit("efm: the end point's checkpoint is of several nodes; --continue-to runs on one")
    ck = work / "ck"
    shutil.copytree(end / "checkpoint", ck)
    t = time.time()
    sdps, _ = execute.build_sdps(site, node, {"c": end / "pmp" / "pmp.nsv"}, work / "sdp", bits, work / "logs", 1,
                                 bench.pmp2sdp_procs(node.cores, 1))
    log(f"efm: pmp2sdp of the end point in {time.time() - t:.0f} s ({bits} bits)")
    flags = {**solver_defaults((problem.numerics["lambda"] + 1) // 2), **problem.run.get("solver", {}),
             "precision": bits, "dualityGapThreshold": gap, "writeSolution": "y,x",
             **({"maxRuntime": execute.job_seconds_left() - 900} if node.launcher != "local" else {})}
    args = [a for k, v in flags.items() for a in (f"--{k}", execute.flag(v))]
    t = time.time()
    code = execute.run_sdpb(site, node, getattr(site, "sdpb", None) or "sdpb_3.0sky", procs, sdps["c"], work / "out",
                            ck, args, work / "logs" / "sdpb")
    out = execute.read_kv(work / "out" / "out.txt") if (work / "out" / "out.txt").exists() else {}
    log(f"efm: continued to {gap} in {time.time() - t:.0f} s with {procs} processes: exit {code}, "
        f"{out.get('terminateReason')}, gap {str(out.get('dualityGap'))[:10]}")
    if out.get("terminateReason", "").strip('"') != "found primal-dual optimal solution":
        raise SystemExit("efm: the continued solve did not end optimal: no EFM")
    return work / "out"


def scaled(ext_step: list, m: int) -> list:
    """m times the solver's step, as decimal strings (the step itself when m = 1)."""
    return ext_step if m == 1 else [decimal_text(m * frac(s)) for s in ext_step]


def moved(x: dict, ext_step: list, m: int) -> dict:
    """x + m dx, coordinate by coordinate (x's order is the coordinates' and ext_step's)."""
    return {c: decimal_text(frac(v) + frac(s)) for (c, v), s in zip(x.items(), scaled(ext_step, m))}


def flat_hessian(rows: list, k: int) -> list:
    """Flatten a k x k Hessian matrix, or return [] if empty or malformed."""
    return [v for row in rows for v in row] if isinstance(rows, list) and len(rows) == k and all(
        isinstance(row, list) and len(row) == k for row in rows) else []


def _recover_hessian(history: list, max_step: int, k: int) -> list:
    """Walk backward over accepted records up to max_step to recover the latest valid Hessian."""
    for line in reversed(history):
        if jump.accepted_step(line) and line.get("step", 0) <= max_step and not line.get("jump_retry"):
            hessian = flat_hessian(line.get("hessian"), k)
            if hessian:
                return hessian
    return []


def step_bfgs(line: dict, m: int, prev_hessian: list = None) -> dict:
    """BFGS inputs from an accepted step, m steps ahead of it."""
    hessian = flat_hessian(line.get("hessian"), len(line["ext_step"])) or list(prev_hessian or [])
    return {"prev_step": scaled(line["ext_step"], m), "prev_gradient": line["gradient"],
            "prev_hessian": hessian, "prev_navigator": line["navigator"]}


def in_box(x: dict, box_min: list, box_max: list) -> bool:
    return all(lo <= frac(v) <= hi for v, lo, hi in zip(x.values(), box_min, box_max))


def ending(status: str, reason: str, n_bound=None) -> str:
    """The ending in words: the reason alone when it already starts with the status ("unfinished: max steps");
    on the boundary with the bound on |N|."""
    if reason == "boundary":
        return f"{status}: on the boundary, |N| <= {n_bound}"
    return reason if reason.startswith(status) else f"{status}: {reason}"


def start_state(problem) -> dict:
    o = problem.run["skydive"]
    x = dict(zip(problem.coords, [str(v) for v in o["start"]]))
    return {"x": x, "n": 0, "bfgs": {"total_iterations": 0, "first_call": True}, "boundary_on": False, "procs": None}


def call_precision(problem, bfgs: dict) -> int:
    """The next call's precision, chosen from the run's state and gap limit when precision is mixed."""
    full, o = problem.solver_precision(), problem.run["skydive"]
    return (bfgs.get("precision") or precision.choose(full, o["gap_upper_limit"])) if o.get("mixed_precision") else full


def call_state(problem, bfgs: dict, boundary_on: bool, threshold) -> dict:
    """The state for dynamical_sdp and its record, also checked against a solve saved before the append."""
    o, k = problem.run["skydive"], len(problem.coords)
    first = bfgs.get("first_call", False)
    n_ref, ref_name, boundary_mode = boundary_reference(bfgs, "gap_upper_limit_track_floor" in o)
    # gap_threshold_tighten = false is set by hand for the finish.
    tighten = o.get("gap_threshold_tighten", True)
    phase = ("travel" if tighten else "finish") if boundary_mode else "finding_minimum"
    if first:
        limit = str(o["gap_upper_limit"])
    elif inputs.track_c(o) is not None:
        limit = tracked_gap_limit(o["gap_upper_limit"], inputs.track_c(o),
                                  o.get("gap_upper_limit_track_floor", TRACK_KAPPA) if n_ref is not None else "0",
                                  bfgs.get("prev_navigator"), n_ref if n_ref is not None else "0")
    else:
        limit = "0" if o.get("gap_upper_limit_first_only", True) else str(o["gap_upper_limit"])
    direction = [str(v) for v in o.get("find_boundary_direction", [])]
    guess = o.get("hessian_guess", [])
    return {**bfgs, "gap_upper_limit": limit,
            "boundary_direction": direction if direction and (boundary_on or not o.get("find_boundary_when_allowed", True)) else None,
            "box_min": [str(v) for v in o["box_min"]], "box_max": [str(v) for v in o["box_max"]],
            "hessian_guess": [str(guess[i]) if i == j else "0" for i in range(k) for j in range(k)] if guess else None,
            "gap_threshold": gap_threshold(threshold, None if first else bfgs.get("prev_navigator"), tighten),
            "gap_limit_reference": ref_name, "gap_threshold_tightened": tighten, "gap_phase": phase,
            "precision": call_precision(problem, bfgs)}


def finite_values(values) -> bool:
    try:
        return all(isinstance(value, str) and Decimal(value).is_finite() for value in values)
    except InvalidOperation:
        return False


def complete_dive(dive, k: int, before: int) -> bool:
    """The small solver outputs needed to apply an already completed solve."""
    if dive.verdict not in ("stepped", "optimal") or type(dive.iterations) is not int or dive.iterations < before:
        return False
    values = [dive.primal, dive.dual, dive.gap]
    if dive.verdict == "stepped":
        vectors = (dive.ext_step, dive.gradient, dive.hessian)
        if any(not isinstance(v, list) or len(v) != k for v in vectors):
            return False
        rows_ok = all(isinstance(row, list) and len(row) == k for row in dive.hessian)
        rows_empty = all(isinstance(row, list) and not row for row in dive.hessian)
        if not (rows_ok or rows_empty):
            return False
        values += [dive.navigator, *dive.ext_step, *dive.gradient, *(h for row in dive.hessian for h in row)]
    return finite_values(values)


def check_generation(ck: Path):
    return execute.generation(ck) if (ck / "checkpoint.json").exists() else None


def solve_source(ck: Path, history: list):
    """The kept record and generation from which the solve starts, before any precision conversion."""
    record, exact = resume_checkpoint_record(history)
    kept = execute.kept_for(ck, record, exact=exact) if record else None
    return [int(kept.name), execute.generation(kept)] if kept else None


def record_digest(line: dict) -> str:
    return hashlib.sha256(json.dumps(line, sort_keys=True).encode()).hexdigest()


def save_json(path: Path, data: dict):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def optimal_assets(center: Path, out: Path):
    """Fingerprint the small file inventory, not the contents of the PMP or solution matrices."""
    try:
        parts = [Path(name) for name in center.read_text().split("\0") if name]
        control = out.parent / "sdp" / "c" / "control.json"
        blocks = json.loads(control.read_text())["num_blocks"] if control.exists() else len(list(out.glob("x_*.txt")))
        if not parts or type(blocks) is not int or blocks < 1:
            return None
        files = [*parts, out / "y.txt", *(out / f"x_{index}.txt" for index in range(blocks))]
        inventory = []
        for path in files:
            st = path.stat()
            if not path.is_file() or not st.st_size:
                return None
            inventory.append((path.name, st.st_size, st.st_mtime_ns))
        return hashlib.sha256(json.dumps(inventory).encode()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def solve_identity(problem, ck: Path, history: list, n: int, x: dict, state: dict, source) -> dict:
    """The inputs, position and checkpoint of the call whose result is about to be recorded."""
    opts = {k: v for k, v in problem.run["skydive"].items() if k not in ("max_steps", "keep_checkpoints")}
    inputs_here = [problem.model, problem.spectrum, problem.objective, problem.numerics, opts,
                   problem.run.get("solver", {}), problem.run.get("dynamical", {})]
    if getattr(problem, "fixed_coords", None):
        inputs_here.append({"fixed_coords": problem.fixed_coords})
    previous = record_digest(history[-1]) if history else None
    return {"run": str(ck.parent.resolve()), "record": len(history) + 1, "step": n, "previous": previous,
            "coords": problem.coords, "x": [x[c] for c in problem.coords],
            "state": {k: v for k, v in state.items() if v is not None},
            "inputs": hashlib.sha256(json.dumps(inputs_here, sort_keys=True, default=str).encode()).hexdigest(),
            "source": source, **({"wide_scalar": True} if problem.wide_scalar else {})}


def completed_dive(problem, run_dir: Path, history: list, *, node=None, scratch=None, logged=None, endpoint=False):
    """Recover a call before its append, or finish a recorded optimum without publishing it twice."""
    ck, record = run_dir / "checkpoint", len(history) + 1
    end = run_dir / "endpoint"
    kept = end / "checkpoint" if endpoint else ck / "kept" / str(record)
    try:
        saved = json.loads((kept / "solve.json").read_text())
        call = saved["call"]
        dive = execute.Dive(**saved["dive"])
        if not complete_dive(dive, len(problem.coords), call["state"]["total_iterations"]):
            return None
        if not isinstance(saved["seconds"], dict) or "pmp2sdp" not in saved:
            return None
        settled = end / "finish.json"
        try:
            finish = json.loads(settled.read_text()) if endpoint and settled.is_file() else {}
        except ValueError:
            finish = {}
        done = (endpoint and isinstance(finish, dict) and finish.get("record") == record_digest(logged)
                and isinstance(finish.get("endpoint_efm"), list))
        lay = execute.kept_layout(kept, None if done else node)
        if (saved["generation"], call["state"]["precision"]) != (lay["generation"], lay["precision"]):
            return None
        pmp_path = Path(saved["pmp"])
        if logged and "record_sha256" in saved and saved["record_sha256"] != record_digest(logged):
            return None
        if logged and (dive.verdict != "optimal" or any(getattr(dive, key) != logged.get(key) for key in
                       ("verdict", "reason", "primal", "dual", "gap", "iterations")) or
                       (call["x"], call["step"], lay["precision"], lay["ppn"]) !=
                       (logged["x"], logged["step"], logged["precision"], logged["procs"])):
            return None
        full = lay["precision"] == problem.solver_precision()
        if dive.verdict == "optimal" and (scratch is not None or endpoint):
            boundary = bool(call["state"].get("boundary_direction"))
            need_files = (problem.builtin or optimal_ending(dive.primal, dive.dual, boundary)[0] == "converged"
                          if full else inputs.efm_options(problem.run)["low"])
        else:
            need_files = False
        if need_files:
            if endpoint:
                pmp_path, out = end / "pmp" / "pmp.nsv", end / "out"
                if int((pmp_path.parent / "precision").read_text()) != lay["precision"]:
                    return None
            else:
                work = pmp.work_dir(scratch, problem.wide_scalar)
                out = work / f"step_{call['step']}" / "out"
                if node.all_hosts != lay["nodes"] or work.resolve() not in pmp_path.resolve().parents:
                    return None
            assets = optimal_assets(pmp_path, out)
            if not assets or execute.read_dive(out, 0) != dive:
                return None
            if "assets" in saved:
                if assets != saved["assets"]:
                    return None
            elif not saved.get("pmp_sha256") or (not endpoint and hashlib.sha256(pmp_path.read_bytes()).hexdigest() != saved["pmp_sha256"]):
                return None
        first, threshold = call["state"]["first_call"], saved["threshold"]
        if not isinstance(first, bool) or first == bool(call["source"]):
            return None
        frac(threshold)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, execute.SolverFormatError):
        return None
    s = resume_state(problem, run_dir, hot=not first, lines=history)
    state = call_state(problem, s["bfgs"], s["boundary_on"], threshold)
    source = call["source"] if endpoint else solve_source(ck, history)
    if s["n"] >= problem.run["skydive"]["max_steps"] or (not first and s["procs"] != lay["ppn"]) or \
            call != solve_identity(problem, ck, history, s["n"] + 1, s["x"], state, source):
        return None
    return {**saved, "pmp": str(pmp_path), "layout": lay, "state": s, "recorded": logged is not None,
            "endpoint_efm": finish["endpoint_efm"] if done else None,
            "endpoint": ("settled" if done else "kept") if endpoint else None}


def record_iterations(dive, before: int) -> tuple:
    """(iterations, why unknown) of a call's record: the solver's cumulative count; for an aborted call the count
    before it plus the iterations it made (its stdout), so the records count every call and a run stopped and
    resumed counts as one that was not; (None, why) when the solver's output has no iteration table."""
    if dive.verdict != "aborted":
        return dive.iterations, None
    if dive.call_iterations is None:
        return None, "no iteration table in the solver's output: this call's iterations are not counted"
    return before + dive.call_iterations, None


def resume_iterations(lines: list) -> tuple:
    """(total, warning) for a resume: the cumulative count of the last record that has one (aborted calls
    count, record_iterations); a last aborted record with its iterations unknown is passed, with a warning."""
    counted = [l for l in lines if l.get("iterations") is not None]
    total = counted[-1]["iterations"] if counted else 0
    last = lines[-1]
    if last.get("iterations_unknown"):
        return total, (f"the last call's iterations are unknown ({last['iterations_unknown']}): the cumulative "
                       f"count goes on from {total}, without that call's")
    return total, None


def physical_record(line: dict, problem) -> bool:
    dimension = len(problem.coords)
    point = line.get("x")
    if type(line.get("step")) is not int or line["step"] < 1:
        return False
    if not isinstance(point, list) or len(point) != dimension or not finite_values(point):
        return False
    if not line.get("node") or not line.get("reason"):
        return False
    if line.get("verdict") == "aborted":
        return line.get("iterations") is None or (type(line["iterations"]) is int and line["iterations"] >= 0)
    if type(line.get("procs")) is not int or line["procs"] < 1:
        return False
    opts = problem.run["skydive"]
    if opts.get("mixed_precision") and (type(line.get("precision")) is not int or
            ("jump_retry" not in line and (not line.get("precision_state") or type(line.get("precision_next")) is not int))):
        return False
    if opts.get("large_steps") and line.get("verdict") == "stepped" and (type(line.get("jump")) is not int or line["jump"] < 1):
        return False
    fields = ("verdict", "reason", "iterations", "primal", "dual", "gap", "navigator", "ext_step", "gradient", "hessian")
    return complete_dive(execute.Dive(**{key: line.get(key) for key in fields}), dimension, 0)


def read_records(run_dir: Path, *, repair_tail: bool = False, allow_torn: bool = True, problem=None, keep=None) -> list:
    wide = problem is not None and problem.wide_scalar

    def complete(line):
        if wide and type(line.get("wide_scalar")) is not bool:
            raise SystemExit(f"{run_dir}: cannot resume wide scalar Skydive: solve records lack generator provenance. "
                             "Keep the old run intact. Copy its inputs, set [skydive].start to the chosen record's "
                             "exact x in coordinate order, and start a new run without the old checkpoint.")
        return physical_record(line, problem)

    return report.read_journal(run_dir, repair_tail, allow_torn=allow_torn,
                               complete=complete if problem is not None else None, keep=keep, terminate_last=False)[0]


def resume_checkpoint_record(lines: list) -> tuple:
    """(Record number, exact) for checkpoint selection, also used by full precision confirmations."""
    source, retry = jump.origin(lines)
    if lines and lines[-1].get("verdict") == "optimal":
        return len(lines), retry is not None    # solve the same point again from its solution
    if retry:
        return source, True
    calls = precision.state_records(lines)
    if calls and calls[-1][1].get("precision_state") == "confirm":
        return calls[-1][0], False  # zero-based index of the provisional call: kept/ before it
    return len(lines), False


def resume_state(problem, run_dir: Path, hot: bool, *, lines=None) -> dict:
    """The point and BFGS state for the next call, using the accepted steps and any pending retry."""
    if lines is None:
        lines = read_records(run_dir, problem=problem)
    if not lines:
        return {**start_state(problem), "pmp2sdp": None, "warnings": []}
    last = lines[-1]
    source, retry = jump.origin(lines)
    if retry and not hot:
        raise SystemExit(f"jump retry needs a hot start from its checkpoint (source record {source})")
    ref = lines[source - 1] if source else None
    stepped = [l for l in lines[:source] if jump.accepted_step(l)]
    o = problem.run["skydive"]
    direction = o.get("find_boundary_direction", [])
    boundary_on = any(l.get("boundary_on", False) or (direction and frac(l["navigator"]) < 0) for l in stepped)
    m = ref.get("jump", 1) if ref else 1
    if retry:
        m = retry["m"]
    accepted = jump.accepted_step(last)
    n = last["step"] if accepted or "jump_retry" in last else last["step"] - 1
    x = dict(zip(problem.coords, last["x"]))
    if retry or accepted:
        x = moved(dict(zip(problem.coords, ref["x"])), ref["ext_step"], m)
    total, warning = resume_iterations(lines)
    bfgs = {"total_iterations": total, "first_call": not hot}
    if ref:
        b = first_boundary_record(stepped)  # N_1 and N_b for the tracked gap upper limit
        prev_h = _recover_hessian(lines[:source], ref["step"], len(problem.coords))
        bfgs.update({**step_bfgs(ref, m, prev_h), "first_navigator": stepped[0]["navigator"],
                     "boundary_navigator": b["navigator"] if b else None, "boundary_step": b["step"] if b else None})
    bfgs["precision"] = next((l["precision_next"] for _, l in reversed(precision.state_records(lines))
                              if "precision_next" in l), None)
    sdp_mem = next((l["pmp2sdp"] for l in reversed(lines) if l.get("pmp2sdp")), None)
    procs = last.get("procs")
    if retry and procs is None:
        procs = ref["procs"]
    return {"x": x, "n": n, "bfgs": bfgs, "boundary_on": boundary_on, "procs": procs,
            "pmp2sdp": sdp_mem, "warnings": [warning] if warning else []}
