"""Execute one step from the central point and neighbours through checkpoint retention.

The driver owns measured memory and the generator cache across steps. Use its
hooks for logging, timing and observing changes even when conversion fails.
"""
import json
import re
import shutil
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import bench, execute, pmp, run_identity
from .numbers import decimal_text, frac
from .solver_contract import SolveResult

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


def points(coords, x, infinitesimal):
    """The centre followed by exactly one positive neighbour per input coordinate."""
    eps = frac(infinitesimal)
    pts = {"c": dict(x)}
    for i, c in enumerate(coords):
        shifted = dict(x)
        shifted[c] = decimal_text(frac(x[c]) + eps)
        pts[f"plus_{i}"] = shifted
    return pts


def generator_stall_s(opts, first_s, default, factor, floor) -> float | None:
    """Seconds a generator call may leave its logs and directories unchanged. [skydive].generator_watchdog
    false or a nonpositive generator_watchdog_timeout gives None; a positive timeout sets a fixed limit.
    With both settings left out, GENERATOR_STALL_* sets the limit."""
    if opts.get("generator_watchdog") is False:
        return None
    custom = opts.get("generator_watchdog_timeout")
    if custom is not None:
        seconds = float(custom)
        return seconds if seconds > 0 else None
    if first_s is None:
        return default
    return max(floor, factor * first_s)


def timed_generator(run, n: int, call, factor, floor):
    """call(stall_s): one generator call, with None for an unmonitored wait. driver.log says the limit
    whenever it changes."""
    stall = run.generator_stall_s()
    if stall is None:
        how = "watchdog disabled"
        msg = f"step {n}: generator watchdog: disabled"
    else:
        custom = run.opts.get("generator_watchdog_timeout")
        if custom is not None:
            how = f"[skydive].generator_watchdog_timeout = {custom}"
            seconds = f"{stall:g}"
        else:
            how = (f"{factor} x this run's first call ({run.build.gen_first_s:.0f} s), at least "
                   f"{floor} s" if run.build.gen_first_s is not None else "no call timed yet: the default")
            seconds = f"{stall:.0f}"
        msg = f"step {n}: generator watchdog: {seconds} s without output ends the run ({how})"
    if stall != run.build.stall_logged:
        run.detail(msg)
        run.build.stall_logged = stall
    try:
        wall = call(stall)
    except execute.Stalled as e:
        raise execute.Stalled(f"{e}; the limit: {how}") from None
    if run.build.gen_first_s is None:
        run.build.gen_first_s = wall


def make_pmps(run, n: int, x: dict, bits: int):
    """Step n's PMPs, of x and its neighbours, in one generator call: (step directory, logs, name -> pmp.nsv)."""
    sdir = run.work / f"step_{n}"
    logs = run.dir / "steps" / str(n)
    pts = run.points(x)
    run_identity.verify_model(run.p, run.model_file)
    req = pmp.write_request(run.p, run.model_file, pts, sdir / "pmp", run.blocks / f"p{bits}", run.node.cores,
                            bits)
    if "blockPrecision" in json.loads(req.read_text())["model"] and bits < run.p.solver_precision():
        run.detail_changed("generator", n, f"the generator at {bits} bits too")
    else:
        run.said.pop("generator", None)
    before = block_tables(run.blocks)
    run.timed_generator(n, lambda stall: pmp.generate(run.site, run.node, req, logs / "generator",
                                                       stall_s=stall, wide=run.wide))
    run.prune_blocks(n, before)
    return sdir, logs, pmp.pmp_lists(sdir / "pmp", pts)


def prune_blocks(run, n: int, before: dict, keep_calls: int):
    """After a generator call: the block tables under run.blocks that neither of the last BLOCK_CALLS_KEPT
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
    now = block_tables(run.blocks)
    run.build.block_calls = (run.build.block_calls + [set(now) - set(before)])[-keep_calls:]
    keep = set().union(*run.build.block_calls)
    gone = [f for f in now if f not in keep and not x_independent(f)]
    for f in gone:
        (run.blocks / f).unlink()
    gb = lambda fs: round(sum(now[f] for f in fs) / 2 ** 30, 2)
    left = [f for f in now if f not in gone]
    run.detail_changed("blocks", n, f"block tables {len(left)} files, {gb(left)} GB kept ({len(run.build.block_calls[-1])} "
                                     f"made by this call); {len(gone)} files, {gb(gone)} GB removed")


def build_sdps(run, n: int, lists: dict, sdp_root: Path, logs: Path, prec: int) -> dict:
    if (getattr(run, "opts", {}).get("sparse_perturbations") and not run.node.multi
            and not run.wide and not run.p.builtin):
        from . import sparse_perturbations

        def build(manifests, log_dir):
            return _build_sdps(run, n, manifests, sdp_root, log_dir, prec)

        return sparse_perturbations.convert(lists, sdp_root, logs, prec, build, program=run.pmp2sdp)
    return _build_sdps(run, n, lists, sdp_root, logs, prec)


def _build_sdps(run, n: int, lists: dict, sdp_root: Path, logs: Path, prec: int) -> dict:
    """pmp2sdp for the step's PMPs, limited by both allocated cores and memory (docs/en/interfaces.md section 9).

    The run's first step, or the first after a resume on another node type or with other processes,
    converts the central point's SDP alone and measures it: its held memory (execute.build_sdps) is the
    peak, and k = bench.pmp2sdp_at_once of it; the other points follow k at a time. Later steps convert k
    at a time without measuring. run.build.sdp_mem keeps the node type, the processes, the peak, k and the step
    it was measured at, and the precision (a mixed precision run measures again when it rises; a record
    without one: the problem's); solves.jsonl records it with each step and a resume takes it from there.
    A row of bootlab bench for this model, Lambda, precision and processes on this node type
    (bench.sdp_build_row) stands for the measurement: k from its held memory, all points k at a time."""
    per = bench.pmp2sdp_procs(run.node.cores, len(lists))
    cpu_limit = run.node.cores // per
    mem = run.node.mem_mb - run.site.driver_reserve_mb
    if mem <= 0:
        raise execute.StepFailed("pmp2sdp: no memory left after the driver reserve")
    here = (run.node.node_type, per, prec)
    m = run.build.sdp_mem
    if not (m and (m["node_type"], m["procs"], m.get("precision", run.p.solver_precision())) == here):
        row = bench.sdp_build_row(bench.load_bench(run.site.bench_dir, run.node.node_type),
                                  run.p.model_name, run.p.numerics["lambda"], prec, per)
        if row and bench.pmp2sdp_at_once(mem, row["held_mb"]) >= 1:
            m = run.build.sdp_mem = {"node_type": run.node.node_type, "procs": per, "precision": prec,
                                "peak_mb": row["held_mb"], "k": bench.pmp2sdp_at_once(mem, row["held_mb"]),
                                "bench": row["source"]}
    if m and (m["node_type"], m["procs"], m.get("precision", run.p.solver_precision())) == here:
        # A resume can have a smaller allocation even on the same node type.
        capacity = bench.pmp2sdp_at_once(mem, m["peak_mb"])
        # A failed measurement can leave k=0. It remains unusable until the peak fits.
        k = min(m["k"], capacity) if m["k"] else capacity
        if k < 1:
            raise execute.StepFailed(f"pmp2sdp: measured peak {m['peak_mb']} MB with margin "
                                     f"{bench.SDP_MEMORY_MARGIN} exceeds the current {mem} MB")
        if k != m["k"]:
            m = run.build.sdp_mem = {**m, "k": k}
        at_once = min(k, cpu_limit, len(lists))
        how = f"measured at step {m['measured_at_step']}" if "measured_at_step" in m else f"bench: {m['bench']}"
        run.detail_changed("pmp2sdp", n, f"pmp2sdp {len(lists)} SDPs, {at_once} at a time with {per} processes "
                                          f"each (k = {m['k']}: {m['peak_mb']} MB an instance, {how})")
        return execute.build_sdps(run.site, run.node, lists, sdp_root, prec, logs, at_once, per,
                                  program=run.pmp2sdp)[0]
    run.detail(f"step {n}: pmp2sdp the central point's SDP alone with {per} processes, to measure its memory")
    sdps, (w,) = execute.build_sdps(run.site, run.node, {"c": lists["c"]}, sdp_root, prec, logs, 1, per,
                                    program=run.pmp2sdp)
    if w.get("measure"):         # local mode: what the watchdog read
        run.detail(f"step {n}: pmp2sdp's memory measured as {w['measure']}"
                 + (": no smaps_rollup here, RssAnon leaves the shared memory out" if w["measure"] == "rss_anon"
                    else ""))
    if w.get("watchdog") is False:
        run.detail(f"step {n}: the steps' cgroups cannot be read here: no memory watchdog for pmp2sdp, and its "
                    f"memory is the node's MemTotal - MemAvailable rise")
    k = bench.pmp2sdp_at_once(mem, w["held_mb"])
    run.build.sdp_mem = {"node_type": run.node.node_type, "procs": per, "precision": prec, "peak_mb": w["held_mb"], "k": k,
                    "measured_at_step": n, "cgroup_peak_mb": w["cgroup_peak_mb"], "node_mb": w["node_mb"]}
    if w["held_mb"] > 0:
        run.detail(f"step {n}: the SDP held {w['held_mb']} MB that --mem pressure cannot reclaim (memory.peak "
                    f"{w['cgroup_peak_mb']} MB, the node's MemTotal - MemAvailable +{w['node_mb']} MB); {mem} MB / "
                    f"({w['held_mb']} MB x {bench.SDP_MEMORY_MARGIN}) = k = {k}")
    else:
        run.detail(f"step {n}: no positive pmp2sdp memory sample, converting one SDP at a time")
    if k < 1:
        raise execute.StepFailed(f"pmp2sdp: one instance holds {w['held_mb']} MB, more than {mem} MB over "
                                 f"the margin {bench.SDP_MEMORY_MARGIN}")
    rest = {name: nsv for name, nsv in lists.items() if name != "c"}
    if rest:
        at_once = min(k, cpu_limit, len(rest))
        run.detail(f"step {n}: pmp2sdp the other {len(rest)} SDPs, {at_once} at a time with {per} processes each")
        sdps.update(execute.build_sdps(run.site, run.node, rest, sdp_root, prec, logs, at_once, per,
                                       program=run.pmp2sdp)[0])
    return sdps


def run_step(run, n: int, x: dict, state: dict, procs):
    """Step n (from 1). Return the Dive, process count, timings, step directory and central PMP."""
    seconds = {}
    t = time.time()
    bits = state["precision"]
    sdir, logs, lists = run.make_pmps(n, x, bits)
    seconds["pmp"] = round(time.time() - t + run.build.pmp_ahead_s, 1)
    run.build.pmp_ahead_s = 0.0

    t = time.time()
    sdps = run.build_sdps(n, lists, sdir / "sdp", logs, bits)
    seconds["sdp"] = round(time.time() - t, 1)
    if run.node.others:         # pmp2sdp ran on node 0; every node reads the SDPs from its own disk (a shared
                                 # scratch: from node 0's, nothing to copy)
        copy = execute.distribute(run.site, run.node, sdir / "sdp")
        seconds["copy"] = copy["seconds"]
        run.detail(f"step {n}: SDPs to {', '.join(run.node.others)}: {copy['files']} files, "
                 f"{copy['bytes']} bytes, {copy['seconds']} s" +
                 (f"; sha256 of all {copy['sha256_same']} files the same on every node" if "sha256_same" in copy else ""))

    if procs is None:
        n_q, blocks = getattr(run, "sdp_size", execute.sdp_size)(sdps["c"])
        procs, why = bench.solver_procs(bench.load_bench(run.site.bench_dir, run.node.node_type),
                                        run.node.cores, n_q, blocks, run.dynamical_sdp, precision=bits)
        run.detail(f"solver processes {procs}: {why}")

    t = time.time()
    if run.ck_store is not None:
        before = run.ck_store.current_generation()
        run.match_checkpoint(bits)
        loaded = run.ck_store.current_generation()
    solver, dynamical = run.solver_options(bits, state["gap_threshold"])
    out = sdir / "out"
    shutil.rmtree(out, ignore_errors=True)
    result, seconds["dive"] = run.solve(x, state, sdps, procs, solver, dynamical, out, logs, t, step=n)
    run.attempt.effective = result.effective
    run.attempt.low_state = result.low_state
    for f in ("out.txt", "skydiving_out.txt"):
        if (out / f).exists():
            shutil.copy(out / f, logs / f)
    done = run.keep_generation(procs, bits) if run.ck_store is not None else None
    if done:
        seconds["checkpoint"] = done["seconds"]
        if result.exit_code == 0 and done["generation"] != loaded and int(solver["precision"]) == bits:
            run.attempt.generations = before, done["generation"]
            if result.low_seed is not None:
                result.low_seed.publish(run.ck_store.record_path(run.records() + 1))
    return result.to_dive(), procs, seconds, sdir, lists["c"]


def recover_step(run, completed, step, record):
    """Reuse a verified receipt with its original mode and precision input."""
    layout = completed["layout"]
    hosts = layout["nodes"]
    where = {"node": hosts[0], **({"nodes": hosts} if len(hosts) > 1 else {})}
    run.build.sdp_mem = completed["pmp2sdp"]
    run.event(step, f"recover the completed solve for record {record}")
    result = SolveResult.from_v1(completed)
    run.attempt.effective = result.effective
    run.attempt.low_state = result.low_state
    return (result.dive, layout["ppn"], completed["seconds"],
            run.work / f"step_{step}", Path(completed["pmp"]), where)
