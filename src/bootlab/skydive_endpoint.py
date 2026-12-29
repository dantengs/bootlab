"""Endpoint publication, continuation and optional extremal-functional analysis.

Use the active driver's hooks for subsequent solves and EFM stages. This keeps
built-in generators, injected solvers and delayed mpmath loading intact.
"""
import json
import shutil
import subprocess
import time
from pathlib import Path

from . import bench, execute, pmp, solver_io
from .checkpoint_store import CheckpointStore
from .numbers import decimal_text, frac
from .skydive_journal import archive_low_logs, record_digest, save_json
from .skydive_state import reached_gap


def refine_optimum(run, step, bits, x, dive, sdir, center_pmp):
    """Archive the low-precision optimum before solving the same point at full precision."""
    if run.efm["low"] and run.replay is None:
        run.efm_stage(f"low-{bits}bits-step{step}", center_pmp, sdir / "out", bits, x, dive)
    archive_low_logs(run.dir, step, bits)
    run._discard_step(sdir)


def finish_optimal(run, n, x, state, dive, line, procs, sdir, center_pmp, endpoint, spectra):
    """Publish a full-precision optimum once, including on recovery after a partial publication."""
    if run.replay is not None:
        return run.finish("replayed", "recorded optimum", x, n, dive=dive)
    status, reason = run.optimal(dive, bool(state["boundary_direction"]), state["gap_threshold"])
    if status == "converged":
        if not endpoint:
            run.keep_endpoint(center_pmp, sdir / "out", line["precision"])
        if spectra is None:
            run._efm_had_error = False
            spectra = run.efm_at_end(x, dive, state, procs, n, sdir, center_pmp)
            finish = {"record": record_digest(line), "endpoint_efm": spectra}
            if run._efm_had_error:
                finish["efm_complete"] = False
            save_json(run.dir / "endpoint" / "finish.json", finish)
        # a converged run keeps its endpoint and no checkpoint (docs/en/interfaces.md section 12)
        if run.ck_store is not None:
            shutil.rmtree(run.ck, ignore_errors=True)
    else:
        run.keep_checkpoint()
    if reason == "boundary":        # N reported as 0, |N| <= the gap
        return run.finish(status, reason, x, n, "0", dive, n_bound=dive.gap, endpoint_efm=spectra)
    return run.finish(status, reason, x, n, None, dive, endpoint_efm=spectra)


def gather_solution(run, out: Path):
    control = out.parent / "sdp" / "c" / "control.json"
    if control.is_file() and all((out / f"x_{i}.txt").is_file() for i in range(json.loads(control.read_text())["num_blocks"])):
        return
    execute.gather(run.site, run.node, out)


def efm_stage(run, name: str, pmp_src: Path, out_dir: Path, bits: int, x: dict, dive, *, center=None, extra=None):
    """The EFM of one solve into a new directory in efm/. pmp_src is its centre's list in scratch or
    endpoint/pmp. An extra solve keeps solve.json even if it does not reach optimal. A successful analysis
    returns the directory name and the solve it used."""
    record = run.records()
    dest = run.dir / "efm" / name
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
        if extra is not None and not reached_gap(dive.reason, dive.gap, run.efm["gap"]):
            run._efm_had_error = True
            run.log(f"efm {dest.name}: the solve ended {dive.reason} (gap {dive.gap}, "
                     f"target {run.efm['gap']}): no EFM")
            return
        if pmp_src.is_dir():
            pmp_dir = pmp_src
        else:
            pmp_dir = dest / "pmp"
            pmp_dir.mkdir()
            shutil.copy(pmp_src, pmp_dir / "pmp.nsv")
            (pmp_dir / "precision").write_text(f"{bits}\n")
            pmp.write_labels(pmp_dir)
            if run.node.others:   # x_<block>.txt are written where the blocks' ranks run
                run.gather_solution(out_dir)
        model = run.p.model
        call = {"record": record, "center_nsv": str(center or pmp_src),
                "precision": bits, "gap": dive.gap, "reason": dive.reason}
        point = run.p.full_point({c: x[c] for c in run.p.coords})
        solver = {**run.solver_base(), **run.p.run.get("solver", {})}
        # The low solve may use the driver's dynamic threshold. Its gap was checked by the caller.
        solver.pop("dualityGapThreshold", None)
        if extra is not None:
            solver["dualityGapThreshold"] = run.efm["gap"]
        t = efm.run(run.site, run.node, pmp_dir, out_dir, dest, model, point, run.efm["z"],
                    run.efm["rank_factor"], stage=dest.name, log=run.log, call=call, solver=solver)
        run.log(f"efm {dest.name}: {len(t['rows'])} zeros, {t['class']}")
        if t["class"] == "incomplete":
            run._efm_had_error = True
            return None
        return {"stage": dest.name, "solve": t["meta"]["solve"]}
    except Exception as e:           # noqa: BLE001 - the EFM never ends a run
        run._efm_had_error = True
        run.log(f"efm {dest.name}: failed: {type(e).__name__}: {e}")


def efm_at_end(run, x: dict, dive, state: dict, procs, n: int, sdir: Path, center: Path):
    """After a converged end (endpoint/ kept; the step's scratch, with its PMP and SDPs, and checkpoint/ still
    there): the EFMs of [efm] (docs/en/interfaces.md section 20), none of which changes the run's end.
    - low: the confirmed solve's own, at the gap where it stopped;
    - high at other bits: a solve with its PMP and SDPs made at those bits (efm_solve);
    - high at full precision, only when [efm] gap is below the run's own stopping threshold (
      else skipped, with a line in driver.log and efm/high-skipped.txt): the end's call (with mixed precision
      the certifying one) continues to it on this step's SDPs and checkpoint, nothing generated (efm_continue).
    The summary uses only the successful endpoint analyses returned here, best first."""
    e = run.efm
    end = run.dir / "endpoint"
    full = state["precision"]
    bits = e["precision"] or full
    spectra = []
    if (e["low"] or e["high"]) and not reached_gap(dive.reason, dive.gap, state["gap_threshold"]):
        run._efm_had_error = True
        run.log(f"efm: the endpoint solve ended {dive.reason} (gap {dive.gap}, target "
                 f"{state['gap_threshold']}): no EFM")
        return spectra
    if e["low"]:
        spectrum = run.efm_stage(f"low-{full}bits-step{n}", end / "pmp", end / "out", full, x, dive, center=center)
        if spectrum is not None:
            spectra.append(spectrum)
        else:
            run._efm_had_error = True
    if not e["high"]:
        return spectra
    run_threshold = state["gap_threshold"]
    if bits == full and frac(e["gap"]) >= frac(run_threshold):
        msg = (f"efm: the high-precision gap {e['gap']} is not below the run's gap threshold {run_threshold}, so "
               f"no further solve")
        run.log(msg)
        (run.dir / "efm").mkdir(exist_ok=True)
        (run.dir / "efm" / "high-skipped.txt").write_text(msg + "\n")
        return spectra
    from . import efm
    try:
        efm.check_available()       # before either extra solve
    except ImportError as err:
        run._efm_had_error = True
        run.log(f"efm high-{bits}bits: {err}")
        return spectra
    try:
        if bits == full and center != end / "pmp" / "pmp.nsv":
            high = run.efm_continue(x, dive, state, procs, n, sdir, center)
        else:
            high = run.efm_solve(x, state, procs, bits)
        if high is None:
            run._efm_had_error = True
        elif bits >= full and frac(high["solve"]["gap"]) <= frac(dive.gap):
            spectra.insert(0, high)
    except (execute.StepFailed, execute.SolverFormatError, OSError, subprocess.CalledProcessError,
            json.JSONDecodeError) as err:
        run._efm_had_error = True
        run.log(f"efm high-{bits}bits: failed: {err}")
    return spectra


def efm_continue(run, x: dict, dive, state: dict, procs, n: int, sdir: Path, center: Path):
    """The end's call continued at the same point and precision to [efm] gap: the step's own SDPs (in its
    scratch) and the checkpoint the call ended with, the gap upper limit below the new threshold so the solver
    takes plain steps only and ends optimal (docs/en/interfaces.md section 20); no generator, no pmp2sdp.
    Its EFM in efm/high-<bits>bits, its numbers in solve.json there, its logs in steps/<n>-efm."""
    gap, bits = run.efm["gap"], state["precision"]
    name = f"high-{bits}bits"
    logs = run.dir / "steps" / f"{n}-efm"
    logs.mkdir(parents=True, exist_ok=True)
    sdps = {nm: sdir / "sdp" / nm for nm in ["c"] + [f"plus_{i}" for i in range(len(run.p.coords))]}
    st = {**state, "gap_threshold": gap, "gap_upper_limit": decimal_text(frac(gap) / 10),
          "boundary_direction": None, "first_call": False,
          "total_iterations": dive.iterations if dive.iterations is not None else state["total_iterations"]}
    solver, dynamical = run.solver_options(bits, gap)
    out = sdir / "out-efm"
    run.log(f"efm {name}: step {n}'s call continued to gap {gap} on its own SDPs ({bits} bits, nothing "
             f"generated)")
    t = time.time()
    result, seconds = run.solve(x, st, sdps, procs, solver, dynamical, out, logs, t, step="efm", read_stderr=False)
    d = result.to_dive()
    if d.iterations is not None and d.iterations < st["total_iterations"]:
        raise execute.SolverFormatError("EFM continuation cumulative iteration count decreased")
    run.log(f"efm {name}: {d.verdict} in {seconds} s, gap {d.gap}")
    return run.efm_stage(name, center, out, bits, x, d, extra={
        "verdict": d.verdict, "reason": d.reason, "primal": d.primal, "dual": d.dual, "gap": d.gap,
        "iterations": (d.iterations - st["total_iterations"]) if d.iterations is not None else None,
        "precision": bits, "seconds": {"dive": seconds}, "generated": False,
        "from": f"step {n}'s SDPs and checkpoint"})


def efm_solve(run, x: dict, state: dict, procs, bits: int):
    """One more solve at the end point at `bits` to [efm] gap: the gap upper limit below the threshold, so the
    solver ends optimal without an external step (docs/en/interfaces.md section 20), from the run's
    checkpoint converted to `bits`; its EFM in efm/high-<bits>bits, its numbers in solve.json there."""
    gap = run.efm["gap"]
    st = {**state, "precision": bits, "gap_threshold": gap, "boundary_direction": None,
          "gap_upper_limit": decimal_text(frac(gap) / 10)}
    name = f"high-{bits}bits"
    run.log(f"efm {name}: one more solve at the end point, {bits} bits, to gap {gap}")
    dive, _, seconds, sdir, center = run.step("efm", x, st, procs)
    return run.efm_stage(name, center, sdir / "out", bits, x, dive, extra={
        "verdict": dive.verdict, "reason": dive.reason, "primal": dive.primal, "dual": dive.dual,
        "gap": dive.gap, "iterations": dive.iterations, "precision": bits, "seconds": seconds})


def keep_endpoint(run, center_nsv: Path, out_dir: Path, bits: int):
    """Copy beside the live endpoint. Keep the old copy until the new one is in place."""
    end = run.dir / "endpoint"
    new, previous = run.dir / "endpoint.new", run.dir / "endpoint.previous"
    if previous.exists():
        if end.exists():
            shutil.rmtree(previous)
        else:
            previous.rename(end)
    if new.exists():
        shutil.rmtree(new)
    sampled = center_nsv.name == "sampled.nsv"
    parts_dir = new / "sdp" / "c" if sampled else new / "pmp" / "parts"
    parts_dir.mkdir(parents=True)
    kept = []
    for p in center_nsv.read_text().split("\0"):
        if p:
            rel = Path(p).name
            if (parts_dir / rel).exists():
                rel = Path(str(len(kept))) / rel
                (parts_dir / rel).parent.mkdir(exist_ok=True)
            shutil.copy2(p, parts_dir / rel)
            kept.append(str(end / parts_dir.relative_to(new) / rel))
    manifest = parts_dir.parent / ("sampled.nsv" if sampled else "pmp.nsv")
    manifest.write_text("".join(f"{p}\0" for p in kept))
    (manifest.parent / "precision").write_text(f"{bits}\n")
    if getattr(run, "bound_solver", None):
        args = [arg for key, value in run.bound_solver.items() if value is not False
                for arg in ([f"--{key}"] if value is True else [f"--{key}", execute.flag(value)])]
        (new / "pmp" / "sdpb.args.json").write_text(json.dumps(args) + "\n")
    if not sampled:
        pmp.write_labels(new / "pmp")
    if run.node.others:          # x_<block>.txt are written where the blocks' ranks run
        run.gather_solution(out_dir)
    shutil.copytree(out_dir, new / "out")
    # the end's call's checkpoint generation: `bootlab efm run --continue-to` goes on from it at
    # the same point; 653 MB for 274 blocks of N = 3045 at 1024 bits on 256 ranks, against 5.4 GB of PMP
    kept = run.ck_store.kept_for(run.records(), exact=True) if run.ck_store is not None else None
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
    store = CheckpointStore(end / "checkpoint")
    if store.current_generation() is None:
        raise SystemExit(f"{run_dir}: endpoint/ has no checkpoint (a run converged before 2026-11-16 kept none): "
                         "nothing to continue from")
    lay = store.layout(end / "checkpoint")
    bits, procs = lay["precision"], lay["ppn"]
    if len(lay.get("nodes", [1])) > 1:
        raise SystemExit("efm: the end point's checkpoint is of several nodes; --continue-to runs on one")
    ck = work / "ck"
    shutil.copytree(end / "checkpoint", ck)
    t = time.time()
    from . import efm
    manifest = efm.local_manifest(end / "pmp", work, efm.resolve_pmp_parts(end / "pmp"))
    flags = {**solver_io.solver_settings(problem, run_dir),
             "precision": bits, "dualityGapThreshold": gap, "writeSolution": "y,x",
             **({"maxRuntime": execute.job_seconds_left() - 900} if node.launcher != "local" else {})}
    flags.pop("findBoundaryDirection", None)
    flags.pop("centeringRThreshold", None)
    # The generator chooses the PMP reader. The plain solver must match the Skydive
    # checkpoint writer, which can be a different version from the scan solver.
    converter = site.generators[problem.model["generator"]]["pmp2sdp"] if problem.builtin else site.pmp2sdp
    sdps, _ = execute.build_sdps(site, node, {"c": manifest}, work / "sdp", bits, work / "logs", 1,
                                 bench.pmp2sdp_procs(node.cores, 1), program=converter)
    log(f"efm: pmp2sdp of the end point in {time.time() - t:.0f} s ({bits} bits)")
    args = [a for k, v in flags.items() if v is not False
            for a in ([f"--{k}"] if v is True else [f"--{k}", execute.flag(v)])]
    t = time.time()
    code = execute.run_sdpb(site, node, getattr(site, "sdpb", None) or "sdpb_3.0sky", procs, sdps["c"], work / "out",
                            ck, args, work / "logs" / "sdpb")
    out = execute.read_kv(work / "out" / "out.txt") if (work / "out" / "out.txt").exists() else {}
    log(f"efm: continued to {gap} in {time.time() - t:.0f} s with {procs} processes: exit {code}, "
        f"{out.get('terminateReason')}, gap {str(out.get('dualityGap'))[:10]}")
    if code or out.get("terminateReason", "").strip('"') != solver_io.PRIMAL_DUAL_OPTIMAL:
        raise SystemExit("efm: the continued solve did not end optimal: no EFM")
    solver_io.check_residuals(out, solver_io.PRIMAL_DUAL_OPTIMAL, flags, required=True)
    if not solver_io.objective_gap_consistent(out.get("primalObjective"), out.get("dualObjective"),
                                              out.get("dualityGap"), max_gap_raw=gap, strict_upper=True):
        raise SystemExit("efm: the continued solve has an inconsistent or excessive objective gap: no EFM")
    return work / "out"
