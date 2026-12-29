"""Skydive solve records, v1 receipts, replay identity and interrupted-run recovery."""
import hashlib
import json
from pathlib import Path

from . import adaptive_mu, dual_mu_deploy, inputs, report, solver_io, trajectory
from .checkpoint_store import CheckpointStore
from .numbers import frac
from .skydive_state import (
    call_state, first_boundary_record, kernel_identity, optimal_ending, source_state, start_state,
)
from .solver_io import check_dive, finite_values
from .solver_defaults import DYNAMICAL_DEFAULTS
from .solver_modes import DUAL_PROFILES, DualMu

STAGED_KEYS = ("dual_mu_start_upper", "dual_mu_relative_entry", "dual_mu_low_handoff", "dual_mu_warm_low",
               "dual_mu_seed_max_shift", "dual_mu_handoff_factor")
KERNEL_KEYS = ("dual_mu_kernel", "dual_mu_revision", "dual_mu_sha256")


def archive_low_logs(run_dir: Path, step: int, bits: int):
    """Idempotent across interruptions on either side of the rename."""
    logs = run_dir / "steps" / str(step)
    saved = logs.with_name(f"{step}-{bits}bits")
    if logs.is_dir() and saved.exists():
        # A failed full solve can cause another confirmation at this same logical step.
        history = read_records(run_dir)
        if any(row["step"] == step and row.get("precision") == bits and
               (row.get("precision_state") == "confirm" or row["verdict"] == "optimal")
               for row in history[:-1]):
            saved = saved.with_name(f"{saved.name}-record{len(history)}")
    if logs.is_dir() and not saved.exists():
        logs.rename(saved)


def append_record(run_dir: Path, line: dict):
    """Append one complete line, including after a record missing only its newline."""
    with open(run_dir / "solves.jsonl", "a+b") as f:
        if f.tell():
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write(json.dumps(line).encode() + b"\n")


def solve_record(step, point, state, dive, *, procs, where, seconds, memory, generator, track_calls):
    """Build the journal row before jump and precision decisions, preserving v1 field order."""
    ref_name, tighten, phase = (state[k] for k in ("gap_limit_reference", "gap_threshold_tightened", "gap_phase"))
    iterations, unknown = record_iterations(dive, state["total_iterations"])
    line = {"step": step, "x": point, "verdict": dive.verdict, "reason": dive.reason,
            "navigator": dive.navigator, "primal": dive.primal, "dual": dive.dual, "gap": dive.gap,
            "ext_step": dive.ext_step, "gradient": dive.gradient, "hessian": dive.hessian,
            "iterations": iterations, **({"iterations_unknown": unknown} if unknown else {}),
            "alpha_p": dive.alpha_p, "alpha_d": dive.alpha_d, "beta": dive.beta,
            "climbed": dive.climbed, "find_minimum": dive.find_minimum,
            "gap_upper_limit": state["gap_upper_limit"], "gap_threshold": state["gap_threshold"],
            "gap_limit_reference": ref_name, "gap_threshold_tightened": tighten, "gap_phase": phase,
            "boundary_on": bool(state["boundary_direction"]),
            "procs": procs, **where, "seconds": seconds, "pmp2sdp": memory,
            "precision": state["precision"], **generator}
    if dive.ext_step_plus is not None:
        line["ext_step_plus"] = dive.ext_step_plus
    line.update(kernel_fields(state))
    if "solver_mode" in state:
        line["solver_mode"] = state["solver_mode"]
        if state.get("dual_mu_stable_centering"):
            line["dual_mu_stable_centering"] = True
            if "dual_mu_beta_mode" in state:
                line["dual_mu_beta_mode"] = state["dual_mu_beta_mode"]
            if "dual_mu_profile" in state:
                line["dual_mu_profile"] = state["dual_mu_profile"]
    for key in STAGED_KEYS:
        if key in state:
            line[key] = state[key]
    if "dual_targets" in state and dive.verdict == "stepped":
        line["dual_mu_adaptive"] = True  # distinguish a missing update from a pre-adaptive row
    if track_calls:
        line["call_iterations"] = (dive.iterations - state["total_iterations"] if dive.iterations is not None
                                   else dive.call_iterations)
        if state.get("first_call"):
            line["first_call"] = True
    return line


def complete_dive(dive, k: int, before: int) -> bool:
    """The small solver outputs needed to apply an already completed solve."""
    if dive.verdict not in ("stepped", "optimal") or type(dive.iterations) is not int or dive.iterations < before:
        return False
    if dive.verdict == "optimal":
        # The call is complete even when the evidence for a boundary or for one of the bounds is missing.
        return dive.reason in solver_io.OPTIMAL
    try:
        check_dive(dive, k)
    except solver_io.SolverFormatError:
        return False
    return True


def check_generation(ck: Path):
    return CheckpointStore(ck).current_generation()


def solve_source(ck: Path, history: list):
    """The kept record and generation from which the solve starts, before any precision conversion."""
    record, exact = resume_checkpoint_record(history)
    kept = CheckpointStore(ck).kept_for(record, exact=exact) if record else None
    return [int(kept.name), CheckpointStore(kept).generation()] if kept else None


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


def kernel_fields(state):
    return {k: state[k] for k in (*KERNEL_KEYS, "sparse_solver_sha256") if k in state}


def solve_inputs(problem, *, legacy=False) -> str:
    opts = {k: v for k, v in problem.run["skydive"].items() if k not in ("max_steps", "keep_checkpoints")}
    inputs_here = [problem.model, problem.spectrum, problem.objective, problem.numerics, opts,
                   problem.run.get("solver", {}), problem.run.get("dynamical", {})]
    if opts.get("sparse_perturbations"):
        inputs_here.append({"sparse_solver": dual_mu_deploy.pin(sparse=True)})
    elif not legacy and (pin := kernel_identity(problem)):
        inputs_here.append(pin)
    if getattr(problem, "fixed_coords", None):
        inputs_here.append({"fixed_coords": problem.fixed_coords})
    return hashlib.sha256(json.dumps(inputs_here, sort_keys=True, default=str).encode()).hexdigest()


def solve_identity(problem, ck: Path, history: list, n: int, x: dict, state: dict, source) -> dict:
    """The inputs, position and checkpoint of the call whose result is about to be recorded."""
    previous = record_digest(history[-1]) if history else None
    return {"run": str(ck.parent.resolve()), "record": len(history) + 1, "step": n, "previous": previous,
            "coords": problem.coords, "x": [x[c] for c in problem.coords],
            "state": {k: v for k, v in state.items() if v is not None},
            "inputs": solve_inputs(problem),
            "source": source, **({"wide_scalar": True} if problem.wide_scalar else {})}


def check_replay_history(call: dict, history: list):
    """Check the original journal chain, not replay timings or paths. There is no live checkpoint."""
    if "record" in call and call["record"] != len(history) + 1:
        raise ValueError("replay record differs from history")
    if "previous" in call:
        previous = None
        if history:
            last = history[-1]
            previous = last["replay"].get("record_sha256") if "replay" in last else record_digest(last)
        if call["previous"] != previous:
            raise ValueError("replay previous record differs from history")
    source = call.get("source")
    if source is not None:
        record, exact = resume_checkpoint_record(history)
        if not (isinstance(source, list) and len(source) == 2 and all(type(v) is int for v in source)
                and 0 < source[0] <= record and source[1] >= 0 and (not exact or source[0] == record)):
            raise ValueError("invalid replay source record")
        origin = history[source[0] - 1].get("replay", {})
        if origin and (origin.get("run"), origin.get("generation")) != (call.get("run"), source[1]):
            raise ValueError("replay source generation differs from history")


def read_spectrum(path: Path) -> dict:
    """Validate fields shared by recovery and the endpoint report, including every displayed row."""
    s = json.loads(path.read_text())
    meta = s["meta"]
    if (not isinstance(meta, dict) or type(meta["precision (bits)"]) is not int
            or not isinstance(s["rows"], list) or not isinstance(s["class"], str)
            or type(s["thresholds_agree"]) is not bool or not finite_values([s["gap"]]) or frac(s["gap"]) < 0):
        raise ValueError("incomplete spectrum")
    if "solve" in meta:
        solve = meta["solve"]
        if ((meta["precision (bits)"], s["gap"]) != (solve["precision"], solve["gap"])
                or not isinstance(solve["coords"], list) or not isinstance(solve["x"], list)
                or not all(isinstance(c, str) for c in solve["coords"]) or not finite_values(solve["x"])
                or len(set(solve["coords"])) != len(solve["coords"])
                or len(solve["coords"]) != len(solve["x"])):
            raise ValueError("inconsistent spectrum receipt")
    for row in s["rows"]:
        if (not isinstance(row["channel"], str) or type(row["spin"]) is not int or not finite_values([row["delta"]])
                or not isinstance(row["flags"], list) or not all(isinstance(flag, str) for flag in row["flags"])):
            raise ValueError("bad spectrum row")
        for matrix in (row["M"], row.get("M_c1", [])):
            if not isinstance(matrix, list) or not all(isinstance(v, list) and len(v) == len(matrix)
                                                      and finite_values(v) for v in matrix):
                raise ValueError("bad spectrum matrix")
    for ward in s.get("stress", []):
        if not isinstance(ward, dict) or (ward.get("kind") != "ward" and
                (not {"channel", "delta", "ratios", "spread", "ward_c"} <= ward.keys()
                 or not finite_values([ward["delta"]]))):
            raise ValueError("bad Ward check")
    return s


def spectra_present(run_dir: Path, refs) -> bool:
    """A finish receipt is reusable only if every registered spectrum still names that solve."""
    if not isinstance(refs, list):
        return False
    for ref in refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("solve"), dict):
            return False
        stage = ref.get("stage")
        if not isinstance(stage, str) or not stage or stage in (".", "..") or "/" in stage or "\\" in stage:
            return False
        try:
            data = read_spectrum(run_dir / "efm" / stage / "spectrum.json")
            if data["class"] == "incomplete" or data["meta"]["stage"] != stage or data["meta"]["solve"] != ref["solve"]:
                return False
        except (KeyError, TypeError, ValueError, OSError):
            return False
    return True


def completed_dive(problem, run_dir: Path, history: list, *, node=None, scratch=None, logged=None, endpoint=False):
    """Recover a call before its append, or finish a recorded optimum without publishing it twice."""
    ck, record = run_dir / "checkpoint", len(history) + 1
    end = run_dir / "endpoint"
    store = CheckpointStore(ck)
    kept = end / "checkpoint" if endpoint else store.record_path(record)
    try:
        saved = json.loads((kept / "solve.json").read_text())
        call = saved["call"]
        dive = solver_io.Dive(**saved["dive"])
        if not complete_dive(dive, len(problem.coords), call["state"]["total_iterations"]):
            return None
        if not isinstance(saved["seconds"], dict) or "pmp2sdp" not in saved:
            return None
        state = call["state"]
        if ("solver_mode" in state or "dual_targets" in state) and not isinstance(saved.get("record_sha256"), str):
            return None
        need_files = False
        if dive.verdict == "optimal" and (scratch is not None or endpoint):
            if state["precision"] == problem.solver_precision():
                ending = optimal_ending(dive.primal, dive.dual, bool(state.get("boundary_direction")),
                                        dive.reason, dive.gap, state.get("gap_threshold"), builtin=problem.builtin)
                need_files = ending[0] == "converged"
            else:
                need_files = inputs.efm_options(problem.run)["low"]
        settled = end / "finish.json"
        try:
            finish = json.loads(settled.read_text()) if endpoint and settled.is_file() else {}
        except ValueError:
            finish = {}
        done = (endpoint and need_files and isinstance(finish, dict) and finish.get("record") == record_digest(logged)
                and finish.get("efm_complete", True) is True
                and spectra_present(run_dir, finish.get("endpoint_efm")))
        lay = store.kept_layout(kept, None if done else node)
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
        if need_files:
            if endpoint:
                pmp_path = end / ("sdp/sampled.nsv" if pmp_path.name == "sampled.nsv" else "pmp/pmp.nsv")
                out = end / "out"
                if int((pmp_path.parent / "precision").read_text()) != lay["precision"]:
                    return None
            else:
                from .pmp import work_dir
                work = work_dir(scratch, problem.wide_scalar)
                out = work / f"step_{call['step']}" / "out"
                if node.all_hosts != lay["nodes"] or work.resolve() not in pmp_path.resolve().parents:
                    return None
            assets = optimal_assets(pmp_path, out)
            use_archived = endpoint and (end / "pmp" / "sdpb.args.json").is_file()
            settings = solver_io.solver_settings(problem, run_dir, None if use_archived else call["step"])
            solver_io.check_residuals(solver_io.read_kv(out / "out.txt"), dive.reason, settings, required=True)
            actual = solver_io.read_dive(out, 0, solver=settings)
            # Before three-state flags, the reader filled in False when the solver printed no flag.
            if actual.find_minimum is None and dive.find_minimum is False:
                actual.find_minimum = False
            if not assets or actual != dive:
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
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, solver_io.SolverFormatError):
        return None
    s = resume_state(problem, run_dir, hot=not first, lines=history)
    state = call_state(problem, s["bfgs"], s["boundary_on"], threshold)
    source = call["source"] if endpoint else solve_source(ck, history)
    if s["n"] >= problem.run["skydive"]["max_steps"] or (not first and s["procs"] != lay["ppn"]) or \
            call != solve_identity(problem, ck, history, s["n"] + 1, s["x"], state, source):
        return None
    if endpoint:
        # An older driver could have published an uncertified solve. Its checkpoint can still be used.
        endpoint = "kept" if need_files else "rejected"
        if done:
            endpoint = "settled"
    return {**saved, "pmp": str(pmp_path), "layout": lay, "state": s, "recorded": logged is not None,
            "endpoint_efm": finish["endpoint_efm"] if done else None, "endpoint": endpoint or None}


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
    if "replay" in line:
        return False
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
    # Strategy switches may have changed since this row was committed.
    if "precision_next" in line and (type(line["precision_next"]) is not int or line["precision_next"] < 1):
        return False
    if "precision_state" in line and "jump_retry" not in line and "precision_next" not in line:
        return False
    if "jump" in line and (type(line["jump"]) is not int or line["jump"] < 1):
        return False
    fields = ("verdict", "reason", "iterations", "primal", "dual", "gap", "navigator", "ext_step", "gradient", "hessian")
    return complete_dive(solver_io.Dive(**{key: line.get(key) for key in fields}), dimension, 0)


def _check_adaptive_source(problem, run_dir, lines):
    """Verify the accepted source, never a provisional call or a rejected landing."""
    opts = problem.run.get("skydive", {})
    # Switching the grid reader mid-run would mix checkpoint provenance and
    # invalidate paired timing. Enforce the same pin on single-mu rows too.
    expected = dual_mu_deploy.SPARSE_SHA256 if opts.get("sparse_perturbations") else None
    if any(line.get("sparse_solver_sha256") != expected for line in lines):
        raise SystemExit("sparse_perturbations or its solver digest changed. Use a new run directory")
    # Changing policy after a committed solve is allowed (e.g. beta proposals
    # to legacy). Check each recorded pin against its own family, independent
    # of whether the current card has already switched back to ordinary CPU.
    pins = {dual_mu_deploy.site_key(**options): dual_mu_deploy.pin(**options)
            for options in ({}, {"beta": True}, {"optimized": True})}
    for line in lines:
        if not any(key in line for key in KERNEL_KEYS):
            continue
        key = line.get("dual_mu_kernel")
        if not isinstance(key, str) or pins.get(key) != (line.get("dual_mu_revision"), line.get("dual_mu_sha256")):
            raise SystemExit("recorded dual-mu solver pin changed or missing. Use a new run directory.")
    if not opts.get("dual_mu_adaptive"):
        return
    source, _ = trajectory.origin(lines)
    if not source:
        return
    row = lines[source - 1]
    try:
        receipt = CheckpointStore(run_dir / "checkpoint").record_path(source) / "solve.json" if run_dir else None
        if receipt and receipt.is_file():
            saved = json.loads(receipt.read_bytes())
            if "dual_targets" not in saved["call"]["state"] and "dual_feedback" not in row and "dual_mu_adaptive" not in row:
                return  # a fixed-mode call before enabling the controller
            if saved["record_sha256"] != record_digest(row):
                raise ValueError("record digest mismatch")
            if saved["call"]["inputs"] != solve_inputs(problem):
                return  # do not reinterpret a verified decision with changed run controls
        previous = next((r.get("dual_feedback") for r in reversed(lines[:source - 1])
                         if trajectory.accepted_step(r)), None)
        if previous is None and "dual_feedback" not in row and "dual_mu_adaptive" not in row:
            return  # legacy source without a retained receipt
        controls = dict(opts)
        for key in STAGED_KEYS:
            controls.pop(key, None)
            if key in row:
                controls[key] = row[key]
        base = DualMu.configured(controls)
        targets = previous["next"] if previous is not None else base.initial_targets()
        mode = adaptive_mu.resolve(base, targets)
        update = row["dual_feedback"]
        if row.get("solver_mode") != (mode.settings() if mode else None) or (not mode and "solver_mode" in row):
            raise ValueError("source mode disagrees with preceding decision")
        low = update.get("low_state")
        if mode:
            solver = solver_io.solver_settings(problem, run_dir, row["step"])
            dyn = problem.run.get("dynamical", {})
            key = "centeringRThreshold"
            adaptive_mu.validate_low_state(low, mode.low, solver.get(key, dyn.get(key, DYNAMICAL_DEFAULTS[key])), solver)
            if not all(0 < frac(row[k]) <= 1 for k in ("alpha_p", "alpha_d")):
                raise ValueError("invalid damping")
        # A legacy row remains the decision made under its own control law.
        # The current card takes effect on the next solve only.
        stable = row.get("dual_mu_stable_centering", False)
        if type(stable) is not bool or (stable and not mode):
            raise ValueError("invalid centering mode")
        controls["dual_mu_stable_centering"] = stable
        beta_mode = row.get("dual_mu_beta_mode", 0)
        if type(beta_mode) is not int or beta_mode not in (0, 1, 2) or (beta_mode and not stable):
            raise ValueError("invalid dual-mu beta mode")
        if "dual_mu_profile" in row and (row["dual_mu_profile"] not in DUAL_PROFILES or not stable or beta_mode):
            raise ValueError("invalid dual-mu profile")
        dive = solver_io.Dive("stepped", row["reason"], alpha_p=row["alpha_p"], alpha_d=row["alpha_d"],
                              primal=row.get("primal"), dual=row.get("dual"), gap=row.get("gap"),
                              gradient=row["gradient"], ext_step=row["ext_step"])
        if adaptive_mu.feedback(controls, targets, dive, low, previous) != update:
            raise ValueError("feedback disagrees with source")
    except (AttributeError, KeyError, OSError, TypeError, ValueError, ZeroDivisionError, solver_io.SolverFormatError) as exc:
        raise solver_io.SolverFormatError(f"invalid adaptive source record {source}: {exc}") from exc


def read_records(run_dir: Path, *, repair_tail: bool = False, allow_torn: bool = True, problem=None, keep=None,
                 before_truncate=None) -> list:
    wide = problem is not None and problem.wide_scalar

    def complete(line):
        if "replay" in line:
            raise SystemExit(f"{run_dir}: cannot resume from replay records")
        if (type(line.get("step")) is not int or not line.get("reason") or not line.get("node")
                or not isinstance(line.get("x"), list) or not line["x"] and problem.coords):
            return False
        if len(line["x"]) != len(problem.coords):
            raise SystemExit(f"{run_dir}: physical coordinate count differs from the recorded solve")
        if wide and type(line.get("wide_scalar")) is not bool:
            raise SystemExit(f"{run_dir}: cannot resume wide scalar Skydive: solve records lack generator provenance. "
                             "Keep the old run intact. Copy its inputs, set [skydive].start to the chosen record's "
                             "exact x in coordinate order, and start a new run without the old checkpoint.")
        return physical_record(line, problem)

    lines = report.read_journal(run_dir, repair_tail, allow_torn=allow_torn,
                                complete=complete if problem is not None else None, keep=keep, terminate_last=False,
                                before_truncate=before_truncate)[0]
    if problem is not None:
        _check_adaptive_source(problem, run_dir, lines)
    return lines


def resume_checkpoint_record(lines: list) -> tuple:
    """(Record number, exact) for checkpoint selection, also used by full precision confirmations."""
    return trajectory.transition(lines).checkpoint


def next_precision(problem, decision):
    """Map a saved choice to the current target on resume and on every jump rollback."""
    bits = decision.get("precision_next")
    if bits is None or not problem.run["skydive"].get("mixed_precision"):
        return bits
    full = problem.solver_precision()
    return full if decision.get("precision_state") in ("confirm", "high", "locked") else min(bits, full)


def resume_state(problem, run_dir: Path, hot: bool, *, lines=None) -> dict:
    """The point and BFGS state for the next call, using the accepted steps and any pending retry."""
    if lines is None:
        lines = read_records(run_dir, problem=problem)
    else:
        _check_adaptive_source(problem, run_dir, lines)
    if not lines:
        return {**start_state(problem), "pmp2sdp": None, "warnings": []}
    last = lines[-1]
    plan = trajectory.transition(lines)
    source, retry = plan.source, plan.retry
    if retry and not hot:
        raise SystemExit(f"jump retry needs a hot start from its checkpoint (source record {source})")
    ref = lines[source - 1] if source else None
    stepped = [l for l in lines[:source] if trajectory.accepted_step(l)]
    direction = inputs.boundary_direction(problem.run)
    boundary_on = any(l.get("boundary_on", False) or (direction and frac(l["navigator"]) < 0) for l in stepped)
    n = last["step"] if plan.consumes_step else last["step"] - 1
    total, warning = resume_iterations(lines)
    bfgs = {"total_iterations": total, "first_call": not hot}
    if ref:
        b = first_boundary_record(stepped)  # N_1 and N_b for the tracked gap upper limit
        x, previous = source_state(problem.coords, lines, plan)
        bfgs.update({**previous, "first_navigator": stepped[0]["navigator"],
                     "boundary_navigator": b["navigator"] if b else None, "boundary_step": b["step"] if b else None})
    else:
        x = dict(zip(problem.coords, last["x"]))
    decision = next((row for _, row in reversed(trajectory.state_records(lines)) if "precision_next" in row), {})
    # Even a fixed-precision optimum without a precision_next must be re-solved at full.
    bfgs["precision"] = (problem.solver_precision() if last["verdict"] == "optimal"
                         and problem.run["skydive"].get("mixed_precision") else next_precision(problem, decision))
    sdp_mem = next((l["pmp2sdp"] for l in reversed(lines) if l.get("pmp2sdp")), None)
    procs = last.get("procs")
    if retry and procs is None:
        procs = ref["procs"]
    return {"x": x, "n": n, "bfgs": bfgs, "boundary_on": boundary_on, "procs": procs,
            "pmp2sdp": sdp_mem, "warnings": [warning] if warning else []}


def inputs_sha(run_dir, numerics) -> dict:
    out = {name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
           for name in ("model.json", "spectrum.toml", "objective.toml")}
    out["numerics"] = hashlib.sha256(json.dumps(numerics, sort_keys=True).encode()).hexdigest()
    return out


def write_result(run_dir, result, *, dive, n_bound, endpoint_efm, scratch, replay):
    """Add the optional v1 fields, calculate position from the journal and publish atomically."""
    if dive is not None:
        result["solver_reason"] = dive.reason
    if n_bound is not None:
        result["n_bound"] = n_bound
    if endpoint_efm is not None:
        result["endpoint_efm"] = endpoint_efm
    if scratch:
        result["scratch"] = scratch
    if replay is not None:
        result.update(status="replayed", replay=replay, versions={"backend": "replay"})
    records = read_records(run_dir)
    result["position"] = report.end_position(records, result["x"])
    pending = run_dir / "result.json.new"
    pending.write_text(json.dumps(result, indent=1) + "\n")
    pending.replace(run_dir / "result.json")
    return result, records
