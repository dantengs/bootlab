"""Skydive state transitions and termination rules shared by fresh runs and recovery.

No files, process launch or Run instance. Coordinates follow the input order.
"""
from fractions import Fraction

from . import dual_mu_deploy, inputs, jump, precision
from .numbers import decimal_text, frac
from .solver_modes import DualMu, mode_settings, uses_optimized_solver
from .adaptive_mu import resolve
from .solver_defaults import GAP_FLOOR
from .solver_io import DUAL_FEASIBLE, PRIMAL_DUAL_OPTIMAL, PRIMAL_FEASIBLE, finite_values, objective_gap_consistent
from .trajectory import Action, Transition, accepted_step, action

# The stopping threshold tightens with |N| (docs/en/interfaces.md section 10): max(floor, min(setting, rho |N_prev|)).
GAP_RHO = Fraction(1, 1000)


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


def optimal_ending(primal: str, dual: str, boundary: bool = False, reason: str = None,
                   gap: str = None, threshold: str = None, *, builtin: bool = False) -> tuple:
    """(status, reason) of an optimal dive (docs/en/interfaces.md section 10, step 4).

    At primal-dual optimality, N lies in [dual, primal]: same sign decides allowed/excluded, and opposite signs
    can certify a boundary when the reported gap meets this call's target. Unilateral feasibility proves only one bound
    (primal feasible: N <= primal; dual feasible: N >= dual), so only the proven side converges and boundary
    does not apply. Feasible jumps do not certify the navigator sign."""
    if builtin and reason != PRIMAL_DUAL_OPTIMAL:
        return "stopped", f"stopped: {reason}"
    if reason == PRIMAL_DUAL_OPTIMAL:
        if not finite_values([primal, dual]):
            return "stopped", "stopped: missing objective bounds"
        p, d = frac(primal), frac(dual)
        if threshold is None or not objective_gap_consistent(primal, dual, gap, max_gap_raw=threshold):
            if boundary and d <= 0 <= p:
                return "stopped", "stopped: boundary gap not certified"
            return "stopped", "stopped: objective gap not certified"
        if builtin:  # OPE bounds have no navigator sign.
            return "converged", "optimum"
        if p < 0 and d < 0:
            return "converged", "allowed"
        if p > 0 and d > 0:
            return "converged", "excluded"
        if boundary:
            if d <= 0 <= p and reached_gap(reason, gap, threshold) and objective_gap_consistent(
                    primal, dual, gap, max_gap_raw=threshold, strict_upper=True):
                return "converged", "boundary"
            return "stopped", "stopped: boundary gap not certified"
        return "stopped", "stopped: N undecided at optimal"
    if reason == PRIMAL_FEASIBLE:
        if finite_values([primal]) and frac(primal) < 0:
            return "converged", "allowed"
        return "stopped", "stopped: primal feasible only, N not proven excluded"
    if reason == DUAL_FEASIBLE:
        if finite_values([dual]) and frac(dual) > 0:
            return "converged", "excluded"
        return "stopped", "stopped: dual feasible only, N not proven allowed"
    return "stopped", f"stopped: {reason} does not certify navigator sign"


def reached_gap(reason: str, gap: str, threshold: str) -> bool:
    """A solve ended primal-dual optimal with a gap below its target."""
    if reason != PRIMAL_DUAL_OPTIMAL or gap is None or threshold is None:
        return False
    try:
        return 0 <= frac(gap) < frac(threshold)
    except (ValueError, ZeroDivisionError):
        return False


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
        if accepted_step(line) and line.get("step", 0) <= max_step:
            hessian = flat_hessian(line.get("hessian"), k)
            if hessian:
                return hessian
    return []


def step_bfgs(line: dict, m: int, prev_hessian: list = None) -> dict:
    """BFGS inputs from an accepted step, m steps ahead of it."""
    hessian = flat_hessian(line.get("hessian"), len(line["ext_step"])) or list(prev_hessian or [])
    update = line.get("dual_feedback")
    return {**({"dual_targets": update["next"]} if update else {}),
            "prev_step": scaled(line["ext_step"], m), "prev_gradient": line["gradient"],
            "prev_hessian": hessian, "prev_navigator": line["navigator"]}


def source_state(coords, history, plan: Transition):
    """Rebuild the point and BFGS inputs from one accepted record, including on a live retry."""
    ref = history[plan.source - 1]
    if plan.retry or plan.consumes_step:
        x = moved(dict(zip(coords, ref["x"])), ref["ext_step"], plan.multiplier)
    else:
        x = dict(zip(coords, history[-1]["x"]))
    previous = _recover_hessian(history[:plan.source], ref["step"], len(coords))
    return x, step_bfgs(ref, plan.multiplier, previous)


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
    return (bfgs.get("precision") or precision.choose(full, mode_settings(o).initial_sizing_gap)) if o.get("mixed_precision") else full


def kernel_identity(problem) -> dict:
    """Pin the executable selected for the whole run, including unpaired lead and finish calls."""
    opts = problem.run["skydive"]
    if opts.get("sparse_perturbations"):
        return {"sparse_solver_sha256": dual_mu_deploy.SPARSE_SHA256}
    if not opts.get("dual_mu") and "freezeOnNegative" not in problem.run.get("dynamical", {}):
        return {}
    beta, optimized = opts.get("dual_mu_beta_mode"), uses_optimized_solver(opts)
    revision, digest = dual_mu_deploy.pin(beta, optimized=optimized)
    return {"dual_mu_kernel": dual_mu_deploy.site_key(beta, optimized=optimized),
            "dual_mu_revision": revision, "dual_mu_sha256": digest}


def call_state(problem, bfgs: dict, boundary_on: bool, threshold) -> dict:
    """The state for dynamical_sdp and its record, also checked against a solve saved before the append."""
    # Full precision keeps the run threshold. Applying the tighter EFM gap here
    # once caused an extra external step. Only the later EFM solve uses it.
    o, k = problem.run["skydive"], len(problem.coords)
    first = bfgs.get("first_call", False)
    n_ref, ref_name, boundary_mode = boundary_reference(bfgs, "gap_upper_limit_track_floor" in o)
    # gap_threshold_tighten = false is set by hand for the finish.
    tighten = o.get("gap_threshold_tighten", True)
    phase = ("travel" if tighten else "finish") if boundary_mode else "finding_minimum"
    effective = gap_threshold(threshold, None if first else bfgs.get("prev_navigator"), tighten)
    mode = DualMu.configured(o)
    if mode and mode.adaptive:
        targets = bfgs.get("dual_targets", mode.initial_targets())
        if mode.start_upper is not None:
            bfgs = {**bfgs, "dual_mu_start_upper": mode.start_upper}
        if mode.relative_entry:
            bfgs = {**bfgs, "dual_mu_relative_entry": True}
        if mode.low_handoff:
            bfgs = {**bfgs, "dual_mu_low_handoff": True}
        if mode.warm_low:
            bfgs = {**bfgs, "dual_mu_warm_low": True}
        for key in ("dual_mu_seed_max_shift", "dual_mu_handoff_factor"):
            if key in o:
                bfgs = {**bfgs, key: str(o[key])}
        mode = resolve(mode, targets)
        bfgs = {**bfgs, "dual_targets": targets}
        if mode and mode.stable_centering:
            bfgs["dual_mu_stable_centering"] = True
            if mode.beta_mode:
                bfgs["dual_mu_beta_mode"] = mode.beta_mode
            if mode.profile != "legacy":
                bfgs["dual_mu_profile"] = mode.profile
    elif "dual_targets" in bfgs:
        bfgs = {k: v for k, v in bfgs.items() if k != "dual_targets"}
    if mode:
        limit, ref_name = mode.upper, "none (fixed)"
        # The legacy seven-digit formatter can round a tightened threshold up to the low target.
        if frac(effective) > frac(threshold):
            effective = str(threshold)
    elif first:
        limit = str(o["gap_upper_limit"])
    elif inputs.track_c(o) is not None:
        limit = tracked_gap_limit(o["gap_upper_limit"], inputs.track_c(o),
                                  o.get("gap_upper_limit_track_floor", TRACK_KAPPA) if n_ref is not None else "0",
                                  bfgs.get("prev_navigator"), n_ref if n_ref is not None else "0")
    else:
        limit = "0" if o.get("gap_upper_limit_first_only", True) else str(o["gap_upper_limit"])
    direction = [str(v) for v in inputs.boundary_direction(problem.run)]
    active = boundary_on or not o.get("find_boundary_direction") or not o.get("find_boundary_when_allowed", True)
    guess = o.get("hessian_guess", [])
    return {**bfgs, **kernel_identity(problem), "gap_upper_limit": limit, **({"solver_mode": mode.settings()} if mode else {}),
            "boundary_direction": direction if direction and active else None,
            "box_min": [str(v) for v in o["box_min"]], "box_max": [str(v) for v in o["box_max"]],
            "hessian_guess": [str(guess[i]) if i == j else "0" for i in range(k) for j in range(k)] if guess else None,
            "gap_threshold": effective,
            "gap_limit_reference": ref_name, "gap_threshold_tightened": tighten, "gap_phase": phase,
            "precision": call_precision(problem, bfgs)}


def bounded_jump(line, history, x, box_min, box_max, cooldown=None, *, profile=None):
    """Limit forward jumps to the box. A retry moves from its source, not from x."""
    fields = jump.decide(line, history, cooldown, profile=profile)
    m = fields["jump"]
    if "jump_retry" not in fields and m > 1 and not in_box(moved(x, line["ext_step"], m), box_min, box_max):
        fields["jump_note"] += f"; {m} steps ahead would leave the box: 1"
        fields["jump"] = 1
    return fields


def preserve_checkpoint(line, retry, full):
    """Keep a retry's source until acceptance and an optimum until publication."""
    selected = action(line, full, retry)
    return selected in (Action.RETRY, Action.OPTIMAL) or (retry is not None and selected != Action.ADVANCE)


def advance_bfgs(previous, line):
    """Next accepted state, including the first observed boundary reference."""
    b = previous.get("boundary_navigator"), previous.get("boundary_step")
    if b[0] is None and line["find_minimum"] is False:
        b = line["navigator"], line["step"]
    return {**step_bfgs(line, line.get("jump", 1), previous.get("prev_hessian")),
            "total_iterations": line["iterations"], "first_call": False,
            "first_navigator": previous.get("first_navigator", line["navigator"]),
            "boundary_navigator": b[0], "boundary_step": b[1],
            "precision": line.get("precision_next")}
