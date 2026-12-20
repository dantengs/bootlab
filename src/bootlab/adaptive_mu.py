"""Control the two trace targets on the next accepted point, never the current hop."""
from dataclasses import replace

from .errors import SolverFormatError
from .numbers import decimal_text, frac
from .solver_defaults import SOLVER_COMMON
from .solver_io import finite_values
from .solver_modes import ADAPTIVE_HIGH_CAP, DualMu

SINGLE = {"stage": "single"}
LEAD = {"stage": "lead"}
LOW_FIELDS = {"primal", "dual", "trace", "primal_error", "dual_error"}


def resolve(base, targets):
    """Reconstruct this call from the accepted source row, including after a retry."""
    if targets == SINGLE or (targets == LEAD and base.start_upper is not None):
        return None
    if not isinstance(targets, dict) or set(targets) != {"high_gap", "low_gap"} or not finite_values(targets.values()):
        raise SolverFormatError("missing adaptive dual-mu targets")
    high, low = targets["high_gap"], targets["low_gap"]
    if not (frac(base.high) <= frac(high) <= frac(ADAPTIVE_HIGH_CAP)
            and frac(base.low) <= frac(low) <= frac(high) / 100):
        raise SolverFormatError("adaptive dual-mu targets outside configured range")
    return replace(base, high=high, low=low)


def validate_low_state(fields, low, centering, solver):
    """Apply the same evidence checks to a fresh solve and a retained source row."""
    if not isinstance(fields, dict) or set(fields) != LOW_FIELDS or not finite_values(fields.values()):
        raise ValueError("invalid field list")
    trace = frac(fields["trace"])
    if trace <= 0 or abs(trace - frac(low)) > frac(centering):
        raise ValueError("unexpected low trace")
    if frac(fields["primal"]) < frac(fields["dual"]):
        raise ValueError("inverted low objective interval")
    for side in ("primal", "dual"):
        key = side + "ErrorThreshold"
        if not 0 <= frac(fields[side + "_error"]) <= frac(solver.get(key, SOLVER_COMMON[key])):
            raise ValueError("low " + side + " residual outside tolerance")


def read_low_state(log, low, centering, solver):
    """Read the pre-restore objective interval. Never substitute the high objectives."""
    prefix = "finite-mu low_state "
    try:
        line, = [s[len(prefix):] for s in log.read_text().splitlines() if s.startswith(prefix)]
        fields = dict(token.split("=", 1) for token in line.split())
        if len(line.split()) != len(LOW_FIELDS):
            raise ValueError("invalid field list")
        validate_low_state(fields, low, centering, solver)
        return fields
    except (OSError, ValueError, ZeroDivisionError) as exc:
        raise SolverFormatError(f"{log}: invalid or missing adaptive low state: {exc}") from exc


def _predicted_decrease(dive):
    # A small alpha can still give a productive move when the raw proposal is
    # large. Use the already damped external displacement exactly once.
    if (not getattr(dive, "gradient", None) or not getattr(dive, "ext_step", None)
            or len(dive.gradient) != len(dive.ext_step)
            or not finite_values(dive.gradient) or not finite_values(dive.ext_step)):
        raise SolverFormatError("missing adaptive gradient or displacement")
    return -sum(frac(g) * frac(dx) for g, dx in zip(dive.gradient, dive.ext_step, strict=True))


def keep_seed(dive, low, max_shift):
    """The previous low center is optional. Avoid guesses far outside its trace scale."""
    return max_shift is None or abs(_predicted_decrease(dive)) <= frac(max_shift) * frac(low["trace"])


def _hold_growth(dive, p, d, previous):
    """Gate a proposed high-trace increase. The 5% threshold is a search heuristic."""
    if d <= 0:
        return "tighten_crossing"
    predicted = _predicted_decrease(dive)
    if previous is not None:
        last = previous.get("low_state") if isinstance(previous, dict) else None
        if not isinstance(last, dict) or set(last) != LOW_FIELDS or not finite_values(last.values()):
            raise SolverFormatError("missing previous low-state evidence")
        last_p, last_d = frac(last["primal"]), frac(last["dual"])
        if last_p < last_d:
            raise SolverFormatError("inverted previous low interval")
        if d > last_p:
            return "hold_rebound"
        if last_d > 0 and 20 * (last_d - p) >= last_d:
            return "hold_progress"
    if 20 * predicted >= d:
        return "hold_progress"
    return None


def _decade_below(goal):
    """Largest power of ten at most a positive rational, without rounding through a float."""
    decade = len(str(goal.numerator)) - len(str(goal.denominator))
    proposal = frac(f"1e{decade}")
    return proposal / 10 if proposal > goal else proposal


def feedback(opts, targets, dive, low, previous=None):
    """Use measured damping for the high trace and the relative objective gap for the low trace."""
    if targets == SINGLE:
        return {"next": SINGLE}
    base = DualMu.configured(opts)
    mode = resolve(base, targets)
    if targets == LEAD:
        # The trigger is measured on the accepted source, before its hop.
        # It is not a certificate on the landing. Keep the next gap within
        # the original high bounds even when the objective is scaled.
        if low or not finite_values([dive.primal, dive.dual, dive.gap]):
            raise SolverFormatError("invalid single-mu lead evidence")
        p, d = frac(dive.primal), frac(dive.dual)
        if p < d or frac(dive.gap) < 0:
            raise SolverFormatError("inverted lead interval")
        if p > frac(base.start_upper):
            return {"next": LEAD, "reason": "above_upper"}
        if p < 0:
            return {"next": SINGLE, "reason": "negative"}
        high = max(frac(base.high), min(frac(ADAPTIVE_HIGH_CAP), frac(dive.gap)))
        entry = base.low
        # A lead has no measured low center yet. Use a positive lower bound
        # only for the initial target. Subsequent low targets can only tighten.
        if base.relative_entry and d > 0:
            proposal = _decade_below(min(high, d) / 100)
            if proposal > frac(base.low):
                entry = decimal_text(proposal)
        return {"next": {"high_gap": decimal_text(high), "low_gap": entry}, "reason": "enter_dual"}
    if not low or set(low) != LOW_FIELDS or not finite_values(low.values()):
        raise SolverFormatError("missing adaptive low-state evidence")
    p, d = frac(low["primal"]), frac(low["dual"])
    if p < d:
        raise SolverFormatError("inverted adaptive low interval")
    floor = frac(base.low)
    scale = min(abs(p), abs(d))
    # A wide interval crossing zero first requests a tight low solve. The
    # transition is a search decision only. Certification stays in the normal solver.
    if p < 0 or (frac(mode.low) == floor and d <= base.handoff_threshold):
        return {"low_state": low, "next": SINGLE, "reason": "negative" if p < 0 else "near_zero"}

    high = frac(mode.high)
    alpha = min(frac(dive.alpha_p), frac(dive.alpha_d))
    if isinstance(previous, dict) and previous.get("reason") == "enter_dual":
        previous = None  # No low interval exists for the single-mu source.
    hold = _hold_growth(dive, p, d, previous) if mode.stable_centering and alpha < frac("0.1") else None
    # The first centering beta is target/current. Large upward jumps can
    # stall the warm Newton solve before it gets to the new target.
    if not hold and alpha < frac("0.1"):
        high *= 4 if alpha < frac("0.01") else 2
    elif alpha > frac("0.8"):
        high /= 2
    high = max(frac(base.high), min(frac(ADAPTIVE_HIGH_CAP), high))

    # Target a relative gap of 1% (Eq. 74). Round down to a decade to avoid
    # changing the low BFGS surface on every call. The trace is a proxy for
    # the objective width, so tighten further when its measured width is larger.
    if d <= 0:
        proposal = floor
    else:
        width = max(p - d, frac(low["trace"]))
        goal = scale * frac(low["trace"]) / (100 * width)
        proposal = _decade_below(goal)
    low_next = max(floor, min(proposal, high / 100))
    if mode.stable_centering:
        # Preserve the low BFGS surface across high-trace increases. A legacy
        # warm source may have left a wider low trace, which can only tighten.
        low_next = min(frac(mode.low), low_next)
    update = {"low_state": low, "next": {"high_gap": decimal_text(high), "low_gap": decimal_text(low_next)},
              "reason": "tighten_crossing" if d <= 0 else hold or "feedback"}
    if base.seed_max_shift is not None:
        update["keep_seed"] = keep_seed(dive, low, base.seed_max_shift)
    return update
