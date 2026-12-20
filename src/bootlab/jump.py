"""Dynamic large steps for a Skydive run ([skydive] large_steps = true): the next point x + m dx instead of x + dx,
m >= 1 chosen from the records (rules taken unchanged from earlier research runs).

An external step's length is set by the gap (about sqrt(gap)), not by how far the boundary is; on a straight stretch
of the path the solver's full step dx / alpha points the same way call after call, and a point m steps ahead
recovers in about 1.2 more iterations a step (measured), against a fixed cost of a whole call. So:

  before: c = cos(full step, the previous stepped call's full step), full step = dx / alpha_d;
     m = 1 when cooling down, c <= C1 or the call climbed; 2 when c <= C2; else floor(F / alpha_d) within [1, M];
  after a call that started m_prev > 1 steps ahead:
     findMinimumQ false to true (left the allowed region) -> back to the point before the jump, m = floor(m_prev / 2)
       steps ahead of it, tried again; halved again until m = 1, which is a normal step and the run goes on
       (2026-11-17; before, the run stopped here);
     true to false (entered it, the usual path of a run started outside) -> m = 1 for COOL calls, as the
       health check of mixed precision;
     N changed sign -> no more large steps in this run; with [skydive] large_steps_sign_cooldown = k (not
       tested yet), m = 1 for the next k calls only;
     more than 3 + 1.5 (m_prev - 1) iterations, or c < COS_ACCEPT -> the point kept, m = 1 for COOL calls.

Measured on a larger problem (N about 3000) at 1024 bits, 13 h: 1.84 times the progress of the same run without;
at 512 bits, 13 h: 1.32 times, N changing sign once at record 27 ended its large steps there. Every point is
still a point the solver converged at: a bad large step costs time, not correctness. M = 8 as in those runs (a
replay with up to 20 steps at once left the allowed region).
"""
import math
import sys

from .numbers import frac
from .solver_contract import JumpProfile
from .trajectory import accepted_step, after_jump, origin

# Historical names for the default single-mu profile.
_DEFAULT = JumpProfile()
F = _DEFAULT.step_fraction
M = _DEFAULT.max_jump
C1 = _DEFAULT.cos_single
C2 = _DEFAULT.cos_double
COS_ACCEPT = _DEFAULT.cos_accept
COOL = _DEFAULT.cooldown
FOREVER = _DEFAULT.sign_cooldown


def full_step(line: dict) -> list:
    """Direction of dx / alpha. Extreme values only need a positive common scale."""
    try:
        a = float(line.get("alpha_d"))
        if not 0 < a < math.inf:
            return []
        dx = [float(s) for s in line["ext_step"]]
        step = [s / a for s in dx]
        if all(sys.float_info.min <= max(map(abs, v), default=0) < math.inf for v in (dx, step)):
            return step if all(map(math.isfinite, step)) else []
        # A subnormal component can round to zero before division. Normalize the original decimals.
        exact = list(map(frac, line["ext_step"]))
        scale = max(map(abs, exact), default=0)
        return [float(s / scale) for s in exact] if scale else []
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return []


def cosine(u: list, v: list) -> float:
    # Preserve v1 rounding for ordinary directions. Rescale before squaring extreme vectors.
    uu, vv = sum(a * a for a in u), sum(b * b for b in v)
    norm2 = uu * vv
    if not (min(uu, vv, norm2) >= sys.float_info.min and norm2 < math.inf):
        a, b = max(map(abs, u), default=0), max(map(abs, v), default=0)
        if not a or not b:
            return 0.0
        u, v = [x / a for x in u], [x / b for x in v]
        norm2 = sum(x * x for x in u) * sum(x * x for x in v)
    return sum(a * b for a, b in zip(u, v)) / math.sqrt(norm2)


def rejection(line: dict, prev: dict, m_prev: int, record: int) -> dict:
    """Settle the incoming move even if the run has disabled new jumps on resume."""
    if m_prev <= 1 or line.get("find_minimum") is not True or prev.get("find_minimum") is not False:
        return {}
    back = m_prev // 2
    return {"jump": back, "jump_cooldown": 0, "jump_note": f"back: m = {m_prev} -> {back} (left the allowed region)",
            "jump_retry": {"m": back, "step": prev["step"], "record": record}}


def decide(line: dict, history: list, sign_cooldown: int | None = None, *, profile: JumpProfile | None = None) -> dict:
    """The large step after the stepped call of record `line` (with call_iterations), the records `history` before
    it. A rejected jump carries jump_retry: {m, step, record}, where record is the source's one-based ordinal in
    solves.jsonl, step is its step number, and m is the multiplier for the retry. sign_cooldown: the calls at
    m = 1 after N changed sign following a large step (FOREVER: no more large steps). An explicit legacy
    sign_cooldown overrides the profile's setting."""
    if profile is None:
        profile = _DEFAULT
    if sign_cooldown is None:
        sign_cooldown = profile.sign_cooldown
    k, retry = origin(history)
    if not k:
        return {"jump": 1, "jump_cooldown": 0, "jump_note": "first step"}
    prev = history[k - 1]
    m_prev = retry["m"] if retry else prev.get("jump", 1)
    if back := rejection(line, prev, m_prev, k):
        return back

    current, previous = full_step(line), full_step(prev)
    valid = any(current) and any(previous) and len(current) == len(previous)
    c = cosine(current, previous) if valid else 0.0
    cool = max(prev.get("jump_cooldown", 0) - 1, 0)
    note = f"cos {c:.8f}"
    if m_prev > 1:
        it = line.get("call_iterations")
        base = profile.iteration_base
        if profile.use_previous_iterations and not prev.get("first_call"):
            baseline = prev.get("call_iterations")
            if type(baseline) is int:
                base = max(base, baseline)
        budget = base + profile.iterations_per_extra_step * (m_prev - 1)
        if prev.get("find_minimum") is True and line.get("find_minimum") is False:
            # entering the allowed region, the usual path of a run started outside; N changes sign
            # with it, which is that, not a step past the boundary
            cool = profile.cooldown
            note += f"; entered the allowed region (findMinimumQ true to false) after a step {m_prev} times ahead: " \
                    f"m = 1 for {cool} calls"
        elif (frac(line["navigator"]) < 0) != (frac(prev["navigator"]) < 0):
            cool = sign_cooldown
            note += f"; N changed sign after a step {m_prev} times ahead: " + (
                "no more large steps" if sign_cooldown == FOREVER else f"m = 1 for {sign_cooldown} calls")
        elif it is not None and it > budget:
            cool = profile.cooldown
            note += f"; {it} iterations after a step {m_prev} times ahead, over {budget:g}"
        elif c < profile.cos_accept:
            cool = profile.cooldown
            note += f"; the direction changed after a step {m_prev} times ahead"
    if not valid:
        note += "; missing or unusable direction: m = 1"
    if not valid or cool > 0 or c <= profile.cos_single or line["climbed"]:
        m = 1
    elif c <= profile.cos_double:
        m = min(2, profile.max_jump)
    elif profile.full_step_growth and frac(line["alpha_d"]) >= frac(profile.full_step_threshold):
        m = min(m_prev * profile.full_step_growth, profile.max_jump)
    else:
        m = max(math.floor(min(profile.step_fraction / float(line["alpha_d"]), profile.max_jump)), 1)
    return {"jump": m, "jump_cooldown": cool, "jump_note": note}


def on_precision_change(proposal: dict, profile: JumpProfile) -> dict:
    """Apply a switch event from the arbiter without reading the precision history."""
    cool = profile.precision_change_cooldown
    if cool <= proposal["jump_cooldown"]:
        return proposal
    return {**proposal, "jump": 1, "jump_cooldown": cool,
            "jump_note": proposal["jump_note"] + f"; precision change: m = 1 for {cool} calls"}
