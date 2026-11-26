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

F = 0.5
M = 8
C1 = 0.99
C2 = 0.999
COS_ACCEPT = 0.98
COOL = 2
FOREVER = 10 ** 9


def full_step(line: dict) -> list:
    a = float(line["alpha_d"])
    return [float(s) / a for s in line["ext_step"]]


def cosine(u: list, v: list) -> float:
    return sum(a * b for a, b in zip(u, v)) / math.sqrt(sum(a * a for a in u) * sum(b * b for b in v))


def accepted_step(line: dict) -> bool:
    """A solve that advanced the trajectory."""
    return (line.get("verdict") == "stepped" and "jump_retry" not in line
            and line.get("precision_state") != "confirm")


def origin(history: list, before: int = None) -> tuple:
    """The source of the call after these records: (one-based record number, pending jump_retry or None).

    A retry stays pending across failed calls and precision confirmations. In older records without a
    jump_retry.record, its source is the last accepted step before the rejection.
    """
    retry = None
    for k in range(len(history) if before is None else before, 0, -1):
        line = history[k - 1]
        if retry is None and "jump_retry" in line:
            retry = line["jump_retry"]
        if accepted_step(line):
            if retry is not None and (retry.get("record", k) != k or line.get("step") != retry["step"]):
                break
            return k, retry
    if retry is not None:
        raise SystemExit(f"jump retry: missing source record for step {retry['step']} "
                         f"(record {retry.get('record', 'not recorded')})")
    return 0, None


def decide(line: dict, history: list, sign_cooldown: int = FOREVER) -> dict:
    """The large step after the stepped call of record `line` (with call_iterations), the records `history` before
    it. A rejected jump carries jump_retry: {m, step, record}, where record is the source's one-based ordinal in
    solves.jsonl, step is its step number, and m is the multiplier for the retry. sign_cooldown: the calls at
    m = 1 after N changed sign following a large step (FOREVER: no more large steps)."""
    k, retry = origin(history)
    if not k:
        return {"jump": 1, "jump_cooldown": 0, "jump_note": "first step"}
    prev = history[k - 1]
    m_prev = retry["m"] if retry else prev.get("jump", 1)
    if m_prev > 1 and line["find_minimum"] and not prev["find_minimum"]:
        back = m_prev // 2
        return {"jump": back, "jump_cooldown": 0, "jump_note": f"back: m = {m_prev} -> {back} (left the allowed region)",
                "jump_retry": {"m": back, "step": prev["step"], "record": k}}

    c = cosine(full_step(line), full_step(prev))
    cool = max(prev.get("jump_cooldown", 0) - 1, 0)
    note = f"cos {c:.8f}"
    if m_prev > 1:
        it = line.get("call_iterations")
        if prev["find_minimum"] and not line["find_minimum"]:
            # entering the allowed region, the usual path of a run started outside; N changes sign
            # with it, which is that, not a step past the boundary
            cool = COOL
            note += f"; entered the allowed region (findMinimumQ true to false) after a step {m_prev} times ahead: " \
                    f"m = 1 for {COOL} calls"
        elif (float(line["navigator"]) < 0) != (float(prev["navigator"]) < 0):
            cool = sign_cooldown
            note += f"; N changed sign after a step {m_prev} times ahead: " + (
                "no more large steps" if sign_cooldown == FOREVER else f"m = 1 for {sign_cooldown} calls")
        elif it is not None and it > 3 + 1.5 * (m_prev - 1):
            cool = COOL
            note += f"; {it} iterations after a step {m_prev} times ahead, over {3 + 1.5 * (m_prev - 1):g}"
        elif c < COS_ACCEPT:
            cool = COOL
            note += f"; the direction changed after a step {m_prev} times ahead"
    if cool > 0 or c <= C1 or line["climbed"]:
        m = 1
    elif c <= C2:
        m = 2
    else:
        m = min(max(math.floor(F / float(line["alpha_d"])), 1), M)
    return {"jump": m, "jump_cooldown": cool, "jump_note": note}


def after_jump(history: list, k: int) -> bool:
    """The call at zero-based index k in the raw history started more than one step ahead."""
    source, retry = origin(history, k)
    return bool(source) and (retry["m"] if retry else history[source - 1].get("jump", 1)) > 1
