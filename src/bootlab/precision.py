"""Mixed precision for a Skydive run ([skydive] mixed_precision = true): the solver and pmp2sdp at the lowest precision of a ladder that keeps enough digits, raised to the
problem's own precision (Problem.solver_precision) when a health check fails and for the end of the run, and lowered
again under conditions (decide: a failed check is first confirmed at full precision; after some healthy calls at full
a run goes back down, a limited number of times, unless it can no longer).

The digits kept: about dec(P) - LOSS - 0.6 log10(1/gap), dec(P) = 0.30103 P. The loss measured: 78 (Lambda 23)
and 83 (Lambda 27) digits with infinitesimal 1e-40; 68 with bootlab's 1e-20 (Ising
Lambda 11: 384 bits agreed with 785 and with bt r3.8 to 47.5 digits at gap 0.08); at gap 6.8e-21
the external steps at 384 and 512 bits agreed with 785 to 40.9 and 80.2 digits, N to 49 and 88: a loss of 62 by this
formula; on a larger problem (N about 2300, 1024 bits full; gap 1.9e-14) 512 bits agreed with 1024 to 54.6 digits, a loss of 91. LOSS is the
largest measured, 91, with some room: 95. The rule asks for MARGIN digits or more: 512 bits keep about 41 at a gap of
1e-30, 384 bits are never chosen.
"""
import math
import statistics
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

from .checkpoint_store import CheckpointStore, convert_rank_file, limbs, rank_files
from .errors import SolverFormatError
from .trajectory import accepted_step, after_jump, origin, state_records

_FROM_RECORD = object()
LADDER = (384, 512, 768, 1024)
MARGIN = 30
LOSS = 95
# Going back down from full precision ([skydive] precision_return_after, precision_return_limit,
# precision_return_margin): starting values, not measured.
RETURN_AFTER = 3       # healthy calls at full precision in a row (climbing calls neither count nor break the run)
RETURN_LIMIT = 2       # returns a run may make
RETURN_MARGIN = 10     # digits above MARGIN a return asks for at the gap of the last call
RECENT = 5             # a failed check within this many calls after a return locks at full at once


def _digits_kept(bits: int, gap) -> Decimal:
    """Evaluate the ladder criterion before rounding the estimate for display."""
    try:
        value = Decimal(str(gap))
    except (InvalidOperation, ValueError):
        return Decimal("-Infinity")
    if not value.is_finite() or value <= 0:
        return Decimal("-Infinity")
    with localcontext(prec=max(32, len(value.as_tuple().digits) + 16)):
        return Decimal("0.30103") * bits - LOSS + Decimal("0.6") * value.log10()


def digits_kept(bits: int, gap) -> float:
    """Approximate digits for reports. An unusable gap cannot justify lowering precision."""
    return float(_digits_kept(bits, gap))


def choose(full: int, gap, margin: float = MARGIN) -> int:
    """The lowest precision of the ladder (below full) that keeps `margin` digits at this gap, else full."""
    for p in LADDER:
        if p < full and _digits_kept(p, gap) >= margin:
            return p
    return full


def health(line: dict, history: list):
    """Why the call of record `line` (after the records `history`) asks for full precision, or None: it was
    aborted; findMinimumQ is True after a stepped record where it was False (the path left the allowed region: from
    False to True; the other way, entering the region, is a Skydive run's usual path); or a call that
    neither climbed, started cold nor
    started a large step ahead (after_jump) made more than max(4, 2 x the median of the last 5 such stepped
    calls) iterations (no check without such calls). The navigator's sign is not checked (it changes near the
    boundary), climbing calls are not, nor the recovery after a large step (its own budget)."""
    if line["verdict"] == "aborted":
        return f"aborted at {line['precision']} bits"
    source, _ = origin(history)
    if source and history[source - 1].get("find_minimum") is False and line.get("find_minimum") is True:
        return "findMinimumQ changed to True (left the allowed region)"
    it = line.get("call_iterations")
    if it is None or line["climbed"] or line.get("first_call") or after_jump(history, len(history)):
        return None
    usual = []
    for k in range(len(history) - 1, -1, -1):
        rec = history[k]
        if (accepted_step(rec) and not rec.get("climbed") and not rec.get("first_call")
                and rec.get("call_iterations") is not None and not after_jump(history, k)):
            usual.append(rec["call_iterations"])
            if len(usual) == 5:
                break
    if usual:
        limit = max(4, 2 * statistics.median(usual))
        if it > limit:
            return f"{it} iterations, more than {limit:g} (2 x the median of the last {len(usual)} such calls)"
    return None


# ---------------------------------------------------------------- going up and down
#
# A record's precision_state is the state the next call is made in: low (below full, the ladder's choice), confirm
# (the call just made below full failed the health check: the same call again at full precision, from the generation
# before it), high (full precision, which may return), locked (full precision to the end). Everything is worked out
# from the records, so a resume needs nothing else.

def state_of(rec: dict, full: int) -> str:
    """The state a record left for the next call; a record from before dynamic precision: low when its
    precision_next is below full, else high."""
    if "precision_state" in rec:
        return rec["precision_state"]
    return "low" if rec.get("precision_next", full) < full else "high"


def returns(history: list, full: int, *, calls=None) -> list:
    """Indices among precision decisions. Health needs the unfiltered incoming jump history."""
    if calls is None:
        calls = state_records(history)
    back = []
    for k, (index, rec) in enumerate(calls):
        if state_of(rec, full) != "low":
            continue
        prev = calls[k - 1][1] if k else {}
        # Starting the policy at low precision after a fixed run is not a return.
        if "precision_next" not in prev and rec.get("precision", full) <= rec.get("precision_next", full):
            continue
        previous = state_of(prev, full)
        # A healthy confirmation can itself complete a streak of one. Reproducing the
        # low call's failure at full precision has always returned without using a slot.
        if previous == "high" or (previous == "confirm" and health(rec, history[:index]) is None):
            back.append(k)
    return back


def healthy_in_a_row(history: list, calls: list, full: int) -> int:
    """The healthy streak ending with the last call in `calls` (state_records). Use the raw history for the
    incoming jump's multiplier. Climbing calls neither count nor break the streak."""
    count = 0
    prev = None
    for k, rec in calls:
        if rec.get("precision", full) != full or (prev and state_of(prev, full) not in ("confirm", "high")):
            count = 0
        elif not rec.get("climbed"):
            count = count + 1 if health(rec, history[:k]) is None else 0
        prev = rec
    return count


def decide(line: dict, history: list, full: int, opts: dict = None, *, sizing_gap=_FROM_RECORD) -> dict:
    """precision_state, precision_next and (when either changes) precision_note after the call of record `line`;
    history: the run's records before it; opts: [skydive] (precision_return_after, _limit, _margin).
    Only callers omitting sizing_gap use the v1 record's gap. A backend may explicitly report zero or None.
    - low: a failed health check asks for confirm, or for locked within RECENT calls of a return; an optimal call is
      solved again at full precision (locked: the end); the ladder's choice at this gap otherwise, locked when that
      is full.
    - confirm (this call was the one before, again at full): it fails the check too: the path's own behaviour, low
      again at the ladder's choice; it passes: high.
    - high: locked when the run has returned precision_return_limit times or no lower precision keeps MARGIN +
      precision_return_margin digits at this gap; low at that precision after precision_return_after healthy calls
      in a row.
    - locked stays."""
    o = opts or {}
    after = o.get("precision_return_after", RETURN_AFTER)
    limit = o.get("precision_return_limit", RETURN_LIMIT)
    extra = o.get("precision_return_margin", RETURN_MARGIN)
    bits = line["precision"]
    gap = line.get("gap") if sizing_gap is _FROM_RECORD else sizing_gap
    calls = state_records(history)
    decisions = [rec for _, rec in calls]
    state = state_of(decisions[-1], full) if decisions else "high"

    def out(s, p, note=None):
        return {"precision_state": s, "precision_next": p, **({"precision_note": note} if note else {})}

    if state == "locked":
        return out("locked", full)
    # The first low call after enabling mixed precision follows a fixed-precision
    # record with no policy state. Check the precision actually used for this call.
    if bits < full:
        if line["verdict"] == "optimal":
            return out("locked", full, f"optimal at {bits} bits: solved again at full precision, full to the end")
        why = health(line, history)
        if why:
            back = returns(history, full, calls=calls)
            if back and len(decisions) - back[-1] <= RECENT:
                return out("locked", full, f"{why}, {len(decisions) - back[-1]} calls after going back down to {bits} "
                                           f"bits: locked at full precision")
            return out("confirm", full, f"{why}: the same call again at full precision, from the generation before it")
        want = choose(full, gap)
        if want >= full:
            kept = digits_kept(bits, gap)
            if not math.isfinite(kept):
                return out("locked", full, "no usable sizing gap: locked at full precision")
            return out("locked", full, f"gap {gap}: {bits} bits keep {kept:.0f} digits, below "
                                       f"{MARGIN}, and no lower precision does: locked at full precision")
        if want > bits:
            return out("low", want, f"gap {gap}: {bits} bits keep {digits_kept(bits, gap):.0f} digits, below {MARGIN}")
        return out("low", bits)
    if state == "confirm":
        low = decisions[-1]
        why = health(line, history)
        if not why and after > 1:
            return out("high", full, f"healthy at full precision where {low['precision']} bits were not: the "
                                     f"precision's; full until {after} healthy calls in a row")
        if why:
            note = f"confirmed at full precision ({why}): the path's own, not the precision's"
            if gap is None:
                return out("locked", full, note)
            want = choose(full, gap)
            if want >= full:
                return out("locked", full, f"{note}; no lower precision keeps {MARGIN} digits at gap {gap}: locked at full")
            return out("low", want, f"{note}: {want} bits again")
    # high
    back = returns(history, full, calls=calls)
    if len(back) >= limit:
        return out("locked", full, f"gone back down {len(back)} times, the limit ({limit}): locked at full precision")
    if gap is None:
        return out("high", full)
    to = choose(full, gap, MARGIN + extra)
    if to >= full:
        return out("locked", full, f"gap {gap}: no lower precision keeps {MARGIN} + {extra} digits: locked at full "
                                   f"precision")
    count = healthy_in_a_row(history, calls + [(len(history), line)], full)
    if count >= after:
        return out("low", to, f"{count} healthy calls at full precision in a row; gap {gap}: {to} bits keep "
                              f"{digits_kept(to, gap):.0f} digits, at least {MARGIN} + {extra}: back to {to} bits "
                              f"(return {len(back) + 1} of {limit})")
    return out("high", full)


def convert_checkpoint(ck: Path, lay: dict, bits_from: int, bits_to: int) -> int:
    """Historical entry point for drivers that convert an Elemental generation."""
    return CheckpointStore(ck).convert(lay, bits_from, bits_to)
