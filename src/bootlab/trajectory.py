"""Shared interpretation of the append-only Skydive solve history. Record numbers are one-based."""
from dataclasses import dataclass
from enum import Enum, auto


def accepted_step(line: dict) -> bool:
    """A solve that advanced the trajectory."""
    return (line.get("verdict") == "stepped" and "jump_retry" not in line
            and line.get("precision_state") != "confirm")


def origin(history: list, before: int = None) -> tuple:
    """The source of the call after these records: (one-based record number, pending jump_retry or None).

    A retry stays pending across failed calls and precision confirmations. In older records without a
    jump_retry.record, its source is the last accepted step before the rejection.
    """
    retry, halvings = None, 0
    for k in range(len(history) if before is None else before, 0, -1):
        line = history[k - 1]
        if "jump_retry" in line:
            halvings += 1
            if retry is None:
                retry = line["jump_retry"]
                if not isinstance(retry, dict) or any(type(v) is not int or v < 1 for v in
                        (retry.get("m"), retry.get("step"), retry.get("record", 1))):
                    raise SystemExit(f"jump retry: invalid parameters at record {k}")
        elif accepted_step(line):
            if retry is not None and (retry.get("record", k) != k or line.get("step") != retry["step"]):
                break
            if retry and "jump" in line and retry["m"] != line["jump"] // (2 ** halvings):
                raise SystemExit(f"jump retry: multiplier disagrees with source record {k}")
            return k, retry
    if retry is not None:
        raise SystemExit(f"jump retry: missing source record for step {retry['step']} "
                         f"(record {retry.get('record', 'not recorded')})")
    return 0, None


def incoming(history, before=None):
    """Source record, pending retry and actual multiplier entering a call."""
    source, retry = origin(history, before)
    if not source:
        return 0, None, 1
    return source, retry, retry["m"] if retry else history[source - 1].get("jump", 1)


def after_jump(history: list, k: int) -> bool:
    """The call at zero-based index k in the raw history started more than one step ahead."""
    return incoming(history, k)[2] > 1


def state_records(history: list) -> list:
    """(Raw index, record) for calls that can change precision, including ordinary confirmations.

    A rejected jump and an abort during its retry leave precision alone, including in old histories that
    gave those records a precision decision. A driver error before a solve has no precision decision either.
    """
    calls = []
    settled = 0
    retry = False
    for k, rec in enumerate(history):
        if "jump_retry" in rec:
            del calls[settled:]    # a provisional solve of the rejected point, for example a low precision abort
            retry = True
        elif rec.get("verdict") != "aborted" or (not retry and "precision_next" in rec):
            calls.append((k, rec))
            if accepted_step(rec):
                settled = len(calls)
                retry = False
    return calls


class Action(Enum):
    START = auto()
    ADVANCE = auto()
    RETRY = auto()
    CONFIRM = auto()
    ABORT = auto()
    REFINE = auto()
    OPTIMAL = auto()


def action(line: dict, full: int | None, retry=None) -> Action:
    """Resolve the recorded decisions in order, even when today's run options differ."""
    if "jump_retry" in line:
        return Action.RETRY
    if line.get("verdict") == "aborted" and (retry or "precision_next" not in line):
        return Action.ABORT
    if line.get("precision_state") == "confirm":
        return Action.CONFIRM
    if line.get("verdict") == "optimal":
        bits = line.get("precision")
        target = full if full is not None else line.get("precision_next")
        if type(bits) is int and type(target) is int and bits < target:
            return Action.REFINE
        return Action.OPTIMAL
    return Action.ADVANCE if accepted_step(line) else Action.ABORT


@dataclass(frozen=True)
class Transition:
    """After a journal prefix. The BFGS source and the binary generation can differ."""
    action: Action
    source: int
    retry: dict | None
    multiplier: int
    checkpoint: tuple[int, bool]  # record number, exact
    rollback_source: int = 0  # also needed before an incoming jump can be accepted or rejected

    @property
    def consumes_step(self) -> bool:
        return self.action in (Action.ADVANCE, Action.RETRY)


def transition(history: list, full: int | None = None) -> Transition:
    """Interpret a committed prefix identically in the live driver and on resume."""
    if not history:
        return Transition(Action.START, 0, None, 1, (0, False))
    source, retry, multiplier = incoming(history)
    last = history[-1]
    selected = action(last, full, retry)
    if last.get("verdict") == "optimal":
        checkpoint = len(history), retry is not None
    elif retry:
        checkpoint = source, True
    elif selected == Action.CONFIRM:
        checkpoint = len(history) - 1, False
    elif selected == Action.ABORT:
        # An abort with no precision_next cannot start or replace a pending confirmation.
        calls = state_records(history)
        provisional = calls and calls[-1][1].get("precision_state") == "confirm"
        checkpoint = (calls[-1][0] if provisional else len(history)), False
    else:
        checkpoint = len(history), False
    can_reject = multiplier > 1 and history[source - 1].get("find_minimum") is False
    return Transition(selected, source, retry, multiplier, checkpoint, source if retry or can_reject else 0)
