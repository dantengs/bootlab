"""Transient state owned by one Run. Only the journal and receipts survive a restart."""
from dataclasses import dataclass, field

from .solver_contract import EffectiveSolve


@dataclass(slots=True)
class BuildState:
    """Generator measurements and caches that survive multiple steps in a job."""
    sdp_mem: dict | None = None   # pmp2sdp sizing, seeded from the journal on resume
    pmp_ahead_s: float = 0.0     # precomputation charged once to the next step
    block_calls: list[set] = field(default_factory=list)
    gen_first_s: float | None = None
    stall_logged: object = field(default_factory=object)


@dataclass(slots=True)
class Attempt:
    """Replaced before every call, including retries and receipt recovery."""
    generations: tuple[int | None, int] | None = None
    effective: EffectiveSolve | None = None
    low_state: dict | None = None


def build_field(name):
    """Retain the named Run attributes used by built-in models, trials and the CLI."""
    return property(lambda run: getattr(run.build, name), lambda run, value: setattr(run.build, name, value))
