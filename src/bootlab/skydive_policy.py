"""Bind backend capabilities once and arbitrate proposals before a row is committed."""
from dataclasses import dataclass

from . import jump, precision
from .numbers import frac
from .skydive_state import bounded_jump
from .solver_contract import Capabilities, sizing_gap
from .solver_modes import mode_settings, single_mu_settings
from .trajectory import Transition


def v1_reproducible(opts, capabilities, effective, dive, state):
    """Recovery reconstructs the configured profile and the precision input from the call state."""
    original = mode_settings(opts)
    if (capabilities.mode != original.mode
            or getattr(capabilities, "sparse_perturbations", False) != original.sparse_perturbations
            or getattr(capabilities, "dual_mu_profile", None) != original.dual_mu_profile):
        return False
    if opts.get("mixed_precision"):
        if capabilities.initial_sizing_gap != original.initial_sizing_gap:
            return False
        limit = state.get("solver_mode", {}).get("low_gap")
        if effective is not None and effective.sizing_gap != sizing_gap(dive.gap, limit):
            return False
    return not opts.get("large_steps") or capabilities.jump_profile == original.jump_profile


@dataclass(frozen=True)
class Policy:
    full: int
    mixed: bool
    jumps: bool
    capabilities: Capabilities
    box_min: tuple
    box_max: tuple

    @classmethod
    def bind(cls, problem, capabilities: Capabilities):
        opts = problem.run["skydive"]
        return cls(problem.solver_precision(), opts.get("mixed_precision", False), opts.get("large_steps", False),
                   capabilities, tuple(map(frac, opts["box_min"])), tuple(map(frac, opts["box_max"])))

    def initial_state(self, bfgs: dict) -> dict:
        """An explicit precision from history always wins over an initial estimate."""
        if not self.mixed or bfgs.get("precision"):
            return bfgs
        return {**bfgs, "precision": precision.choose(self.full, self.capabilities.initial_sizing_gap)}

    def decide(self, line, history, current: Transition, x, precision_fields):
        """Only the arbiter combines proposals. Rejecting a point rolls back its precision decision too."""
        proposal, sizing = {}, {}
        if self.jumps and line["verdict"] == "stepped":
            proposal = bounded_jump(line, history, x, self.box_min, self.box_max, profile=self.capabilities.jump_profile)
        elif current.multiplier > 1 and line["verdict"] == "stepped":
            proposal = jump.rejection(line, history[current.source - 1], current.multiplier, current.source)
        if self.mixed and "jump_retry" not in proposal and not (current.retry and line["verdict"] == "aborted"):
            sizing = precision_fields(line, history, self.full)
            if proposal and sizing["precision_state"] != "confirm" and sizing["precision_next"] != line["precision"]:
                proposal = jump.on_precision_change(proposal, self.capabilities.jump_profile)
        return {**line, **proposal, **sizing}
