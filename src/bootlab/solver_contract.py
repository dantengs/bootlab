"""One Skydive solver call and its v1 checkpoint projection (docs/en/interfaces.md)."""
import math
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .dual_mu_seed import LowSeed

from .errors import SolverFormatError
from .solver_io import Dive, check_dive, check_residuals, flag


def sizing_gap(gap, limit=None):
    """Cap the precision input without changing the physical gap or rounding through float."""
    if limit is None:
        return gap
    if gap is None:
        return limit
    try:
        value = Decimal(gap)
        if value.is_finite() and value >= 0:
            return gap if value < Decimal(limit) else limit
    except (InvalidOperation, TypeError):
        pass
    raise SolverFormatError(f"invalid sizing gap {gap!r}")


# The ordered state passed to run_dynamical_sdp. Driver-only fields stay on the request.
_REQUIRED_STATE = ("gap_upper_limit", "box_min", "box_max", "total_iterations")
_OPTIONAL_STATE = ("boundary_direction", "prev_step", "prev_gradient", "prev_hessian", "hessian_guess")
SOLVER_STATE = _REQUIRED_STATE + _OPTIONAL_STATE


@dataclass
class SolveRequest:
    coords: tuple[str, ...]
    x: tuple[str, ...]
    center: Path
    neighbors: tuple[Path, ...]  # plus_i perturbs coords[i]; this is the order in new_sdp_dirs.nsv
    out_dir: Path
    checkpoint: Path
    log: Path                    # prefix for the .cmd, .out and .err files
    procs: int                   # solver processes per node
    solver: dict                 # resolved Run.solver_options, including the per-call overrides
    dynamical: dict
    gap_upper_limit: str
    box_min: list[str]
    box_max: list[str]
    total_iterations: int
    first_call: bool
    boundary_direction: list[str] | None
    prev_step: list[str] | None
    prev_gradient: list[str] | None
    prev_hessian: list[str] | None  # flattened in coordinate order; takes precedence over hessian_guess
    hessian_guess: list[str] | None
    read_stderr: bool = True     # same-precision EFM continuations historically parse stdout only
    step: int | str | None = None
    inputs: str | None = None    # v1 call.inputs, independent of the run and scratch paths
    dual_targets: dict | None = None

    @property
    def precision(self) -> int:
        return self.solver["precision"]

    @property
    def gap_threshold(self) -> str:
        return self.solver["dualityGapThreshold"]

    @classmethod
    def from_skydive(cls, *, coords, x, center, neighbors, out_dir, checkpoint, log, procs,
                     solver, dynamical, state, read_stderr=True):
        """Capture the resolved inputs of Run.step at its call to run_dynamical_sdp."""
        return cls(coords=tuple(coords), x=tuple(x[c] for c in coords), center=center, neighbors=tuple(neighbors),
                   out_dir=out_dir, checkpoint=checkpoint, log=log, procs=procs, solver=solver, dynamical=dynamical,
                   **{k: state[k] for k in _REQUIRED_STATE}, first_call=state.get("first_call", False),
                   **{k: state.get(k) for k in _OPTIONAL_STATE}, read_stderr=read_stderr,
                   dual_targets=state.get("dual_targets"))


@dataclass(frozen=True)
class JumpProfile:
    """Large-step rules. Defaults retain the original single-mu behavior."""
    sign_cooldown: int = 10 ** 9
    iteration_base: int = 3
    iterations_per_extra_step: float = 1.5
    max_jump: int = 8
    step_fraction: float = 0.5
    cos_single: float = 0.99
    cos_double: float = 0.999
    cos_accept: float = 0.98
    cooldown: int = 2
    precision_change_cooldown: int = 0  # the single-mu rule has no additional cooldown
    use_previous_iterations: bool = False  # a warm source can raise the baseline for the landing
    full_step_growth: int | None = None    # multiply the incoming jump on straight, near-full steps
    full_step_threshold: float = 0.99

    def __post_init__(self):
        for name in ("max_jump", "cooldown", "sign_cooldown", "iteration_base", "precision_change_cooldown"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name == "max_jump" else 0):
                raise ValueError(f"invalid {name} for large steps: {value!r}")
        for name in ("step_fraction", "iterations_per_extra_step", "cos_single", "cos_double", "cos_accept",
                     "full_step_threshold"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"invalid {name} for large steps: {value!r}")
        if self.step_fraction <= 0 or self.iterations_per_extra_step < 0:
            raise ValueError("large steps require a positive step fraction and nonnegative iteration budget")
        if not (-1 <= self.cos_single <= self.cos_double <= 1 and -1 <= self.cos_accept <= 1):
            raise ValueError("invalid large-step cosine thresholds")
        if type(self.use_previous_iterations) is not bool:
            raise ValueError("use_previous_iterations must be a boolean")
        growth = self.full_step_growth
        if growth is not None and (type(growth) is not int or growth < 2):
            raise ValueError("full_step_growth must be an integer of at least 2")
        if not 0 < self.full_step_threshold <= 1:
            raise ValueError("full_step_threshold must be in (0, 1]")


@dataclass(frozen=True)
class Capabilities:
    """Properties of the mode bound for this run, available before the first solve."""
    mode: str
    finite_mu_steps: bool
    boundary_solve: bool
    initial_sizing_gap: str
    jump_profile: JumpProfile
    uses_binary_checkpoint: bool = True   # replay reads the archived call independently of the active generation
    replay: bool = False
    dual_mu_profile: str | None = None  # explicit profile only on the pinned optimized binary
    sparse_perturbations: bool = False

    @classmethod
    def current_single_mu(cls, gap_upper_limit: str | int, *, sign_cooldown: int | None = None):
        profile = JumpProfile() if sign_cooldown is None else JumpProfile(sign_cooldown=sign_cooldown)
        return cls(mode="single_mu", finite_mu_steps=True, boundary_solve=True,
                   initial_sizing_gap=str(gap_upper_limit), jump_profile=profile)


@dataclass(frozen=True)
class EffectiveSolve:
    precision: int
    gap_upper_limit: str
    gap_threshold: str
    sizing_gap: str | None           # single-mu uses the gap reported by this call, including zero or missing
    primal_error_threshold: str | None = None
    dual_error_threshold: str | None = None

    @classmethod
    def requested(cls, request: SolveRequest, sizing_gap=None):
        def threshold(key):
            return flag(request.solver[key]) if key in request.solver else None

        return cls(request.precision, request.gap_upper_limit, request.gap_threshold, sizing_gap,
                   threshold("primalErrorThreshold"), threshold("dualErrorThreshold"))


@dataclass
class SolveResult:
    dive: "Dive"                     # verdict, reason, objectives, BFGS, iteration counts and damping
    effective: EffectiveSolve
    terminate_reason: str | None = None   # literal out.txt value, before the v1 category prefix
    primal_error: str | None = None
    dual_error: str | None = None
    solution_files: tuple[Path, ...] | None = None  # v1 did not record an inventory
    exit_code: int | None = None      # used with a new checkpoint generation to admit a v1 receipt
    process_ended_at: float | None = field(default=None, compare=False, repr=False)  # excludes output parsing from v1 timing
    replay: dict | None = None
    low_state: dict | None = None
    low_seed: "LowSeed | None" = field(default=None, compare=False, repr=False)

    @classmethod
    def from_dive(cls, dive: "Dive", request: SolveRequest, *, raw_output=None, solution_files=None, exit_code=None):
        """Single-mu projection. Supply read_kv(out.txt) and verified solution paths from this call only.

        read_dive uses 'failed:' when it rejects the solver files. It can accept a nonzero SIGTERM exit
        as 'unfinished:'; that call's reported values are still available.
        """
        raw = raw_output or {}
        if dive.verdict == "aborted" and dive.reason.startswith("failed: "):
            raw = {}
            solution_files = None
        effective = EffectiveSolve.requested(request, dive.gap)
        return cls(dive, effective, raw.get("terminateReason"), raw.get("primalError"), raw.get("dualError"),
                   tuple(solution_files) if solution_files is not None else None, exit_code)

    @property
    def category(self) -> str | None:
        """The legacy abort category in Dive.reason, when present."""
        prefix, sep, _ = self.dive.reason.partition(": ")
        return prefix if self.dive.verdict == "aborted" and sep else None

    def to_dive(self) -> "Dive":
        return self.dive

    @classmethod
    def from_v1(cls, saved: dict):
        """Read a kept/<record>/solve.json. v1 stores the resolved gap threshold in call.state."""
        dive = Dive(**saved["dive"])
        state = saved["call"]["state"]
        limit = state.get("solver_mode", {}).get("low_gap")
        effective = EffectiveSolve(state["precision"], state["gap_upper_limit"], state["gap_threshold"],
                                   sizing_gap(dive.gap, limit))
        return cls(dive, effective, low_state=saved.get("low_state"))

    def to_v1(self, saved: dict) -> dict:
        """Project the result into a v1 receipt, retaining its driver metadata and original optional keys."""
        return {**saved, "dive": {key: getattr(self.dive, key) for key in saved["dive"]}}


class SolverBackend(Protocol):
    capabilities: Capabilities

    def solve(self, request: SolveRequest) -> SolveResult: ...


def check_result(result: SolveResult, expected: EffectiveSolve, dimension: int):
    """Validate any backend against settings captured before calling it."""
    if result.dive.verdict == "aborted":
        return
    if not isinstance(result.effective, EffectiveSolve):
        raise SolverFormatError("successful solve without effective settings")
    for key in ("precision", "gap_threshold", "gap_upper_limit", "primal_error_threshold", "dual_error_threshold"):
        actual, wanted = getattr(result.effective, key), getattr(expected, key)
        if actual != wanted:
            raise SolverFormatError(f"effective {key} {actual!r} differs from request {wanted!r}")
    check_dive(result.dive, dimension)
    if result.dive.verdict == "optimal":
        if result.exit_code not in (None, 0) or result.terminate_reason not in (None, result.dive.reason):
            raise SolverFormatError("optimal result disagrees with solver exit or reason")
        limits = {key: value for key, value in (("primalErrorThreshold", expected.primal_error_threshold),
                                                ("dualErrorThreshold", expected.dual_error_threshold))
                  if value is not None}
        errors = {"primalError": result.primal_error, "dualError": result.dual_error}
        # Replay cannot publish an endpoint. Old recordings may lack residuals entirely.
        check_residuals(errors, result.dive.reason, limits, required=result.replay is None)
