"""The single-mu CPU backend, with the same result reader for CPU and replay."""
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import execute
from .execute import run_dynamical_sdp  # legacy backend entry point
from .solver_contract import Capabilities, SolveRequest, SolveResult
from .solver_defaults import SOLVER_COMMON
from .solver_io import call_iterations, check_dive, read_dive, read_ext_step_plus, resolve_centering, step_stdout_fields


def read_result(request: SolveRequest, out: Path, log: Path, code: int, *, saved_dive=None, from_receipt=True) -> SolveResult:
    stderr = {"stderr": log.with_suffix(".err")} if request.read_stderr else {}
    custom = any(request.solver.get(key, SOLVER_COMMON[key]) != SOLVER_COMMON[key]
                 for key in ("primalErrorThreshold", "dualErrorThreshold"))
    if saved_dive is not None and code == 0:
        if isinstance(saved_dive, execute.Dive):
            saved_dive = vars(saved_dive)
        dive = read_dive(out, code, log.with_suffix(".out"), saved_dive=saved_dive, from_receipt=from_receipt,
                         solver=request.solver, **stderr)
    elif custom:
        dive = read_dive(out, code, log.with_suffix(".out"), solver=request.solver, **stderr)
    else:
        # Same-precision EFM also supports three-argument read_dive replacements.
        dive = execute.read_dive(out, code, log.with_suffix(".out"), **stderr)
    check_dive(dive, len(request.coords))
    # A rejected, possibly corrupt out.txt must not be read again for its residuals.
    failed = dive.verdict == "aborted" and dive.reason.startswith("failed: ")
    raw = None if failed else execute.read_kv(out / "out.txt")
    return SolveResult.from_dive(dive, request, raw_output=raw, exit_code=code)


def launch_dynamical(request: SolveRequest, capabilities: Capabilities) -> dict:
    """The ordered dynamical options the CPU launches and replay must match."""
    if any("sparsePerturbations".startswith(k.partition("=")[0])
           for k in request.solver.keys() | request.dynamical.keys()):
        raise execute.StepFailed("sparsePerturbations is private to the backend")
    dyn = resolve_centering(request.solver, request.dynamical)
    if capabilities.sparse_perturbations:
        return {**dyn, "sparsePerturbations": 1}
    return dyn


@dataclass
class SdpbCpuBackend:
    site: execute.Site
    node: execute.Node
    program: str
    capabilities: Capabilities
    runner: Callable[[list, int, Path], int] | None = None

    def solve(self, request: SolveRequest) -> SolveResult:
        state = {"gap_upper_limit": request.gap_upper_limit, "box_min": request.box_min, "box_max": request.box_max,
                 "total_iterations": request.total_iterations, "boundary_direction": request.boundary_direction,
                 "prev_step": request.prev_step, "prev_gradient": request.prev_gradient,
                 "prev_hessian": request.prev_hessian, "hessian_guess": request.hessian_guess}
        # Trials wrap this public entry point to record the actual solver launch.
        caches = [request.dynamical[k] for k in ("dualCacheDirectory", "dualSeedDirectory")
                  if request.dynamical.get(k)]
        site = execute.with_binds(self.site, caches) if caches else self.site
        dyn = launch_dynamical(request, self.capabilities)
        code = execute.run_dynamical_sdp(site, self.node, request.procs, request.center, list(request.neighbors),
                                         request.out_dir, request.checkpoint, request.solver, dyn,
                                         state, request.log, program=self.program,
                                         **({"runner": self.runner} if self.runner is not None else {}))
        ended = time.time()
        result = read_result(request, request.out_dir, request.log, code)
        result.process_ended_at = ended
        return result
