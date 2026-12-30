"""Numerical decisions for one SDP, independent of its search algorithm.

These are solver-reported numerical results at the configured precision, not
independently verified mathematical certificates. Keep the original out.txt
alongside the decision and the effective solver options.
"""
import re
from decimal import Decimal

from .errors import SolverFormatError
from .solver_defaults import SOLVER_COMMON, solver_defaults
from .solver_io import (DUAL_FEASIBLE, PRIMAL_DUAL_OPTIMAL, PRIMAL_FEASIBLE,
                        STALLED, UNFINISHED, check_residuals, finite_values, objective_gap_consistent)


_STOPS = {
    "primal feasible jump detected": ("allowed", "detectPrimalFeasibleJump"),
    "dual feasible jump detected": ("excluded", "detectDualFeasibleJump"),
    PRIMAL_FEASIBLE: ("allowed", "findPrimalFeasible"),
    DUAL_FEASIBLE: ("excluded", "findDualFeasible"),
}
_NUMBERS = ("primalObjective", "dualObjective", "dualityGap", "primalError", "dualError")


def _complete(raw):
    runtime, reason = raw.get("Solver runtime"), raw.get("terminateReason")
    return (isinstance(runtime, str) and runtime.isascii() and runtime.isdecimal()
            and isinstance(reason, str) and bool(reason)
            and finite_values(raw.get(k) for k in _NUMBERS)
            and 0 <= Decimal(raw["dualityGap"]) <= 1
            and Decimal(raw["primalError"]) >= 0 and Decimal(raw["dualError"]) >= 0)


def parse_output(text: str) -> dict:
    """Parse one plain SDPB out.txt. Never overwrite an earlier termination or number."""
    raw = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r'\s*([A-Za-z ]+?)\s*=\s*("[^"]+"|[+0-9.eE-]+)\s*;\s*', line)
        if not m or m[1] in raw or (m[1] == "terminateReason") != m[2].startswith('"'):
            raise ValueError("malformed or duplicate field in out.txt")
        raw[m[1]] = m[2].strip('"')
    if not _complete(raw):
        raise ValueError("incomplete or invalid out.txt")
    return raw


def jump_defaults(nmax: int) -> dict:
    """Reference nmax settings with jump detection in place of feasibility stopping."""
    return {**solver_defaults(nmax), "detectPrimalFeasibleJump": True,
            "detectDualFeasibleJump": True, "findPrimalFeasible": False,
            "findDualFeasible": False, "primalErrorThreshold": "1e-200",
            "dualErrorThreshold": "1e-200"}


def verdict(reason: str, decide: str, primal=None, dual=None, gap=None,
            threshold=None, warm_from=None) -> tuple[str, str]:
    """Return (decision, explanation); caller must verify exit and residuals.

    An interrupted or failed call is aborted. A cold point with an iteration
    limit or stagnation is skipped; a warm point must stop for investigation.
    """
    if decide not in ("jump", "sign"):
        raise ValueError(f"unknown point decision mode {decide!r}")
    if reason in _STOPS:
        if decide == "sign":
            return "aborted", f"failed: unexpected {reason}"
        return _STOPS[reason][0], reason
    if reason == PRIMAL_DUAL_OPTIMAL:
        # The same bounds and gap checks protect both modes. In jump mode an
        # optimal feasibility solve implies dual feasibility, per the design.
        if (threshold is None or not finite_values([primal, dual, gap]) or
                not objective_gap_consistent(primal, dual, gap, max_gap_raw=threshold, strict_upper=True)):
            return "aborted", "failed: objective gap not certified"
        if decide == "jump":
            if Decimal(dual):
                return "aborted", "failed: nonzero dual feasibility objective"
            return "excluded", reason
        # The certified numerical interval is [dual, primal].
        return ("allowed" if Decimal(primal) < 0 else "excluded" if Decimal(dual) > 0 else "undecided"), reason
    if reason in UNFINISHED | STALLED:
        category = "stalled" if reason in STALLED else "unfinished"
        if warm_from is None and (reason == "maxIterations exceeded" or reason in STALLED):
            return "skipped", f"{category}: {reason}"
        return "aborted", f"{category}: {reason}"
    return "aborted", f"failed: unknown terminateReason {reason!r}"


def assess(raw: dict | None, solver: dict, decide: str, *, exit_code: int = 0,
           warm_from=None) -> tuple[str, str]:
    """Check solver exit, out.txt and side residuals before applying verdict().

    ``raw`` is the unmodified key/value map from out.txt, or None if missing;
    ``solver`` contains the effective options, including user overrides.
    """
    if type(exit_code) is not int:
        return "aborted", "failed: invalid solver exit code"
    sigterm = (exit_code == 15 and isinstance(raw, dict) and raw.get("terminateReason") == "SIGTERM signal received"
               and _complete(raw))
    if exit_code != 0 and not sigterm:
        return "aborted", f"failed: sdpb exit {exit_code}"
    if not isinstance(raw, dict):
        return "aborted", "failed: sdpb exit 0, no out.txt"
    if not sigterm and not _complete(raw):
        return "aborted", "failed: incomplete or invalid out.txt"
    reason = raw["terminateReason"]
    if decide == "jump" and (reason in _STOPS or reason in ("SIGTERM signal received", "maxRuntime exceeded")):
        # Empty objective: D=0. Before feasibility, P can have either sign.
        p = Decimal(raw["primalObjective"]).copy_abs()
        if Decimal(raw["dualObjective"]) or not objective_gap_consistent(p, "0", raw["dualityGap"]):
            return "aborted", "failed: inconsistent feasibility objective or gap"
    if sigterm:
        return "aborted", "unfinished: SIGTERM signal received (sdpb exit 15)"
    # A jump signals a full step. It need not meet the residual threshold
    # that a 'found ... feasible solution' termination must meet.
    if reason in _STOPS and solver.get(_STOPS[reason][1]) is not True:
        return "aborted", f"failed: unexpected {reason}"
    try:
        check_residuals(raw, reason, solver, required=True)
    except SolverFormatError as err:
        return "aborted", f"failed: {err}"
    return verdict(reason, decide, raw.get("primalObjective"), raw.get("dualObjective"),
                   raw.get("dualityGap"), solver.get("dualityGapThreshold", SOLVER_COMMON["dualityGapThreshold"]),
                   warm_from)
