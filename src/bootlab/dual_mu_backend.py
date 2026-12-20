"""One finite-gap Skydive call. The high response lives only inside this invocation."""
import os
import re
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import mkdtemp

from .errors import SolverFormatError, StepFailed
from .numbers import decimal_text, frac
from .dual_mu_seed import LowSeed
from .solver_contract import SolveRequest, SolveResult, SolverBackend, sizing_gap
from .solver_io import _rounding_radius, finite_values, resolve_centering
from .solver_modes import DualMu, stable_option
from .adaptive_mu import keep_seed, read_low_state, resolve


def _trace_scales(mu, target, tolerance):
    """Possible tr(XY)/mu, accounting for the kernel's short stdout mantissa."""
    radius = Fraction(10) ** Decimal(mu).as_tuple().exponent / 2
    return ((frac(target) - tolerance) / (frac(mu) + radius),
            (frac(target) + tolerance) / (frac(mu) - radius))


def _check_proposals(lines, mode, raw, alpha_d, bits):
    """The accepted low proposal must match the restored high response, including on replay."""
    events = [s.strip() for s in lines if s.startswith("dual-beta ")]
    if not mode:
        if events:
            raise ValueError("unexpected dual-beta proposals")
        return
    if len(events) != 5 or not events[0].startswith("dual-beta model "):
        raise ValueError("missing or repeated dual-beta proposals")

    def same(x, y):
        return abs(frac(x) - frac(y)) <= _rounding_radius(x) + _rounding_radius(y)

    model = re.fullmatch(r"dual-beta model g=(\S+) H=(\S+) navigator=(\S+) mu=(\S+) logdet=(\S+)", events[0])
    if not model:
        raise ValueError("malformed dual-beta model")
    n = len(raw)
    g, h = model[1].split(","), model[2].split(",")
    if len(g) != n or len(h) != n*n or not finite_values([*g, *h, *model.groups()[2:]]):
        raise ValueError("invalid dual-beta model")
    g, h = list(map(frac, g)), list(map(frac, h))
    trials, guards = {}, {}
    for b, line in zip(("1", "0.5", "0.25"), events[1:-1], strict=True):
        match = re.fullmatch(r"dual-beta candidate beta=(\S+) alpha=(\S+) score=(\S+) upper=(\S+) raw_dp=(\S+)", line)
        if not match:
            raise ValueError("malformed dual-beta candidate")
        beta, alpha, score, upper, direction = match.groups()
        q = direction.split(",")
        if len(q) != len(raw) or not finite_values([beta, upper, *q]) or frac(beta) != frac(b):
            raise ValueError("invalid dual-beta candidate")
        v = list(map(frac, q))
        linear = [-gi * vi for gi, vi in zip(g, v)]
        quadratic = [v[i] * h[i*n+j] * v[j] for i in range(n) for j in range(n)]
        slope, curvature = sum(linear), sum(quadratic)
        # Bound roundoff relative to unsigned terms, including near cancellation.
        scale = sum(map(abs, linear + quadratic))
        rounding = scale * Fraction(1, 1 << (bits * 3 // 4))
        guards[frac(beta)] = scale * Fraction(8, 1 << (bits // 2))
        bound = (slope*slope / (2*curvature) if 0 < slope < curvature
                 else max(0, slope - curvature/2))
        if abs(frac(upper) - bound) > rounding:
            raise ValueError("incorrect dual-beta score bound")
        if alpha == score == "skip":
            if mode != 1 or not trials or not 0 <= frac(upper) < max(frac(t[1]) for t in trials.values()):
                raise ValueError("invalid dual-beta pruning")
            continue
        if not finite_values([alpha, score]) or not 0 <= frac(alpha) <= 1:
            raise ValueError("invalid dual-beta response")
        a = frac(alpha)
        if abs(frac(score) - a*(slope - a*curvature/2)) > rounding:
            raise ValueError("incorrect dual-beta score")
        trials[frac(beta)] = alpha, score, q
    winner = re.fullmatch(r"dual-beta winner beta=(\S+) alpha=(\S+) score=(\S+) responses=(\d+)", events[-1])
    if (not winner or int(winner[4]) != len(trials) or not finite_values(winner.groups()[:3])
            or frac(winner[1]) not in trials):
        raise ValueError("invalid dual-beta winner")
    beta = frac(winner[1])
    alpha, score, q = trials[beta]
    if any(frac(s) > max(0, frac(score)) + guards[b] + guards[beta]
           for b, (_, s, _) in trials.items()):
        raise ValueError("better dual-beta candidate ignored")
    # Compare to the baseline, leaving the solver's precision-dependent margin intact.
    if (beta != 1 and frac(score) <= max(0, frac(trials[1][1]))) or (
            frac(winner[2]) != frac(alpha) or frac(winner[3]) != frac(score) or not same(alpha_d, alpha)
            or not all(same(x, y) for x, y in zip(q, raw))):
        raise ValueError("dual-beta winner differs from high response")


def check_hop(log: Path, dive, bits, mode, centering):
    """Check the kernel's ordered capture, low proposal, restore and actual damped movement."""
    try:
        lines = log.read_text(errors="replace").splitlines()
        events = [line.strip() for line in lines if line.startswith("dual-cache ")]
        patterns = (r"save_seconds=(\S+) mu_high=(\S+)", r"mu_low=(\S+)", r"raw_dp (.+)",
                    r"restore_seconds=(\S+)", r"after mu=(\S+) R=(\S+)")
        if len(events) != len(patterns):
            raise ValueError("missing or repeated cache event")
        # A single proposal is known before restore. Multiple proposals are
        # selected only after each surviving high-center response has been tested.
        if mode.beta_mode:
            events[2], events[3] = events[3], events[2]
        parts = []
        for pattern, line in zip(patterns, events):
            match = re.fullmatch("dual-cache " + pattern, line)
            if not match:
                raise ValueError(f"unexpected cache event {line[:80]}")
            parts.extend(match.groups())
        saved, high, low, proposal, restored, after, residual = parts
        raw = proposal.split()
        if len(raw) != len(dive.ext_step) or not finite_values(
                [saved, high, low, restored, after, residual, dive.alpha_p, dive.alpha_d, *raw]):
            raise ValueError("bad high/low state, damping or proposal")
        # Nearby targets may print identically. Their trace windows are disjoint by construction.
        if not (0 < frac(low) <= frac(high) and frac(after) > 0 and min(map(frac, [saved, restored, residual])) >= 0
                and 0 < frac(dive.alpha_p) <= 1 and 0 < frac(dive.alpha_d) <= 1):
            raise ValueError("inconsistent high/low state or damping")
        if dive.find_minimum is not True or dive.climbed or not finite_values([dive.beta]) or frac(dive.beta) != 1:
            raise ValueError("expected a finite-gap minimization step at beta=1")
        if mode.beta_mode and frac(dive.alpha_p) != frac(dive.alpha_d):
            raise ValueError("dual-beta proposals require shared damping")
        _check_proposals(lines, mode.beta_mode, raw, dive.alpha_d, bits)
        # Both states have the same number of PSD rows, not necessarily the same normalized gap.
        h_min, h_max = _trace_scales(high, mode.high, frac(centering))
        l_min, l_max = _trace_scales(low, mode.low, frac(centering))
        if max(h_min, l_min) > min(h_max, l_max):
            raise ValueError("reported mu values are incompatible with the two target traces")
        # The executable prints raw_dp separately, with a different digit count from the matrix.
        for dp, actual in zip(raw, dive.ext_step):
            a, x = frac(dive.alpha_d), frac(dp)
            error = abs(frac(actual) - a * x)
            rounding = _rounding_radius(actual) + a * _rounding_radius(dp)
            if a != 1:
                rounding += abs(x) * _rounding_radius(dive.alpha_d)
            rounding += abs(a * x) * 8 / (1 << bits)
            if error > rounding:
                raise ValueError("external step differs from dualStepSize times raw_dp")
    except (OSError, ValueError, ZeroDivisionError) as err:
        raise SolverFormatError(f"{log}: invalid dual-mu step: {err}") from err


def low_transition(log, result, mode, centering, request, handoff, seed=None):
    """Require a low-centered, pre-hop transition exactly when the low interval permits it."""
    text = log.read_text(errors="replace")
    markers = [s for s in text.splitlines() if s.startswith("finite-mu handoff=")]
    if result.dive.verdict != "stepped" and not markers:
        return False
    if seed is not None:
        events = [s for s in text.splitlines() if s.startswith("finite-mu seed=")]
        if seed.loaded:
            if (len(events) != 2 or events[0] != "finite-mu seed=loaded"
                    or not re.fullmatch(r"finite-mu seed=(accepted|fallback) corrections=[0-6]", events[1])):
                raise SolverFormatError(f"{log}: incomplete low seed correction")
        elif events:
            raise SolverFormatError(f"{log}: unexpected low seed")
    low = read_low_state(log, mode.low, centering, request.solver)
    result.low_state = low
    p, d = frac(low["primal"]), frac(low["dual"])
    if (handoff and d <= frac(handoff)) or (mode.low_handoff and mode.relative_entry and p < 0):
        stage = "fixed" if p < 0 else "scan"
        if (markers != [f"finite-mu handoff={stage} before_hop=1"]
                or text.count("dual-cache save_seconds=") != 1 or "dual-cache restore_seconds=" in text
                or "dual-cache raw_dp" in text or "dual-cache after mu=" in text or "dual-beta " in text):
            raise SolverFormatError(f"{log}: invalid low-mu handoff")
        dive = result.dive
        if stage == "fixed":
            if dive.verdict != "optimal" or "fixed-point finish:" not in text:
                raise SolverFormatError(f"{log}: fixed point did not finish")
        elif (dive.verdict != "stepped" or dive.climbed or not dive.find_minimum
              or not finite_values((dive.alpha_p, dive.alpha_d, dive.beta))
              or not all(0 < frac(v) <= 1 for v in (dive.alpha_p, dive.alpha_d))
              or not finite_values((dive.primal, dive.dual))
              or (frac(dive.primal), frac(dive.dual)) != (p, d)):
            raise SolverFormatError(f"{log}: single-mu scan did not start at the low center")
        return True
    if markers:
        raise SolverFormatError(f"{log}: unsolicited low-mu handoff")
    return False


@dataclass
class DualMuBackend:
    solver: SolverBackend
    mode: DualMu

    @property
    def capabilities(self):
        return self.solver.capabilities

    @contextmanager
    def cache(self, request):
        if not self.mode.cache_root or self.capabilities.replay:
            yield None
            return
        # Run-relative roots are stable across resume. No listing or sweeping a shared root.
        root = (request.checkpoint.parent / self.mode.cache_root).resolve()
        if root.is_relative_to(request.checkpoint.resolve()):
            raise StepFailed("dual_mu_cache_dir cannot be inside the checkpoint")
        root.mkdir(parents=True, exist_ok=True)
        private = Path(mkdtemp(dir=root, prefix="dual-mu-"))
        owner = private.stat()
        try:
            yield str(private)
        finally:
            if private.is_symlink() or not private.exists() or not os.path.samestat(private.stat(), owner):
                raise StepFailed(f"dual-mu cache was replaced: {private}")
            shutil.rmtree(private)

    def solve(self, request: SolveRequest) -> SolveResult:
        if any(key in ("dualCacheDirectory", "dualCacheLowGap", "freezeOnNegative") or stable_option(key)
               for key in request.solver.keys() | request.dynamical.keys()):
            raise StepFailed("dual-mu cache and centering options are private to the backend")
        if "centeringRThreshold" in request.solver:
            request = replace(request, dynamical=resolve_centering(request.solver, request.dynamical))
        if request.step == "efm":
            return self.solver.solve(request)  # plain centering, with the EFM threshold and limit
        mode = resolve(self.mode, request.dual_targets) if self.mode.adaptive else self.mode
        if mode is None:
            if frac(request.dynamical.get("finiteDualityGapTarget", 0)) != 0:
                raise StepFailed("adaptive single-mu finish requires a zero finite target")
            if self.mode.low_handoff:
                request = replace(request, dynamical={**request.dynamical, "freezeOnNegative": True})
            return self.solver.solve(request)
        if request.boundary_direction or request.gap_upper_limit != mode.upper:
            raise StepFailed("dual_mu requires finite-gap minimization with its configured upper limit")
        with self.cache(request) as cache:
            dyn = {**request.dynamical, "finiteDualityGapTarget": mode.high,
                   "dualCacheLowGap": mode.low, "maxClimbingSteps": 0}
            if mode.stable_centering:
                dyn["stableDualCentering"] = True
            if mode.beta_mode:
                dyn["dualBetaMode"] = mode.beta_mode
            if mode.profile != "legacy":
                dyn["dualMuProfile"] = mode.profile
            if cache:
                dyn["dualCacheDirectory"] = cache
            if mode.low_handoff and frac(mode.low) == frac(self.mode.low):
                dyn.update(dualHandoffThreshold=decimal_text(self.mode.handoff_threshold), freezeOnNegative=True)
            elif mode.low_handoff and mode.relative_entry:
                # At a looser trace only an entirely negative interval can
                # freeze the coordinates. No positive scan threshold yet.
                dyn["freezeOnNegative"] = True
            seed = LowSeed(request) if mode.warm_low and not self.capabilities.replay else None
            if mode.warm_low:
                dyn["dualSeedDirectory"] = str(seed.path) if seed else "<replay>"
            try:
                result = self.solver.solve(replace(request, dynamical=dyn))
                if result.dive.verdict != "aborted":
                    centering = request.solver.get("centeringRThreshold") or dyn["centeringRThreshold"]
                    log = request.log.with_suffix(".out")
                    transition = mode.adaptive and low_transition(
                        log, result, mode, centering, request, dyn.get("dualHandoffThreshold"), seed)
                    if result.dive.verdict == "stepped" and not transition:
                        check_hop(log, result.dive, request.precision, mode, centering)
                        if seed and keep_seed(result.dive, result.low_state, mode.seed_max_shift):
                            result.low_seed, seed = seed, None  # retained with this generation by run_step
            finally:
                if seed:
                    seed.temp.cleanup()
            gap = result.dive.gap
            if result.dive.verdict == "aborted" and (not finite_values([gap]) or frac(gap) < 0):
                gap = None
            result.effective = replace(result.effective, sizing_gap=sizing_gap(gap, mode.low))
            return result
