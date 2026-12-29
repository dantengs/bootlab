"""Run-card settings shared by live Skydive, recovery and offline replay."""
import re
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation

from . import dual_mu_deploy
from .numbers import frac
from .solver_contract import Capabilities
from .solver_defaults import DYNAMICAL_DEFAULTS, GAP_FLOOR, SOLVER_COMMON, solver_defaults
from .solver_io import CENTERING_CONFLICT, centering_alias

ADAPTIVE_HIGH_CAP = "1e-4"  # tr(XY), one decade below the entry limit
DUAL_PROFILES = ("optimized", "batched", "reference")


def staged_dual(o):
    return o.get("dual_mu_low_handoff") or o.get("dual_mu_warm_low") or "dual_mu_start_upper" in o


def uses_optimized_solver(opts):
    return opts.get("dual_mu_profile", "legacy") in DUAL_PROFILES


@dataclass(frozen=True)
class DualMu:
    high: str
    low: str
    cache_root: str
    growth: int
    adaptive: bool = False
    stable_centering: bool = False
    low_handoff: bool = False
    warm_low: bool = False
    start_upper: str | None = None
    seed_max_shift: str | None = None
    handoff_factor: str = "100"
    relative_entry: bool = False
    beta_mode: int = 0
    profile: str = "legacy"
    upper = "1e-3"  # dynamical_sdp's entry limit, distinct from either raw trace target

    @classmethod
    def configured(cls, opts):
        if not opts.get("dual_mu"):
            return None
        return cls(str(opts.get("dual_mu_high_gap", "1e-10")), str(opts.get("dual_mu_low_gap", "1e-12")),
                   opts.get("dual_mu_cache_dir", "").strip(), opts.get("large_steps_dual_mu_growth", 2),
                   opts.get("dual_mu_adaptive", False), opts.get("dual_mu_stable_centering", False),
                   opts.get("dual_mu_low_handoff", False), opts.get("dual_mu_warm_low", False),
                   str(opts["dual_mu_start_upper"]) if "dual_mu_start_upper" in opts else None,
                   str(opts["dual_mu_seed_max_shift"]) if "dual_mu_seed_max_shift" in opts else None,
                   str(opts.get("dual_mu_handoff_factor", "100")), opts.get("dual_mu_relative_entry", False),
                   opts.get("dual_mu_beta_mode", 0), opts.get("dual_mu_profile", "legacy"))

    @property
    def handoff_threshold(self):
        return frac(self.low) * frac(self.handoff_factor)

    def initial_targets(self):
        if self.start_upper is not None:
            return {"stage": "lead"}
        return {"high_gap": self.high, "low_gap": self.low}

    def settings(self):
        return {"mode": "dual_mu", "high_gap": self.high, "low_gap": self.low,
                "cache": "disk" if self.cache_root else "memory"}


def single_mu_settings(opts):
    return Capabilities.current_single_mu(opts["gap_upper_limit"], sign_cooldown=opts.get("large_steps_sign_cooldown"))


def mode_settings(opts):
    caps = single_mu_settings(opts)
    if opts.get("sparse_perturbations"):
        caps = replace(caps, sparse_perturbations=True)
    mode = DualMu.configured(opts)
    if not mode:
        return caps
    profile = replace(caps.jump_profile, iterations_per_extra_step=2, use_previous_iterations=True,
                      full_step_growth=mode.growth, precision_change_cooldown=2)
    return replace(caps, mode="dual_mu", boundary_solve=False, initial_sizing_gap=mode.low, jump_profile=profile,
                   dual_mu_profile=mode.profile if mode.profile != "legacy" else None)


def _generator(problem, site):
    if problem.builtin:
        name = problem.model["generator"]
        if name not in site.generators:
            raise SystemExit(f"site has no generator {name!r}")
        return site.generators[name]
    return {}


def dual_program(problem, site):
    """Single-mu controls can also require a pinned executable."""
    opts = problem.run.get("skydive", {})
    if opts.get("sparse_perturbations"):
        program = getattr(site, "sparse_solver", None)
        if not isinstance(program, str) or not program.strip() or program != program.strip():
            raise SystemExit("sparse_perturbations requires sparse_solver in site.toml. "
                             "Run bootlab check-dual-mu --sparse after deployment.")
        return program
    if not opts.get("dual_mu") and "freezeOnNegative" not in problem.run.get("dynamical", {}):
        return None
    gen = _generator(problem, site)
    optimized = uses_optimized_solver(opts)
    key = dual_mu_deploy.site_key(opts.get("dual_mu_beta_mode"), optimized=optimized)
    program = gen.get(key, getattr(site, key, None))
    if not isinstance(program, str) or not program.strip() or program != program.strip():
        flag = " --optimized" if optimized else " --beta-proposals" if opts.get("dual_mu_beta_mode") else ""
        raise SystemExit(f"dual_mu and freezeOnNegative require the pinned {key} in site.toml "
                         f"or the selected generator. Run bootlab check-dual-mu{flag} after deployment. "
                         "For ordinary single mu set [skydive] dual_mu = false and omit freezeOnNegative.")
    if opts.get("dual_mu_solver", program) != program:
        raise SystemExit("run.toml dual_mu_solver differs from the site's declared solver")
    return program


def _decimal(value):
    try:
        syntax = r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
        if type(value) in (str, int) and re.fullmatch(syntax, str(value)):
            return Decimal(value)
    except InvalidOperation:
        pass
    return None


def _positive(value):
    number = _decimal(value)
    return number is not None and number > 0


# Keep these out of DYNAMICAL_DEFAULTS. Older solvers reject even a disabled new flag.
_BETA = {"betaRefineSteps", "betaRefineThreshold", "betaScanFloor", "betaPrune"}
_GRID = ("betaScanMin", "betaScanMax", "betaScanStep")


def beta_option_errors(solver, dyn):
    errors = []
    for key in solver.keys() | dyn.keys():
        if key in _BETA:
            if key in solver:
                errors.append(f"{key} belongs only in [dynamical]")
        elif key.startswith("beta") and any(name.startswith(key.partition("=")[0]) for name in _BETA):
            errors.append(f"use complete beta option names, got {key!r}")
    if _BETA.isdisjoint(dyn):
        return errors
    for key in _GRID:
        if key in solver:
            errors.append(f"{key} belongs only in [dynamical]")
    steps = dyn.get("betaRefineSteps", 0)
    if type(steps) not in (int, str) or not re.fullmatch(r"[0-9]+", str(steps)) or Decimal(steps) > 2147483647:
        errors.append("betaRefineSteps must be a nonnegative 32-bit signed integer")
    for key in ("betaRefineThreshold", "betaPrune"):
        val = dyn.get(key, False)
        if type(val) is not bool and val not in ("True", "False", "true", "false"):
            errors.append(f"{key} must be true or false")
    floor = _decimal(dyn.get("betaScanFloor", 0))
    start, stop, step = (_decimal(dyn.get(k, DYNAMICAL_DEFAULTS[k])) for k in _GRID)
    if start is None or stop is None or stop < start or step is None or step <= 0:
        errors.append("require betaScanMin <= betaScanMax and betaScanStep > 0")
    # A negative betaScanMin selects the solver's internal centering parameter.
    elif floor is None or floor < 0 or (start >= 0 and floor > start):
        errors.append("require betaScanFloor >= 0 and at most a nonnegative betaScanMin")
    return errors


def require_beta_program(site, program, dyn):
    if not _BETA.isdisjoint(dyn):
        registered = getattr(site, "beta_scan_solvers", None)
        if not isinstance(registered, list) or str(program) not in registered:
            raise SystemExit(f"{program!r} must be declared in site.toml beta_scan_solvers for beta scan options")


def preflight_program(problem, site, *, probe=False):
    """Check the selected program before starting a live run or touching its checkpoint."""
    if getattr(problem, "sampled_o2", False):
        from .sdpx_o2 import generator
        generator(site)
    pinned_single = getattr(site, "dynamical_sdp_sha256", None) is not None
    if pinned_single:
        opts = problem.run.get("skydive", {})
        if opts.get("dual_mu") or opts.get("sparse_perturbations") or "freezeOnNegative" in problem.run.get("dynamical", {}):
            raise SystemExit("This site pins a single-mu solver. Set dual_mu = false and omit "
                             "freezeOnNegative and sparse_perturbations, or select a dual-mu site.")
        dual_mu_deploy.verify_single(site)
        if probe:
            dual_mu_deploy.probe_single(site)
    program = site.dynamical_sdp if pinned_single else dual_program(problem, site)
    dual = not pinned_single and program is not None
    dyn = problem.run.get("dynamical", {})
    if not _BETA.isdisjoint(dyn):
        if program is None:
            program = _generator(problem, site).get("dynamical_sdp", site.dynamical_sdp)
        require_beta_program(site, program, dyn)
    if dual:
        opts = problem.run.get("skydive", {})
        dual_mu_deploy.check(site, program, opts.get("dual_mu_beta_mode"), probe,
                             optimized=uses_optimized_solver(opts), sparse=opts.get("sparse_perturbations", False))
    return program


# Accept complete option names only. Boost long-option guessing, paramFile and
# duplicate paths must never override an argument owned by the driver.
_SOLVER = set(solver_defaults(1)) | {"precision", "maxRuntime", "maxSharedMemory", "minPrimalStep", "minDualStep"}
_DYNAMICAL = (set(DYNAMICAL_DEFAULTS) - {"finiteDualityGapTarget", "maxClimbingSteps"}) | _BETA
_STABLE = {"stableDualCentering", "dualSeedDirectory", "dualHandoffThreshold", "dualBetaMode", "dualMuProfile"}
MODE_OPTIONS = _STABLE | _BETA | set(DYNAMICAL_DEFAULTS) | {
    "dualCacheDirectory", "dualCacheLowGap", "freezeOnNegative", "sparsePerturbations"}


def stable_option(key):
    """Boost also accepts unambiguous prefixes and --name=value."""
    return any(name.startswith(key.partition("=")[0]) for name in _STABLE)


def sparse_option_errors(run, solver, dyn, builtin):
    o = run.get("skydive", {})
    errors = []
    if any("sparsePerturbations".startswith(k.partition("=")[0]) for k in solver.keys() | dyn.keys()):
        errors.append("sparsePerturbations is driver-managed. Use [skydive] sparse_perturbations")
    if type(o.get("sparse_perturbations", False)) is not bool:
        return errors + ["[skydive] sparse_perturbations must be true or false"]
    if not o.get("sparse_perturbations"):
        return errors
    if builtin or "scan" in run or "feasibility" in run or o.get("mixed_precision") or o.get("large_steps"):
        errors.append("sparse_perturbations requires a fixed-precision scalar Skydive run with unit hops")
    if (o.get("dual_mu") is not False and
            (not o.get("dual_mu") or o.get("dual_mu_profile") not in ("optimized", "batched"))):
        errors.append("sparse_perturbations needs dual_mu = false or an optimized or batched dual_mu_profile")
    if o.get("dual_mu_beta_mode") or "dual_mu_solver" in o:
        errors.append("sparse_perturbations requires the separate sparse_solver without beta proposals")
    nodes = run.get("resources", {}).get("nodes")
    if isinstance(nodes, list) and len(nodes) != 1:
        errors.append("sparse_perturbations requires one node")
    # Single-mu normally forwards arbitrary native flags. On the sparse binary
    # apply the same ownership rules as a paired call (including paramFile).
    if not o.get("dual_mu"):
        for section, values, allowed in (("solver", solver, _SOLVER | {"centeringRThreshold"}),
                                         ("dynamical", dyn, _DYNAMICAL | {"freezeOnNegative"})):
            for key, value in values.items():
                if key not in allowed or not isinstance(value, (str, int)) or str(value).lstrip().startswith("--"):
                    errors.append(f"sparse_perturbations: unsupported or driver-managed [{section}] {key}")
    return errors


def option_errors(run, *, generated=None, builtin=False):
    o = run.get("skydive", {})
    solver, dyn = run.get("solver", {}), run.get("dynamical", {})
    merged = {**(generated or {}), **solver}
    errors = beta_option_errors(merged, dyn)
    errors += sparse_option_errors(run, merged, dyn, builtin)
    if "skydive" in run and any("paramFile".startswith(k.partition("=")[0]) for k in merged.keys() | dyn.keys()):
        errors.append("Skydive cannot verify paramFile. Supply the options directly in the run card.")
    if centering_alias(merged, dyn):
        errors.append("use the complete name centeringRThreshold without an embedded value")
    if "centeringRThreshold" in merged and "centeringRThreshold" in dyn:
        errors.append(CENTERING_CONFLICT)
    if "scan" in run and not _BETA.isdisjoint(dyn):
        errors.append("beta scan options require Skydive")
    if type(o.get("dual_mu", False)) is not bool:
        return ["[skydive] dual_mu must be true or false"]
    if type(o.get("dual_mu_adaptive", False)) is not bool:
        errors.append("[skydive] dual_mu_adaptive must be true or false")
    elif o.get("dual_mu_adaptive") and not o.get("dual_mu"):
        errors.append("dual_mu_adaptive requires dual_mu")
    if type(o.get("dual_mu_stable_centering", False)) is not bool:
        errors.append("[skydive] dual_mu_stable_centering must be true or false")
    elif o.get("dual_mu_stable_centering") and not o.get("dual_mu_adaptive"):
        errors.append("dual_mu_stable_centering requires dual_mu_adaptive")
    beta_mode = o.get("dual_mu_beta_mode", 0)
    if type(beta_mode) is not int or beta_mode not in (0, 1, 2):
        errors.append("dual_mu_beta_mode must be the integer 0, 1 or 2")
    elif beta_mode and not o.get("dual_mu_stable_centering"):
        errors.append("dual_mu_beta_mode requires dual_mu_stable_centering")
    for key in ("dual_mu_beta_solver", "dual_mu_optimized_solver", "sparse_solver"):
        if key in o:
            errors.append(f"{key} belongs in site.toml")
    if "dual_mu_profile" in o:
        if o["dual_mu_profile"] not in (*DUAL_PROFILES, "legacy"):
            errors.append("dual_mu_profile must be optimized, batched, reference or legacy")
        if not o.get("dual_mu"):
            errors.append("dual_mu_profile requires dual_mu")
        if uses_optimized_solver(o):
            if not o.get("dual_mu_stable_centering") or not staged_dual(o):
                errors.append("dual_mu_profile requires staged dual_mu with stable centering")
            if beta_mode:
                errors.append("dual_mu_beta_mode requires an omitted or legacy dual_mu_profile")
    for name in ("dual_mu_low_handoff", "dual_mu_warm_low"):
        if type(o.get(name, False)) is not bool:
            errors.append(f"[skydive] {name} must be true or false")
        elif o.get(name) and not o.get("dual_mu_stable_centering"):
            errors.append(f"{name} requires dual_mu_stable_centering")
    if "dual_mu_start_upper" in o:
        if not _positive(o["dual_mu_start_upper"]) or not o.get("dual_mu_stable_centering"):
            errors.append("dual_mu_start_upper requires a positive decimal and dual_mu_stable_centering")
    if type(o.get("dual_mu_relative_entry", False)) is not bool:
        errors.append("dual_mu_relative_entry must be true or false")
    elif o.get("dual_mu_relative_entry") and "dual_mu_start_upper" not in o:
        errors.append("dual_mu_relative_entry requires dual_mu_start_upper")
    if "dual_mu_seed_max_shift" in o and (
            not o.get("dual_mu_warm_low") or not _positive(o["dual_mu_seed_max_shift"])):
        errors.append("dual_mu_seed_max_shift requires dual_mu_warm_low and a positive decimal")
    if "dual_mu_handoff_factor" in o and (
            not o.get("dual_mu_low_handoff") or not _positive(o["dual_mu_handoff_factor"])
            or _decimal(o["dual_mu_handoff_factor"]) > 100):
        errors.append("dual_mu_handoff_factor requires dual_mu_low_handoff and 0 < factor <= 100")
    staged = staged_dual(o)
    if staged and builtin:
        errors.append("staged dual_mu requires a navigator run")
    if staged and (o.get("mixed_precision") or o.get("large_steps") or o.get("stop_on_negative")):
        errors.append("staged dual_mu requires fixed precision, unit hops and normal optimality checks")
    if staged and o.get("gap_threshold_tighten", True):
        errors.append("staged dual_mu requires gap_threshold_tighten = false")
    for key in merged.keys() | dyn.keys():
        if "freezeOnNegative".startswith(key.partition("=")[0]) and (key in merged or key != "freezeOnNegative"):
            errors.append("use the full freezeOnNegative name in [dynamical] only")
    if "freezeOnNegative" in dyn:
        flag = dyn["freezeOnNegative"]
        if (o.get("dual_mu") or o.get("find_boundary_direction") or o.get("stop_on_negative")
                or builtin or "scan" in run
                or (type(flag) is not bool and flag not in ("True", "False", "true", "false"))):
            errors.append("freezeOnNegative requires single-mu navigator minimization and a boolean")
    if not o.get("dual_mu"):
        return errors + [f"{k} is reserved for [skydive] dual_mu" for k in merged.keys() | dyn.keys()
                         if k.startswith("dualCache") or stable_option(k)]
    if not isinstance(o.get("dual_mu_cache_dir", ""), str) or "\0" in o.get("dual_mu_cache_dir", ""):
        return ["dual_mu_cache_dir must be a path string"]
    mode = DualMu.configured(o)
    if not (_positive(o.get("dual_mu_high_gap", mode.high)) and _positive(o.get("dual_mu_low_gap", mode.low))
            and Decimal(mode.low) < Decimal(mode.high) <= Decimal(mode.upper)):
        return [f"dual_mu requires positive decimals with dual_mu_low_gap < dual_mu_high_gap <= {mode.upper}"]
    if type(mode.growth) is not int or mode.growth < 2:
        errors.append("large_steps_dual_mu_growth must be an integer >= 2")
    if mode.adaptive and not 100 * frac(mode.low) <= frac(mode.high) <= frac(ADAPTIVE_HIGH_CAP):
        errors.append("dual_mu_adaptive requires 100 * dual_mu_low_gap <= dual_mu_high_gap <= 1e-4")
    if o.get("find_boundary_direction"):
        errors.append("dual_mu does not support find_boundary_direction")
    if "dual_mu_solver" in o and (not isinstance(o["dual_mu_solver"], str) or not o["dual_mu_solver"].strip()):
        errors.append("dual_mu_solver must name the executable declared by the site")
    for section, values, allowed in (("solver", merged, _SOLVER | {"centeringRThreshold"}),
                                     ("dynamical", dyn, _DYNAMICAL)):
        for key, value in values.items():
            if key not in allowed or not isinstance(value, (str, int)) or str(value).lstrip().startswith("--"):
                errors.append(f"dual_mu: unsupported or driver-managed [{section}] {key} = {value!r}")
    reduction = merged.get("stepLengthReduction", SOLVER_COMMON["stepLengthReduction"])
    if not _positive(reduction) or Decimal(reduction) >= 1:
        errors.append("dual_mu requires 0 < stepLengthReduction < 1 to stay inside the PSD cone")
    centering = merged.get("centeringRThreshold", dyn.get("centeringRThreshold", DYNAMICAL_DEFAULTS["centeringRThreshold"]))
    if not _positive(centering) or Decimal(centering) >= Decimal(mode.low):
        errors.append("dual_mu requires 0 < centeringRThreshold < dual_mu_low_gap")
    elif frac(mode.high) - frac(mode.low) <= 2 * frac(centering):
        errors.append("dual_mu target intervals overlap at this centeringRThreshold")
    # The kernel checks termination before taking a finite-gap step. Never
    # silently tighten the user's requested optimality tolerance.
    threshold = merged.get("dualityGapThreshold")
    if threshold is None and not builtin:
        threshold = SOLVER_COMMON["dualityGapThreshold"]
    if threshold is not None and (not _positive(threshold) or Decimal(threshold) >= Decimal(mode.low)):
        errors.append("dual_mu requires 0 < [solver] dualityGapThreshold < dual_mu_low_gap")
    if o.get("gap_threshold_tighten", True) and Decimal(mode.low) <= Decimal(GAP_FLOOR):
        errors.append(f"dual_mu_low_gap <= {GAP_FLOOR} requires gap_threshold_tighten = false")
    return errors
