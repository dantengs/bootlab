"""The physics layer: the model (bt-model/2 JSON, or a built-in model's card: builtin.py), the spectrum and the
objective (TOML), and run.toml.

Everything is checked once, here. A spectrum value may refer to point parameters; resolve_spectrum works
it out exactly at a point and gives bt's spectrum section (docs/en/interfaces.md section 3).
"""
import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .numbers import Expr, Num, decimal_text, frac
from .solver_defaults import solver_defaults
from .solver_modes import DualMu, option_errors, staged_dual

INPUT_FILES = {"model": "model.json", "spectrum": "spectrum.toml", "objective": "objective.toml"}

# simpleboot's HYC block setting (bt Projects.BT.Model.hycPreset): Lambda -> (kept pole order, spins).
HYC = {
    5: (9, list(range(0, 6))),
    7: (9, list(range(0, 21)) + [49, 52]),
    9: (9, list(range(0, 21)) + [49, 52]),
    11: (12, list(range(0, 21)) + [49, 52]),
    13: (12, list(range(0, 27)) + [49, 52]),
    15: (14, list(range(0, 27)) + [49, 50]),
    17: (14, list(range(0, 27)) + [49, 50]),
    19: (14, list(range(0, 27)) + [49, 50]),
    21: (18, list(range(0, 31)) + [38, 49, 52]),
    23: (18, list(range(0, 31)) + [38, 49, 52]),
    25: (20, list(range(0, 31)) + [38, 49, 52]),
    27: (20, list(range(0, 32)) + [33, 34, 37, 38, 41, 42, 45, 46, 49, 50]),
    29: (20, list(range(0, 36)) + [38, 41, 42, 45, 46, 49, 50, 51, 52, 55, 56]),
    31: (25, list(range(0, 41)) + [47, 48, 51, 52, 55, 56, 59, 60]),
    35: (30, list(range(0, 45)) + [47, 48, 51, 52, 55, 56, 59, 60, 63, 64, 67, 68]),
    43: (40, list(range(0, 65)) + [67, 68, 71, 72, 75, 76, 79, 80, 83, 84, 87, 88]),
}


def file_sha256(path) -> str:
    """Return the hex SHA-256 digest of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def unitarity(spin: int) -> Fraction:
    """The d = 3 unitarity bound."""
    return Fraction(1, 2) if spin == 0 else Fraction(spin + 1)


RULE = {"even": "even spins", "odd": "odd spins", "all": "all spins"}
SPECTRUM_KEYS = ["format", "default_above_unitarity", "gap", "isolated"]
GAP_KEYS = ["channel", "spins", "delta", "above_unitarity"]
ISOLATED_KEYS = ["channel", "spin", "delta"]
BAD_SPINS = 'spins must be a list, a spin, "all", "a-b" or "a-b:step", not '


def allows(rule: str, spin: int) -> bool:
    return spin >= 0 and (rule == "all" or (rule == "even") == (spin % 2 == 0))


def read_spins(spec):
    """bt's reading of spins (Projects.BT.Spectrum.Spins): a list, one spin, "all", "a-b" or "a-b:step" with
    0 <= a <= b and step > 0. A ValueError says what is wrong."""
    if isinstance(spec, int) and not isinstance(spec, bool):
        return ("list", [spec])
    if isinstance(spec, list) and all(isinstance(l, int) and not isinstance(l, bool) for l in spec):
        return ("list", list(spec))
    if spec == "all":
        return ("all",)
    if isinstance(spec, str):
        rng, colon, step = spec.partition(":")
        ends = [x.strip() for x in rng.split("-")]
        nums = ends + ([step.strip()] if colon else [])
        if len(ends) == 2 and all(x.isdigit() for x in nums):
            a, b = int(ends[0]), int(ends[1])
            s = int(step) if colon else 1
            if s > 0 and a <= b:
                return ("range", a, b, s)
    raise ValueError(BAD_SPINS + repr(spec))


def resolve_spins(spins, ch, rule, problem_spins):
    """The spins of channel ch an entry sets, as bt resolves them: "all" is the run's spins that the channel
    allows, a range the allowed spins in it (also beyond the run's spins); a list must name allowed spins
    only. A ValueError says what is wrong."""
    if spins[0] == "all":
        ls = [l for l in problem_spins if allows(rule, l)]
    elif spins[0] == "range":
        _, a, b, s = spins
        ls = [l for l in range(a, b + 1, s) if allows(rule, l)]
    else:
        ls = spins[1]
        bad = [l for l in ls if not allows(rule, l)]
        if bad:
            raise ValueError(f"{ch} has {RULE[rule]}, not spin {', '.join(map(str, bad))}")
    if not ls:
        raise ValueError(f"no spin of {ch} ({RULE[rule]}) is in it")
    return ls


def rule_of(ch, channels):
    """The spin rule of channel ch; a ValueError names the model's channels."""
    if ch not in channels:
        raise ValueError(f"there is no channel {ch!r}; the channels of this model are "
                         + ", ".join(f"{c} ({RULE[r]})" for c, r in channels.items()))
    return channels[ch]


def _value(where, key, v, errors):
    """A spectrum value as an expression. A TOML float has already lost the decimal written, so it is an error."""
    if isinstance(v, bool) or not isinstance(v, (str, int)):
        errors.append(f"{where}: write {key} as a string, such as \"0.518149\" or \"deltaSig + 2\", not {v!r}; "
                      "a TOML float is not the exact decimal written")
        return None
    try:
        return Expr(v)
    except ValueError as e:
        errors.append(f"{where}: {key}: {e}")
        return None


def _unknown_keys(where, entry, allowed):
    bad = [k for k in entry if k not in allowed]
    return [f"{where}: unknown key {', '.join(bad)}; the keys are {', '.join(allowed)}"] if bad else []


def check_spectrum(spectrum, channels, problem_spins):
    """bt's checks of a spectrum (Projects.BT.Spectrum.buildSpectrum) that do not depend on the values: the
    errors, the warnings, the resolved spins of each gap and the parameter names the values use. The checks
    that do are spectrum_warnings and resolve_spectrum's."""
    errors = _unknown_keys("spectrum", spectrum, SPECTRUM_KEYS)
    warnings, gap_spins, names = [], [], []

    def expr(where, key, v):
        e = _value(where, key, v, errors)
        if e is not None:
            names.extend(n for n in e.names if n not in names)

    expr("spectrum", "default_above_unitarity", spectrum.get("default_above_unitarity", "0"))
    set_by = {}
    for i, g in enumerate(spectrum.get("gap", [])):
        at = f"spectrum gap[{i}]"
        errors += _unknown_keys(at, g, GAP_KEYS)
        values = [k for k in ("delta", "above_unitarity") if k in g]
        if len(values) != 1:
            errors.append(f"{at}: the gap for {g.get('channel')} needs exactly one of delta and above_unitarity")
        else:
            expr(at, values[0], g[values[0]])
        ls = []
        try:
            spins = read_spins(g["spins"])
            ls = resolve_spins(spins, g["channel"], rule_of(g["channel"], channels), problem_spins)
        except ValueError as e:
            errors.append(f"{at}: {e}")
        gap_spins.append(ls)
        for l in ls:
            set_by.setdefault((g["channel"], l), []).append(i)
        outside = [l for l in ls if l not in problem_spins] if ls and spins[0] == "list" else []
        if outside:
            warnings.append(f"{at}: spin {', '.join(map(str, outside))} is not among the spins of this run, "
                            "so the gap does nothing there")
    for (ch, l), idx in sorted(set_by.items(), key=lambda kv: kv[1]):
        if len(idx) > 1:
            errors.append(f"spectrum: the gap of {ch} spin {l} is set twice, in " + " and ".join(f"gap[{i}]" for i in idx))
    for i, o in enumerate(spectrum.get("isolated", [])):
        at = f"spectrum isolated[{i}]"
        errors += _unknown_keys(at, o, ISOLATED_KEYS)
        expr(at, "delta", o["delta"])
        try:
            resolve_spins(read_spins([o["spin"]]), o["channel"], rule_of(o["channel"], channels), problem_spins)
        except ValueError as e:
            errors.append(f"{at}: {e}")
            continue
        if o["spin"] not in problem_spins:
            warnings.append(f"{at}: spin {o['spin']} is not among the spins of this run, so the operator is left out")
    return errors, warnings, gap_spins, names


SKYDIVE_VECTORS = ["start", "box_min", "box_max", "hessian_guess", "find_boundary_direction"]
SKYDIVE_NUMBERS = ["gap_upper_limit", "infinitesimal", "gap_upper_limit_track", "gap_upper_limit_track_floor"]
# gap_upper_limit_track = c (docs/en/interfaces.md section 10): untested with correct gradients above 3. On by default; "off" gives bt's limits, which every run compared with bt must write.
TRACK_MAX = 3
TRACK_C = "1"                      # [skydive].gap_upper_limit_track when left out
TRACK_OFF = "off"
# [skydive] keep_checkpoints: the kept generations a run leaves after each record (execute.prune_kept);
# the latest 2 by default, for Skydive and the navigator.
KEEP_CHECKPOINTS = 2


def track_c(o: dict):
    """The c of the tracked gap upper limit for [skydive] o, or None when the limit does not track N: "off" written,
    or gap_upper_limit_first_only = true with no c written (first_only is its own choice of the limits after the
    first call)."""
    c = o.get("gap_upper_limit_track")
    if c == TRACK_OFF:
        return None
    if c is None:
        return None if o.get("gap_upper_limit_first_only") is True else TRACK_C
    return c
INFINITESIMAL = "1e-20"            # bt's and upstream's
INFINITESIMAL_MIN = "1e-25"
WIDE_INFINITESIMAL_MIN = "1e-40"


def _exact(v) -> bool:
    """An integer, or a string numbers.frac reads exactly."""
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    try:
        frac(v)
        return True
    except (ValueError, ZeroDivisionError):
        return False


def boundary_direction(run):
    """The coordinate-ordered direction shared by the solver, state and reports."""
    direction = run.get("skydive", {}).get("find_boundary_direction")
    if not direction:
        direction = run.get("dynamical", {}).get("findBoundaryDirection",
                                                run.get("solver", {}).get("findBoundaryDirection"))
    values = direction.split() if isinstance(direction, str) else direction or []
    if isinstance(values, list):
        return [decimal_text(frac(v)) if isinstance(v, str) and "/" in v else v for v in values]
    return values


def require_run(problem):
    """Physics-only cards are valid for inspection but have no executable trajectory."""
    if not any(k in problem.run for k in ("skydive", "scan", "feasibility")):
        raise SystemExit("run.toml needs [skydive], [scan] or [feasibility] to execute a run")


DEFAULT_FEASIBILITY_SDPB = "3.1.0"
FEASIBILITY_SDPB = {v: (f"pmp2sdp_{v}", f"sdpb_{v}") for v in (DEFAULT_FEASIBILITY_SDPB, "3.0sky")}


def _point_solver_errors(solver, decide):
    """Only full names of plain SDPB options. Never pass path options, --key=value or abbreviations."""
    if not isinstance(solver, dict):
        return ["run.toml [solver] must be a table"]
    switches = {"findPrimalFeasible", "findDualFeasible", "detectPrimalFeasibleJump", "detectDualFeasibleJump",
                "noFinalCheckpoint"}
    integers = {"precision", "procGranularity", "procsPerNode", "maxIterations", "maxRuntime", "checkpointInterval"}
    decimals = {"dualityGapThreshold", "primalErrorThreshold", "dualErrorThreshold", "initialMatrixScalePrimal",
                "initialMatrixScaleDual", "feasibleCenteringParameter", "infeasibleCenteringParameter",
                "stepLengthReduction", "minPrimalStep", "minDualStep", "maxComplementarity"}
    errors = []
    for key, value in solver.items():
        at = f"run.toml [solver] {key}"
        if key in switches:
            if not isinstance(value, bool):
                errors.append(f"{at} must be true or false")
            elif value and decide == "sign" and key != "noFinalCheckpoint":
                errors.append(f"{at} conflicts with sign optimization")
            continue
        if key == "writeSolution":
            pattern = r"(?:[xXyYz](?:,[xXyYz])*)?"
        elif key == "maxSharedMemory":
            pattern = r"[0-9]+[kKmMgG]?[bB]?"
        elif key == "verbosity":
            pattern = r"[0-3]|none|regular|debug|trace"
        elif key in integers:
            pattern = r"[+]?[0-9]+"
        elif key in decimals:
            pattern = r"[+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
        else:
            errors.append(f"{at} is not a supported SDPB option or is driver-managed")
            continue
        if not isinstance(value, (str, int)) or not re.fullmatch(pattern, str(value)):
            errors.append(f"{at} has an invalid value {value!r}")
        elif key in ("maxRuntime", "procGranularity", "procsPerNode") and not int(value):
            errors.append(f"{at} must be positive")
    return errors


def _sigma_navigator_errors(target):
    if (target.get("objective") != [{"fixed": "identity"}] or not isinstance(target.get("sigma"), dict)
            or "normalization" in target):
        return ["sign currently requires identity objective and Sigma navigator normalization"]
    sigma = {"coeff": "1", **target["sigma"]}
    errors = _unknown_keys("sigma", sigma, ["shift", "step", "width", "coeff"])
    # The generator samples gap + shift + k*step for k = 0 .. floor(width/step).
    for key in ("shift", "step", "width", "coeff"):
        positive = key in ("step", "coeff")
        try:
            if not isinstance(sigma[key], (str, int)):
                raise ValueError
            value = Expr(sigma[key]).value({})
            if value < 0 or positive and value == 0:
                raise ValueError
        except (ValueError, KeyError, ZeroDivisionError):
            errors.append(f"sigma.{key} must be a {'positive' if positive else 'nonnegative'} exact constant")
    return errors


def is_navigator(model, kind) -> bool:
    """Recognize the two scalar navigator conventions after applying objective overrides."""
    if model.get("format") != "bt-model/2":
        return False
    target = model.get("objectives", {}).get(kind)
    if not isinstance(target, dict):
        return False
    if kind == "navigator":
        return not _sigma_navigator_errors(target)
    if kind != "navigator_gff" or target.get("objective") != [{"fixed": "identity"}] or "sigma" in target:
        return False
    # The GFF convention uses the negative sum of exchanged blocks.
    terms = target.get("normalization")
    return isinstance(terms, list) and bool(terms) and all(
        isinstance(term, dict) and term.get("channel") and "spin" in term and "delta" in term
        and _exact(term.get("coeff")) and frac(term["coeff"]) < 0 for term in terms)


def check_feasibility(run, coords, kind, model=None):
    """Validate the currently executable single-slot point-table subset."""
    errors = []
    algorithms = [k for k in ("skydive", "scan", "feasibility", "bisection", "delaunay", "ope", "navigator")
                  if k in run]
    if len(algorithms) > 1:
        errors.append("run.toml: choose only one of " + ", ".join(f"[{k}]" for k in algorithms))
    if "feasibility" not in run:
        return errors
    name = run.get("name")
    if not isinstance(name, str) or not name.strip() or name in (".", "..") or re.search(r"[/\\:\x00-\x1f]", name):
        errors.append("run.toml name must be a single directory name")
    if len(set(coords)) != len(coords):
        errors.append("run.toml [coords] coordinate names must be unique")
    table = run["feasibility"]
    point = run.get("point", {})
    slots = run.get("slots", {})
    for name, value in (("feasibility", table), ("point", point), ("slots", slots)):
        if not isinstance(value, dict):
            errors.append(f"run.toml [{name}] must be a table")
    if not all(isinstance(v, dict) for v in (table, point, slots)):
        return errors
    errors += _unknown_keys("run.toml [feasibility]", table, ["points", "sdpb_version"])
    version = table.get("sdpb_version", DEFAULT_FEASIBILITY_SDPB)
    if not isinstance(version, str) or version not in FEASIBILITY_SDPB:
        errors.append('run.toml [feasibility] sdpb_version must be "3.1.0" or "3.0sky"')
    errors += _unknown_keys("run.toml [point]", point, ["decide", "warm_start"])
    errors += _unknown_keys("run.toml [slots]", slots, ["count"])
    decide = point.get("decide", "jump")
    if decide not in ("jump", "sign"):
        errors.append('run.toml [point] decide must be "jump" or "sign"')
    elif kind != {"jump": "feasibility", "sign": "navigator"}[decide]:
        required = {"jump": "feasibility", "sign": "navigator"}[decide]
        errors.append(f"run.toml [point] decide = {decide!r} requires objective kind "
                      f"{required!r}")
    elif model is not None:
        target = model.get("objectives", {}).get(kind, {})
        identity = [{"fixed": "identity"}]
        if decide == "jump" and (target.get("objective") != [] or target.get("normalization") != identity
                                  or "sigma" in target):
            errors.append("jump requires an empty objective normalized by the identity")
        if decide == "sign":
            errors += _sigma_navigator_errors(target)
    if point.get("warm_start", "cold") != "cold":
        errors.append('run.toml [point] warm_start currently supports only "cold"')
    if type(slots.get("count", 1)) is not int or slots.get("count", 1) != 1:
        errors.append("run.toml [slots] count currently must be 1")
    if "files" in run:
        errors.append("run.toml [files] is not supported by the single-slot point table yet")
    errors += _point_solver_errors(run.get("solver", {}), decide)
    points = table.get("points")
    if not isinstance(points, list) or not points:
        errors.append("run.toml [feasibility] points must be a nonempty list of coordinate lists")
    else:
        for i, values in enumerate(points):
            if not isinstance(values, list) or len(values) != len(coords):
                errors.append(f"run.toml [feasibility] points[{i}] needs {len(coords)} coordinates")
                continue
            try:
                if any(isinstance(v, (bool, float)) or not _exact(v) for v in values):
                    raise ValueError
                for v in values:
                    decimal_text(frac(v))
            except (ValueError, ZeroDivisionError):
                errors.append(f"run.toml [feasibility] points[{i}] needs exact finite decimals")
    return errors


def check_run_numbers(run, coords, *, infinitesimal_min=INFINITESIMAL_MIN, builtin=False) -> list:
    """Every number of run.toml that reaches a program keeps the digits written: [skydive]'s numbers are
    strings frac reads or integers, its vectors have one entry per coordinate (hessian_guess and
    find_boundary_direction when given), and [skydive], [solver] and [dynamical] have no TOML float, which
    has already lost the digits written. Booleans and other strings (writeSolution = "x,y") are left as they are."""
    errors = check_solver_precision(run) + option_errors(run, builtin=builtin)
    if len(set(coords)) != len(coords):
        errors.append("run.toml [coords] coordinate names must be unique")
    for sec in ("skydive", "solver", "dynamical"):
        for k, v in run.get(sec, {}).items():
            if any(isinstance(x, float) for x in (v if isinstance(v, list) else [v])):
                errors.append(f"run.toml [{sec}] {k} = {v!r} has a TOML float, which has already lost the digits "
                              f"written; put each number in quotes, with all the digits as you wrote them in the file")
    o = run.get("skydive", {})
    solver = run.get("solver", {})
    for key in ("dualityGapThreshold", "primalErrorThreshold", "dualErrorThreshold"):
        if key in solver and (not _exact(solver[key]) or frac(solver[key]) <= 0):
            errors.append(f"run.toml [solver] {key} must be positive")
    if "skydive" in run:
        if "gap_upper_limit" in o and _exact(o["gap_upper_limit"]) and frac(o["gap_upper_limit"]) < 0:
            errors.append("run.toml [skydive] gap_upper_limit must be nonnegative")
        for key in ("start", "box_min", "box_max", "gap_upper_limit"):
            if key not in o:
                errors.append(f"run.toml [skydive] missing {key}")
        if type(o.get("max_steps")) is not int or o["max_steps"] < 1:
            errors.append("run.toml [skydive] max_steps must be a positive integer")
        native = [s for s in ("solver", "dynamical") if "findBoundaryDirection" in run.get(s, {})]
        if native:
            if len(native) > 1 or o.get("find_boundary_direction"):
                errors.append("give a boundary direction only once in [skydive], [dynamical] or [solver]")
            direction = run[native[0]]["findBoundaryDirection"]
            if isinstance(direction, str):
                direction = direction.split()
            if not isinstance(direction, list) or len(direction) != len(coords) or not all(
                    isinstance(x, (str, int)) and _exact(x) for x in direction):
                errors.append(f"findBoundaryDirection needs {len(coords)} exact numbers in coordinate order")
        try:
            boundary_direction(run)
        except (ValueError, ZeroDivisionError):
            errors.append("the boundary direction needs finite decimal components")
    for k in SKYDIVE_VECTORS:
        v = o.get(k)
        if v is None or (k in ("hessian_guess", "find_boundary_direction") and v == []):
            continue
        if not isinstance(v, list) or len(v) != len(coords):
            errors.append(f"run.toml [skydive] {k} needs {len(coords)} entries, one for each of {coords}, not {v!r}")
        elif not all(isinstance(x, float) or _exact(x) for x in v):
            errors.append(f"run.toml [skydive] {k}: {v!r} is not all numbers")
    for k in SKYDIVE_NUMBERS:
        if k in o and not (k == "gap_upper_limit_track" and o[k] == TRACK_OFF) \
                and not isinstance(o[k], float) and not _exact(o[k]):
            errors.append(f"run.toml [skydive] {k}: {o[k]!r} is not a number")
    c = o.get("gap_upper_limit_track")
    if isinstance(c, (int, str)) and c != TRACK_OFF and _exact(c) and not 0 < frac(c) <= TRACK_MAX:
        errors.append(f"run.toml [skydive] gap_upper_limit_track {c} is not in (0, {TRACK_MAX}]: with the gap upper "
                      f"limit much larger than |N| (about 10 |N|) the runs drifted, and above {TRACK_MAX} it is untested "
                      f"with correct gradients; \"{TRACK_OFF}\" gives bt's limits (docs/en/interfaces.md 10)")
    if c is not None and c != TRACK_OFF and o.get("gap_upper_limit_first_only") is True:
        errors.append("run.toml [skydive] gap_upper_limit_track and gap_upper_limit_first_only = true are exclusive: "
                      "track sets the limit of every call after the first, first_only passes 0 there; set "
                      "gap_upper_limit_first_only = false (docs/en/interfaces.md 10)")
    if "gap_upper_limit_track_floor" in o and track_c(o) is None:
        errors.append("run.toml [skydive] gap_upper_limit_track_floor is set while the gap upper limit does not track N "
                      f"(gap_upper_limit_track = \"{TRACK_OFF}\" or gap_upper_limit_first_only = true): it is the kappa "
                      "of the tracked limit and does nothing alone (docs/en/interfaces.md 10)")
    if not isinstance(o.get("gap_threshold_tighten", True), bool):
        errors.append(f"run.toml [skydive] gap_threshold_tighten = {o['gap_threshold_tighten']!r} is not true or false: "
                      "false keeps [solver] dualityGapThreshold at every step, true (the default) tightens it with N "
                      "(docs/en/interfaces.md 10)")
    if not isinstance(o.get("mixed_precision", False), bool):
        errors.append(f"run.toml [skydive] mixed_precision = {o['mixed_precision']!r} is not true or false: true runs "
                      "the solver and pmp2sdp at the lowest precision that keeps enough digits and ends the run at "
                      "the problem's own (precision.py); false (the default) keeps the problem's at every call")
    if not isinstance(o.get("large_steps", False), bool):
        errors.append(f"run.toml [skydive] large_steps = {o['large_steps']!r} is not true or false: true takes the "
                      "next point up to 8 solver steps ahead on straight stretches of the path (jump.py); false (the "
                      "default) takes the solver's step")
    for key, least, what in (("precision_return_after", 1, "healthy calls at full precision in a row before a mixed "
                                                           "precision run goes back down"),
                             ("precision_return_limit", 0, "times a mixed precision run may go back down"),
                             ("precision_return_margin", 0, "digits above 30 a return asks for")):
        v = o.get(key, least)
        if isinstance(v, bool) or not isinstance(v, int) or v < least:
            errors.append(f"run.toml [skydive] {key} = {v!r} is not a whole number of at least {least}: the {what} "
                          "(precision.decide; left out: precision.RETURN_AFTER, RETURN_LIMIT, RETURN_MARGIN)")
    keep = o.get("keep_checkpoints", KEEP_CHECKPOINTS)
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
        errors.append(f"run.toml [skydive] keep_checkpoints = {keep!r} is not a whole number of at least 1: the solver "
                      f"checkpoints kept after each record, the newest first ({KEEP_CHECKPOINTS} when left out); a "
                      "resume loads the newest")
    k = o.get("large_steps_sign_cooldown")
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        errors.append(f"run.toml [skydive] large_steps_sign_cooldown = {k!r} is not a whole number from 1: the calls "
                      "at one step after N changed sign following a large step; left out, no more large steps (jump.py)")
    eps = o.get("infinitesimal")
    if isinstance(eps, (int, str)) and _exact(eps) and frac(eps) < frac(infinitesimal_min):
        errors.append(f"run.toml [skydive] infinitesimal {eps} is below {infinitesimal_min}, the supported "
                      f"minimum for this generator (docs/en/interfaces.md section 6); use {INFINITESIMAL} (the default) or leave it out")
    return errors


def check_solver_precision(run) -> list:
    """The two settings of the run's full solver precision must agree when both are given."""
    errors, bits = [], {}
    for sec, key in (("numerics", "solver_precision"), ("solver", "precision")):
        if key not in run.get(sec, {}):
            continue
        v = run[sec][key]
        if not str(v).removeprefix("+").isdecimal() or int(v) < 1:
            errors.append(f"run.toml [{sec}] {key} = {v!r} needs a positive whole number of bits")
        else:
            bits[key] = int(v)
    if len(set(bits.values())) > 1:
        errors.append(f"run.toml [numerics] solver_precision = {bits['solver_precision']} and [solver] precision = "
                      f"{bits['precision']} disagree. Give one full solver precision or the same value in both.")
    if "precision" in run.get("dynamical", {}):
        errors.append("run.toml [dynamical] precision belongs in [solver], where it sets the run's full precision")
    return errors


# [efm] (docs/en/interfaces.md section 20): the EFM of the confirmed endpoint and any low-precision candidate (low, default on),
# and optionally of one more solve at the endpoint at a given precision and duality gap (high).
EFM_DEFAULTS = {"low": True, "high": False, "precision": None, "gap": "1e-30",
                "z": ["1e-12", "1e-10", "1e-8"], "rank_factor": "1e6"}


def block_precision(numerics: dict) -> int:
    """The precision of the block tables: numerics.block_precision, else the preset's (simpleboot 1024, upstream
    768; docs/en/interfaces.md section 6)."""
    return numerics.get("block_precision") or (1024 if numerics.get("block_preset", "simpleboot") == "simpleboot"
                                               else 768)


def efm_options(run) -> dict:
    o = {**EFM_DEFAULTS, **run.get("efm", {})}
    return {**o, "gap": str(o["gap"]), "z": [str(v) for v in o["z"]], "rank_factor": str(o["rank_factor"])}


def check_efm(run) -> list:
    o = run.get("efm", {})
    errors = _unknown_keys("run.toml [efm]", o, list(EFM_DEFAULTS))
    for k in ("low", "high"):
        if not isinstance(o.get(k, EFM_DEFAULTS[k]), bool):
            errors.append(f"run.toml [efm] {k} = {o[k]!r} is not true or false")
    p = o.get("precision")
    top = block_precision(run.get("numerics", {}))
    if p is not None and (isinstance(p, bool) or not isinstance(p, int) or not 64 <= p <= top):
        errors.append(f"run.toml [efm] precision = {p!r}: the bits of the high-precision solve, a whole number from 64 "
                      f"to the block tables' precision {top} (more bits than the blocks have add nothing)")
    for k in ("gap", "rank_factor"):
        if k in o and (isinstance(o[k], float) or not _exact(o[k]) or frac(o[k]) <= 0):
            errors.append(f"run.toml [efm] {k} = {o[k]!r}: a positive number in quotes")
    z = o.get("z", EFM_DEFAULTS["z"])
    if not isinstance(z, list) or not z or not all(not isinstance(v, float) and _exact(v) and frac(v) > 0 for v in z):
        errors.append(f"run.toml [efm] z = {z!r}: a list of positive numbers in quotes, the main threshold first")
    return errors


def skydive_gap_limit(o):
    """The single-mu cap, if any call can use it, else the fixed dual-mu entry cap."""
    # Cold recovery in the single-mu tail sets first_call even for a dual start.
    if o.get("dual_mu") and not o.get("dual_mu_adaptive"):
        return DualMu.upper
    return o.get("gap_upper_limit")


def check_gap_limit(run) -> list:
    """A gap upper limit at or below the solver's dualityGapThreshold makes dynamical_sdp end its call as
    primal-dual optimal before it computes any step: the run
    would end converged at the point it started from."""
    o = run.get("skydive", {})
    if "gap_upper_limit" not in o:      # the physics layer's checks load run.toml files without [skydive]
        return []
    active = skydive_gap_limit(o)
    limit = frac(active)
    threshold = run.get("solver", {}).get("dualityGapThreshold",
                                          solver_defaults((run["numerics"]["lambda"] + 1) // 2)["dualityGapThreshold"])
    if 0 < limit <= frac(threshold):
        return [f"run.toml [skydive] gap_upper_limit {active} is not above the solver's dualityGapThreshold "
                f"{threshold}: dynamical_sdp would stop as primal-dual optimal before taking a step; set [solver] "
                f"dualityGapThreshold below it"]
    return []


@dataclass
class Problem:
    run_toml: Path
    run: dict
    model: dict            # bt-model/2, with the objective's Sigma override applied
    spectrum: dict
    objective: dict
    model_coords: list     # the model's own coordinates, in bt's order
    coords: list           # free model coordinates, then the parameters only the spectrum uses
    spins: list            # the run's spin list
    gap_spins: list        # for each spectrum gap, the spins it sets (bt's resolution of its spins)
    warnings: list = field(default_factory=list)   # the spectrum's warnings that do not depend on the point

    fixed_coords: dict = field(default_factory=dict)

    def full_point(self, point: dict) -> dict:
        """Free coordinates plus the model's exact fixed coordinates."""
        return point | self.fixed_coords

    @property
    def numerics(self) -> dict:
        return self.run["numerics"]

    @property
    def model_name(self) -> str:
        """The model as bench rows and logs name it: bt-model/2's name, a built-in model's card its bound (the card has no name)."""
        return self.model["bound"] if self.model.get("format") == "bootlab-builtin/1" else self.model["name"]

    @property
    def builtin(self) -> bool:
        """A built-in model's problem (builtin.py): its PMP from the card's generator, its solver options the bound's."""
        return self.model.get("format") == "bootlab-builtin/1"

    @property
    def wide_scalar(self) -> bool:
        """A scalar Skydive below the ordinary block table resolution margin (docs/en/interfaces.md section 6)."""
        return not self.builtin and frac(self.run["skydive"].get("infinitesimal", INFINITESIMAL)) < frac(INFINITESIMAL_MIN)

    def solver_precision(self) -> int:
        """Full precision for the solver and pmp2sdp. [solver] precision also sets it for existing cards.
        A built-in model defaults to its bound's block_precision (SimpleBoundParams)."""
        n = self.numerics
        if "solver_precision" in n:
            return int(n["solver_precision"])
        solver = self.run.get("solver", {})
        if "precision" in solver:
            return int(solver["precision"])
        if self.builtin:
            return n["block_precision"]
        if n.get("block_preset", "simpleboot") == "simpleboot":
            return 785 if n["lambda"] <= 19 else 1024
        return 768 if (n["lambda"] + 1) // 2 <= 6 else 1024


def model_coordinates(model: dict) -> list:
    """bt's point order: the external dimensions, the OPE coordinates, then theta if there is an OPE angle."""
    names = [e["delta"] for e in model["externals"]]
    names += [c for f in model["fixed"] for c in f.get("opeCoordinates", [])]
    if any(f.get("opeAngle") for f in model["fixed"]):
        names.append("theta")
    return names


def _reject_float(token):
    raise SystemExit(f"model: write {token} as an exact decimal string")


def skydive_mode_errors(problem):
    """Sign-based decisions require a navigator, including when the card was edited in Python."""
    run = problem.run
    if problem.builtin:
        return []
    freeze = run.get("dynamical", {}).get("freezeOnNegative") in (True, "True", "true")
    if freeze and ("skydive" not in run or boundary_direction(run)):
        return ["freezeOnNegative requires single-mu navigator minimization"]
    if "skydive" not in run:
        return []
    errors = check_gap_limit(run)
    o = run["skydive"]
    if o.get("sparse_perturbations") and (
            problem.wide_scalar or boundary_direction(run) or not is_navigator(problem.model, problem.objective.get("kind"))):
        errors.append("sparse_perturbations requires standard scalar navigator minimization")
    staged = staged_dual(o)
    if (staged or freeze) and not is_navigator(problem.model, problem.objective.get("kind")):
        errors.append(f"{'staged dual_mu' if staged else 'freezeOnNegative'} requires a navigator "
                      "with identity objective and Sigma or GFF normalization")
    return errors


def _default_search(run):
    """Resolve omitted controls once for a new scalar navigator minimization."""
    o = run["skydive"]
    solver, dyn = run.get("solver", {}), run.get("dynamical", {})
    if "dual_mu" in o:
        return  # explicit opt-out or existing dual-mu card
    for key in o:
        if key.startswith("dual_mu") and key not in ("dual_mu_solver", "dual_mu_profile"):
            raise SystemExit(f"[skydive] {key} requires an explicit dual_mu setting")
    if (o.get("find_boundary_direction") or "findBoundaryDirection" in solver or "findBoundaryDirection" in dyn
            or o.get("mixed_precision") or o.get("large_steps") or o.get("stop_on_negative")
            or o.get("gap_threshold_tighten") or "freezeOnNegative" in dyn
            or "finiteDualityGapTarget" in dyn or "maxClimbingSteps" in dyn):
        return
    threshold = solver.get("dualityGapThreshold", "1e-15")
    if not _exact(threshold) or frac(threshold) >= frac("1e-12"):
        return  # preserve explicit coarse tolerances and let normal validation handle bad input
    run.setdefault("solver", {}).setdefault("dualityGapThreshold", "1e-15")
    o.update(dual_mu=True, dual_mu_adaptive=True, dual_mu_stable_centering=True,
             dual_mu_start_upper="1e-6", dual_mu_low_handoff=True, dual_mu_warm_low=True,
             dual_mu_seed_max_shift="10", dual_mu_handoff_factor="1", dual_mu_relative_entry=True,
             gap_threshold_tighten=False)


def execution_errors(run):
    """Checks shared by polynomial and sampled Skydive runs."""
    errors = []
    bt = run.get("skydive", {}).get("block_timings")
    if bt is not None and not (isinstance(bt, str) and Path(bt).is_absolute() and Path(bt).is_file()):
        errors.append(f"run.toml [skydive] block_timings = {bt!r}: give the absolute path of an existing file (an "
                      "earlier run's checkpoint/block_timings); a new run then makes no timing run")
    # the solver's nodes (layout.choose_nodes): a list of nodes or "auto", and auto's limits; allow_multinode:
    # several nodes where the site's default is one (layout.permitted)
    res = run.get("resources", {})
    errors += _unknown_keys("run.toml [resources]", res,
                            ["nodes", "max_nodes", "min_cores", "mem_gb", "prefer", "allow_multinode"])
    if not isinstance(res.get("allow_multinode", False), bool):
        errors.append(f"run.toml [resources] allow_multinode = {res['allow_multinode']!r}: true or false")
    errors += check_efm(run)
    return errors


def load(run_toml, *, fresh=False) -> Problem:
    """Read a literal card for recovery and replay. Request fresh=True for new live searches."""
    run_toml = Path(run_toml).resolve()
    base = run_toml.parent
    with open(run_toml, "rb") as f:
        run = tomllib.load(f)
    inputs = run["inputs"]
    exact = dict(parse_float=_reject_float, parse_constant=_reject_float) if "feasibility" in run else {}
    model = json.loads((base / inputs["model"]).read_text(encoding="utf-8"), **exact)
    with open(base / inputs["spectrum"], "rb") as f:
        spectrum = tomllib.load(f)
    with open(base / inputs["objective"], "rb") as f:
        objective = tomllib.load(f)
    return _build_problem(run_toml, run, model, spectrum, objective, fresh=fresh)


def _build_problem(run_toml, run, model, spectrum, objective, *, fresh=False) -> Problem:
    """Validate already parsed inputs, including the effective objective overrides."""
    if model.get("format") == "sdpx-o2/1":
        from . import sdpx_skydive
        return sdpx_skydive.load(run_toml, run, model, spectrum, objective)
    if model.get("format") == "bootlab-builtin/1":
        from . import builtin   # here: builtin imports this module
        if "feasibility" in run:
            raise SystemExit("[feasibility] requires a bt-model/2 model; built-in models use [scan]")
        if "fixed" in run.get("coords", {}):
            raise SystemExit("coords.fixed is supported only for bt-model/2 inputs")
        return builtin.load(run_toml, run, model, spectrum, objective)

    errors, warnings = [], []
    if "feasibility" in run:
        for key in ("solver", "skydive", "dynamical"):
            if not isinstance(run.get(key, {}), dict):
                raise SystemExit(f"run.toml [{key}] must be a table")
    if "scan" in run:
        errors.append("run.toml [scan] is for built-in models (bootlab-builtin/1, interfaces section 19); "
                      "a bt-model/2 model runs a Skydive")
    if model.get("format") != "bt-model/2":
        errors.append(f"model: format is {model.get('format')!r}, not bt-model/2")
    if spectrum.get("format") != "bootlab-spectrum/1":
        errors.append("spectrum: format must be bootlab-spectrum/1")
    if objective.get("format") != "bootlab-objective/1":
        errors.append("objective: format must be bootlab-objective/1")
    kind = objective.get("kind")
    if kind not in model.get("objectives", {}):
        errors.append(f"objective: kind {kind!r} is not among the model's objectives {sorted(model.get('objectives', {}))}")
    elif "sigma" in objective:
        if not isinstance(objective["sigma"], dict) or not isinstance(model["objectives"][kind].get("sigma"), dict):
            errors.append(f"objective: the model's {kind} objective has no Sigma to override")
        else:
            for k, v in objective["sigma"].items():
                if isinstance(v, bool) or not isinstance(v, (str, int)):
                    errors.append(f"objective: write sigma.{k} as a string such as \"3/10\", not {v!r}; "
                                  "a TOML float is not the exact decimal written")
                model["objectives"][kind]["sigma"][k] = str(v)

    n = run["numerics"]
    lam = n["lambda"]
    if "feasibility" in run:
        if type(lam) is not int:
            raise SystemExit("numerics.lambda must be an integer")
        if "block_precision" in n and (type(n["block_precision"]) is not int or n["block_precision"] < 1):
            raise SystemExit("numerics.block_precision must be a positive integer")
        if "spins" in n:
            spins = n["spins"]
            if (not isinstance(spins, list) or not spins or any(type(s) is not int or s < 0 for s in spins)
                    or len(set(spins)) != len(spins)):
                raise SystemExit("numerics.spins must be a nonempty list of unique nonnegative integers")
    if lam % 2 == 0 or lam < 3:
        errors.append(f"numerics.lambda {lam} must be odd and at least 3")
    if "spins" in n:
        spins = list(n["spins"])
    elif n.get("block_preset", "simpleboot") == "simpleboot" and lam in HYC:
        spins = HYC[lam][1]
    else:
        spins = []
        errors.append("numerics: give spins, or use block_preset simpleboot at a Lambda it has")

    channels = {c["name"]: c["spins"] for c in model["channels"]}
    model_coords = model_coordinates(model)
    if len(set(model_coords)) != len(model_coords):
        raise SystemExit("model coordinate names must be unique, including fixed coordinates")
    errs, warns, gap_spins, names = check_spectrum(spectrum, channels, spins)
    errors += errs
    warnings += warns
    extra = [name for name in names if name not in model_coords]

    fixed = run["coords"].get("fixed", {})
    if not isinstance(fixed, dict):
        raise SystemExit("run.toml [coords.fixed] must be a table of model coordinates and exact values")
    errors += _unknown_keys("run.toml [coords.fixed]", fixed, model_coords)
    fixed_coords = {}
    for name, value in fixed.items():
        try:
            if isinstance(value, float) or not _exact(value):
                raise ValueError
            fixed_coords[name] = decimal_text(frac(value))
        except (ValueError, ZeroDivisionError):
            errors.append(f"run.toml coords.fixed.{name}: use an exact finite decimal, not {value!r}")
    coords = [name for name in model_coords if name not in fixed] + extra
    if not coords:
        errors.append("Skydive requires at least one free coordinate")
    given = run["coords"]["names"]
    if given != coords:
        errors.append(f"run.toml coords.names is {given}; this model and spectrum give {coords}")
    if fresh and not errors and "skydive" in run and is_navigator(model, kind):
        _default_search(run)
        opts = run["skydive"]
        if (opts.get("dual_mu") and staged_dual(opts) and opts.get("dual_mu_stable_centering")
                and not opts.get("dual_mu_beta_mode") and "dual_mu_solver" not in opts):
            opts.setdefault("dual_mu_profile", "optimized")
    errors += check_run_numbers(run, coords, infinitesimal_min=WIDE_INFINITESIMAL_MIN)
    errors += check_feasibility(run, coords, kind, model)
    errors += execution_errors(run)
    problem = Problem(run_toml, run, model, spectrum, objective, model_coords, coords, spins, gap_spins, warnings, fixed_coords)
    if not errors:
        errors += skydive_mode_errors(problem)
    if errors:
        raise SystemExit("the inputs have errors:\n  " + "\n  ".join(errors))
    for i, x in enumerate(run.get("feasibility", {}).get("points", [])):
        try:
            resolve_spectrum(problem, dict(zip(coords, x)))
        except (ValueError, ZeroDivisionError, SystemExit) as exc:
            raise SystemExit(f"run.toml [feasibility] points[{i}] invalid spectrum: {exc}") from exc
    return problem


def _values(problem: Problem, point: dict):
    """The spectrum's values at a point, exact: default_above_unitarity, each gap's, each isolated delta."""
    env = {k: frac(v) for k, v in problem.full_point(point).items()}
    s = problem.spectrum
    twist = Expr(s.get("default_above_unitarity", "0")).value(env)
    gaps = [Expr(g["delta"] if "delta" in g else g["above_unitarity"]).value(env) for g in s.get("gap", [])]
    isolated = [Expr(o["delta"]).value(env) for o in s.get("isolated", [])]
    return twist, gaps, isolated


def resolve_spectrum(problem: Problem, point: dict) -> dict:
    """bt's spectrum section at a point (coordinate name -> decimal string), with every value exact. Like bt,
    the same isolated operator twice is an error."""
    s = problem.spectrum
    twist, gaps, isolated = _values(problem, point)
    seen = set()
    for o, d in zip(s.get("isolated", []), isolated):
        if (o["channel"], o["spin"], d) in seen:
            raise SystemExit(f"spectrum isolated has {o['channel']} spin {o['spin']} at {decimal_text(d)} twice "
                             f"at the point {point}")
        seen.add((o["channel"], o["spin"], d))
    out = {"twistGap": Num(decimal_text(twist)), "gaps": [], "isolated": []}
    for g, x in zip(s.get("gap", []), gaps):
        key = "gap" if "delta" in g else "aboveUnitarity"
        out["gaps"].append({"channel": g["channel"], "spins": g["spins"], key: Num(decimal_text(x))})
    for o, d in zip(s.get("isolated", []), isolated):
        out["isolated"].append({"channel": o["channel"], "spin": o["spin"], "delta": Num(decimal_text(d))})
    return out


def spectrum_warnings(problem: Problem, point: dict) -> list:
    """bt's warnings that depend on the values (bt computes with the values as written): a negative
    default_above_unitarity or above_unitarity, a gap below the unitarity bound, an isolated operator below
    the bound or above where the continuum of its channel and spin starts."""
    s = problem.spectrum
    twist, gaps, isolated = _values(problem, point)
    out = ["spectrum default_above_unitarity is negative, below the unitarity bound"] if twist < 0 else []
    start = {}
    for i, (g, x, ls) in enumerate(zip(s.get("gap", []), gaps, problem.gap_spins)):
        for l in ls:
            start[(g["channel"], l)] = x if "delta" in g else unitarity(l) + x
        if "delta" not in g and x < 0:
            out.append(f"spectrum gap[{i}]: above_unitarity is negative, below the unitarity bound")
        if "delta" in g:
            out += [f"spectrum gap[{i}]: delta {decimal_text(x)} of {g['channel']} spin {l} is below the unitarity "
                    f"bound {decimal_text(unitarity(l))}" for l in ls if x < unitarity(l)]
    for i, (o, d) in enumerate(zip(s.get("isolated", []), isolated)):
        ch, l = o["channel"], o["spin"]
        u = unitarity(l)
        continuum = start.get((ch, l), u + twist)
        if d < u:
            out.append(f"spectrum isolated[{i}]: delta {decimal_text(d)} is below the unitarity bound {decimal_text(u)}")
        if d > continuum:
            out.append(f"spectrum isolated[{i}]: delta {decimal_text(d)} is above where the continuum of {ch} spin {l} "
                       f"starts, {decimal_text(continuum)}")
    return out
