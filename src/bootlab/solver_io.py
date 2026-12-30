"""SDPB command arguments, status codes and text files, independent of the launcher."""
import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from .errors import SolverFormatError, StepFailed
from .numbers import frac
from .solver_defaults import DYNAMICAL_DEFAULTS, SOLVER_COMMON, solver_defaults

STEPPED = {"met criteria to update sdp input files"}
PRIMAL_DUAL_OPTIMAL = "found primal-dual optimal solution"
PRIMAL_FEASIBLE = "found primal feasible solution"
DUAL_FEASIBLE = "found dual feasible solution"
FEASIBLE_JUMPS = {"primal feasible jump detected", "dual feasible jump detected"}
OPTIMAL = {PRIMAL_DUAL_OPTIMAL, PRIMAL_FEASIBLE, DUAL_FEASIBLE, *FEASIBLE_JUMPS}
UNFINISHED = {"maxIterations exceeded", "maxRuntime exceeded", "SIGTERM signal received"}
STALLED = {"maxComplementarity exceeded", "primal step too small", "dual step too small"}


_KV = re.compile(r'^\s*([A-Za-z][A-Za-z ]*?)\s*=\s*"?(.*?)"?\s*;?\s*$')


def read_kv(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if m := _KV.match(line):
            key, value = m.groups()
            if key in out and key in ("terminateReason", "primalObjective", "dualObjective",
                                       "dualityGap", "primalError", "dualError"):
                raise SolverFormatError(f"{path}: duplicate {key}")
            out[key] = value
    return out


def finite_values(values) -> bool:
    try:
        return all(isinstance(value, str) and Decimal(value).is_finite() for value in values)
    except InvalidOperation:
        return False


def solver_options(args_file: Path, bits: int = None) -> dict:
    """The bound's sdpb options (the generator's sdpb.args.json, sdpb's command line) by flag name: a value, or
    True for a switch. A Skydive passes them to dynamical_sdp, as upstream's runSkydive passes the bound's
    solverParams (SDPB.getParamArgs). When given, bits is the precision requested from the generator."""
    opts = solver_options_from(json.loads(args_file.read_text()))
    if bits is not None and int(opts["precision"]) != bits:
        raise StepFailed(f"generator: the bound's solver precision {opts['precision']} is not "
                         f"{bits}, requested for the PMP")
    return opts


def solver_options_from(argv: list) -> dict:
    out, i = {}, 0
    while i < len(argv):
        has_value = i + 1 < len(argv) and not argv[i + 1].startswith("--")
        out[argv[i][2:]] = argv[i + 1] if has_value else True
        i += 2 if has_value else 1
    return out


def solver_settings(problem, run_dir: Path, step=None) -> dict:
    """Restore the solver parameters of an archived endpoint, including generator defaults."""
    if problem.builtin:
        if step is None:
            args = run_dir / "endpoint" / "pmp" / "sdpb.args.json"
            if not args.is_file():
                step = json.loads((run_dir / "result.json").read_text())["steps"]
        if step is not None:
            if type(step) is not int or step < 1:
                raise ValueError("invalid step for generator parameters")
            args = run_dir / "steps" / str(step) / "sdpb.args.json"
        base = solver_options(args)
    else:
        base = solver_defaults((problem.numerics["lambda"] + 1) // 2)
    return {**base, **problem.run.get("solver", {})}


def check_residuals(raw: dict, reason: str, solver: dict, *, required=False):
    """Only a proven side is required to meet its effective feasibility threshold."""
    for side, one_sided in (("primal", PRIMAL_FEASIBLE), ("dual", DUAL_FEASIBLE)):
        if reason not in (PRIMAL_DUAL_OPTIMAL, one_sided):
            continue
        name = side + "Error"
        key = name + "Threshold"
        value = raw.get(name)
        if value is None and not required:
            continue
        limit = solver.get(key, SOLVER_COMMON[key])
        try:
            ok = 0 <= frac(value) <= (threshold := frac(limit)) and threshold > 0
        except (ValueError, TypeError, ZeroDivisionError):
            ok = False
        if not ok:
            raise SolverFormatError(f"missing or invalid {name}={value!r} for {key}={limit!r}")


def _rounding_radius(raw):
    """Half a unit at the last printed place, assuming at least five significant digits for short literals."""
    number = Decimal(str(raw))
    if not number:
        return Fraction(0)
    return Fraction(10) ** min(number.as_tuple().exponent, number.adjusted() - 4) / 2


def objective_gap_consistent(primal, dual, gap, *, max_gap_raw=None, strict_upper=False) -> bool:
    """Compare SDPB's reported gap with |P-D|/max(1,|P|+|D|), allowing for printed precision."""
    try:
        p, d, g = map(frac, (primal, dual, gap))
        if p < d or not 0 <= g <= 1 or (g == 0 and p != d):
            return False
        radius = _rounding_radius(primal) + _rounding_radius(dual)
        radius_g = _rounding_radius(gap)
        delta, scale = p - d, abs(p) + abs(d)
        lower = max(0, delta - radius) / max(Fraction(1), scale + radius)
        upper = (delta + radius) / max(Fraction(1), scale - radius)
        if lower > g + radius_g or upper < g - radius_g:
            return False
        if max_gap_raw is None:
            return True
        required, limit = max(g, lower), frac(max_gap_raw)
        return limit > 0 and (required < limit if strict_upper else required <= limit)
    except (InvalidOperation, TypeError, ValueError, ZeroDivisionError):
        return False


def read_matrix(path: Path):
    """Elemental's ASCII matrix: "rows cols", then the entries. Returns (rows, cols, entries as strings)."""
    tokens = path.read_text().split()
    try:
        rows, cols = map(int, tokens[:2])
    except ValueError as err:
        raise SolverFormatError(f"{path}: invalid matrix header") from err
    values = tokens[2:]
    if rows < 0 or cols < 0 or len(values) != rows * cols or not finite_values(values):
        raise SolverFormatError(f"{path}: expected {rows} x {cols} finite entries, got {len(values)} entries")
    return rows, cols, values


def classify(reason: str) -> tuple:
    """(verdict, category) of a solver's terminateReason (docs/en/interfaces.md section 8)."""
    if reason in STEPPED:
        return "stepped", None
    if reason in OPTIMAL:
        return "optimal", None
    if reason in UNFINISHED:
        return "aborted", "unfinished"
    if reason in STALLED:
        return "aborted", "stalled"
    raise SolverFormatError(f"unknown terminateReason {reason!r}; add it to execute.py")


@dataclass
class Dive:
    verdict: str                      # stepped | optimal | aborted
    reason: str
    primal: str = None
    dual: str = None
    gap: str = None
    navigator: str = None
    ext_step: list = field(default_factory=list)
    gradient: list = field(default_factory=list)
    hessian: list = field(default_factory=list)   # rows, each a list of strings
    iterations: int = None
    alpha_p: str = None
    alpha_d: str = None
    beta: str = None
    climbed: bool = None
    find_minimum: bool = None
    seconds: dict = field(default_factory=dict)
    call_iterations: int = None       # aborted: the iterations this call made (call_iterations), None unknown
    ext_step_plus: list[str] | None = None


def sdp_size(sdp: Path):
    """(N, blocks) of an SDP directory written by pmp2sdp 3.0: N from objectives.json's b, blocks from
    block_info_*.json (checked on a Lambda 11 SDP: b has 608 entries, its N)."""
    blocks = sum(1 for _ in sdp.glob("block_info_*.json"))
    obj = json.loads((sdp / "objectives.json").read_text())
    return len(obj["b"]), blocks


def flag(v) -> str:
    """A run.toml value as a command-line value. Floats never get here: load rejects them."""
    return str(v)


def sdpb_args(settings: dict) -> list:
    """Plain sdpb uses standalone switches. dynamical_sdp takes explicit boolean values."""
    return [arg for key, value in settings.items() if value is not False
            for arg in ([f"--{key}"] if value is True else [f"--{key}", flag(value)])]


CENTERING_CONFLICT = "set centeringRThreshold in only one section, [solver] or [dynamical]"


def centering_alias(solver, dynamical):
    return any(name != "centeringRThreshold" and "centeringRThreshold".startswith(name.partition("=")[0])
               for name in solver.keys() | dynamical.keys())


def resolve_centering(solver, dynamical):
    """Drop only the implicit dynamical default when the solver supplies the threshold."""
    if centering_alias(solver, dynamical):
        raise StepFailed("use the complete name centeringRThreshold without an embedded value")
    key = "centeringRThreshold"
    if key not in solver or key not in dynamical:
        return dynamical
    if dynamical[key] != DYNAMICAL_DEFAULTS[key]:
        raise StepFailed(CENTERING_CONFLICT)
    return {k: v for k, v in dynamical.items() if k != key}


def dynamical_argv(program, center, nsv, out_dir, ck_dir, solver, dynamical, state):
    """Preserve solver option order and prefer the latest measured Hessian to the initial guess."""
    argv = [program, "--sdpDir", center, "--newSdpDirs", nsv, "--outDir", out_dir,
            "--checkpointDir", ck_dir]
    def options(settings):
        for k, v in settings.items():
            argv.append(f"--{k}")
            if k == "findBoundaryDirection":
                argv.extend(map(flag, v if isinstance(v, (list, tuple)) else str(v).split()))
            else:
                argv.append(flag(v))

    options(solver)
    argv += ["--numExternalParams", len(state["box_min"])]
    options(resolve_centering(solver, dynamical))
    argv += ["--dualityGapUpperLimit", state["gap_upper_limit"], "--totalIterationCount", state["total_iterations"]]
    argv += ["--boundingBoxMax", *state["box_max"], "--boundingBoxMin", *state["box_min"]]
    if state.get("boundary_direction"):
        argv += ["--findBoundaryDirection", *state["boundary_direction"]]
    argv += ["--useExactHessian", "False"]
    if state.get("prev_step"):
        argv += ["--prevExternalStep", *state["prev_step"], "--prevGradientBFGS", *state["prev_gradient"]]
    hessian = state.get("prev_hessian") or state.get("hessian_guess")
    if hessian:
        argv += ["--prevHessianBFGS", *hessian]
    return argv


# a row of dynamical_sdp's iteration table: the call's iteration number, the seconds, mu, P-obj (signed), ...
_ITERATION_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+\S+\s+[+-]\S+\s", re.M)
_EXTERNAL_STEP = re.compile(r"^\s*(ext-step(?!-size\s*=)(?:[_-][\w-]+)?)\s*=(.*)$")


def call_iterations(stdout: Path):
    """The iterations a dynamical_sdp call made, from its own output (the iteration table's numbers start at 1
    in every call, a call resumed from a checkpoint too); None without a table."""
    try:
        rows = _ITERATION_ROW.finditer(stdout.read_text(errors="replace"))
    except OSError:
        return None
    return max((int(row[1]) for row in rows), default=None)


def step_stdout_fields(record: dict) -> dict:
    """The precision and final solve numbers printed in stdout as well as saved in the journal."""
    return {"Elemental precision": str(record.get("precision")), "totalIteration so far": str(record.get("iterations")),
            "primalObjective": record.get("primal"), "dualObjective": record.get("dual"), "dualityGap": record.get("gap")}


def read_ext_step_plus(stdout: Path, dimension: int, *, expected=None) -> list[str] | None:
    """The last undamped vector of a stepped call, only if the solver labeled it ext-step_plus.

    The BFGS solver may re-aim before hopping. A later ext-step_zero or ext-step replaces an earlier
    ext-step_plus. For an old stdout require one matching, completed solve. Keep the printed digits.
    """
    marker = None
    missing = dict(expected or {})
    ended = False
    try:
        with stdout.open(errors="replace") as stream:
            for line in stream:
                if expected is not None:
                    key, sep, value = line.partition("=")
                    key = key.strip()
                    if sep and key in expected and missing.pop(key, None) != value.strip():
                        return None
                    if line.strip() == "-----met criteria to update sdp input files-----":
                        if ended:
                            return None
                        ended = True
                match = _EXTERNAL_STEP.match(line)
                if match:
                    if ended or "Elemental precision" in missing:
                        return None
                    marker = match
    except OSError:
        return None
    if expected is not None and (not ended or missing):
        return None
    if marker is None or marker[1] != "ext-step_plus":
        return None
    values = marker[2].split()
    return values if len(values) == dimension and finite_values(values) else None


_STDERR_PRIMARY = re.compile(r"Error when computing|Cholesky|not numerically HPD|Segmentation fault")
_STDERR_ERROR = re.compile(r"Error when computing|Cholesky|not numerically HPD|MPI_ABORT|Segmentation fault|ERROR|error:")
_STDERR_FATAL = re.compile(r"MPI_ABORT|not numerically HPD|Cholesky|Segmentation fault")


def _stderr_text(stderr: Path | None) -> str:
    if stderr is None:
        return ""
    try:
        return stderr.read_text(errors="replace")
    except OSError:
        return ""


def _summarize_stderr(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    chosen = next((line for line in lines if _STDERR_PRIMARY.search(line)), None)
    if chosen is None:
        chosen = next((line for line in lines if _STDERR_ERROR.search(line)), lines[-1])
    return chosen[:240]


def read_dive(out_dir: Path, exit_code: int, stdout: Path = None, stderr: Path = None, *,
              saved_dive=None, from_receipt=False, solver=SOLVER_COMMON) -> Dive:
    """The solver's results; for an aborted call also the iterations it made (call_iterations of its stdout)."""
    try:
        d = _read_dive(out_dir, exit_code, stdout, stderr, saved_dive, from_receipt, solver)
    except (KeyError, TypeError, ValueError) as err:   # missing fields or malformed numbers in the solver files
        raise SolverFormatError(f"{out_dir}: invalid solver output: {err}") from err
    if d.verdict == "aborted" and stdout is not None:
        d.call_iterations = call_iterations(stdout)
    return d


def _step_files(out: Path, optimal: bool, fallback: dict) -> dict:
    """The solver writes a flattened Hessian or a square one. An empty Hessian keeps the previous BFGS."""
    values = {}
    for name, file in (("ext_step", "externalParamStep.txt"), ("gradient", "gradient.txt")):
        path = out / file
        if name in fallback and not path.exists():
            continue
        rows, cols, data = read_matrix(path)
        if not ((rows > 0 and cols == 1) or (optimal and rows == 0 and cols in (0, 1))):
            raise SolverFormatError(f"{path}: expected a column vector")
        values[name] = data
    k = len(values.get("ext_step", fallback.get("ext_step")))
    if not optimal and "gradient" in values and len(values["gradient"]) != k:
        raise SolverFormatError(f"{out}: gradient and step dimensions differ")
    path = out / "hessBFGS.txt"
    if "hessian" not in fallback or path.exists():
        rows, cols, data = read_matrix(path)
        if (rows, cols) not in ((0, 0), (0, 1), (k, k), (k * k, 1)):
            raise SolverFormatError(f"{path}: expected a {k} x {k} Hessian")
        values["hessian"] = [data[i * k:(i + 1) * k] for i in range(k)]
    path = out / "iterations.txt"
    if "iterations" not in fallback or path.exists():
        values["iterations"] = int(path.read_text().strip())
    return values


def _read_dive(out_dir, exit_code, stdout, stderr, saved, from_receipt, solver=SOLVER_COMMON) -> Dive:
    out_txt = out_dir / "out.txt"
    present = out_txt.exists()
    if present and exit_code == 0:
        o = read_kv(out_txt)
    else:
        err_text = _stderr_text(stderr)
        o = None
        if present and not _STDERR_FATAL.search(err_text):
            try:
                o = read_kv(out_txt)
            except (OSError, UnicodeDecodeError):
                pass
        if o is None or o.get("terminateReason") != "SIGTERM signal received":
            detail = _summarize_stderr(err_text)
            suffix = "" if present else ", no out.txt"
            return Dive("aborted", f"failed: dynamical_sdp exit {exit_code}{suffix}" + (f": {detail}" if detail else ""))
    reason = o["terminateReason"]
    verdict, category = classify(reason)
    # Short parser fixtures and v1 fragments can omit the whole residual section. The
    # backend contract always requires it before accepting any physical certificate.
    check_residuals(o, reason, solver, required=saved is None and any(
        k in o for k in ("Solver runtime", "primalError", "dualError")))
    sky_txt = out_dir / "skydiving_out.txt"
    s = read_kv(sky_txt) if (exit_code == 0 or sky_txt.exists()) else {}
    # Compare only fields actually printed. In particular a missing flag is not evidence of False.
    raw = {"verdict": verdict, "reason": f"{category}: {reason}" if category else reason}
    for name, source, key in (("primal", o, "primalObjective"), ("dual", o, "dualObjective"),
                              ("gap", o, "dualityGap"), ("navigator", s, "NavigatorValue"),
                              ("alpha_p", s, "primalStepSize"), ("alpha_d", s, "dualStepSize"), ("beta", s, "beta")):
        if key in source:
            raw[name] = source[key]
    if verdict == "optimal":   # The printed zero is a placeholder, not N (docs/en/interfaces.md section 8).
        raw["navigator"] = None
    for name, key in (("climbed", "climbedQ"), ("find_minimum", "findMinimumQ")):
        if key in s:
            raw[name] = {"0": False, "1": True}[s[key]]
    fallback = saved if saved and from_receipt else {"climbed": False, "find_minimum": None}
    if verdict != "aborted":
        raw.update(_step_files(out_dir, verdict == "optimal", fallback))
    if verdict == "stepped" and stdout is not None and raw.get("find_minimum", fallback.get("find_minimum")) is False:
        proposal = read_ext_step_plus(stdout, len(raw.get("ext_step", fallback.get("ext_step"))))
        if proposal is not None:
            raw["ext_step_plus"] = proposal
    if saved:
        for name, value in raw.items():
            if name in saved and value != saved[name]:
                raise SolverFormatError(f"{out_dir}: {name} disagrees with solve.json")
    return Dive(**{**fallback, **raw})


def check_dive(dive: Dive, dimension: int):
    """Check a completed call against the requested coordinates, including receipt-only arrays."""
    if dive.verdict == "aborted":
        return
    optimal = dive.verdict == "optimal"
    if dive.verdict not in ("stepped", "optimal"):
        raise SolverFormatError(f"unknown solver verdict {dive.verdict}")
    if type(dive.iterations) is not int or dive.iterations < 0:
        raise SolverFormatError("expected a nonnegative iteration count")
    if not optimal and not finite_values((dive.primal, dive.dual, dive.gap, dive.navigator)):
        raise SolverFormatError("expected finite objectives, gap and navigator for a stepped call")
    for name in ("ext_step", "gradient", "ext_step_plus"):
        v = getattr(dive, name)
        if (v is None and name == "ext_step_plus") or (optimal and v == []):
            continue
        if not isinstance(v, list) or len(v) != dimension or not finite_values(v):
            raise SolverFormatError(f"{name}: expected {dimension} finite coordinates")
    h = dive.hessian
    if optimal and h == []:
        return
    if isinstance(h, list) and len(h) == dimension:
        if all(row == [] for row in h) or all(isinstance(row, list) and len(row) == dimension
                                             and finite_values(row) for row in h):
            return
    raise SolverFormatError(f"hessian: expected {dimension} x {dimension} finite entries or an empty Hessian")
