"""Built-in models: bounds whose physics is Haskell code in a generator, named by a model card (docs/en/interfaces.md, section 19).

The first such generator is the current bootstrap's: DSD's stress-tensors-3d with bootlab's `pmp` entry
(gen/current). A card names the generator and its bound, the bound's channels and objectives;
the spectrum is a bootlab-spectrum/1 file as for bt-model/2 models, the objective a bootlab-objective/1 file
with the card's objective kinds. Spectrum and objective values may refer to point parameters, worked out
exactly at each point. Everything is checked here, once.
"""
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from . import execute, inputs, pmp, skydive
from .numbers import Expr, Num, decimal_text, dumps, frac
from .solver_modes import DualMu, option_errors

CARD = "bootlab-builtin/1"
NUMERICS = ["lambda", "order", "num_poles", "max_spin", "block_precision"]
OBJECTIVE_KEYS = ["format", "kind", "lambda", "direction"]
DIRECTIONS = ["upper", "lower"]


def check_objective(objective, card) -> tuple:
    """The objective's errors and the parameter names its values use. Kinds: feasibility (lambda optional),
    ope_bound (lambda and direction); lambda has the card's length."""
    errors = inputs._unknown_keys("objective", objective, OBJECTIVE_KEYS)
    names = []
    kind = objective.get("kind")
    if objective.get("format") != "bootlab-objective/1":
        errors.append("objective: format must be bootlab-objective/1")
    if kind not in card["objectives"]:
        errors.append(f"objective: kind {kind!r} is not among this model's objectives {card['objectives']}")
        return errors, names
    lam = objective.get("lambda")
    if kind == "ope_bound" and lam is None:
        errors.append("objective: ope_bound needs lambda, the direction of the external OPE coefficients")
    if lam is not None:
        if not isinstance(lam, list) or len(lam) != card["lambda"]:
            errors.append(f"objective: lambda needs {card['lambda']} entries, not {lam!r}")
        else:
            for i, v in enumerate(lam):
                e = inputs._value("objective", f"lambda[{i}]", v, errors)
                if e is not None:
                    names.extend(n for n in e.names if n not in names)
    d = objective.get("direction")
    if kind == "ope_bound" and d not in DIRECTIONS:
        errors.append(f"objective: ope_bound needs direction {' or '.join(DIRECTIONS)}, not {d!r}")
    if kind == "feasibility" and d is not None:
        errors.append("objective: feasibility has no direction")
    return errors, names


def check_points(run, coords) -> list:
    """[scan] points: a list of points, each one value per coordinate, as exact strings or integers."""
    pts = run.get("scan", {}).get("points")
    if not isinstance(pts, list) or not pts:
        return ["run.toml [scan] points needs a list of points, each a list with one value per coordinate"]
    errors = []
    for i, p in enumerate(pts):
        if not isinstance(p, list) or len(p) != len(coords):
            errors.append(f"run.toml [scan] points[{i}] needs {len(coords)} values, one for each of {coords}, not {p!r}")
        elif not all(inputs._exact(v) and not isinstance(v, float) for v in p):
            errors.append(f"run.toml [scan] points[{i}]: {p!r} is not all exact numbers; write each as a string "
                          "with the digits you mean (a TOML float has already lost them)")
    return errors


def check_skydive(run, objective) -> list:
    """[skydive] of a built-in model: the solver minimizes the SDP's objective over the coordinates, so the
    objective must have one (ope_bound; a feasibility SDP has none). That N is the bound itself, not a navigator
    whose sign says allowed or excluded: no find_boundary_direction, no stop_on_negative. The bound gives
    the solver's default options (the generator's sdpb.args.json)."""
    o = run["skydive"]
    errors = []
    if objective.get("kind") != "ope_bound":
        errors.append(f"objective: a built-in model's Skydive minimizes the SDP's objective; kind {objective.get('kind')!r} "
                      "has none (use ope_bound)")
    if o.get("find_boundary_direction") or any("findBoundaryDirection" in run.get(k, {}) for k in ("solver", "dynamical")):
        errors.append("run.toml [skydive] find_boundary_direction: with an ope_bound objective N is the bound, it has "
                      "no boundary at N = 0")
    if o.get("stop_on_negative"):
        errors.append("run.toml [skydive] stop_on_negative: with an ope_bound objective the sign of N is the bound's")
    t = run.get("solver", {}).get("dualityGapThreshold")
    limit = inputs.skydive_gap_limit(o)
    if t is not None and inputs._exact(t) and inputs._exact(limit) and 0 < frac(limit) <= frac(t):
        errors.append(f"run.toml [skydive] gap_upper_limit {limit} is not above [solver] "
                      f"dualityGapThreshold {t}: dynamical_sdp would stop as primal-dual optimal before taking a step")
    return errors


def solver_options(args_file: Path, bits: int = None) -> dict:
    """The bound's sdpb options (the generator's sdpb.args.json, sdpb's command line) by flag name: a value, or
    True for a switch. A Skydive passes them to dynamical_sdp, as upstream's runSkydive passes the bound's
    solverParams (SDPB.getParamArgs). When given, bits is the precision requested from the generator."""
    opts = solver_options_from(json.loads(args_file.read_text()))
    if bits is not None and int(opts["precision"]) != bits:
        raise execute.StepFailed(f"generator: the bound's solver precision {opts['precision']} is not "
                                 f"{bits}, requested for the PMP")
    return opts


def solver_options_from(argv: list) -> dict:
    out, i = {}, 0
    while i < len(argv):
        has_value = i + 1 < len(argv) and not argv[i + 1].startswith("--")
        out[argv[i][2:]] = argv[i + 1] if has_value else True
        i += 2 if has_value else 1
    return out


def load(run_toml: Path, run: dict, card: dict, spectrum: dict, objective: dict) -> inputs.Problem:
    errors = []
    if spectrum.get("format") != "bootlab-spectrum/1":
        errors.append("spectrum: format must be bootlab-spectrum/1")
    n = run["numerics"]
    missing = [k for k in NUMERICS if k not in n]
    extra = [k for k in n if k not in NUMERICS]
    if missing or extra:
        errors.append(f"numerics: a built-in model takes exactly {', '.join(NUMERICS)}"
                      + (f"; missing {', '.join(missing)}" if missing else "")
                      + (f"; unknown {', '.join(extra)}" if extra else ""))
        raise SystemExit("the inputs have errors:\n  " + "\n  ".join(errors))
    if n["lambda"] % 2 == 0 or n["lambda"] < 3:
        errors.append(f"numerics.lambda {n['lambda']} must be odd and at least 3")
    spins = list(range(0, n["max_spin"] + 1))
    channels = {c["name"]: c["spins"] for c in card["channels"]}
    errs, warnings, gap_spins, names = inputs.check_spectrum(spectrum, channels, spins)
    errors += errs
    errs, obj_names = check_objective(objective, card)
    errors += errs
    model_coords = list(card["coordinates"])
    coords = model_coords + [m for m in dict.fromkeys(names + obj_names) if m not in model_coords]
    given = run["coords"]["names"]
    if given != coords:
        errors.append(f"run.toml coords.names is {given}; this model, spectrum and objective give {coords}")
    errors += inputs.check_run_numbers(run, coords, builtin=True)
    errors += inputs.check_efm(run)
    if ("scan" in run) == ("skydive" in run):
        errors.append("run.toml: a built-in model has either [scan] (one solve per point) or [skydive], one of them")
    elif "scan" in run:
        errors += check_points(run, coords)
    else:
        errors += check_skydive(run, objective)
    if errors:
        raise SystemExit("the inputs have errors:\n  " + "\n  ".join(errors))
    return inputs.Problem(run_toml, run, card, spectrum, objective, model_coords, coords, spins, gap_spins, warnings)


def spectrum_at(problem, point: dict) -> dict:
    """bootlab's spectrum at a point, each gap with its resolved spins (the generator does not resolve them)."""
    s = inputs.resolve_spectrum(problem, point)
    for g, ls in zip(s["gaps"], problem.gap_spins):
        g["spins"] = ls
    return s


def objective_at(problem, point: dict) -> dict:
    env = {k: frac(v) for k, v in point.items()}
    o = problem.objective
    out = {"kind": o["kind"]}
    if "lambda" in o:
        out["lambda"] = [Num(decimal_text(Expr(v).value(env))) for v in o["lambda"]]
    if "direction" in o:
        out["direction"] = o["direction"]
    return out


def pmp_precision(problem, bits: int = None) -> int:
    """The bound and its block tables use block_precision, capped at the call's bits below full precision."""
    block_bits = problem.numerics["block_precision"]
    return min(bits, block_bits) if bits is not None and bits < problem.solver_precision() else block_bits


def write_request(problem, points: dict, out: Path, blocks: Path, cores: int, bits: int = None) -> Path:
    """points: name -> {coordinate: decimal string}, in problem.coords. bits: the solve this PMP is for."""
    n = problem.numerics
    req = {
        "bound": problem.model["bound"],
        "numerics": {"nmax": (n["lambda"] + 1) // 2, "order": n["order"], "numPoles": n["num_poles"],
                     "maxSpin": n["max_spin"], "precision": pmp_precision(problem, bits)},
        "points": [{"name": name,
                    "coords": [Num(p[c]) for c in problem.model_coords],
                    "spectrum": spectrum_at(problem, p),
                    "objective": objective_at(problem, p)}
                   for name, p in points.items()],
        "out": str(out),
        "blocks": str(blocks),
        "cores": cores,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "request.json"
    path.write_text(dumps(req) + "\n")
    return path


def generator_env(gen: dict, mem_mb: int, local_dir: Path) -> dict:
    """The generator's environment: the site's (its site scripts, libraries), the memory its scheduler may plan
    with (this step's --mem), and no node-local paths, so the scheduler keeps the block tables for the next
    points and the parts for pmp2sdp instead of deleting them (Hyperion's site configuration).
    Hyperion's data directory (HYP_DATA_DIR) is the site's, else one under local_dir: the pmp path writes nothing
    there (the bound's files go to the request's out), but it must be a writable place, which /opt in the image
    is not."""
    own = {k: str(v).replace("{root}", str(execute.REPO)) for k, v in gen.get("env", {}).items()}   # {root}: install root
    return {**os.environ, "HYP_DATA_DIR": str(local_dir / "hyp-data"), **own, "CUR_MEM_MB": str(mem_mb),
            "CUR_LOCAL_PATHS": "", "CUR_LOCAL_DIR": str(local_dir)}


def generate(site, gen: dict, node, request: Path, local_dir: Path, log: Path, stall_s: float = None) -> float:
    """Run the generator on the whole node: in the site's image when the site says container = true (a generator
    carried by the image, whose program sets its own libraries), else on the host. stall_s: as pmp.generate's.
    Returns its wall time."""
    t = time.time()
    mem = node.mem_mb - site.driver_reserve_mb
    cmd = execute.srun_argv(site, [gen["program"], "pmp", request], 1, node.cores, mem, mpi=False,
                            container=gen.get("container", False), hosts=node.solo())
    proc = execute.start(cmd, log, env=generator_env(gen, mem, local_dir))
    return pmp.wait_generator(proc, request, log, stall_s, t)


_SCRIPT_DIR_EXPR = re.compile(
    r"^(?:"
    r"\$\(\s*cd\s+(?:-[LP]\s+)?(?:--\s+)?['\"]?\$\(\s*dirname\s+(?:--\s+)?['\"]?(?:\$0|\$\{0\}|\$\{?BASH_SOURCE(?:\[0\])?\}?)['\"]?\s*\)['\"]?\s*(?:&&|;)\s*pwd(?:\s+-[LP])?\s*\)"
    r"|\$\(\s*dirname\s+(?:--\s+)?['\"]?(?:\$0|\$\{0\}|\$\{?BASH_SOURCE(?:\[0\])?\}?)['\"]?\s*\)"
    r"|`\s*cd\s+[^`]*dirname[^`]*pwd\s*`"
    r"|`\s*dirname\s+[^`]*`"
    r")$"
)
_CD_PWD_EXPR = re.compile(r"^\$\(\s*cd\s+(?:-[LP]\s+)?(?:--\s+)?(.+?)\s*(?:&&|;)\s*pwd(?:\s+-[LP])?\s*\)$")
_VAR_REF = re.compile(r"\$(?:([A-Za-z_][A-Za-z0-9_]*)|\{([A-Za-z_][A-Za-z0-9_]*)\})")
_SCRIPT_ASSIGN = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.+)$")
_SHELL_TOKEN = re.compile(r'"([^"]*)"|\'([^\']*)\'|([^\s"\']+)')
_EXEC_LINE = re.compile(r"^exec\s+(.+)$")


def file_sha256(path) -> str:
    """Return the hex SHA-256 digest of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _strip_outer_quotes(text: str) -> tuple[str, str | None]:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1], text[0]
    return text, None


def _strip_inline_comment(text: str) -> str:
    quote = None
    for i, ch in enumerate(text):
        if quote is None and ch in ("'", '"'):
            quote = ch
        elif quote == ch:
            quote = None
        elif quote is None and ch == "#" and (i == 0 or text[i - 1].isspace()):
            return text[:i].rstrip()
    return text.rstrip()


def _expand_script_vars(text: str, env: dict) -> str | None:
    missing = False

    def replace(match):
        nonlocal missing
        name = match.group(1) or match.group(2)
        if name not in env:
            missing = True
            return match.group(0)
        return env[name]

    out = _VAR_REF.sub(replace, text)
    if missing or "$" in out or "`" in out:
        return None
    return out


def _eval_script_rhs(rhs: str, script_dir: str, env: dict) -> str | None:
    rhs = _strip_inline_comment(rhs.strip())
    if not rhs:
        return None
    inner, quote = _strip_outer_quotes(rhs)
    if quote == "'":
        return None if "'" in inner else inner
    candidate = inner if quote == '"' else rhs
    if _SCRIPT_DIR_EXPR.match(candidate):
        return script_dir
    if m := _CD_PWD_EXPR.match(candidate):
        target_raw, target_quote = _strip_outer_quotes(m.group(1).strip())
        expanded = target_raw if target_quote == "'" else _expand_script_vars(target_raw, env)
        if not expanded:
            return None
        return os.path.normpath(expanded)
    if quote is None and any(ch in rhs for ch in (" ", "\t", ";", "|", "&", "`", "$(")):
        return None
    if "$(" in candidate or "`" in candidate:
        return None
    return _expand_script_vars(candidate, env)


def _split_exec_tokens(rest: str) -> list[tuple[str, bool]]:
    tokens = []
    pos = 0
    while pos < len(rest):
        while pos < len(rest) and rest[pos].isspace():
            pos += 1
        if pos >= len(rest) or rest[pos] == "#":
            break
        parts = []
        single_only = False
        while pos < len(rest) and not rest[pos].isspace():
            m = _SHELL_TOKEN.match(rest, pos)
            if not m:
                return []
            if m.group(1) is not None:
                parts.append(m.group(1))
            elif m.group(2) is not None:
                parts.append(m.group(2))
                single_only = True
            else:
                parts.append(m.group(3))
            pos = m.end()
        tokens.append(("".join(parts), single_only))
    return tokens


def _resolve_script_binary(program: Path, raw: bytes) -> str | None:
    """Inspect a #! wrapper script for a literal or trivially variable-resolved `exec <path>` without running it."""
    text = raw.decode("utf-8", errors="replace")
    script_dir = str(program.absolute().parent)
    env: dict[str, str] = {}
    depth = 0
    exec_targets: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        opens = len(re.findall(r"(?:^|[;\s])(if|case|for|while|until)(?=\s|$)", line))
        closes = len(re.findall(r"(?:^|[;\s])(fi|esac|done)(?=\s|$)", line))
        if depth == 0 and opens == 0:
            if m := _EXEC_LINE.match(line):
                tokens = _split_exec_tokens(m.group(1))
                if not tokens or tokens[0][0].startswith("-"):
                    return None
                target_raw, single_only = tokens[0]
                target = target_raw if single_only else _expand_script_vars(target_raw, env)
                if not target:
                    return None
                exec_targets.append(target)
            elif m := _SCRIPT_ASSIGN.match(line):
                val = _eval_script_rhs(m.group(2), script_dir, env)
                if val is not None:
                    env[m.group(1)] = val
        depth = max(0, depth + opens - closes)

    if len(exec_targets) != 1:
        return None
    target_path = Path(exec_targets[0])
    if not target_path.is_absolute():
        return None
    norm = Path(os.path.normpath(str(target_path)))
    if norm.is_file():
        return str(norm)
    resolved = target_path.resolve()
    if resolved.is_file():
        return str(resolved)
    return None


def generator_versions(gen: dict) -> dict:
    """Version metadata for a generator entry: image marker if containerized, else host script/binary sha256."""
    program = gen["program"]
    v = {"generator": program}
    if gen.get("container"):
        v["generator_in"] = "image"
        return v
    v["generator_sha256"] = file_sha256(program)
    binary = gen.get("binary")
    if binary:
        bp = Path(binary)
        if not bp.is_file() and not bp.is_absolute():
            rel = Path(program).parent / bp
            if rel.is_file():
                bp = rel
        v["generator_binary"] = str(binary)
        if bp.is_file():
            v["generator_binary_sha256"] = file_sha256(bp)
    else:
        with open(program, "rb") as f:
            head = f.read(2)
            raw = head + f.read() if head == b"#!" else b""
        if head == b"#!":
            v["generator_is_script"] = True
            resolved = _resolve_script_binary(Path(program), raw)
            if resolved:
                v["generator_binary"] = resolved
                v["generator_binary_sha256"] = file_sha256(resolved)
    return v


class Skydive(skydive.Run):
    """A built-in model's Skydive: bootlab's loop (skydive.Run, unchanged) with the card's generator for the PMPs,
    the pmp2sdp and dynamical_sdp it names (dynamical_sdp: the site's unless it names one), the bound's own solver
    options under run.toml [solver] (the centre's sdpb.args.json: upstream's Skydive passes the bound's
    solverParams to dynamical_sdp, Skydive/Bound.hs runSkydiveBound), and an ope_bound's ending at optimal: the
    bound's optimum over the coordinates (check_skydive).

    One directory per generator precision under pmp_dir keeps the parts between steps. Upstream's Skydive also
    keeps its json directory from step to step (runSkydiveBound deletes only the SDPs). The scheduler skips parts that exist,
    so a step builds only the parts that depend on x (for a 1-parameter bound: 2 of 64, 1.4 s instead of 20.5 s, the parts byte for
    byte the same). Each step takes its points' pmp.nsv from there. pmp_dir is in the scratch: a resume
    on another node or in another job starts without it and the generator builds everything once more."""

    def __init__(self, problem, site, node, run_dir: Path, scratch: Path = None, **backend_options):
        super().__init__(problem, site, node, run_dir, scratch, **backend_options)
        self.pmp_dir = self.scratch / "pmp"
        self.gen = site.generators[problem.model["generator"]]
        self.pmp2sdp = self.gen["pmp2sdp"]
        if not self.opts.get("dual_mu"):
            self.dynamical_sdp = self.gen.get("dynamical_sdp", site.dynamical_sdp)
        self.bound_solver = None    # the bound's options: the same at every point (make_pmps checks)
        self.ahead = None           # (step, x, bits, its PMPs or the generator's failure), made by threshold_setting

    def make_pmps(self, n: int, x: dict, bits: int):
        if self.ahead and self.ahead[:3] == (n, x, bits):
            made, self.ahead = self.ahead[3], None
            if isinstance(made, execute.StepFailed):
                raise made
            return made
        sdir = self.scratch / f"step_{n}"
        logs = self.dir / "steps" / str(n)
        pts = self.points(x)
        pmp_bits = pmp_precision(self.p, bits)
        pmp_dir = self.pmp_dir / f"p{pmp_bits}"
        req = write_request(self.p, pts, pmp_dir, self.blocks / f"p{pmp_bits}", self.node.cores, bits)
        self.timed_generator(n, lambda stall: generate(self.site, self.gen, self.node, req, self.scratch / "local",
                                                       logs / "generator", stall_s=stall))
        lists = pmp.pmp_lists(pmp_dir, pts)
        args = pmp_dir / "c" / "sdpb.args.json"
        shutil.copy(args, logs / "sdpb.args.json")
        opts = solver_options(args, pmp_bits)
        threshold = self.p.run.get("solver", {}).get("dualityGapThreshold", opts.get("dualityGapThreshold"))
        if threshold is None or not inputs._exact(threshold) or frac(threshold) <= 0:
            raise execute.StepFailed("generator: missing or invalid dualityGapThreshold")
        mode = DualMu.configured(self.opts)
        if mode and self.bound_solver is None:
            errors = option_errors(self.p.run, generated=opts)
            if errors:
                raise execute.StepFailed("generator: " + ", ".join(errors))
        if 0 < frac(inputs.skydive_gap_limit(self.opts)) <= frac(threshold):
            raise execute.StepFailed(f"gap_upper_limit must exceed the active dualityGapThreshold {threshold}")
        same = {**opts, "precision": None} == {**(self.bound_solver or opts), "precision": None}
        if not same:            # the bound's options but the precision are the same at every point and step
            raise execute.StepFailed(f"generator: the bound's solver options at step {n} are not those of the "
                                     f"run's first point: {opts} against {self.bound_solver}")
        self.bound_solver = opts
        return sdir, logs, lists

    def solver_base(self) -> dict:
        return self.bound_solver

    def threshold_setting(self, n: int, x: dict, bits: int) -> str:
        """[solver] dualityGapThreshold, else the bound's, which only the generator gives: step n + 1's PMPs are
        made here, ahead, and its make_pmps returns them (a generator failure is raised there, inside the loop's
        handling of a failed step; the threshold returned then is never used)."""
        t = time.time()
        try:
            made = self.make_pmps(n + 1, x, bits)
        except execute.StepFailed as e:
            made = e
        self.ahead = (n + 1, dict(x), bits, made)
        self.pmp_ahead_s = time.time() - t        # in step n + 1's record (its seconds.pmp)
        if isinstance(made, execute.StepFailed):
            return skydive.GAP_FLOOR
        return {**self.bound_solver, **self.p.run.get("solver", {})}["dualityGapThreshold"]

    def versions(self) -> dict:
        """The image's sha256, and the generator's: in the image (container = true), or its own sha256 on the host."""
        return {**super().versions(), **generator_versions(self.gen)}
