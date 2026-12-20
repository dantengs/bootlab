"""A scan: one solve per point of a list, for the bounds of built-in models (docs/en/interfaces.md, section 19).

Each point: the generator writes its PMP (block tables are kept in the run's block directory, and the parts
in the run's one PMP directory, so later points reuse what they share with earlier ones: blocks, and the parts
that do not depend on the point, as upstream's persistent composite blocks and json parts are reused);
pmp2sdp builds its SDP; one sdpb call with the bound's own solver parameters (the generator's
sdpb.args.json, upstream's), run.toml [solver] on top. solves.jsonl records each attempt. A failure ends the
scan; `bootlab resume` goes on from the first point without a completed result.
"""
import hashlib
import json
import re
import shlex
import shutil
import time
import tomllib
import uuid
from contextlib import contextmanager, suppress
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import bench, builtin, execute, inputs, pmp, point, report
from .numbers import frac
from .solver_defaults import SOLVER_COMMON
from .solver_io import check_residuals, objective_gap_consistent


OPTIMUM = "found primal-dual optimal solution"
FEASIBLE = ("found primal feasible solution", "found dual feasible solution")
OBJECTIVES = {"primal": "primalObjective", "dual": "dualObjective", "gap": "dualityGap"}
ERRORS = {"primal_error": "primalError", "dual_error": "dualError"}
INPUT_FILES = {"model": "model.json", "spectrum": "spectrum.toml", "objective": "objective.toml"}


def read_records(run_dir: Path, repair_tail: bool = False) -> tuple:
    return report.read_journal(run_dir, repair_tail, parse_float=Decimal)


def matches(line: dict, i: int, x: list) -> bool:
    """The plan's number and exact coordinates, including when several points share the same x."""
    got = line.get("x")
    if type(line.get("point")) is not int or line["point"] != i or not isinstance(got, list) or len(got) != len(x):
        return False
    try:
        return all(frac(a) == frac(b) for a, b in zip(got, x))
    except (ValueError, ZeroDivisionError):
        return False


def finite(v) -> bool:
    try:
        return Decimal(str(v)).is_finite()
    except InvalidOperation:
        return False


def successful_exit(line):
    # A keyed receipt exists before SDPB starts. Only unkeyed historical
    # journal rows predate the requirement to record a process exit code.
    code = line.get("exit_code", None if "solve_key" in line else 0)
    return type(code) is int and code == 0


def complete(line: dict, kind: str, gap_threshold=None, *, primal_error_threshold=None,
             dual_error_threshold=None) -> bool:
    """A bound needs the optimum. A feasibility scan can also end with an actual feasible solution."""
    reason = line.get("reason")
    if (not successful_exit(line) or line.get("verdict") != "optimal"
            or not (reason == OPTIMUM or (kind == "feasibility" and reason in FEASIBLE))
            or not all(finite(line.get(k)) for k in OBJECTIVES)):
        return False
    limits = {"primalErrorThreshold": primal_error_threshold, "dualErrorThreshold": dual_error_threshold}
    limits = {k: v for k, v in limits.items() if v is not None}
    raw = {key: line.get(field) for field, key in ERRORS.items()}
    try:
        check_residuals(raw, reason, limits, required=bool(limits))
    except execute.SolverFormatError:
        return False
    if reason != OPTIMUM:
        return frac(line["gap"]) >= 0
    return objective_gap_consistent(line["primal"], line["dual"], line["gap"],
                                    max_gap_raw=gap_threshold, strict_upper=True)


def solve_limits(problem, logs: Path | None):
    """Thresholds from the point's generator, then the solver overrides."""
    defaults = {}
    if logs is not None and (logs / "sdpb.args.json").is_file():
        defaults = builtin.solver_options(logs / "sdpb.args.json")
    opts = {**defaults, **problem.run.get("solver", {})}
    return {"gap_threshold": opts.get("dualityGapThreshold"),
            "primal_error_threshold": opts.get("primalErrorThreshold"),
            "dual_error_threshold": opts.get("dualErrorThreshold")}


def verified(line, problem, logs: Path | None) -> bool:
    """A later attempt at points/i cannot relax the limits recorded for this solve."""
    try:
        saved = line.get("limits", {})
        if not isinstance(saved, dict):
            return False
        if logs is not None and (logs / "solve.json").is_file():
            info = json.loads((logs / "solve.json").read_text())
            if (not isinstance(info, dict) or not matches(info, line["point"], line["x"])
                    or "solve_key" in line and line["solve_key"] != info.get("solve_key")):
                logs = None  # points/i now refers to a different call
        limits = solve_limits(problem, logs)
        for key, value in saved.items():
            if value is not None and (limits.get(key) is None or frac(value) < frac(limits[key])):
                limits[key] = value
        if "solve_key" in line or "limits" in line:
            # The built-in bound sets its own gap. Never assume Skydive's scalar default.
            if line.get("reason") == OPTIMUM and limits["gap_threshold"] is None:
                return False
            for side in ("primal", "dual"):
                key = side + "_error_threshold"
                if limits.get(key) is None:
                    limits[key] = SOLVER_COMMON[side + "ErrorThreshold"]
        if logs is not None and (logs / "out.txt").is_file():
            raw, _ = read_output(logs / "out.txt")
            if any(line.get(k) != raw.get(k) for k in ("reason", *OBJECTIVES)):
                return False
            if any(line.get(k) is not None and line[k] != raw.get(k) for k in ERRORS):
                return False
            line = {**line, **{k: raw.get(k) for k in ERRORS}}
        return complete(line, problem.objective["kind"], **limits)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, execute.StepFailed):
        return False


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def solve_inputs(problem) -> list:
    return [problem.model, problem.spectrum, problem.objective, problem.numerics, problem.coords,
            problem.run.get("solver", {})]


def same_solve(line, key, bits) -> bool:
    return line.get("solve_key") == key and line.get("precision") == bits


def completed_points(lines: list, problem, key, legacy: dict, run_dir=None) -> dict:
    """Point number -> its last completed record's index in the journal."""
    points = problem.run["scan"]["points"]
    bits, kind = problem.solver_precision(), problem.objective["kind"]
    inherited = set(legacy["rows"]) if legacy.get("checked_under") == key else set()
    done = {}
    for n, line in enumerate(lines):
        i = line.get("point")
        if not (same_solve(line, key, bits) or ("solve_key" not in line and n in inherited)):
            continue
        if (type(i) is int and 0 <= i < len(points) and matches(line, i, points[i])
                and verified(line, problem, run_dir / "points" / str(i) if run_dir is not None else None)):
            done[i] = n
    return done


def logged_settings(run_dir, run):
    """Old drivers logged the run card at each change and the point they were about to solve."""
    log = run_dir / "driver.log"
    history = log.read_text() if log.exists() else ""
    cards, points = [], {}
    for item in re.split(r"(?m)^\d\d-\d\d \d\d:\d\d:\d\d ", history):
        first, _, body = item.partition("\n")
        if re.fullmatch(r"    run\.toml sha256 [0-9a-f]{12}:", first):
            try:
                old = tomllib.loads("\n".join(line[report.CLOCK:] for line in body.splitlines()))
            except tomllib.TOMLDecodeError:
                continue
            if "numerics" in old:
                cards.append(all(old.get(k, {}) == run.get(k, {}) for k in ("numerics", "coords", "solver")))
        elif cards and (point := re.match(r"    point (\d+) at ", first)):
            points.setdefault(int(point[1]), []).append(cards[-1])
    return cards, points


def legacy_rows(run_dir, problem, lines, old_key, versions=None) -> list:
    """Which unkeyed rows the old run's surviving evidence permits us to keep on first resume."""
    try:
        result = json.loads((run_dir / "result.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        result = {}
    saved = result.get("inputs", {})
    programs = result.get("versions", {})
    same_run = True
    if versions:
        actual = versions()
        same_run = (all(actual.get(k) == v for k, v in programs.items())
                    and all(programs.get(k) == actual.get(k) for k in
                            ("generator_sha256", "generator_binary_sha256", "generator_scope")))
    for field, name in INPUT_FILES.items():
        source = run_dir / problem.run["inputs"][field]
        copy = run_dir / name
        if name in saved and hashlib.sha256(source.read_bytes()).hexdigest() != saved[name]:
            same_run = False
        if source != copy and copy.exists() and source.read_bytes() != copy.read_bytes():
            same_run = False
    cards, settings = logged_settings(run_dir, problem.run)
    rows = []
    bits = problem.solver_precision()
    for n, line in enumerate(lines):
        i = line.get("point")
        if ("solve_key" in line or type(i) is not int or not isinstance(line.get("x"), list)
                or line.get("precision", bits) != bits):
            continue
        logs = run_dir / "points" / str(i)
        if not verified(line, problem, logs):
            continue
        call = logs / "solve.json"
        if call.exists():
            try:
                info = json.loads(call.read_text())
                output, _ = read_output(logs / "out.txt")
            except (ValueError, execute.StepFailed):
                continue
            if (not isinstance(info, dict) or old_key is None or info.get("solve_key") != old_key
                    or not successful_exit(info)
                    or not matches(info, i, line["x"]) or info.get("precision", bits) != bits
                    or any(line.get(k) != v for k, v in output.items() if k not in ERRORS or k in line)):
                continue
        elif not same_run or not all(settings.get(i, cards)):
            continue
        if legacy_options_match(logs, problem):
            rows.append(n)
    return rows


def legacy_options_match(logs, problem):
    args = logs / "sdpb.args.json"
    defaults = builtin.solver_options(args) if args.exists() else {}
    if "precision" in defaults and int(defaults["precision"]) != problem.numerics["block_precision"]:
        return False
    bits = problem.solver_precision()
    converter = logs / "pmp2sdp-p.cmd"
    if converter.exists() and any(int(v) != bits for v in re.findall(r"--precision[ =](\d+)", converter.read_text())):
        return False
    solver = logs / "sdpb.cmd"
    if solver.exists():
        try:
            argv = shlex.split(solver.read_text())
        except ValueError:
            return False
        # srun, apptainer and mpirun options are outside the solver's argv.
        end = argv.index("--sdpDir") if "--sdpDir" in argv else len(argv)
        start = next((i for i in range(end - 1, -1, -1)
                      if re.fullmatch(r"sdpb(?:[_.-].*)?", Path(argv[i]).name)), None)
        if start is None:
            return False
        actual = {}
        i = start + 1
        while i < len(argv):
            key, eq, value = argv[i].partition("=")
            if not key.startswith("--") or key[2:] in actual:
                return False
            i += 1
            if not eq and i < len(argv) and not argv[i].startswith("--"):
                value = argv[i]
                i += 1
            if key not in ("--sdpDir", "--outDir", "--checkpointDir"):
                actual[key[2:]] = value
        defaults.pop("maxRuntime", None)
        expected = {**defaults, **problem.run.get("solver", {}), "precision": bits}
        if "maxRuntime" not in expected:
            actual.pop("maxRuntime", None)
        return actual == {k: "" if v is True else str(v) for k, v in expected.items() if v is not False}
    return True


def legacy_check(run_dir, problem, lines, key, setup, old_key=None, versions=None):
    if "legacy" in setup or not any("solve_key" not in line for line in lines):
        return setup.get("legacy", {})
    return {"checked_under": key, "rows": legacy_rows(run_dir, problem, lines, old_key, versions)}


def read_output(path: Path) -> tuple:
    """SDPB writes Solver runtime after the objectives and errors. Use the solver's own termination test."""
    try:
        o = point.parse_output(path.read_text())
    except FileNotFoundError:
        raise execute.StepFailed("no out.txt") from None
    except ValueError as e:
        raise execute.StepFailed(str(e)) from None
    reason = o["terminateReason"]
    try:
        verdict, category = execute.classify(reason)
    except execute.SolverFormatError as e:
        raise execute.StepFailed(str(e)) from None
    line = {"verdict": verdict, "reason": f"{category}: {reason}" if category else reason,
            **{k: o.get(v) for k, v in {**OBJECTIVES, **ERRORS}.items()}}
    return line, int(o["Solver runtime"])


def solver_args(args_file: Path, overrides: dict, max_runtime: int, bits: int = None) -> list:
    """sdpb's options: the generator's (flags with their values, switches alone), maxRuntime from the job's
    time left, then run.toml [solver]: a value replaces the flag's, true adds a switch, false removes it.
    When given, bits is the precision of pmp2sdp and this call."""
    flags = {k: None if v is True else v for k, v in builtin.solver_options(args_file).items()}
    flags["maxRuntime"] = str(max_runtime)
    for k, v in overrides.items():
        if v is False:
            flags.pop(k, None)
        else:
            flags[k] = None if v is True else str(v)
    if bits is not None:
        flags["precision"] = str(bits)
    out = []
    for k, v in flags.items():
        out += [f"--{k}"] + ([v] if v is not None else [])
    return out


@contextmanager
def phase_time(seconds: dict, phase: str):
    start = time.monotonic()
    try:
        yield
    finally:
        seconds[phase] = round(time.monotonic() - start, 1)


def _direct_generator(gen, host):
    """Only a literal forwarding wrapper proves which executable supplies the PMP."""
    if gen.get("binary"):
        return "generator_binary_sha256" in host
    if not host.get("generator_is_script"):
        return True
    target = host.get("generator_binary")
    if not target:
        return False
    program = Path(gen["program"])
    lines = [s.strip() for s in program.read_text(errors="replace").splitlines()
             if s.strip() and not s.lstrip().startswith("#")]
    if len(lines) != 1:
        return False
    try:
        args = shlex.split(lines[0], comments=True)
    except ValueError:
        return False
    if args not in (["exec", target], ["exec", target, "$@"]):
        return False
    with open(target, "rb") as binary:
        return binary.read(2) != b"#!"


class Scan:
    def __init__(self, problem, site, node, run_dir: Path, scratch: Path = None):
        """scratch: the run's directory as execute.choose_scratch chose it; left out, under the site's one
        scratch path."""
        self.p, self.site, self.node, self.dir = problem, site, node, run_dir
        self.gen = site.generators[problem.model["generator"]]
        self.program_versions = None
        versions = []
        for path in [site.sif] + ([] if self.gen.get("container") else [self.gen["program"]]):
            stat = Path(path).stat()
            versions.append((str(path), stat.st_size, stat.st_mtime_ns))
        if not self.gen.get("container"):
            # A stable wrapper path can launch different binaries. Bind the
            # solve, PMP and report to one snapshot, taken once per driver.
            host = self.finish_versions()
            if not _direct_generator(self.gen, host):
                # An opaque wrapper can still run, but its cache is local to this invocation.
                host["generator_scope"] = uuid.uuid4().hex
            versions.append(host)
        physical = solve_inputs(problem)
        self.key = {"inputs": digest(physical), "programs": digest([self.gen, versions])}
        self.old_key = digest([*physical, self.gen, versions])
        setup = run_dir / "scan-setup.json"
        self.setup = json.loads(setup.read_text()) if setup.exists() else {}
        self.scratch = scratch or Path(site.scratch) / run_dir.name
        generation = self.scratch / digest([*physical[:-1], self.key["programs"]])
        self.blocks = generation / "blocks"
        self.pmp_dir = generation / "pmp"
        self.points = problem.run["scan"]["points"]
        self.kind = problem.objective["kind"]
        self.started = time.strftime("%F %T")
        self.t0 = time.monotonic()

    def log(self, msg: str):
        """To the job's output and driver.log (report: the levels)."""
        report.emit(self.dir, msg)

    def detail(self, msg: str):
        report.emit(self.dir, f"    {msg}", echo=False)

    def warn(self, msg: str):
        self.log(f"!! {msg}")

    def record(self, line: dict):
        with open(self.dir / "solves.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    def done(self, lines: list = None) -> int:
        """Points with a completed result for their place in the plan."""
        if lines is None:
            lines, _ = read_records(self.dir)
        legacy = legacy_check(self.dir, self.p, lines, self.key, self.setup, self.old_key, self.finish_versions)
        return len(completed_points(lines, self.p, self.key, legacy, self.dir))

    def recover(self, i: int, x: list):
        """Check the previous call's small output before generating the point again."""
        logs = self.dir / "points" / str(i)
        try:
            line = json.loads((logs / "solve.json").read_text())
        except (FileNotFoundError, ValueError):
            return None
        if not isinstance(line, dict) or not matches(line, i, x):
            return None
        if not any(same_solve(line, key, self.p.solver_precision()) for key in (self.key, self.old_key)):
            return None
        try:
            result, runtime = read_output(logs / "out.txt")
        except execute.StepFailed:
            return None
        if not verified({**line, **result}, self.p, logs):
            return None
        seconds = line.get("seconds")
        line["seconds"] = seconds if isinstance(seconds, dict) else {}
        line["seconds"].setdefault("solve", runtime)
        # Upgrade the old key only after matching the actual call's receipt and limits.
        if "limits" not in line:
            line["limits"] = solve_limits(self.p, logs)
        return {**line, **result, "solve_key": self.key, "recovered": True}

    def prepare(self, i: int):
        """Give every call its own small files; points/<i> names the current attempt as before."""
        logs = self.dir / "points" / str(i)
        attempts = logs.parent / "attempts" / str(i)
        attempts.mkdir(parents=True, exist_ok=True)
        n = max((int(p.name) for p in attempts.iterdir()), default=0) + 1
        if logs.exists() and not logs.is_symlink():
            logs.rename(attempts / str(n))
            n += 1
        current = attempts / str(n)
        current.mkdir()
        link = logs.with_suffix(".new")
        link.unlink(missing_ok=True)
        link.symlink_to(current.relative_to(logs.parent), target_is_directory=True)
        link.replace(logs)
        d = self.scratch / f"point_{i}"
        if d.exists():
            execute.discard_step(self.site, self.node, d)

    def run(self):
        execute.prepare_scratch(self.site, self.node, self.dir, self.scratch)
        lines, torn = read_records(self.dir, repair_tail=True)
        if torn:
            self.warn("partial last record saved to solves.jsonl.tail")
        legacy = legacy_check(self.dir, self.p, lines, self.key, self.setup, self.old_key, self.finish_versions)
        current = {"programs": self.key["programs"], "legacy": legacy}
        result = self.dir / "result.json"
        if current != self.setup:
            path = self.dir / "scan-setup.json"
            tmp = path.with_suffix(".new")
            tmp.write_text(json.dumps(current) + "\n")
            tmp.replace(path)
            if legacy and "legacy" not in self.setup and result.exists():
                result.replace(self.dir / "result.legacy.json")
            self.setup = current
        result.unlink(missing_ok=True)
        done = completed_points(lines, self.p, self.key, legacy, self.dir)
        self.log(report.item("points", f"{len(done)}/{len(self.points)} complete"))
        procs = None
        self.log(report.scan_header(self.p.coords))
        for i, point in enumerate(self.points):
            if i in done:
                continue
            x = dict(zip(self.p.coords, map(str, point)))
            self.detail(f"point {i} at {point}")
            line = self.recover(i, list(x.values()))
            status = "unfinished"
            if line is None:
                self.prepare(i)
                seconds = {}
                try:
                    line, procs = self.point(i, x, procs, seconds)
                except execute.StepFailed as e:
                    status = "failed"
                    line = {"point": i, "x": list(x.values()), "verdict": "aborted", "reason": f"failed: {e}",
                            "node": self.node.host, "precision": self.p.solver_precision(), "solve_key": self.key,
                            "seconds": seconds}
            if line["verdict"] != "aborted" and not (matches(line, i, point)
                                                    and verified(line, self.p, self.dir / "points" / str(i))):
                line.update(verdict="aborted", reason=f"unfinished: no complete {self.kind} result ({line['reason']})")
            self.record(line)
            self.log(report.scan_row(line))
            event = report.scan_event(line)
            if line["verdict"] == "aborted":
                self.warn(event)
                return self.finish(status, line["reason"])
            if event:
                self.log(f">> {event}")
            execute.discard_step(self.site, self.node, self.scratch / f"point_{i}")
        return self.finish("done", f"{len(self.points)} points")

    def point(self, i: int, x: dict, procs, seconds: dict):
        d = self.scratch / f"point_{i}"
        logs = (self.dir / "points" / str(i)).resolve()
        bits = self.p.solver_precision()
        with phase_time(seconds, "pmp"):
            req = builtin.write_request(self.p, {"p": x}, self.pmp_dir, self.blocks, self.node.cores)
            builtin.generate(self.site, self.gen, self.node, req, self.scratch / "local", logs / "generator")
            lists = pmp.pmp_lists(self.pmp_dir, ["p"])
            for f in ("sdpb.args.json", "bound.json"):
                shutil.copy(self.pmp_dir / "p" / f, logs / f)

        args_file = self.pmp_dir / "p" / "sdpb.args.json"
        with phase_time(seconds, "sdp"):
            sdps, _ = execute.build_sdps(self.site, self.node, lists, d / "sdp", bits, logs, 1,
                                         bench.pmp2sdp_procs(self.node.cores, 1), program=self.gen["pmp2sdp"])
        n_q, blocks = execute.sdp_size(sdps["p"])
        if procs is None:
            procs, why = bench.solver_procs(bench.load_bench(self.site.bench_dir, self.node.node_type),
                                            self.node.cores, n_q, blocks, self.gen["sdpb"], precision=bits)
            self.detail(f"solver processes {procs}: {why}")

        line = {"point": i, "x": [x[c] for c in self.p.coords], "N": n_q, "blocks": blocks, "procs": procs,
                "node": self.node.host, "precision": bits, "seconds": seconds, "solve_key": self.key,
                "limits": solve_limits(self.p, logs)}
        saved = logs / "solve.json"
        with phase_time(seconds, "solve"):
            args = solver_args(args_file, self.p.run.get("solver", {}), execute.job_seconds_left() - 900, bits)
            out = d / "out"
            saved.write_text(json.dumps(line) + "\n")
            # Keep only out.txt on the run's filesystem, even if the driver is killed while SDPB is writing its output.
            out.mkdir()
            (out / "out.txt").symlink_to((logs / "out.txt").absolute())
            code = execute.run_sdpb(self.site, self.node, self.gen["sdpb"], procs, sdps["p"], out, d / "ck", args,
                                    logs / "sdpb")
            line["exit_code"] = code
        with suppress(OSError):
            pending = saved.with_suffix(".new")
            pending.write_text(json.dumps(line) + "\n")
            pending.replace(saved)
        try:
            result, _ = read_output(logs / "out.txt")
            line.update(result)
        except execute.StepFailed as e:
            line.update(verdict="aborted", reason=f"failed: sdpb exit {code}, {e}")
        return line, procs

    def finish(self, status: str, reason: str):
        lines, _ = read_records(self.dir)
        result = {"status": status, "reason": reason, "points": self.done(lines), "attempts": len(lines),
                  "solve_key": self.key, "inputs": {
                      name: hashlib.sha256((self.dir / self.p.run["inputs"][field]).read_bytes()).hexdigest()
                      for field, name in INPUT_FILES.items()},
                  "versions": self.finish_versions(),
                  "start": self.started, "end": time.strftime("%F %T")}
        tmp = self.dir / "result.json.new"
        tmp.write_text(json.dumps(result, indent=1) + "\n")
        tmp.replace(self.dir / "result.json")
        self.log("\n".join([f"== end: {report.scan_ending(status, reason)} ==",
                            report.item("points", f"{result['points']}/{len(self.points)} complete "
                                                  f"({len(lines)} recorded attempts)"),
                            report.item("time", f"this job {report.duration(time.monotonic() - self.t0)}; "
                                                f"{report.scan_time(lines)}")]))
        execute.clear(self.site, self.node, self.scratch)

    def finish_versions(self) -> dict:
        if self.program_versions is None:
            self.program_versions = {**self.versions(), "pmp2sdp": self.gen["pmp2sdp"], "sdpb": self.gen["sdpb"]}
        return self.program_versions

    def versions(self) -> dict:
        """What fixes the programs: the image's sha256 (pmp2sdp and sdpb are in it; so is the generator when it
        runs there, container = true, its path then being the image's), and a host generator's own sha256."""
        return {"sif": self.site.sif, "sif_sha256": builtin.file_sha256(self.site.sif),
                **builtin.generator_versions(self.gen)}


def write_summary(run_dir: Path, run: dict) -> str:
    lines, torn = read_records(run_dir)
    problem = inputs.load(run_dir / "run.toml")
    path = run_dir / "scan-setup.json"
    setup = json.loads(path.read_text()) if path.exists() else {}
    programs = setup.get("programs") or next((line["solve_key"]["programs"] for line in reversed(lines)
                                          if isinstance(line.get("solve_key"), dict)), None)
    key = {"inputs": digest(solve_inputs(problem)), "programs": programs}
    legacy = legacy_check(run_dir, problem, lines, key, setup)
    points = run["scan"]["points"]
    done = completed_points(lines, problem, key, legacy, run_dir)
    try:
        result = json.loads((run_dir / "result.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        result = {}
    ending = "not finished"
    if len(done) == len(points):
        ending = f"done: {len(points)} points"
    elif result.get("solve_key", key) == key and result.get("status") in ("failed", "unfinished"):
        ending = report.scan_ending(result["status"], result["reason"])
    out = [f"# {run_dir.name}", "", f"- model: {run['inputs']['model']}, Lambda = {run['numerics']['lambda']}",
           f"- result: {ending}", f"- completed points: {len(done)}/{len(points)} ({len(lines)} recorded attempts)"]
    if torn:
        out.append("- solves.jsonl has an incomplete last record")
    if legacy and legacy.get("checked_under") == key and any("solve_key" not in lines[n] for n in done.values()):
        out.append("- Legacy results match the available snapshots; their full solve identity was not recorded.")
    out += [""] + summary_lines(run, lines, done)
    events = ["- partial journal record saved to solves.jsonl.tail"] if (run_dir / "solves.jsonl.tail").is_file() else []
    events += [f"- {event}" for line in lines if (event := report.scan_event(line))]
    if events:
        out += ["", "Events:", ""] + events
    if lines:
        out += ["", f"Time: {report.scan_time(lines)}."]
    (run_dir / "summary.md").write_text("\n".join(out) + "\n")
    return f"{ending} ({len(done)}/{len(points)} complete)"


def summary_lines(run: dict, lines: list, done: dict) -> list:
    coords = run["coords"]["names"]
    head = ["point", *coords, "state", "reason", "primal", "dual", "gap", "N", "blocks", "pmp s", "sdp s", "solve s"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n, l in enumerate(lines):
        i, x, sec = l.get("point"), l.get("x"), l.get("seconds")
        state = "complete" if type(i) is int and done.get(i) == n else "attempt"
        if not isinstance(x, list) or len(x) != len(coords):
            x = [""] * len(coords)
        if not isinstance(sec, dict):
            sec = {}
        values = [report.num(l[k], 8) if finite(l.get(k)) else "" for k in OBJECTIVES]
        row = [i, *x, state, l.get("reason", "incomplete record"), *values,
               l.get("N", ""), l.get("blocks", ""), sec.get("pmp", ""), sec.get("sdp", ""), sec.get("solve", "")]
        out.append("| " + " | ".join(str(v) if v is not None else "" for v in row) + " |")
    return out
