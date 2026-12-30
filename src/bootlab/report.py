"""The text a person reads while a run goes and after it: the job's output, driver.log, summary.md and bootlab summary.

Levels: the job's output (standard output) has the start block, the step table (a row a step), the events (">>"),
the warnings ("!!") and the end block; driver.log has all that and the details (indented 4 spaces): each step's x,
the programs' routine lines (written when they change), run.toml, the probe's basis. Numbers are cut for reading:
the records (solves.jsonl, result.json) and summary.md's end point table have every digit.
"""
import json
import re
import time
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import solver_io, trajectory
from .numbers import decimal_text, frac
from .solver_modes import DualMu

X_DIGITS = 12                       # a coordinate's significant digits in the log
CLOCK = len("11-15 20:41:55 ")      # the line prefix: month-day and time
LONG_NUMBER = re.compile(r"[-+]?\d+\.\d{12,}(?:[eE][-+]?\d+)?")
VERDICT = {"stepped": "step", "optimal": "OPT", "aborted": "ABORT"}
PROGRAMS = (("dive", "solver"), ("pmp", "generator"), ("sdp", "pmp2sdp"))


# ------------------------------------------------------------ lines

def describe_call(n, state):
    ref_name, tighten, phase = (state[k] for k in ("gap_limit_reference", "gap_threshold_tightened", "gap_phase"))
    return (f"step {n}: gap upper limit {state['gap_upper_limit']} (kappa term: {ref_name}), gap "
            f"threshold {state['gap_threshold']} ({'tightened with |N|' if tighten else 'not tightened'}), "
            f"boundary {'on' if state['boundary_direction'] else 'off'}, phase {phase}, "
            f"{state['precision']} bits")


def read_journal(run_dir: Path, repair_tail: bool = False, *, parse_float=float, allow_torn=True,
                 complete=None, keep=None, terminate_last=True, before_truncate=None) -> tuple:
    """Read the journal. A final JSON object counts without a newline; keep the bytes of a torn append."""
    path = run_dir / "solves.jsonl"
    try:
        f = path.open("r+b" if repair_tail else "rb")
    except FileNotFoundError:
        return [], False
    lines = []
    with f:
        def truncate(offset):
            if before_truncate:
                before_truncate()
            f.truncate(offset)

        for number, raw in enumerate(f, 1):
            if repair_tail and keep == len(lines):
                truncate(f.tell() - len(raw))
                break
            if raw.strip():
                try:
                    line = json.loads(raw, parse_float=parse_float)
                except (json.JSONDecodeError, UnicodeDecodeError) as e:
                    if raw.endswith(b"\n") or not allow_torn:
                        raise SystemExit(f"{path}:{number}: invalid JSON: {e}") from None
                    if repair_tail:
                        with path.with_suffix(".jsonl.tail").open("ab") as tail:
                            tail.write(raw + b"\n")
                        truncate(f.tell() - len(raw))
                    return lines, True
                if not isinstance(line, dict):
                    raise SystemExit(f"{path}:{number}: expected a JSON object")
                if complete and not complete(line):
                    offset = f.tell() - len(raw)
                    if any(rest.strip() for rest in f):
                        raise SystemExit(f"{path}:{number}: incomplete physical solve record")
                    if repair_tail:
                        truncate(offset)
                    return lines, True
                lines.append(line)
            if repair_tail and terminate_last and not raw.endswith(b"\n"):
                f.write(b"\n")
                break
    return lines, False


def emit(run_dir: Path, msg: str, echo: bool = True):
    """msg with the clock in front (its later lines indented under the first) to driver.log, and with echo to
    standard output."""
    first, *rest = msg.split("\n")
    text = "\n".join([f"{time.strftime('%m-%d %H:%M:%S')} {first}"] + [" " * CLOCK + l if l else "" for l in rest])
    if echo:
        print(text, flush=True)
    with open(Path(run_dir) / "driver.log", "a") as f:
        f.write(text + "\n")


class DriverLog:
    """Common output levels for drivers with a run directory."""
    dir: Path

    def log(self, msg: str):
        """To the job's output and driver.log (report: the levels)."""
        emit(self.dir, msg)

    def detail(self, msg: str):
        """To driver.log only."""
        emit(self.dir, f"    {msg}", echo=False)

    def warn(self, msg: str):
        self.log(f"!! {msg}")


def save_json(path: Path, data: dict):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def publish_result(run_dir: Path, result: dict, *, indent=1):
    pending = run_dir / "result.json.new"
    pending.write_text(json.dumps(result, indent=indent) + "\n")
    pending.replace(run_dir / "result.json")


def item(label: str, text: str) -> str:
    """A line of the start or end block."""
    return f"  {label:<12}{text}"


def header(kind: str, name: str, at: str = None) -> str:
    """The start block's first line: the full date once, the Slurm job when there is one."""
    import os
    job = os.environ.get("SLURM_JOB_ID")
    return (f"== {kind} {name}" + (f" at {at}" if at else "") + f", {time.strftime('%Y-%m-%d %H:%M:%S %z')}"
            + (f", Slurm job {job}" if job else "") + " ==")


# ------------------------------------------------------------ numbers

def num(v, digits: int = 4, sign: bool = False) -> str:
    """A record's number (a decimal string) in scientific notation; "-" for none."""
    if v is None or v == "":
        return "-"
    try:
        d = Decimal(str(v))
    except InvalidOperation:
        return str(v)
    return format(d, f"{'+' if sign else ''}.{digits - 1}e")


def sig(v, digits: int = X_DIGITS) -> str:
    """A coordinate to `digits` significant digits in plain notation."""
    d = Decimal(str(v))
    if d == 0:
        return "0"
    s = format(d.quantize(Decimal(1).scaleb(d.adjusted() - digits + 1)), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def xs(values, digits: int = X_DIGITS) -> str:
    return " ".join(sig(v, digits) for v in values)


def short_numbers(text: str, digits: int = 6) -> str:
    """Every number with more than 12 decimals in a note cut to `digits` significant digits."""
    return LONG_NUMBER.sub(lambda m: num(m.group(), digits), text)


def digits_to_tell(values: list, lo: int = 6, hi: int = 16) -> int:
    """The significant digits that tell each value of a column from the next (lo to hi)."""
    need = lo
    for a, b in zip(values, values[1:]):
        a, b = Decimal(str(a)), Decimal(str(b))
        if a != b:
            need = max(need, a.adjusted() - (a - b).adjusted() + 2)
    return min(need, hi)


def duration(s: float) -> str:
    s = int(s)
    return f"{s // 3600} h {s % 3600 // 60} min" if s >= 3600 else f"{s // 60} min {s % 60} s"


# ------------------------------------------------------------ the step table

def watched(coords: list, direction: list) -> list:
    """The coordinates a step's row shows: those the boundary direction moves; with none, all of at most three."""
    idx = [i for i, d in enumerate(direction or []) if Decimal(str(d)) != 0]
    return idx or (list(range(len(coords))) if len(coords) <= 3 else [])


def direction_text(coords: list, direction: list) -> str:
    parts = [("-" if Decimal(str(d)) < 0 else "+") + (c if Decimal(str(d)).copy_abs() == 1 else f"{str(d).strip().lstrip('+-')} {c}")
             for c, d in zip(coords, direction or []) if Decimal(str(d)) != 0]
    return " ".join(parts) if parts else "none"


def max_dx(line: dict):
    """The largest |m dx_i| proposed by the driver, before the next point is tried."""
    if not trajectory.accepted_step(line) or not line.get("ext_step"):
        return None
    return max(abs(Decimal(s)) for s in line["ext_step"]) * line.get("jump", 1)


def call_iterations(line: dict, prev: dict = None):
    """The call's own iterations: recorded (mixed precision, large steps), else the cumulative count's rise."""
    if line.get("call_iterations") is not None:
        return line["call_iterations"]
    it = line.get("iterations")
    if it is None:
        return None
    return it - prev["iterations"] if prev and prev.get("iterations") is not None else it


def step_header(coords: list, watch: list) -> str:
    return (f"{'step':>5} {'bits':>4} {'verdict':<7} {'N':>11} {'gap':>10} {'threshold':>9} {'it':>4} {'m':>2} "
            f"{'max|dx|':>8}" + "".join(f" {coords[i]:>{X_DIGITS + 3}}" for i in watch)
            + f" {'gen':>5} {'sdp':>5} {'solve':>6}")


def step_row(line: dict, watch: list, it=None) -> str:
    s = line.get("seconds", {})
    stepped = line["verdict"] == "stepped"
    n = line.get("navigator") if stepped else None
    verdict = "retry" if "jump_retry" in line else VERDICT.get(line["verdict"], line["verdict"])
    t = lambda k: round(s[k]) if k in s else ""
    return (f"{line['step']:>5} {line.get('precision', ''):>4} {verdict:<7} "
            f"{num(n, sign=True):>11} {num(line.get('gap')):>10} {num(line.get('gap_threshold'), 3):>9} "
            f"{'' if it is None else it:>4} {line.get('jump', '') if stepped else '':>2} "
            f"{num(max_dx(line), 2) if trajectory.accepted_step(line) else '':>8}"
            + "".join(f" {sig(line['x'][i]):>{X_DIGITS + 3}}" for i in watch)
            + f" {t('pmp'):>5} {t('sdp'):>5} {t('dive'):>6}")


def events(line: dict) -> list:
    """A record's events worth a line of their own: a precision change, a large step's cooldown or going back, and
    the stop of a record from before 2026-11-17 (a jump that left the allowed region stopped the run then)."""
    out = []
    if line.get("precision_note") and "jump_retry" not in line:
        state = line.get("precision_state")
        out.append(f"precision {line['precision']} -> {line['precision_next']} bits" + (f" ({state})" if state else "")
                   + ": " + short_numbers(line["precision_note"]))
    note = line.get("jump_note", "")
    if note and ("jump_retry" in line or ("; " in note and not line.get("jump_stop"))):
        out.append("large steps: " + note.split("; ", 1)[-1])
    if line.get("jump_stop"):
        out.append("large steps stop the run: " + line["jump_stop"])
    return out


# ------------------------------------------------------------ start and end

def problem_items(problem, x: dict, n: int, watch: list) -> list:
    """The start block's lines on the problem and the Skydive settings."""
    o = problem.run["skydive"]
    from . import inputs           # inputs imports nothing of this module
    coords = problem.coords
    full = problem.solver_precision()
    c = inputs.track_c(o)
    limit = f"first call's limit {o['gap_upper_limit']}, then " + (
        f"tracked (track {c}" + (f", floor {o['gap_upper_limit_track_floor']}" if "gap_upper_limit_track_floor" in o
                                 else "") + ")" if c is not None else
        "0 (first call only)" if o.get("gap_upper_limit_first_only", True) else "the same at every call")
    if mode := DualMu.configured(o):
        lead = f"single mu ({limit}) until upper <= {mode.start_upper}, then " if mode.start_upper else ""
        limit = lead + f"dual mu, fixed limit {mode.upper}, targets {mode.high} and {mode.low}, {mode.settings()['cache']} cache"
        if mode.adaptive:
            limit += ", adaptive traces with single-mu finish"
        if mode.profile != "legacy":
            limit += f", paired profile {mode.profile}"
    rows = ("rows: " + ", ".join(coords[i] for i in watch) if watch else "rows: max|dx| only")
    return [item("problem", f"{problem.run['inputs']['model']}, Lambda {problem.numerics['lambda']}; "
                            f"{len(coords)} coordinates: {' '.join(coords)}"),
            item("x", f"step {n + 1} at {xs(x[k] for k in coords)}"),
            item("skydive", f"max {o['max_steps']} steps; boundary direction {direction_text(coords, inputs.boundary_direction(problem.run))}; "
                            + (f"mixed precision (full {full} bits)" if o.get("mixed_precision") else f"{full} bits")
                            + ("; large steps" if o.get("large_steps") else "")
                            + ("; threshold tightened with |N|" if o.get("gap_threshold_tighten", True) else
                               "; threshold not tightened")),
            item("gap", limit),
            item("details", f"driver.log: each step's x to {X_DIGITS} digits, the programs' lines, the decisions; "
                            f"every digit in solves.jsonl; {rows}; max|dx| is the proposed move")]


def accepted_records(lines: list) -> list[int]:
    """One-based journal records of the accepted points, one per step, including the final optimal point."""
    accepted = {line["step"]: record for record, line in enumerate(lines, 1) if trajectory.accepted_step(line)}
    if lines:
        last = lines[-1]
        bits, next_bits = last.get("precision"), last.get("precision_next")
        if (last["verdict"] == "optimal" and "jump_retry" not in last and last.get("precision_state") != "confirm"
                and (next_bits is None or (bits is not None and next_bits <= bits))):
            accepted[last["step"]] = len(lines)
    return sorted(accepted.values())


def end_position(lines: list, end_x: list, run_dir: Path = None) -> dict:
    """The last three moves between accepted points, not from their proposed step lengths."""
    tail = accepted_records(lines)[-4:]
    moves = []
    for before, after in zip(tail, tail[1:]):
        start, end = lines[before - 1], lines[after - 1]
        raw = start.get("ext_step_plus")
        if run_dir is not None and "ext_step_plus" not in start and start.get("find_minimum") is False:
            calls = [line for line in lines if line["step"] == start["step"]]
            fields = solver_io.step_stdout_fields(start)
            if calls[-1] is start and all(solver_io.step_stdout_fields(line) != fields for line in calls[:-1]):
                stdout = run_dir / "steps" / str(start["step"]) / "dynamical_sdp.out"
                raw = solver_io.read_ext_step_plus(stdout, len(start["x"]), expected=fields)
        moves.append({"from_record": before, "to_record": after, "from_step": start["step"], "to_step": end["step"],
                      "ext_step_plus": raw,
                      "displacement": [decimal_text(frac(stop) - frac(origin))
                                       for origin, stop in zip(start["x"], end["x"], strict=True)]})
    last = tail[-1] if tail else None
    at_result = last is not None and list(map(frac, lines[last - 1]["x"])) == list(map(frac, end_x))
    return {"last_record": last, "at_result": at_result, "moves": moves}


def _last_solve_reason(result: dict, records: list):
    return result.get("solver_reason") or (records[-1].get("reason") if records else None)


def _unilateral_bounds_text(reason, result: dict, digits: int = None) -> str:
    n_digits = 4 if digits is None else digits
    primal = num(result.get("primal"), n_digits)
    dual = num(result.get("dual"), n_digits)
    gap = num(result.get("gap"), n_digits)
    if reason == solver_io.PRIMAL_FEASIBLE:
        return f"primal feasible only: N <= {primal} (dual {dual} is not a valid lower bound), gap {gap}"
    if reason == solver_io.DUAL_FEASIBLE:
        return f"dual feasible only: N >= {dual} (primal {primal} is not a valid upper bound), gap {gap}"
    if reason is not None and reason != solver_io.PRIMAL_DUAL_OPTIMAL:
        return f"{reason}: bounds not certified (primal {primal}, dual {dual}), gap {gap}"
    if digits is None:
        return f"N in [dual, primal] = [{dual}, {primal}], gap {gap}"
    return f"N not computed (optimal): N in [dual, primal], primal {primal}, dual {dual}, gap {gap}"


def end_items(result: dict, records: list, coords: list, watch: list, ending: str, job_seconds: float = None) -> list:
    """The end block: where, the last solve, the records, the large steps and the time."""
    if "replay" in result or any("replay" in row for row in records):
        return ["== Replay only. No physical certification. See solves.jsonl for the recorded calls. =="]
    out = [f"== end: {ending}, after {result['steps']} steps =="]
    show = watch or range(len(coords))
    out.append(item("end point", " ".join(f"{coords[i]} {sig(result['x'][i])}" for i in show)
                    + " (every digit: result.json, summary.md)"))
    if result.get("gap") is not None:
        if result.get("navigator") is None:
            out.append(item("last solve", _unilateral_bounds_text(_last_solve_reason(result, records), result)))
        else:
            out.append(item("last solve", f"N {num(result['navigator'], sign=True)}"
                            + (f" (|N| <= {num(result['n_bound'])})" if result.get("n_bound") else "")
                            + f", gap {num(result['gap'])}"))
    position = result["position"] if "position" in result else end_position(records, result["x"])
    moves = position["moves"]
    scale = "no move between accepted points"
    if moves:
        measured = sum(move["ext_step_plus"] is not None for move in moves)
        scale = f"{len(moves)} recent accepted move{'s' if len(moves) > 1 else ''}; ext-step_plus on {measured}/{len(moves)}"
    if position["last_record"] is not None and not position["at_result"]:
        scale += "; reported point is not the last accepted solve"
    out.append(item("position", scale + " (summary.md)"))
    if records:
        verdicts = Counter("rejected" if "jump_retry" in l else l["verdict"] for l in records)
        bits = Counter(l.get("precision") for l in records)
        changes = sum(1 for l in records if l.get("precision_note") and "jump_retry" not in l)
        out.append(item("records", f"{len(records)}: " + ", ".join(f"{v} {k}" for k, v in verdicts.items())
                        + ("; " + ", ".join(f"{b} bits {v}" for b, v in sorted(bits.items(), key=lambda kv: kv[0] or 0))
                           + f"; {changes} precision changes" if len(bits) > 1 else "")))
        m = Counter(l["jump"] for l in records if trajectory.accepted_step(l) and l.get("jump", 1) > 1)
        if m:
            out.append(item("large steps", ", ".join(f"m = {k}: {v}" for k, v in sorted(m.items()))))
        out.append(item("time", ((f"this job {duration(job_seconds)}; " if job_seconds is not None else "")
                                 + time_split(records))))
    return out


def time_split(records: list) -> str:
    sec = Counter()
    for l in records:
        sec.update({k: v for k, v in l.get("seconds", {}).items() if isinstance(v, (int, float))})
    total = sum(sec[k] for k, _ in PROGRAMS)
    if not total:
        return "no step timed"
    return f"the run's steps {duration(total)}: " + ", ".join(
        f"{name} {round(100 * sec[k] / total)}%" for k, name in PROGRAMS)


# ------------------------------------------------------------ summary.md

def position_md(coords: list, position: dict) -> list:
    """A coordinate-by-coordinate view of the end of the accepted trajectory."""
    out = ["## End point position", ""]
    if position["last_record"] is not None and not position["at_result"]:
        out += ["The reported point is not the last accepted solve. Only moves between accepted solves are shown.", ""]
    if not position["moves"]:
        return out + ["No move between accepted points was recorded.", ""]
    out += ["The last three accepted moves (or all if fewer). `ext-step_plus` is the solver's undamped BFGS boundary "
            "proposal, at the precision printed in its log. The accepted displacement is the difference of the "
            "two recorded coordinates, not a step proposal.", "",
            "Use their magnitudes as empirical position scales, not coordinate error bounds. The duality gap "
            "measures objective agreement; the finite-difference epsilon perturbs inputs for derivatives. "
            "Neither measures position uncertainty.", "",
            "| steps | coordinate | raw `ext-step_plus` | accepted displacement |", "|---|---|---:|---:|"]
    for move in position["moves"]:
        steps = f"{move['from_step']} → {move['to_step']}"
        raw = move["ext_step_plus"]
        for index, coord in enumerate(coords):
            displacement = move["displacement"][index]
            out.append(f"| {steps} | {coord} | {raw[index] if raw is not None else 'not recorded'} | "
                       f"{num(displacement, 9, sign=True) if displacement != '0' else '0'} |")
    return out + [""]


def summary_md(name: str, run: dict, lines: list, result: dict, ending: str) -> list:
    """Summary of the accepted trajectory, with events and time from every call."""
    from . import inputs
    if (result and "replay" in result) or any("replay" in row for row in lines):
        return [f"# {name} (replay)", "", "No physical certification. See `solves.jsonl` for the recorded calls."]
    coords = run["coords"]["names"]
    o = run["skydive"]
    out = [f"# {name}", "",
           f"- model: {run['inputs']['model']}, Lambda = {run['numerics']['lambda']}; coordinates {', '.join(coords)}",
           f"- start: {xs(o['start'])} (every digit: run.toml)",
           f"- boundary direction: {direction_text(coords, inputs.boundary_direction(run))}",
           f"- result: {ending}"]
    if result and result.get("gap") is not None:
        n = result.get("navigator")
        if n is not None:
            out.append(f"- last solve: N {num(n, 8, True)}, primal {num(result['primal'], 8)}, "
                       f"dual {num(result['dual'], 8)}, gap {num(result['gap'], 8)}")
        else:
            out.append(f"- last solve: {_unilateral_bounds_text(_last_solve_reason(result, lines), result, 8)}")
    out.append("")
    if result:
        out += ["| coordinate | end point |", "|---|---|"] + [f"| {c} | {v} |" for c, v in zip(coords, result["x"])] + [""]
        position = result["position"] if "position" in result else end_position(lines, result["x"])
        out += position_md(coords, position)
    accepted = set(accepted_records(lines))
    path = []
    prev = None
    for record, l in enumerate(lines, 1):
        if record in accepted:
            path.append((l, call_iterations(l, prev)))
        if l.get("iterations") is not None:
            prev = l
    digits = [digits_to_tell([l["x"][i] for l, _ in path]) for i in range(len(coords))]
    out += ["## Accepted trajectory", "", "One row per accepted point; the final optimal solve does not take a step. "
            "Iterations and timings are per call. See solves.jsonl for every attempt.", ""]
    head = ["step", "bits", "verdict", "N", "gap", "it", "m", *coords, "gen", "sdp", "solve"]
    out += ["| " + " | ".join(head) + " |", "|" + "---:|" * len(head)]
    for l, it in path:
        s = l.get("seconds", {})
        stepped = l["verdict"] == "stepped"
        row = [l["step"], l.get("precision", ""), l["verdict"], num(l.get("navigator") if stepped else None, 5, True),
               num(l.get("gap"), 5), "" if it is None else it, l.get("jump", "") if stepped else "",
               *[sig(v, d) for v, d in zip(l["x"], digits)],
               *[round(s[k]) if k in s else "" for k in ("pmp", "sdp", "dive")]]
        out.append("| " + " | ".join(map(str, row)) + " |")
    ev = [f"- step {l['step']}: {e}" for l in lines for e in events(l)]
    first_travel = next((l for l, _ in path if trajectory.accepted_step(l) and l.get("find_minimum") is False), None)
    if first_travel:
        ev.append(f"- step {first_travel['step']}: findMinimumQ false for the first time "
                  f"(N {num(first_travel['navigator'], sign=True)})")
    ev += [f"- step {l['step']}: {l['reason']}" for l in lines if l["verdict"] == "aborted"]
    if ev:
        out += ["", "Events:", ""] + sorted(ev, key=lambda e: int(e.split()[2].rstrip(":")))
    if lines:
        out += ["", f"Time: {time_split(lines)}."]
    return out


# ------------------------------------------------------------ a scan

def scan_header(coords: list) -> str:
    return f"{'point':>5} {'verdict':<8} {'primal':>11} {'dual':>11} {'gap':>10}  x ({' '.join(coords)})"


def scan_row(line: dict) -> str:
    s = line.get("seconds", {})
    return (f"{line['point']:>5} {line['verdict']:<8} {num(line.get('primal'), sign=True):>11} "
            f"{num(line.get('dual'), sign=True):>11} {num(line.get('gap')):>10}  {short_numbers(' '.join(map(str, line['x'])))}"
            + (f"  ({' + '.join(str(round(s[k])) for k in ('pmp', 'sdp', 'solve') if k in s)} s)" if s else ""))


def scan_event(line: dict) -> str | None:
    if line.get("verdict") == "aborted":
        return f"point {line['point']}: {line['reason']}"
    if line.get("recovered"):
        return f"point {line['point']}: recovered from out.txt"
    return None


def scan_ending(status: str, reason: str) -> str:
    return reason if reason.startswith(f"{status}:") else f"{status}: {reason}"


def scan_time(records: list) -> str:
    """Recorded phase time across all attempts, not just the points that completed."""
    programs = (("pmp", "generator"), ("sdp", "pmp2sdp"), ("solve", "solver"))
    totals = Counter()
    for line in records:
        seconds = line.get("seconds")
        if isinstance(seconds, dict):
            for key, _ in programs:
                value = seconds.get(key)
                if isinstance(value, (int, float, Decimal)):
                    totals[key] += float(value)
    if not totals:
        return "no phase times recorded"
    return f"recorded phases {sum(totals.values()):.1f} s: " + ", ".join(
        f"{name} {totals[key]:.1f} s" if key in totals else f"{name} not timed" for key, name in programs)
