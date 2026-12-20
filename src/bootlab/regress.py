"""bootlab's regression (docs/en/interfaces.md section 16): examples/ising (ising-oe, Lambda = 11,
bt r3.8's Skydive settings), three steps, against bt r3.8's first three steps kept in the package
(tests/reference/ising-l11/bt-steps.json). Standard library only (decimal at 500 digits): the installation's
Python has no mpmath.

For each step and each number: the digits on which bootlab and bt agree, -log10(|a - b| / max(|a|, |b|)), "all"
when equal; every number must agree to MIN_DIGITS or more, and the reason, the iteration count, climbedQ and
findMinimumQ must be equal; every reference step must be there.
"""
import decimal
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "tests" / "reference" / "ising-l11" / "bt-steps.json"
EXAMPLE = REPO / "examples" / "ising"
MIN_DIGITS = 130
STEPS = 3
NUMBERS = ["navigator", "primal", "dual", "gap", "alpha_p", "alpha_d", "beta"]
VECTORS = ["x", "ext_step", "gradient"]
EXACT = ["reason", "iterations", "climbed", "find_minimum"]
CTX = decimal.Context(prec=500)


def raw_digits(a: str, b: str):
    """Preserve the input digits and keep the unrounded comparison separate from its display."""
    if any(type(v) not in (str, int, decimal.Decimal) for v in (a, b)):
        return f"invalid number ({a} vs {b})"
    try:
        x, y = decimal.Decimal(a), decimal.Decimal(b)
        if not x.is_finite() or not y.is_finite():
            return f"non-finite ({a} vs {b})"
        if x == y:
            return "all"
        with decimal.localcontext(CTX) as ctx:
            ctx.prec = max(ctx.prec, len(x.as_tuple().digits) + 20, len(y.as_tuple().digits) + 20)
            rel = abs(x - y) / max(abs(x), abs(y))
            return -rel.log10()
    except (decimal.DecimalException, TypeError, ValueError):
        return f"invalid number ({a} vs {b})"


def digits(a: str, b: str):
    value = raw_digits(a, b)
    return value if isinstance(value, str) else round(float(value), 1)


def least(ds):
    for d in ds:
        if isinstance(d, str) and d != "all":     # a shape mismatch leaves this comparison without digits
            return d
    nums = [d for d in ds if d != "all"]
    return min(nums) if nums else "all"


def run_steps(run: Path) -> list:
    lines = [json.loads(l) for l in (Path(run) / "solves.jsonl").read_text().splitlines() if l.strip()]
    for l in lines:   # bootlab writes "unfinished: <solver's reason>" for a step the solver gave up on
        l["reason"] = l["reason"].split(": ", 1)[-1]
    return lines


def row_lengths(matrix):
    if isinstance(matrix, list):
        return [len(row) if isinstance(row, list) else None for row in matrix]


def compare(ours: dict, ref: dict, *, measure=digits) -> dict:
    row = {"step": ours["step"]}
    for key in EXACT:
        row[key] = "same" if ours.get(key) == ref.get(key) else f"{ours.get(key)} != {ref.get(key)}"
    if ours["verdict"] != ref.get("verdict", "stepped"):
        row["verdict"] = f"{ours['verdict']} != {ref.get('verdict', 'stepped')}"
    if ours["verdict"] == "aborted":
        return row
    for key in NUMBERS:
        row[key] = measure(ours.get(key), ref[key])
    for key in VECTORS:
        a, b = ours.get(key), ref[key]
        n = len(a) if isinstance(a, list) else None
        row[key] = least([measure(x, y) for x, y in zip(a, b)]) if n == len(b) else f"length {n} != {len(b)}"
    a, b = ours.get("hessian"), ref["hessian"]
    shape, expected = row_lengths(a), row_lengths(b)
    if shape != expected:
        row["hessian"] = f"row lengths {shape} != {expected}"
    else:
        row["hessian"] = least([measure(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)])
    return row


def check(run: Path, reference: Path = REFERENCE, min_digits: float = MIN_DIGITS) -> tuple:
    """(passed, report lines, report dict) of a run against the reference: each step's last record (a run
    stopped and resumed has the stopped call's record too); a call whose iterations are unknown is named, and
    so is an iteration count that differs after it."""
    every = run_steps(run)
    if any("replay" in row for row in every):
        raise ValueError("a replay cannot certify a solver regression")
    last = {}
    for r in every:
        last[r["step"]] = r
    ours = [last[s] for s in sorted(last)]
    stopped = [r for r in every if r["verdict"] == "aborted" and r is not last[r["step"]]]
    unknown = [r for r in every if r.get("iterations_unknown")]
    ref = json.loads(Path(reference).read_text())["steps"]
    by_step = {r["step"]: r for r in ref}
    threshold = decimal.Decimal(str(min_digits))
    if not threshold.is_finite() or threshold < 0:
        raise ValueError("min_digits must be finite and nonnegative")
    rows = [compare(o, by_step[o["step"]], measure=raw_digits) for o in ours if o["step"] in by_step]
    bad = []
    for row in rows:
        for key, value in row.items():
            if key == "step":
                continue
            if isinstance(value, decimal.Decimal):
                failed = value < threshold
                display = round(float(value), 1)
                row[key] = f"{value:.12f} (below {threshold})" if failed and display >= threshold else display
            else:
                failed = value != ("same" if key in EXACT else "all")
            if failed:
                bad.append(f"step {row['step']} {key}: {row[key]}")
    cols = ["step", "x", "navigator", "ext_step", "gradient", "hessian", "primal", "dual", "gap", "alpha_p", "beta",
            *EXACT]
    lines = [f"bootlab {len(ours)} steps ({run}), reference {len(ref)} steps ({reference}); compared {len(rows)}",
             " ".join(f"{c[:9]:>9}" for c in cols)]
    lines += [" ".join(f"{str(r.get(c, '')).replace('same', '=')[:9]:>9}" for c in cols) for r in rows]
    worst = {c: least([r[c] for r in rows if c in r]) for c in ["x", "navigator", "ext_step", "gradient", "hessian"]}
    lines.append("least digits: " + json.dumps(worst))
    lines += [f"step {r['step']}: a call ended ({r['reason']}) and the step was done again; its iterations "
              + (f"unknown: {r['iterations_unknown']}" if r.get("iterations_unknown") else f"counted: {r.get('iterations')}")
              for r in stopped]
    if unknown:
        first = min(r["step"] for r in unknown)
        bad = [b + (f" (step {first} has a call with its iterations unknown: the counts from there leave it out)"
                    if " iterations:" in b and int(b.split()[1]) >= first else "") for b in bad]
    if len(rows) < len(ref):
        bad.append(f"{len(rows)} steps compared, the reference has {len(ref)}")
    lines.append("FAIL\n" + "\n".join(bad) if bad else f"PASS: {len(rows)} steps, every number to {min_digits} digits or more")
    report = {"run": str(run), "reference": str(reference), "min_digits": min_digits, "ours_steps": len(ours),
              "ref_steps": len(ref), "least": worst, "steps": rows, "passed": not bad, "problems": bad}
    return not bad, lines, report


def input_dir(out: Path, site: str = None, nodes: list = None) -> Path:
    """examples/ising with STEPS steps (and the site and nodes when given) in a new directory out."""
    out.mkdir(parents=True)
    for f in ("model.json", "spectrum.toml", "objective.toml"):
        (out / f).write_bytes((EXAMPLE / f).read_bytes())
    text = (EXAMPLE / "run.toml").read_text()
    a, b = 'name   = "ising-l11-skydive"', "max_steps      = 300"
    assert text.count(a) == 1 and text.count(b) == 1, "examples/ising/run.toml changed: the regression's edits"
    text = text.replace(a, 'name   = "regress-ising-l11"').replace(b, f"max_steps      = {STEPS}")
    if site:
        text += f'\n[exec]\nsite = "{site}"\n'
    if nodes:
        text += "\n[resources]\nnodes = [" + ", ".join(json.dumps(n) for n in nodes) + "]\n"
    (out / "run.toml").write_text(text)
    return out / "run.toml"
