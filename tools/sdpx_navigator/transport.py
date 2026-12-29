"""Time one fresh O(2) Skydive run or compare two runs with matched settings."""
from argparse import ArgumentParser
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib

KERNEL = Path(__file__).resolve().parents[1] / "sdpx_skydive"
sys.path.insert(0, str(KERNEL))
import timing

from bootlab.sdpx_memory import MEMBERS, NAMES
from bootlab.sdpx_o2 import require


def read(path):
    return json.loads(path.read_bytes())


def weights_digest(root, path):
    """Check recorded weights even when archiving to another machine."""
    require(path, "use fixed block weights")
    log = (root / "driver.log").read_text(encoding="utf-8")
    hashes = re.findall(r"block_timings from " + re.escape(path) + r" \(sha256 ([0-9a-f]{64})\)", log)
    require(len(hashes) == 1, "expected one recorded block weight hash for a fresh run")
    return hashes[0]


def measure(card, output):
    weights = tomllib.loads(card.read_text(encoding="utf-8"))["skydive"].get("block_timings")
    require(weights and Path(weights).is_absolute() and Path(weights).is_file(), "use fixed block weights")
    output.mkdir(parents=True)
    env = dict(os.environ, BOOTLAB_STAGE_TIMING="1", BOOTLAB_RUNS=str(output / "runs"))
    with (output / "run.log").open("x") as log:
        start = time.monotonic_ns()
        proc = subprocess.run([sys.executable, "-Bu", "-m", "bootlab.cli", "run", card],
                              stdout=log, stderr=subprocess.STDOUT, env=env)
        end = time.monotonic_ns()
    data = dict(code=proc.returncode, real=(end - start)*1e-9, start_ns=start, end_ns=end)
    (output / "measurement.json").write_text(json.dumps(data) + "\n")
    proc.check_returncode()
    result, = output.glob("runs/*/result.json")
    require(read(result)["status"] == "converged", f"check {result}")
    require(weights_digest(result.parent, weights) == hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
            "weights changed during measurement")
    end = result.parent / "endpoint"
    with (output / "audit.json").open("x") as audit:
        subprocess.run([sys.executable, KERNEL / "audit.py", end / "sdp/c", end / "out"], stdout=audit, check=True)
    return data


def stage(path):
    with path.open(encoding="utf-8") as log:
        row, = [json.loads(s.split(" ", 1)[1]) for s in log if s.startswith("BOOTLAB_STAGE_TIMING ")]
    timing.summarize(row)
    require(0 <= row["nested_input_mean_s"] <= row["input_mean_s"] < math.inf
            and 1 <= row["panels_mean"] < math.inf,
            "invalid SDP input timers")
    return row


def critical(folder, mode):
    """Estimate the critical worker. Parallel worker durations must never be summed."""
    panels = []
    for name in NAMES:
        r = read(folder / f"{name}.json")
        if mode == "files":
            p, = r["history"]
            parts = (r["setup_s"], p["build_s"], p["export_s"], 0.)
        else:
            parts = (r["setup_s"], r["build_s"], r["convert_s"], r["memory_s"])
        require(all(math.isfinite(v) and v >= 0 for v in parts), "invalid worker time")
        panels.append(parts)
    return dict(zip(("setup_s", "model_s", "format_s", "memfd_s"), max(panels, key=sum)))


def inspect(output, mode):
    measure = read(output / "measurement.json")
    audit = read(output / "audit.json")
    path, = output.glob("runs/*/solves.jsonl")
    root = path.parent
    report = read(root / "result.json")
    history = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    require(measure["code"] == 0 and report["status"] == "converged" and report["reason"] == "allowed"
            and audit["passed"] is True and history
            and report["steps"] == len(history) and history[-1]["verdict"] == "optimal"
            and report["versions"]["sdpx_transport"] == mode, "incomplete or mislabelled O(2) run")
    rows, files, counter = [], [], 0
    layout = read(root / ".sdpx-o2.json")["layout"]
    for i, entry in enumerate(history, 1):
        step = root / "steps" / str(i)
        folder = step / "generator"
        t = read(folder / "timing.json")
        s = stage(step / "dynamical_sdp.err")
        require(t["transport"] == mode and entry["step"] == i and entry["procs"] == s["ranks"]
                and entry["iterations"] - counter == s["iterations"] + (entry["verdict"] == "optimal"),
                f"unexpected step or update counts at {i}")
        counter = entry["iterations"]
        manifest = read(folder / "panels.json")
        require(manifest["layout"] == layout, f"layout changed at call {i}")
        panels = manifest["files"]
        require(set(panels) == set(NAMES) and all(set(p) == MEMBERS for p in panels.values()), "missing panel")
        require(all(re.fullmatch("[a-f0-9]{64}", h) for p in panels.values() for h in p.values()), "invalid digest")
        parts = [t[k] for k in ("generate_s", "prepare_s", "solve_s")] + [t.get("materialize_s", 0)]
        require(all(v >= 0 for v in parts) and math.fsum(parts) <= t["step_s"] < math.inf,
                f"invalid duration at call {i}")
        files.append(panels)
        rows.append(dict(step=i, updates=s["iterations"], generate_s=t["generate_s"], prepare_s=t["prepare_s"],
                         solve_s=t["solve_s"], materialize_s=t.get("materialize_s", 0), step_s=t["step_s"],
                         read_s=s["input_mean_s"], nested_read_s=s["nested_input_mean_s"], reads=s["panels_mean"],
                         **critical(folder, mode), **{f"inner_{k}": v for k, v in s["mean_s"].items()}))
    for name, digest in files[-1]["c"].items():
        with (root / "endpoint/sdp/c" / name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "endpoint differs from last center")
    totals = {k: math.fsum(v[k] for v in rows) for k in rows[0] if k != "step"}
    wall = measure["real"]
    phases = {k: totals[k] for k in ("generate_s", "prepare_s", "solve_s", "materialize_s")}
    phases["other_s"] = wall - math.fsum(phases.values())
    require(all(math.isfinite(v) and v >= 0 for v in phases.values()) and wall >= totals["step_s"] > 0,
            "invalid wall time")
    # The original weights can be outside the archived Run. Check the
    # driver's digest recorded when it actually copied them to scratch.
    card = tomllib.loads((root / "run.toml").read_text(encoding="utf-8"))
    weight_hash = weights_digest(root, card["skydive"].pop("block_timings", None))
    out = root / "endpoint/out"
    solution = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for pattern in ("x_*.txt", "y.txt", "X_matrix_*.txt", "Y_matrix_*.txt") for p in out.glob(pattern)}
    expected = {"y.txt"} | {f"x_{i}.txt" for i in range(34)} | {
        f"{var}_matrix_{i}.txt" for var in ("X", "Y") for i in range(67)
    }
    require(solution.keys() == expected, "incomplete O(2) endpoint solution")
    solution_hash = hashlib.sha256(json.dumps(solution, sort_keys=True).encode()).hexdigest()
    data = dict(wall_s=wall, phases_s=phases, percent={k: 100*v/wall for k, v in phases.items()},
                totals=totals, updates=int(totals["updates"]), node=history[0]["node"],
                weights_sha256=weight_hash, inputs=report["inputs"], solution_sha256=solution_hash,
                versions=report["versions"], endpoint=report["x"], gap=report["gap"])
    return data, history, files, rows, card


def require_same(first, second):
    """Compare the entire physical trajectory independently of the packaging of an SDP."""
    a, old, raw, _, ca = first
    b, new, direct, _, cb = second
    require(ca == cb and a["endpoint"] == b["endpoint"] and a["gap"] == b["gap"], "different cards or endpoints")
    for k in ("weights_sha256", "inputs", "solution_sha256"):
        require(a[k] == b[k], f"different {k}")
    for k in ("generator_sha256", "dynamical_sdp_sha256", "sdpx_switches_sha256", "sif_sha256"):
        require(re.fullmatch("[a-f0-9]{64}", a["versions"][k]) and a["versions"][k] == b["versions"][k],
                f"different or invalid {k}")
    for i, (r, s, p, q) in enumerate(zip(old, new, raw, direct, strict=True), 1):
        require(p == q, f"SDP contents differ at call {i}")
        for k in r.keys() | s.keys():
            if k not in ("node", "seconds"):
                require(k in r and k in s and r[k] == s[k], f"{k} differs at call {i}")


def compare(files_dir, memory_dir, csv_path=None):
    first = inspect(files_dir, "files")
    second = inspect(memory_dir, "memory")
    require_same(first, second)
    a, old, _, x, _ = first
    b, _, _, y, _ = second
    if csv_path:
        with csv_path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["transport", *x[0]])
            writer.writeheader()
            for label, rows in (("files", x), ("memory", y)):
                writer.writerows(dict(transport=label, **r) for r in rows)
    return dict(calls=len(old), identical_members=len(old)*len(NAMES)*len(MEMBERS),
                speedup=a["wall_s"]/b["wall_s"], files=a, memory=b)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    run = modes.add_parser("run")
    run.add_argument("card", type=Path)
    run.add_argument("output", type=Path)
    pair = modes.add_parser("compare")
    pair.add_argument("files", type=Path)
    pair.add_argument("memory", type=Path)
    pair.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        result = measure(args.card, args.output.absolute())
    else:
        result = compare(args.files, args.memory, args.csv)
    print(json.dumps(result, indent=2, allow_nan=False))
