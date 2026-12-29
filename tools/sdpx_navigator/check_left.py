"""Verify a complete 'navigator left' directory without executing an archived command."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import re

from bootlab import sdpx_left as left, sdpx_navigator as nav, sdpx_o2 as o2
from bootlab.sdpx_o2 import require


def check(folder):
    run = left.read(folder / "run.json")
    require(run["schema"] == "bootlab.sdpx-o2/1" and run["verified"] is True and
            re.fullmatch("[a-f0-9]{64}", run["sha256"]), "unverified invocation")
    require(nav.digests(folder) == run["files"], "changed files")
    cfg = run["settings"]
    require(cfg["mode"] == "left" and cfg["vector"] is False and cfg["cutoff"] in o2.CUTOFFS and
            type(cfg["threads"]) is int and cfg["strict"] is False and cfg["outside"] is None, "invalid settings")
    o2.validate_point(cfg["point"])
    expected = o2.command(run["program"], cfg["threads"], cfg["cutoff"], mode="left")
    args = left.read(folder / "argv.json")
    require(args[:-1] == expected + ["--mode", "oracle", "--result"] and Path(args[-1]).name == "result.json",
            "changed search command")
    summary = left.validate(folder, left.read(folder / "result.json"), cfg)
    elapsed = run["summary"]["search_seconds"]
    require(0 < elapsed <= run["wall_seconds"] and math.isfinite(run["wall_seconds"]) and
            dict(summary, search_seconds=elapsed) == run["summary"], "changed search summary")
    return run["summary"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", action="store_true", help="print the verified Delta_phi and Delta_s for trace")
    args = parser.parse_args()
    try:
        summary = check(args.folder)
        if args.seed:
            print(*summary["point"])
        else:
            print(json.dumps(summary, indent=2))
    except (OSError, KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
        raise SystemExit(f"Validation failed: {exc}") from exc
