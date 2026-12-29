"""Recheck a BootLab trace offline. Optionally repeat selected witnesses in separate cold solves."""
from argparse import ArgumentParser, Namespace
from decimal import Decimal
import json
from pathlib import Path
import re

from bootlab import sdpx_navigator as nav, sdpx_trace as trace
from bootlab.sdpx_o2 import AXES, CUTOFFS, executable, require


def check(folder):
    def load(name):
        return json.loads((folder / name).read_bytes())

    run = load("run.json")
    require(run["schema"] == "bootlab.sdpx-o2/1" and run["verified"] is True, "unverified invocation")
    require(re.fullmatch("[a-f0-9]{64}", run["sha256"]), "invalid program digest")
    require(nav.digests(folder) == run["files"], "changed files")
    cfg = run["settings"]
    require(cfg["cutoff"] in CUTOFFS and type(cfg["vector"]) is bool, "invalid model")
    seed = cfg["seed"] or [None, None]
    args = Namespace(mode="trace", cutoff=cfg["cutoff"], vector_only=cfg["vector"], threads=cfg["threads"],
                     strict=False, outside=None, phi=seed[0], singlet=seed[1], max_phi=str(cfg["max_phi"]),
                     direction=cfg["direction"], arc_steps=cfg["arc_steps"], prediction=cfg["prediction"],
                     cheb_nodes=cfg["cheb_nodes"], wide=cfg.get("wide"))
    require(nav.options(args) == cfg, "invalid archived settings")
    cmd = load("argv.json")
    require(cmd[:-2] == trace.command(run["program"], cfg) and cmd[-2] == "--result"
            and Path(cmd[-1]).name == "result.json", "trace command changed")
    summary, arc = trace.validate(load("result.json"), cfg)
    summary["native_exit"] = 0 if summary["closed"] else 2
    require(summary == run["summary"] and load("arc.json") == dict(
        axes=AXES, status=summary["status"], closed=summary["closed"], points=arc), "derived result changed")
    return summary


def cold_pairs(folder, dest, program=None, sha256=None, threads=1):
    """Use the first, leftmost sampled and last points. Never execute an archived command."""
    run = json.loads((folder / "run.json").read_bytes())
    cfg = run["settings"]
    arc = json.loads((folder / "arc.json").read_bytes())["points"]
    indices = {0, min(range(len(arc)), key=lambda i: Decimal(arc[i]["point"][0])), len(arc) - 1}
    if program is not None:
        require(not dest.resolve().is_relative_to(folder.resolve()), "keep cold solves outside the trace")
        require(threads > 0 and sha256 == run["sha256"], "expected the same pinned trace executable")
        executable(program, sha256)
        dest.mkdir(parents=True)
    differences = {}
    for index in sorted(indices):
        for side in ("inside", "outside"):
            witness = arc[index][side]
            key = f"{index}_{side}"
            point = dest / key
            phi, singlet = witness["point"]
            settings = Namespace(mode="point", program=program, sha256=sha256, site=None, output=point,
                                 cutoff=cfg["cutoff"], vector_only=cfg["vector"], threads=threads,
                                 strict=True, outside=None, phi=phi, singlet=singlet)
            if program is not None:
                nav.run(settings, quiet=True)
            record = json.loads((point / "run.json").read_bytes())
            settings.threads = record["settings"]["threads"]
            expected = nav.options(settings)
            require(record["schema"] == "bootlab.sdpx-o2/1" and record["verified"] is True
                    and record["settings"] == expected and record["sha256"] == run["sha256"]
                    and record["files"] == nav.digests(point), f"invalid cold receipt {key}")
            report = json.loads((point / "result.json").read_bytes())
            solved = nav.validate(point, report, **expected)
            delta = abs(Decimal(solved["navigator"]) - Decimal(witness["navigator"]))
            require(solved == record["summary"] and solved["point"] == witness["point"] and solved["side"] == side
                    and delta < Decimal("1e-15"), f"cold comparison failed at {key}")
            differences[key] = str(delta)
    return differences


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cold", type=Path, help="check existing cold solves or generate them with --program and --sha256")
    parser.add_argument("--program")
    parser.add_argument("--sha256")
    parser.add_argument("--threads", type=int, default=1)
    opts = parser.parse_args()
    if (opts.program is None) != (opts.sha256 is None) or (opts.program is not None and opts.cold is None):
        parser.error("running cold solves needs --cold, --program and --sha256")
    result = check(opts.folder)
    if opts.cold is not None:
        result["cold_difference"] = cold_pairs(opts.folder, opts.cold, opts.program, opts.sha256, opts.threads)
    print(json.dumps(result, indent=2))
