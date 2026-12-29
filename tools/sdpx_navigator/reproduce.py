"""Reproduce the 18 Lambda-11 runs, including eight independent point solves at search coordinates."""
import argparse
import json
import subprocess
import sys
from argparse import Namespace
from decimal import Decimal
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program")
    parser.add_argument("--sha256")
    parser.add_argument("--verify", action="store_true", help="check a completed suite offline without running SDPX")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.absolute()
    if args.verify:
        from bootlab.sdpx_navigator import digests, options as settings, validate
    else:
        if not args.program or not args.sha256:
            parser.error("provide --program and --sha256 to run the suite")
        dest.mkdir(parents=True)
    runs, differences = {}, {}

    def run(name, mode, *options, vector=False):
        folder = dest / name
        cmd = [sys.executable, "-m", "bootlab.cli", "navigator", mode, "--program", args.program,
               "--sha256", args.sha256, "--threads", str(args.threads), "--output", str(folder), *options]
        if vector:
            cmd.append("--vector-only")
        if not args.verify:
            print(name, flush=True)
            with (dest / f"{name}.log").open("x") as log:
                subprocess.run(cmd, check=True, stdout=log)
        record = json.loads((folder / "run.json").read_bytes())
        report = json.loads((folder / "result.json").read_bytes())
        if record["verified"] is not True or record["schema"] != "bootlab.sdpx-o2/1":
            raise ValueError(name)
        if args.verify:
            def value(key):
                return options[options.index(key) + 1] if key in options else None
            requested = settings(Namespace(mode=mode, cutoff=11, threads=record["settings"]["threads"],
                                           vector_only=vector, strict="--strict" in options, phi=value("--phi"),
                                           singlet=value("--singlet"), outside=value("--outside")))
            if (record["files"] != digests(folder) or record["settings"] != requested
                    or validate(folder, report, **requested) != record["summary"]):
                raise ValueError(f"invalid receipts for {name}")
        runs[name] = record["summary"]
        return report["history"]

    def cold(name, row, vector=False):
        phi, singlet = row["point"]
        solved, = run(name, "point", "--strict", "--phi", phi, "--singlet", singlet, vector=vector)
        delta = abs(Decimal(solved["dual_objective"]) - Decimal(row["dual_objective"]))
        if solved["point"] != row["point"] or solved["nav"] * row["nav"] <= 0 or delta >= Decimal("1e-15"):
            raise ValueError(f"{name}: cold and search solves disagree")
        differences[name] = str(delta)

    run("mixed-point", "point")
    run("vector-point", "point", vector=True)
    run("gff-point", "point", "--phi", "0.6", "--singlet", "1.2", vector=True)
    run("mixed-check", "check")
    run("mixed-taylor", "taylor")
    profile = run("mixed-profile", "profile")
    center = run("mixed-center", "center")
    cold("cold-start-point", center[0])
    cold("cold-end-point", center[-1])
    for key, prefix, extra in (("mixed-slice", "mixed", []), ("vector-slice", "vector", []),
                               ("mixed-lower", "lower", ["--singlet", "1.50", "--outside", "1.49"])):
        vector = prefix == "vector"
        history = run(key, "slice", *extra, vector=vector)
        for label, row in zip(("in", "out"), history[-2:], strict=True):
            cold(f"{prefix}-{label}-point", row, vector)
    if (any(runs[key]["side"] != "inside" for key in ("mixed-point", "vector-point", "gff-point"))
            or center[0]["nav"] <= 0 or runs["mixed-center"]["used_reference"]
            or [r["nav"] > 0 for r in profile] != [True, False, False, True, True]):
        raise ValueError("unexpected reference signs or search fallback")
    result = dict(runs=runs, cold_difference=differences, evaluations=sum(r["evaluations"] for r in runs.values()))
    if args.verify:
        if result != json.loads((dest / "verification.json").read_bytes()):
            raise ValueError("suite summary changed")
    else:
        (dest / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Checked {len(runs)} runs, {result['evaluations']} evaluations, {len(differences)} cold comparisons.")


if __name__ == "__main__":
    main()
