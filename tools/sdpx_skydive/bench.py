"""Run the fixed 512-bit O(2) comparison with precomputed SDPB 3.0sky inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import register
import timing

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bootlab.runtime_process import local_env
from bootlab.solver_defaults import DYNAMICAL_DEFAULTS, solver_defaults
from bootlab.solver_io import dynamical_argv, read_kv


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(program, paths, dest, external):
    solver = dict(solver_defaults(6), precision=512, dualityGapThreshold="1e-16",
                  primalErrorThreshold="1e-24", dualErrorThreshold="1e-24",
                  maxSharedMemory=4294967296, writeSolution="x,y,X,Y", verbosity="regular")
    state = dict(box_min=["0.50", "1.45"], box_max=["0.55", "1.60"], total_iterations=0,
                 gap_upper_limit="1e-3" if external else "1e-40")
    dynamic = dict(DYNAMICAL_DEFAULTS, externalParamInfinitestimal="1e-30")
    args = dynamical_argv(program, paths[0], dest / "neighbors.nsv", dest / "out",
                          dest / "ck", solver, dynamic, state)
    return list(map(str, args))


def inputs(paths):
    manifests = []
    counts = []
    for folder in paths:
        control = folder / "control.json"
        count = json.loads(control.read_bytes())["num_blocks"]
        counts.append(count)
        files = [control, folder / "objectives.json"]
        for i in range(count):
            files.extend([folder / f"block_info_{i}.json", folder / f"block_data_{i}.json"])
        manifests.append({f.name: sha(f) for f in files})
    if min(counts) <= 0 or len(set(counts)) != 1:
        raise ValueError("inconsistent block counts")
    for i in range(counts[0]):
        if len({m[f"block_info_{i}.json"] for m in manifests}) != 1:
            raise ValueError(f"mismatched block metadata in block {i}")
    return counts[0], manifests


def run(args):
    source, dest, program = args.data.resolve(), args.dest.resolve(), args.binary.resolve(strict=True)
    paths = [source / name for name in ("c", "plus_0", "plus_1")]
    if args.ranks < 1 or dest.exists() or args.dest.is_symlink() or dest.is_relative_to(source):
        raise ValueError("choose a positive rank count and a new output directory outside the input")
    digest = sha(program)
    build = register.check_build({"binds": [str(program.parent)]}, program, digest)
    switches = register.switches(args.mode, *build)
    switches["BOOTLAB_STAGE_TIMING"] = "1"
    if args.verify_q:
        if switches.get("BOOTLAB_SCHUR_Q") != "1":
            raise ValueError("--verify-q requires a mode that enables Schur Q")
        switches["BOOTLAB_SCHUR_VERIFY"] = "1"
    count, manifests = inputs(paths)
    weights = args.weights or paths[0] / "block_timings"
    costs = weights.read_text().split() if weights.is_file() else []
    if len(costs) != count or not all(re.fullmatch("[0-9]+", cost) for cost in costs):
        raise ValueError("provide a common block_timings file with one cost per block")
    dest.mkdir(parents=True)
    (dest / "ck").mkdir()
    frozen = dest / "ck/block_timings"
    shutil.copyfile(weights, frozen)
    (dest / "neighbors.nsv").write_bytes(b"".join(os.fsencode(p) + b"\0" for p in paths[1:]))

    default = ("BOOTLAB_SDPX_", "BOOTLAB_SCHUR_", "BOOTLAB_OPT_", "BOOTLAB_PC_",
               "BOOTLAB_PAIR_", "BOOTLAB_X_", "BOOTLAB_XY_", "BOOTLAB_STEP_", "BOOTLAB_STAGE_")
    env = local_env()
    for key in list(env):
        if key.removeprefix("APPTAINERENV_").removeprefix("SINGULARITYENV_").startswith(default):
            del env[key]
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.update(switches)
    cmd = []
    if args.image:
        cmd = ["apptainer", "exec", "--bind", f"{source}:{source}:ro", "--bind", str(dest),
               "--bind", f"{program}:{program}:ro", str(args.image.resolve(strict=True))]
        env.update({"APPTAINERENV_" + k: v for k, v in switches.items()})
    cmd += ["mpirun", "-n", str(args.ranks), *args.mpi_arg]
    cmd += command(program, paths, dest, args.first_update)
    meta = dict(argv=cmd, mode=args.mode, switches=switches, ranks=args.ranks, binary_sha256=digest,
                inputs=manifests, weights_sha256=sha(frozen), first_update=args.first_update)
    receipt = dest / "benchmark.json"
    receipt.write_text(json.dumps(meta, indent=2) + "\n")
    with (dest / "solver.log").open("x") as log:
        start = time.monotonic()
        process = subprocess.run(cmd, cwd=dest, env=env, stdout=log, stderr=subprocess.STDOUT)
        meta.update(exit=process.returncode, elapsed_s=time.monotonic() - start)
    receipt.write_text(json.dumps(meta, indent=2) + "\n")
    process.check_returncode()
    out = dest / "out"
    reason = read_kv(out / "out.txt")["terminateReason"]
    expected = "met criteria to update sdp input files" if args.first_update else "found primal-dual optimal solution"
    if reason != expected:
        raise ValueError(f"unexpected termination: {reason}")
    rows = json.loads((out / "iterations.json").read_bytes())
    text = (dest / "solver.log").read_text()
    records = re.findall("^BOOTLAB_STAGE_TIMING (.+)$", text, re.M)
    if len(records) != 1:
        raise ValueError("expected exactly one stage record")
    stats = timing.summarize(json.loads(records[0]))
    if stats["iterations"] != len(rows) or stats["ranks"] != args.ranks:
        raise ValueError("timings disagree with the solver output")
    if args.verify_q:
        checks = re.findall(r"^BOOTLAB_SCHUR .*?q_entries=(\d+) q_verified=(\d+)", text, re.M)
        if len(checks) != 1 or not int(checks[0][0]) or checks[0][0] != checks[0][1]:
            raise ValueError("Q verification was skipped or incomplete")
    meta.update(reason=reason, timing=stats, iter_ms=1000 * sum(r["iter_time"] for r in rows) / len(rows))
    receipt.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{args.mode}  {len(rows)} updates  {meta['iter_ms']:.3f} ms/update  {reason}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="directory containing c, plus_0 and plus_1")
    cli.add_argument("binary", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--mode", required=True, choices=register.MODES)
    cli.add_argument("--ranks", type=int, default=1)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--image", type=Path)
    cli.add_argument("--mpi-arg", action="append", default=[])
    cli.add_argument("--first-update", action="store_true")
    cli.add_argument("--verify-q", action="store_true")
    try:
        run(cli.parse_args())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
