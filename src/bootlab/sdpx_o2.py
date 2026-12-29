"""Contracts shared by the O(2) SDPX navigator and the sampled Skydive generator."""
import json
import os
import subprocess
from decimal import Context, Decimal, InvalidOperation, localcontext
from pathlib import Path

from .builtin import file_sha256
from .runtime_process import local_env

AXES = ["Delta_phi", "Delta_s"]
REFERENCE = ["0.519088", "1.51136"]
CUTOFFS = {11: (14, 12), 19: (20, 24), 27: (26, 30)}


def require(ok, reason):
    if not ok:
        raise ValueError(f"SDPX O(2): {reason}")


def number(value):
    require(type(value) in (int, str), "expected an integer or decimal string")
    try:
        x = Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"SDPX O(2): invalid number {value!r}") from None
    require(x.is_finite(), "nonfinite number")
    return x


def validate_point(point, vector=False):
    require(len(point) == 2, "expected Delta_phi, Delta_s")
    phi, singlet = map(number, point)
    # SDPX checks this domain in the binary64 scan coordinates, even in exact point mode.
    require(0.5 < float(phi) < float(singlet) < 3, "expected 1/2 < Delta_phi < Delta_s < 3")


def cold_difference(a, b, label):
    """Compare before rounding, then keep the original 28-digit receipt format."""
    with localcontext(Context(prec=185)) as ctx:
        error = abs(number(a) - number(b))
        require(error < Decimal("1e-15"), f"cold comparison failed at {label}")
        ctx.prec = 28
        return str(+error)


def executable(program, sha256):
    path = Path(program or "")
    require(path.is_absolute() and path.is_file() and os.access(path, os.X_OK),
            "expected an executable absolute host path")
    require(file_sha256(path) == sha256, f"wrong sha256 for {path}")
    return str(path)


def generator_env():
    return dict(local_env(), SLURM_NTASKS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")


def generator(site):
    gen = site.generators.get("sdpx-o2", {})
    if not isinstance(gen, dict) or set(gen) - {"transport", "execution", "checkpoint_stride"} != {"program", "sha256"}:
        raise SystemExit("configure program and sha256 in site.toml [generators.sdpx-o2]")
    if gen.get("transport", "files") not in ("files", "memory"):
        raise SystemExit("SDPX transport must be files or memory")
    mode = gen.get("execution", "process")
    stride = gen.get("checkpoint_stride", 1)
    if mode not in ("process", "mpi", "state", "resident"):
        raise SystemExit("SDPX execution must be process, mpi, state or resident")
    if mode != "process" and gen.get("transport") != "memory":
        raise SystemExit("SDPX sessions require memory transport")
    if type(stride) is not int or stride < 1 or (stride != 1 and mode not in ("state", "resident")):
        raise SystemExit("positive checkpoint_stride required, use state or resident for values above 1")
    try:
        executable(gen["program"], gen["sha256"])
    except (OSError, ValueError, TypeError) as exc:
        raise SystemExit(str(exc)) from exc
    return dict(gen)


def tolerances(mode, strict=False):
    if mode in ("check", "taylor", "left"):
        return "1e-24", "1e-31"
    return ("1e-20", "1e-28") if strict else ("1e-16", "1e-24")


def command(program, threads, cutoff, vector=False, mode="point", strict=False):
    require(threads > 0, "threads must be positive")
    gap, feas = tolerances(mode, strict)
    return [program, "--lambda", str(cutoff), "--threads", str(threads), "--precision", "512",
            "--no-cascade", "--cheb-nodes", "0", "--tol-gap", gap, "--tol-feas", feas,
            *(["--vector-only"] if vector else [])]


def launch(args, log, stall=None, *, exit_codes=(0,)):
    """SDPX owns the thread pool. It must never inherit an MPI world from the driver."""
    env = generator_env()
    out, err = log.with_suffix(".out"), log.with_suffix(".err")
    with out.open("wb") as stdout, err.open("wb") as stderr:
        with subprocess.Popen(args, env=env, stdout=stdout, stderr=stderr) as proc:
            if stall is None:
                code = proc.wait()
            else:
                from .execute import wait_watched
                export = Path(args[args.index("--export") + 1])
                code = wait_watched(proc, [out, err, export.parent, export], stall, "SDPX generator", log)
    require(code in exit_codes, f"exit {code}, see {err}")
    return code


def block_count(cutoff, vector):
    # S has even spins, T and A split all spins, V has all spins, and
    # the isolated operators share one constant block.
    spin = CUTOFFS[cutoff][1]
    return spin // 2 + 1 + (1 if vector else 2) * (spin + 1) + 1


def check_model(report, cutoff, vector):
    require(report["schema"] == "sdpx.benchmark.v1" and report["benchmark"] == "pmp_o2_3d" and
            report.get("bound", "navigator") == report["variant"] == "navigator" and report["precision"] == 512 and
            report["lambda"] == cutoff and (report["k_max"], report["l_max"]) == CUTOFFS[cutoff] and
            report["fields"] == ("phi" if vector else "phi,s") and report["axes"] == AXES and
            report["sigma_anchor"] == [0.515, 1.508], "wrong model, cutoffs, axes or normalization")
    require(report["evaluations"] == len(report["history"]) > 0, "incomplete evaluation history")
    # Each continuum block has two parities. The isolated block has one.
    expected = 2 * block_count(cutoff, vector) - 1
    require(all(row.get("sampled") == expected for row in report["history"]), "wrong sampled block count")


def check_export(path, report, point, vector=False):
    meta = json.loads(Path(str(path) + ".bench.json").read_bytes())
    row, = report["history"]
    require(meta["schema"] == "sdpx.benchmark.input.v1" and meta["vector_only"] is vector and
            (meta["value_factor"], meta["value_offset"]) == (1, 0) and
            all(meta[key] == report[key] for key in ("benchmark", "bound", "variant", "lambda", "precision")) and
            meta["point"] == row["point"] and meta["objective_offset"] == row["objective_offset"] and
            file_sha256(path) == meta["sha256"], "export does not match the report")
    require(len(meta["point"]) == len(point) == 2 and
            all(abs(number(a) - number(b)) < Decimal("1e-151") for a, b in zip(meta["point"], point)),
            "export is for another point")
    return meta
