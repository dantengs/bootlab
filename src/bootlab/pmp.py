"""The conversion layer's side of PMP generation: the generator's input (docs/en/interfaces.md section 6), the
generator's run, and the PMP of each point.

The generator is bt's scalars-3d-exec with the `pmp` subcommand. It reads each point's coordinates as bt's
Skydive does (to BigFloat 512, then to the bound's key), builds the blocks and writes the PMP json parts of
all the points into one shared directory, and one NUL-separated list of parts per point,
<out>/<name>/pmp.nsv. It runs in bootlab's image (site.toml sif), as the other programs do.
"""
import json
import re
import time
import os
import shutil
from contextlib import suppress
from pathlib import Path

from . import execute
from .inputs import Problem, resolve_spectrum
from .numbers import Num, dumps

_LABEL = re.compile(r"^(continuum|isolated)_(.+)_l(\d+)_([ud])(.+?)_mat_")
_WORKER_PROGRESS = re.compile(
    rb'\[[A-Z][a-z]{2} \d\d/\d\d/\d\d \d\d:\d\d:\d\d\] (?:'
    rb'(?:Deployed worker|Worker finished): \( ServiceId "[^"\r\n]+" , JobName "[^"\r\n]+" \)|'
    rb'Acquired worker: \(ServiceId "[^"\r\n]+",JobName "[^"\r\n]+",pid://[^\s(),]+\))')


def model_section(problem: Problem, model_file: Path, bits=None) -> dict:
    """bits: the precision of the call the PMP is for. Below the problem's (Problem.solver_precision, a mixed
    precision call) the generator works at it too, blocks and parts (blockPrecision; at most the problem's
    block_precision when it sets one); at the problem's precision the request is the one without bits."""
    n = problem.numerics
    out = {"name": "data", "file": str(model_file), "lambda": n["lambda"],
           "blockPreset": n.get("block_preset", "simpleboot")}
    if "block_precision" in n:
        out["blockPrecision"] = n["block_precision"]
    if bits is not None and bits < problem.solver_precision():
        out["blockPrecision"] = min(bits, n.get("block_precision", bits))
    if "spins" in n:
        out["spinList"] = n["spins"]
    return out


def request_data(problem: Problem, model_file: Path, points: dict, bits=None) -> dict:
    """points: name -> {coordinate: decimal string}, in problem.coords; bits: the call's precision (model_section)."""
    return {
        "model": model_section(problem, model_file, bits),
        "objective": problem.objective["kind"],
        "points": [{"name": name,
                    "coords": [Num(problem.fixed_coords[c] if c in problem.fixed_coords else p[c]) for c in problem.model_coords],
                    "spectrum": resolve_spectrum(problem, p)}
                   for name, p in points.items()],
    }


def write_request(problem: Problem, model_file: Path, points: dict, out: Path, blocks: Path, cores: int,
                  bits=None) -> Path:
    return save_request(request_data(problem, model_file, points, bits), out, blocks, cores)


def save_request(req: dict, out: Path, blocks: Path, cores: int) -> Path:
    """Both generators use the same paths and exact-number JSON encoding."""
    req = dict(req, out=str(out), blocks=str(blocks), cores=cores)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "request.json"
    path.write_text(dumps(req) + "\n")
    return path


def watched(request: Path, log: Path) -> list:
    """What a generator call changes while it works: its logs, its output directory, its block directory."""
    return [log.with_suffix(".out"), log.with_suffix(".err"), request.parent,
            Path(json.loads(request.read_text())["blocks"])]


def compact_generator_stderr(err: Path):
    """Replace only the routine worker lifecycle lines of a successful call with a count."""
    lines = err.read_bytes().splitlines(keepends=True)
    kept = [line for line in lines if not _WORKER_PROGRESS.fullmatch(line.rstrip(b"\r\n"))]
    omitted = len(lines) - len(kept)
    if omitted:
        pending = err.with_suffix(".err.new")
        with pending.open("wb") as out:
            out.write(f"pmp: {omitted} routine worker messages omitted\n".encode())
            out.writelines(kept)
        pending.replace(err)


def wait_generator(proc, request: Path, log: Path, stall_s: float, started: float, *, label="generator") -> float:
    """Wait with stderr intact, including for the watchdog. Keep every line if generation fails."""
    code = proc.wait() if stall_s is None else \
        execute.wait_watched(proc, watched(request, log), stall_s, label, log)
    seconds = time.time() - started
    err = log.with_suffix(".err")
    if code != 0:
        raise execute.StepFailed(f"{label} exit {code}; see {err}")
    with suppress(OSError):
        compact_generator_stderr(err)
    return seconds


def work_dir(scratch: Path, wide: bool) -> Path:
    """Wide tables and generated PMPs/SDPs do not share the ordinary scalar generator's directories."""
    return scratch / "wide" if wide else scratch


def distribution_config(site) -> dict:
    """Older site objects omit the optional distribution setting entirely."""
    return getattr(site, "generator_distribution", None) or {}


def generator_program(site, wide: bool) -> str:
    if not wide and (cfg := distribution_config(site)):
        return cfg["program"]
    return site.generator_wide if wide else site.generator


def generate(site, node, request: Path, log: Path, stall_s: float = None, *, wide: bool = False) -> float:
    """Run the chosen scalar generator in the image on the whole node (node 0 in a job of several nodes).
    Its workers share the container. stall_s: the call ends as failed when none of its logs, output and block
    directories changes for that long (execute.wait_watched). Returns its wall time."""
    if distribution_config(site):
        return generate_distributed(site, node, request, log, stall_s, wide=wide)
    program = generator_program(site, wide)
    if wide and program == site.generator:
        raise execute.StepFailed("site.toml generator_wide must name a wide scalar generator, not generator")
    label = f"wide scalar generator {program}" if wide else "generator"
    t = time.time()
    proc = execute.launch(site, node, [program, "pmp", request], 1, node.cores,
                          node.mem_mb - site.driver_reserve_mb, False, log, hosts=node.solo())
    return wait_generator(proc, request, log, stall_s, t, label=label)


def generate_distributed(site, node, request, log, stall_s, *, wide=False):
    """One global gen5 plan, with required worker nodes and shared published tables."""
    cfg = distribution_config(site)
    if wide:
        raise execute.StepFailed("distributed gen5 currently requires the ordinary precision path")
    if node.launcher == "local" or len(node.all_hosts) < 2 or not node.shared:
        raise execute.StepFailed("distributed gen5 requires a multi-node Slurm allocation and shared scratch")
    cores = cfg.get("cores_per_node", node.cores)
    if not isinstance(cores, int) or not 1 <= cores <= node.cores:
        raise execute.StepFailed("generator_distribution.cores_per_node exceeds allocated physical cores")
    program = cfg["program"]
    transport = Path(__file__).with_name("pmp_transport.py").resolve()
    context = request.with_name("distributed-context.json")
    # Do not round physical JSON numbers through Python float while changing
    # the resource count. The request writer emits exactly one cores field.
    raw, count = re.subn(r'("cores"\s*:\s*)\d+', lambda m: m[1] + str(cores), request.read_text())
    if count != 1:
        raise execute.StepFailed("distributed request must contain exactly one cores field")
    request.write_text(raw)
    env = {"SLURM_JOB_ID": os.environ["SLURM_JOB_ID"],
           "SLURM_JOB_NUM_NODES": str(len(node.all_hosts))}
    env.update(BOOTLAB_PMP_DISTRIBUTED="1", BOOTLAB_PMP_TRANSPORT=str(transport),
               BOOTLAB_PMP_CONTEXT=str(context), SLURM_NTASKS_PER_NODE=str(cores),
               SLURM_JOB_NODELIST=",".join(node.all_hosts), SLURMD_NODENAME=node.host)
    context.write_text(json.dumps(dict(hosts=node.all_hosts, cores=cores, env=env,
        sif=site.sif, binds=site.binds, python=site.python or os.sys.executable,
        apptainer=shutil.which("apptainer"), transport=str(transport),
        known_hosts=cfg.get("known_hosts", os.path.expanduser("~/.ssh/known_hosts")),
        mem_mb=node.mem_mb-site.driver_reserve_mb), indent=2) + "\n")
    context.chmod(0o600)
    argv = ["env", *(f"{k}={v}" for k, v in env.items()), '/usr/bin/python3', transport,
            '--inside', str(cores), context, program, "pmp", request]
    t = time.time()
    proc = execute.launch(site, node, argv, 1, cores,
                          node.mem_mb-site.driver_reserve_mb, False, log, hosts=node.solo())
    return wait_generator(proc, request, log, stall_s, t, label="distributed gen5")


def pmp_lists(out: Path, names) -> dict:
    """name -> the point's pmp.nsv, checking that every part it lists exists."""
    lists = {}
    for name in names:
        nsv = out / name / "pmp.nsv"
        missing = [p for p in nsv.read_text().split("\0") if p and not Path(p).exists()]
        if missing:
            raise execute.StepFailed(f"generator: {len(missing)} parts of {name} missing, e.g. {missing[0]}")
        lists[name] = nsv
    return lists


def labels(nsv: Path) -> list:
    """The constraint labels bt writes into part names (continuum_<channel>_l<spin>_<u|d><gap>_mat_...)."""
    out = []
    for p in nsv.read_text().split("\0"):
        name = Path(p).name
        if m := _LABEL.match(name):
            kind, channel, spin, rel, delta = m.groups()
            out.append({"part": name, "kind": kind, "channel": channel, "spin": int(spin),
                        "delta": delta, "relative_to_unitarity": rel == "u"})
    return out


def write_labels(pmp_dir: Path):
    """labels.json next to pmp_dir/pmp.nsv: the constraint of each part, for the EFM (docs/en/interfaces.md section 7)."""
    (pmp_dir / "labels.json").write_text(json.dumps(labels(pmp_dir / "pmp.nsv"), indent=1) + "\n")
