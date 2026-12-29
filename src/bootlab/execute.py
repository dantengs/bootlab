"""Execution entry points for drivers, trials and site tooling.

This module resolves installation settings and coordinates program launches,
conversion waves and copies. Low-level operations are re-exported here so
existing callers can keep using the same entry points. The orchestration
uses these names at call time, including trial overrides of srun_argv.

Slurm steps run with their cores and memory given explicitly (docs/en/interfaces.md
section 8; concurrent steps need --mem).
"""
import json
import os
import secrets
import shlex
import shutil
import socket
import subprocess
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import runtime_site, runtime_transfer, solver_io
from .checkpoint_store import CheckpointStore, RANK_FILE, check_hard_links, kept_layout, rank_files, wait_present
from .errors import SolverFormatError, StepFailed
from .layout import node_type_of
from .solver_modes import beta_option_errors, require_beta_program
from .runtime_hosts import (
    NET_KINDS, RUNS_NET_SCRIPT, _ADDRESSES, apply_env, choose_scratch, clear, copy_address, ib_address, net_env,
    net_report, on_host, on_hosts, probe_dirs, remote_argv, runs_measured_note, runs_network, runs_network_lines,
    scratch_candidates, srun_light, ssh_argv, clear_remote, prepare_scratch, scratch_guard,
)
from .runtime_hosts import clear as discard_step
from .runtime_process import (
    LOCAL_UNSET, NODE_MPIRUN, active_step, descendants, end_trees, group_alive, job_cgroup, job_cgroup_of,
    last_change, local_argv, local_env, node_used_mb, now, running, scope_cgroup, scope_memory, solver_ranks, srun_argv,
    srun_steps, start, step_memory, tree_memory_mb, wait_all, wait_up_to, write_rankfile,
    conversion_step, driver_running, driver_stat,
)
from .runtime_site import (
    LAUNCHERS, RANK_ENV, Node, Site, alloc_mem_mb, job_hosts, job_mem_mb, job_seconds_left, local_mem_mb,
    physical_cpus, site_launcher, with_binds,
)
from .runtime_transfer import (
    RECEIVE, _close_copy, _copy_error, _copy_process, _copy_tail, finish_streams, remote_tar, small_tar, stream,
    tar_argv,
)
# The status table and all terminateReason handling live in solver_io.
from .solver_io import (
    call_iterations, flag, read_ext_step_plus, step_stdout_fields,
    DUAL_FEASIBLE, FEASIBLE_JUMPS, OPTIMAL, PRIMAL_DUAL_OPTIMAL, PRIMAL_FEASIBLE, STALLED, STEPPED, UNFINISHED,
    Dive, _KV, classify, finite_values, read_kv, read_matrix, sdp_size,
)

REPO = Path(__file__).resolve().parents[2]


def install_config(root: Path = None) -> dict:
    return runtime_site.read_install_config(root or REPO)


def install_runs(root: Path = None) -> str:
    """The installation's runs directory before any site: $BOOTLAB_RUNS, bootlab.toml's runs, <install root>/runs
    (site_paths without the site's own runs). probe plan measures the shared file system there by default."""
    root = root or REPO
    return os.environ.get("BOOTLAB_RUNS") or install_config(root).get("runs") or str(root / "runs")


def site_name(run_exec: dict, root: Path = None) -> str:
    """run.toml [exec] site, else bootlab.toml's site."""
    name = run_exec.get("site") or install_config(root).get("site")
    if not name:
        raise SystemExit("no site: run.toml [exec] site, or site in <install root>/bootlab.toml")
    return name


def site_paths(s: dict, root: Path = None) -> dict:
    root = root or REPO
    return runtime_site.resolve_site_paths(s, root, install_config(root))


def load_site(name: str, root: Path = None) -> Site:
    root = root or REPO
    d = root / "sites" / name
    with open(d / "site.toml", "rb") as f:
        s = site_paths(tomllib.load(f), root)
    return runtime_site.configured_site(name, d, s)


LOCK = None   # the local driver's lock file, open while it runs


def local_lock(runs: Path, what: str):
    """One local run on this machine at a time: an exclusive flock on
    <runs>/.local.lock, held while the driver lives; its text names what holds it."""
    import fcntl
    global LOCK
    runs.mkdir(parents=True, exist_ok=True)
    f = open(runs / ".local.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        held = f.read().strip()
        f.close()
        raise SystemExit(f"another local run holds {runs / '.local.lock'}: {held}")
    f.seek(0)
    f.truncate()
    f.write(f"{what} pid {os.getpid()} since {now()}\n")
    f.flush()
    LOCK = f


def write_driver_pid(run_dir: Path):
    """<run dir>/driver.pid: the driver's process group (bootlab submit starts it with setsid), for bootlab stop
    and for a resume to see that no driver of the run still lives."""
    if LOCK:
        LOCK.write(f"run directory {run_dir.resolve()}\n")
        LOCK.flush()
    identity = driver_stat(Path("/proc/self"))
    (run_dir / "driver.pid").write_text(json.dumps({"pid": os.getpid(), "pgid": os.getpgid(0),
                                                    "host": socket.gethostname().split(".")[0], "start": now(),
                                                    "starttime": identity[1] if identity else None}) + "\n")


def lock_holder(runs: Path):
    """What holds <runs>/.local.lock now, or None (bootlab submit looks before it starts a driver)."""
    import fcntl
    f = runs / ".local.lock"
    if not f.exists():
        return None
    with open(f, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.seek(0)
            return fh.read().strip() or "a local run"
        fcntl.flock(fh, fcntl.LOCK_UN)
    return None


def launch(site: Site, node: Node, argv: list, ntasks: int, cpus: int, mem_mb: int, mpi: bool, log: Path,
           container: bool = True, hosts: list = None, cores: list = None, wrap: list = None) -> subprocess.Popen:
    """Start one program of a step: srun (srun_argv, unchanged) or, local, on cores (default the first
    ntasks x cpus physical cores); wrap goes before a local command (systemd-run's scope)."""
    if node.launcher != "local":
        return start(srun_argv(site, argv, ntasks, cpus, mem_mb, mpi, container, hosts), log)
    if not container:
        raise SystemExit("local mode runs only the image's programs")
    use = cores if cores is not None else node.cpus[:ntasks * cpus]
    env = local_env()
    if not mpi:    # the generator: Hyperion asks scontrol (the image's stand-in) for $SLURM_JOB_NODELIST's hosts
        env["SLURM_JOB_NODELIST"] = node.host
    rankfile = write_rankfile(log.with_suffix(".rankfile"), use) if mpi else None
    return start((wrap or []) + local_argv(site, argv, use, mpi, rankfile), log, env=env)


class Stalled(StepFailed):
    """A program that stopped writing anything (wait_watched): the run ends as unfinished, its checkpoint intact, a
    resume starts the step again (as after maxRuntime or SIGTERM)."""


STALL_POLL_SECONDS = 30
STALL_GRACE_SECONDS = 60


def wait_watched(proc: subprocess.Popen, watch: list, stall_s: float, what: str, log: Path,
                 poll: float = None) -> int:
    """proc's exit code, or Stalled when none of `watch` (its logs, its output directories) has changed for
    stall_s seconds: the program is ended (SIGTERM, then SIGKILL after STALL_GRACE_SECONDS; for srun that ends
    the step) and the error gives the last lines of its log.err. A program that hangs without a word (the
    generator in its parts stage once: 1 h 48 min until the job's time limit) ends the run as unfinished
    instead of holding the node (an abnormal result ends the run; no retry)."""
    start = time.time()
    while True:
        code = proc.poll()
        if code is not None:
            return code
        quiet = time.time() - max(last_change(watch), start)
        if quiet > stall_s:
            proc.terminate()
            try:
                proc.wait(STALL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            err = log.with_suffix(".err")
            tail = [l.strip()[:200] for l in err.read_text(errors="replace").splitlines() if l.strip()][-5:] if err.exists() else []
            raise Stalled(f"{what} stalled after {quiet:.0f} s without output (limit {stall_s:.0f} s); "
                          f"its last lines: {' | '.join(tail) or 'none'}")
        code = wait_up_to(proc, min(poll or STALL_POLL_SECONDS, stall_s - quiet))
        if code is not None:
            return code


# A step whose memory that --mem pressure cannot reclaim passes this share of its --mem is cancelled:
# pmp2sdp given too little memory stalls instead of failing, so a wave must fail at once.
MEMORY_WATCH = 0.95
SAMPLE_SECONDS = 0.2


def build_sdps(site: Site, node: Node, pmps: dict, sdp_root: Path, precision: int, log_dir: Path, instances: int,
               procs: int, program: str = None):
    """pmp2sdp (site.pmp2sdp, or program: a built-in model's generator names its own, interfaces section 19) for each
    named PMP (its pmp.nsv), `instances` at a time with `procs` processes each, each step
    with --mem = (node memory - driver reserve) / instances.

    While a wave runs, the steps' cgroups are read every SAMPLE_SECONDS. Returns (name -> SDP directory,
    waves): for each wave its names, held_mb (the most one of its steps held that --mem pressure cannot
    reclaim), cgroup_peak_mb (the largest memory.peak of one step) and node_mb (the node's MemTotal -
    MemAvailable above its level before the wave). A step holding more than MEMORY_WATCH of its --mem is
    cancelled with its whole wave, and the step fails; so does a pmp2sdp that exits non-zero.

    Where the steps' cgroups cannot be read (cgroup v1, another layout: an external boundary) there is no
    watchdog: the wave's "watchdog" is false and held_mb is node_mb, the node's MemTotal - MemAvailable rise."""
    if type(instances) is not int or instances < 1 or node.mem_mb - site.driver_reserve_mb < instances:
        raise StepFailed("pmp2sdp: no positive instance count and memory share")
    if node.launcher == "local":
        return build_sdps_local(site, node, pmps, sdp_root, precision, log_dir, instances, procs, program)
    mem = (node.mem_mb - site.driver_reserve_mb) // instances
    try:
        job = job_cgroup()
        job = job if job.is_dir() else None
    except (OSError, IndexError, StopIteration, ValueError):
        job = None
    names = list(pmps)
    sdps, failed, waves = {}, [], []
    for i in range(0, len(names), instances):
        batch = names[i:i + instances]
        before, base = (srun_steps(job) if job else set()), node_used_mb()
        running = {}
        commands, owned = set(), set()
        for name in batch:
            sdps[name] = sdp_root / name
            argv = [program or site.pmp2sdp, "--precision", precision, "--input", pmps[name], "--output", sdps[name]]
            commands.add((os.path.basename(argv[0]), *map(str, argv[1:])))
            running[name] = start(srun_argv(site, argv, procs, 1, mem, mpi=True, hosts=node.solo()),
                                  log_dir / f"pmp2sdp-{name}")
        wave = {"names": batch, "held_mb": 0.0, "cgroup_peak_mb": 0.0, "node_mb": 0.0}
        over = None
        while over is None and (active := active_step(running)) is not None:
            for d in (srun_steps(job) - before if job else ()):
                if d not in owned:
                    if not conversion_step(d, commands):
                        continue
                    owned.add(d)
                try:
                    held, peak, limit = step_memory(d)
                except (OSError, KeyError, ValueError):      # the step ending as it is read
                    continue
                wave["held_mb"] = max(wave["held_mb"], held)
                wave["cgroup_peak_mb"] = max(wave["cgroup_peak_mb"], peak)
                if limit and held > MEMORY_WATCH * limit:
                    over = f"{d.name} held {held:.0f} MB of its {limit:.0f} MB"
            wave["node_mb"] = max(wave["node_mb"], node_used_mb() - base)
            if over is None:
                wait_up_to(active, SAMPLE_SECONDS)
        if over:
            for d in owned & srun_steps(job):
                subprocess.run(["scancel", f"{os.environ['SLURM_JOB_ID']}.{d.name[5:]}"])
            if len(owned) < len(batch):
                # Launchers without ranks yet are ours only by process handle.
                for child in running.values():
                    if child.poll() is None:
                        child.terminate()
            wait_all(running)
            raise StepFailed(f"pmp2sdp {', '.join(batch)}: {over}; the wave was cancelled (an instance needs "
                             f"more memory than its share)")
        failed += [f"{n} exit {c}" for n, c in wait_all(running).items() if c != 0]
        if job is None or wave["held_mb"] == 0:      # no cgroup read: the node's measure stands for the step's
            wave.update({"held_mb": wave["node_mb"], "watchdog": False})
        waves.append({**wave, **{k: round(wave[k]) for k in ("held_mb", "cgroup_peak_mb", "node_mb")}})
    if failed:
        raise StepFailed("pmp2sdp " + ", ".join(failed))
    return sdps, waves


def build_sdps_local(site: Site, node: Node, pmps: dict, sdp_root: Path, precision: int, log_dir: Path,
                     instances: int, procs: int, program: str = None):
    """build_sdps on a machine without Slurm: the instances of a wave on disjoint physical cores; the
    watchdog reads each instance's process tree (tree_memory_mb) or, with memory_guard = systemd, its scope's
    cgroup; over MEMORY_WATCH of its share the wave's trees are ended and the step fails. The waves as
    build_sdps's, with "measure" (pss, rss_anon, cgroup) and "watchdog" true."""
    mem = (node.mem_mb - site.driver_reserve_mb) // instances
    scoped = site.memory_guard == "systemd"
    names = list(pmps)
    sdps, failed, waves = {}, [], []
    for i in range(0, len(names), instances):
        batch = names[i:i + instances]
        base = node_used_mb()
        running, units, scopes = {}, {}, {}
        for j, name in enumerate(batch):
            sdps[name] = sdp_root / name
            argv = [program or site.pmp2sdp, "--precision", precision, "--input", pmps[name], "--output", sdps[name]]
            wrap = None
            if scoped:
                units[name] = f"bootlab-pmp2sdp-{os.getpid()}-{i + j}.scope"
                wrap = ["systemd-run", "--user", "--scope", "--quiet", "--unit", units[name],
                        "-p", f"MemoryMax={mem}M", "-p", f"MemoryHigh={mem}M"]
            running[name] = launch(site, node, argv, procs, 1, mem, True, log_dir / f"pmp2sdp-{name}",
                                   cores=node.cpus[j * procs:(j + 1) * procs], wrap=wrap)
        wave = {"names": batch, "held_mb": 0.0, "cgroup_peak_mb": 0.0, "node_mb": 0.0, "watchdog": True,
                "measure": "cgroup" if scoped else "pss"}
        over = None
        while over is None and (active := active_step(running)) is not None:
            for name, p in running.items():
                if p.poll() is not None:
                    continue
                if scoped:
                    d = scopes.get(name) or scope_cgroup(units[name])
                    if d is None:  # systemd has not registered this scope yet
                        continue
                    try:
                        held, peak, _ = scope_memory(d)
                    except (OSError, KeyError, ValueError, TypeError):
                        scopes.pop(name, None)
                        continue
                    scopes[name] = d
                else:
                    held, measure = tree_memory_mb(p.pid)
                    peak = held
                    if measure != "pss":
                        wave["measure"] = measure
                wave["held_mb"] = max(wave["held_mb"], held)
                wave["cgroup_peak_mb"] = max(wave["cgroup_peak_mb"], peak)
                if held > MEMORY_WATCH * mem:
                    over = f"{name} held {held:.0f} MB of its {mem} MB ({wave['measure']})"
            wave["node_mb"] = max(wave["node_mb"], node_used_mb() - base)
            if over is None:
                wait_up_to(active, SAMPLE_SECONDS)
        if over:
            end_trees([p.pid for p in running.values()])
            wait_all(running)
            raise StepFailed(f"pmp2sdp {', '.join(batch)}: {over}; the wave was ended (an instance needs "
                             f"more memory than its share)")
        failed += [f"{n} exit {c}" for n, c in wait_all(running).items() if c != 0]
        waves.append({**wave, **{k: round(wave[k]) for k in ("held_mb", "cgroup_peak_mb", "node_mb")}})
    if failed:
        raise StepFailed("pmp2sdp " + ", ".join(failed))
    return sdps, waves


def run_sdpb(site: Site, node: Node, program: str, procs: int, sdp: Path, out_dir: Path, ck_dir: Path,
             args: list, log: Path) -> int:
    """One sdpb call on the whole node: args are its options (sdpb-haskell getParamArgs' order), then the
    directories, as sdpb-haskell's getInputArgs puts them."""
    argv = [program, *args, "--sdpDir", sdp, "--outDir", out_dir, "--checkpointDir", ck_dir]
    mem = node.mem_mb - site.driver_reserve_mb
    return launch(site, node, argv, procs, 1, mem, True, log, hosts=node.solo()).wait()


def run_dynamical_sdp(site: Site, node: Node, procs: int, center: Path, neighbors: list, out_dir: Path,
                      ck_dir: Path, solver: dict, dynamical: dict, state: dict, log: Path, program: str = None,
                      *, runner=None) -> int:
    """One dynamical_sdp call (site.dynamical_sdp, or program: a built-in model's generator may name its own).
    solver: SDPB options by flag name; dynamical: dynamical_sdp's own options;
    state: total_iterations, prev_step, prev_gradient, prev_hessian (flattened), hessian_guess (flattened),
    gap_upper_limit, boundary_direction, box_min, box_max."""
    # Direct callers may supply a different program and options from the run card.
    program = program or site.dynamical_sdp
    errors = beta_option_errors(solver, dynamical)
    if errors:
        raise StepFailed(", ".join(errors))
    require_beta_program(site, program, dynamical)
    nsv = out_dir.parent / "new_sdp_dirs.nsv"
    nsv.write_text("".join(f"{p}\0" for p in neighbors))
    argv = solver_io.dynamical_argv(program, center, nsv, out_dir, ck_dir,
                                    solver, dynamical, state)
    if runner is not None:
        return runner(argv, procs, log)
    mem = node.mem_mb - site.driver_reserve_mb
    if node.others:
        # Every node needs the neighbour list and the out directory in the scratch (the checkpoint directory
        # is the run's, which every node sees). One remote call: a step costs about a second with transfer srun.
        setup = scratch_guard(node, out_dir) + f"mkdir -p -- {shlex.quote(str(out_dir))} && "
        on_hosts(site, node, remote_tar(site, "-C", "/", "-xf", "-", before=setup),
                 node.others, small_tar([nsv]))
    return launch(site, node, argv, procs, 1, mem, True, log, hosts=node.spread()).wait()


def read_dive(out_dir: Path, exit_code: int, stdout: Path = None, stderr: Path = None) -> Dive:
    return solver_io.read_dive(out_dir, exit_code, stdout, stderr)


def copy_report(site: Site, node: "Node") -> list:
    """driver.log: how node 0's step files reach each other node (a run's log names the
    scratch, the copies and the MPI device of every node). One node: nothing; a shared scratch: no copies."""
    if not node.multi:
        return []
    if node.shared:
        return ["copies: none, the scratch is shared (every node sees node 0's files)"]
    k = site.multinode.get("copy_streams", 1)
    if site.transfer == "ssh":
        return [f"copies to {h}: transfer ssh, {k} tar streams to {ib_address(site, node, h)} (IPoIB, ipoib_prefix "
                f"{site.multinode.get('ipoib_prefix')})" for h in node.others]
    net = site.multinode.get("copy_network")
    return [f"copies to {h}: transfer srun, {k} tar streams to receive.py at {copy_address(site, node, h)} "
            + (f"(copy_network {net})" if net else "(the address of its name)") for h in node.others]


def tcp_copy(site: Site, node: Node, host: str, send_argv: list, dest: Path) -> str:
    """send's output (a tar) unpacked into dest on host by receive.py, which a light srun step starts there:
    it listens on host's copy address only, takes node 0's address only and then this copy's one-time token
    (passed in the step's environment). Node 0 connects from its own copy address. The failure as text, or
    None."""
    if not getattr(site, "python", None):
        raise StepFailed("srun transfers require site.python for the receiving node")
    token = secrets.token_hex(32)
    bind, peer = copy_address(site, node, host), copy_address(site, node, node.host)
    recv_argv = srun_light([host]) + [site.python, str(RECEIVE), str(dest)]
    return runtime_transfer.tcp_stream(host, send_argv, recv_argv, bind, peer, token)


def tree_sizes(site: Site, node: Node, hosts: list, d: Path) -> dict:
    """Count files and bytes on all peers in one step. Avoid awk's exponential notation for large SDPs."""
    cmd = (f"set -o pipefail; find {shlex.quote(str(d))} -type f -printf '%s\\n' "
           "| awk '{s += $1} END {printf \"%d %.0f\\n\", NR, s}'")
    results = on_hosts(site, node, cmd, hosts)
    return {h: tuple(map(int, results.get(h, "").split())) for h in hosts}


def tree_size(site: Site, node: Node, host: str, d: Path) -> tuple:
    return tree_sizes(site, node, [host], d)[host]


def distribute(site: Site, node: Node, src: Path) -> dict:
    """The directory src of node 0 to the same path on every other node of the job: the directory tree first
    in one remote call (tar streams making the same parent directories at once lost a file), then
    copy_streams tar streams to each node (tar | ssh over IPoIB, or tar | an srun step's stdin), all nodes at
    once, the files dealt to the streams largest first. Checked by the number of files and their bytes on each
    node. Returns {files, bytes, seconds}."""
    t = time.time()
    others = node.others
    if others and site.transfer == "srun" and not getattr(site, "python", None):
        raise StepFailed("srun transfers require site.python for the receiving nodes")
    files = sorted(((p.stat().st_size, str(p.relative_to(src))) for p in src.rglob("*") if p.is_file()), reverse=True)
    dirs = "\n".join(str(p.relative_to(src)) for p in src.rglob("*") if p.is_dir())
    want = (len(files), sum(s for s, _ in files))
    k = site.multinode.get("copy_streams", 1)
    lists = []
    try:
        for i in range(k):
            names = [n for _, n in files[i::k]]
            if names:
                lst = src.parent / f".{src.name}.copy{i}"
                lists.append(lst)
                lst.write_text("\n".join(names) + "\n")
        path = shlex.quote(str(src))
        on_hosts(site, node, scratch_guard(node, src) + f"mkdir -p -- {path} && cd -- {path} && "
                 "xargs -r -d '\\n' mkdir -p --", others, dirs.encode())
        if not lists:
            bad = []
        elif site.transfer == "srun":
            with ThreadPoolExecutor(len(others) * len(lists)) as ex:
                bad = [b for b in ex.map(lambda hl: tcp_copy(site, node, hl[0], tar_argv(site, "-C", src, "-cf", "-", "-T", hl[1]), src),
                                         [(h, lst) for h in others for lst in lists]) if b]
        else:
            pipes = (stream(tar_argv(site, "-C", src, "-cf", "-", "-T", lst),
                            remote_argv(site, node, h, remote_tar(site, "-C", str(src), "-xf", "-"), bulk=True), h)
                     for h in others for lst in lists)
            bad = finish_streams(pipes)
    finally:
        for lst in lists:
            lst.unlink(missing_ok=True)
    if bad:
        raise StepFailed(f"copy of {src}: " + "; ".join(bad))
    for h, have in tree_sizes(site, node, others, src).items():
        if have != want:
            raise StepFailed(f"copy of {src} to {h}: {have} (files, bytes), want {want}")
    done = {"files": want[0], "bytes": want[1], "seconds": round(time.time() - t, 1)}
    if os.environ.get("BOOTLAB_COPY_SHA256"):   # the acceptance's check, file by file (plan 4.3, item 1)
        sums = on_hosts(site, node, f"cd -- {shlex.quote(str(src))} && find . -type f -print0 | sort -z | xargs -0 sha256sum",
                        [node.host] + others)
        differ = [h for h in others if sums[h] != sums[node.host]]
        if differ:
            raise StepFailed(f"copy of {src}: sha256 differs on {differ}")
        done["sha256_same"] = len(sums[node.host].splitlines())
    return done


def gather(site: Site, node: Node, d: Path):
    """The files the other nodes wrote under d (the solution's x_<block>.txt of the blocks their ranks hold)
    into d on node 0, keeping node 0's own (nothing to do with a shared scratch)."""
    for h in node.others:
        bad = finish_streams([stream(remote_argv(site, node, h, remote_tar(site, "-C", str(d), "-cf", "-", "."), bulk=True),
                                     tar_argv(site, "-C", d, "-xf", "-", "--skip-old-files"), f"gather {d} from {h}")])
        if bad:
            raise StepFailed("; ".join(bad))


# Historical entry points used by trials and external drivers.

def generation(ck: Path) -> int:
    return CheckpointStore(ck).generation()


def keep_generation(ck: Path, k: int, lay: dict):
    return CheckpointStore(ck).keep(k, lay)


def kept_for(ck: Path, records: int, *, exact: bool = False):
    return CheckpointStore(ck).kept_for(records, exact=exact)


def jump_layout(ck: Path, record: int, node=None, ppn=None) -> dict:
    return CheckpointStore(ck).jump_layout(record, node, ppn)


def prune_kept(ck: Path, records: int, keep: int):
    return CheckpointStore(ck).prune(records, keep)


def restore_generation(ck: Path, kept: Path) -> int:
    return CheckpointStore(ck).restore(kept)
