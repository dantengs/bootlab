"""Program arguments, process lifetimes and Linux memory measurements.

The caller supplies placement and budgets. These primitives do not choose a
launch mode, schedule conversion waves or decide when to cancel a wave.
"""
import os
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .runtime_site import Site

NODE_MPIRUN = Path(__file__).resolve().parent / "node_mpirun.sh"
LOCAL_UNSET = ("SLURM_", "PMIX_", "PMI_")   # mpirun in a Slurm job would start its ranks with srun


def now() -> str:
    """The time bootlab writes (driver.log, result.json): ISO 8601 with this machine's UTC offset, e.g.
    2026-11-13T11:27:05+08:00 (nodes of one cluster can be in different time zones). probe.now is the same for the probe, which runs on Python 3.9."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def srun_argv(site: Site, argv: list, ntasks: int, cpus: int, mem_mb: int, mpi: bool, container: bool = True,
              hosts: list = None) -> list:
    """One srun step. Programs of the image run in the container; bt's Hyperion executables run on the host.
    hosts: the step's nodes by name, ntasks and mem_mb then per node (Node.solo, Node.spread); None: one node,
    the step's command as in a job of one node."""
    where = ["--nodes=1"] if hosts is None else [f"--nodes={len(hosts)}", "-w", ",".join(hosts)]
    if mpi and container and cpus == 1 and (not hosts or len(hosts) == 1) \
            and getattr(site, "mpi", {}).get("one_node", "mpirun") == "mpirun":
        # One node: one task, one container, the image's mpirun (node_mpirun.sh), shared memory only. srun
        # --mpi=pmix with UCX took 21 s to start 256 ranks and 8.7 s to end them, this 0.4 s and 0.1 s
        # (measured on the development cluster). [mpi] one_node = "srun" keeps a rank a task.
        cmd = ["srun", "--exact", *where, "--ntasks=1", f"--cpus-per-task={ntasks}", f"--mem={mem_mb}M",
               "--immediate=10", "--hint=nomultithread", "--cpu-bind=cores", "bash", str(NODE_MPIRUN),
               "apptainer", "exec"]
        for b in site.binds:
            cmd += ["--bind", b]
        return cmd + [site.sif, "mpirun", "-np", str(ntasks), "--map-by", "core", "--bind-to", "core"] + \
            [str(a) for a in argv]
    tasks = [f"--ntasks={ntasks}"] if not hosts or len(hosts) == 1 else \
        [f"--ntasks={ntasks * len(hosts)}", f"--ntasks-per-node={ntasks}"]
    cmd = ["srun", "--exact", *where, *tasks, f"--cpus-per-task={cpus}", f"--mem={mem_mb}M",
           "--immediate=10", "--hint=nomultithread", "--cpu-bind=cores", "--kill-on-bad-exit=1"]
    if mpi:
        cmd += [f"--mpi={getattr(site, 'mpi', {}).get('plugin', 'pmix')}", "bash", site.rank_env]
    if not container:
        return cmd + [str(a) for a in argv]
    cmd += ["apptainer", "exec"]
    for b in site.binds:
        cmd += ["--bind", b]
    return cmd + [site.sif] + [str(a) for a in argv]


def local_env() -> dict:
    """The environment of a local program: the driver's without Slurm's and PMIx's variables, and mpirun's
    launcher isolated (Open MPI 4.1.1 in the image has it: every rank on this machine, never through srun)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(LOCAL_UNSET)}
    env["OMPI_MCA_plm"] = "isolated"
    return env


def write_rankfile(path: Path, cpus: list) -> Path:
    """Open MPI's rankfile: rank i on cpu i of the list (physical cpu numbers, rmaps_rank_file_physical; with
    --bind-to hwthread each rank on that hardware thread alone: the first of its core, no hyperthread). mpirun's
    --cpu-set bound every rank to the whole set instead, taskset around mpirun was not honoured (two programs
    landed on the same cores), and logical numbers put a rank on a core's second thread."""
    host = socket.gethostname().split(".")[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"rank {i}={host} slot={c}\n" for i, c in enumerate(cpus)))
    return path


def local_argv(site: Site, argv: list, cpus: list, mpi: bool, rankfile: Path = None) -> list:
    """A program of the image on these cpus: MPI through the image's mpirun with a rankfile (write_rankfile), a
    rank a core of the list; otherwise under the image's taskset (the host needs apptainer only: no host tool
    is assumed, a node had no tar)."""
    image = ["apptainer", "exec"]
    for b in site.binds:
        image += ["--bind", b]
    image += [site.sif]
    if mpi:
        return image + ["mpirun", "-np", str(len(cpus)), "--rankfile", str(rankfile),
                        "--mca", "rmaps_rank_file_physical", "1", "--bind-to", "hwthread"] + [str(a) for a in argv]
    return image + ["taskset", "-c", ",".join(map(str, cpus))] + [str(a) for a in argv]


def start(cmd: list, log: Path, env: dict = None) -> subprocess.Popen:
    """Start a step; its stdout and stderr go to log.out and log.err, the command line to log.cmd. env, if
    given, is the step's whole environment (srun passes it on)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    log.with_suffix(".cmd").write_text(" ".join(map(str, cmd)) + "\n")
    out = open(log.with_suffix(".out"), "w")
    err = open(log.with_suffix(".err"), "w")
    return subprocess.Popen([str(c) for c in cmd], stdout=out, stderr=err, env=env)


def wait_all(procs: dict) -> dict:
    """Wait for named steps; their exit codes."""
    return {name: p.wait() for name, p in procs.items()}


def wait_up_to(proc: subprocess.Popen, seconds: float):
    """Return the exit code promptly, or None when it is time for the next watchdog check."""
    try:
        return proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        return None


def active_step(running: dict):
    """Wait on just one live step per sample, regardless of the number of concurrent conversions."""
    return next((p for p in running.values() if p.poll() is None), None)


def last_change(paths: list) -> float:
    """The latest modification time among these paths: files themselves, directories with every directory
    below them (a file made or renamed in a directory changes the directory's time; files are not read)."""
    t = 0.0
    for p in map(Path, paths):
        if not p.exists():
            continue
        t = max(t, p.stat().st_mtime)
        if p.is_dir():
            for d, subdirs, _ in os.walk(p):
                for s in subdirs:
                    try:
                        t = max(t, os.stat(os.path.join(d, s)).st_mtime)
                    except FileNotFoundError:     # removed while walked
                        pass
    return t


def job_cgroup_of(line: str) -> Path:
    """The job's cgroup v2 directory from a /proc/<pid>/cgroup line of a process in one of its steps: the
    directory above the first step_* one. Some Slurm set-ups name it with no job id
    (0::/system.slice/slurmstepd.scope/<id>/step_batch/user/task_0), others job_<id>."""
    parts = Path(line.split("::", 1)[1].strip()).parts
    i = next(i for i, p in enumerate(parts) if p.startswith("step_"))
    return Path("/sys/fs/cgroup", *parts[1:i])


def job_cgroup() -> Path:
    """This job's cgroup directory, from the driver's own /proc/self/cgroup: the driver runs in the batch step,
    the srun steps are step_<n> beside it."""
    return job_cgroup_of(Path("/proc/self/cgroup").read_text())


def srun_steps(job: Path) -> set:
    """The cgroup directories of the job's srun steps (step_0, step_1, ...; not the batch or extern step)."""
    return {d for d in job.glob("step_*") if d.name[5:].isdigit()}


def conversion_step(step: Path, commands: set[tuple[str, ...]], proc: Path = Path("/proc")) -> bool:
    """Own a Slurm step only after seeing a rank running an exact conversion command for this wave.

    A launcher or another process mentioning the executable in its arguments is insufficient.
    Missing process data leaves the step unclaimed.
    """
    for members in (step / "user").rglob("cgroup.procs"):
        try:
            pids = members.read_text().split()
        except OSError:
            continue
        for pid in pids:
            try:
                raw = (proc / pid / "cmdline").read_bytes()
            except OSError:
                continue
            argv = os.fsdecode(raw).rstrip("\0").split("\0")
            if (os.path.basename(argv[0]), *argv[1:]) in commands:
                return True
    return False


def step_memory(d: Path):
    """(held, peak, limit) of one step in MB, from its user/ cgroup: Slurm sets the step's --mem there as
    memory.max and memory.high, step_<n>/ itself and the task_* below are unlimited. Over
    memory.high the kernel throttles and reclaims instead of killing: how pmp2sdp stalls. held =
    memory.current less the page cache plus shmem (memory.stat's file counts shmem), what --mem pressure cannot
    reclaim; peak = memory.peak, page cache included (an SDP written stays in it); limit = memory.max, None
    when unlimited."""
    d = d / "user"
    stat = dict(line.split() for line in (d / "memory.stat").read_text().splitlines())
    current = int((d / "memory.current").read_text())
    peak = int((d / "memory.peak").read_text())
    limit = (d / "memory.max").read_text().strip()
    return ((current - int(stat["file"]) + int(stat["shmem"])) / 2 ** 20, peak / 2 ** 20,
            None if limit == "max" else int(limit) / 2 ** 20)


def node_used_mb() -> float:
    """MemTotal - MemAvailable of the node, MB: the measure of the bench's sdp_build peaks (multinode mn.py)."""
    m = {k: int(v.split()[0])
         for k, v in (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
    return (m["MemTotal"] - m["MemAvailable"]) / 1024


def descendants(pid: int, proc: Path = Path("/proc")) -> list:
    """pid and every process below it (by the parent pids of /proc/<n>/stat)."""
    children = {}
    for d in proc.iterdir():
        if d.name.isdigit():
            try:
                stat = (d / "stat").read_text()
            except OSError:
                continue
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            children.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += children.get(p, [])
    return out


def tree_memory_mb(pid: int, proc: Path = Path("/proc")) -> tuple:
    """(MB, measure) of a process tree that memory pressure cannot reclaim: the sum of smaps_rollup's
    Pss_Anon + Pss_Shmem (shared pages split between their processes, so the sum counts each once: MPI's sm
    transport is shared memory); without smaps_rollup the sum of RssAnon, which leaves the shared memory out.
    A process that has ended (a zombie: neither of the two) holds no memory and is passed."""
    total, measure = 0, "pss"
    for p in descendants(pid, proc):
        try:
            rollup = (proc / str(p) / "smaps_rollup").read_text()
            kb = dict((l.split(":")[0], int(l.split()[1])) for l in rollup.splitlines() if l.startswith("Pss_"))
            total += kb["Pss_Anon"] + kb["Pss_Shmem"]
        except (OSError, KeyError, IndexError, ValueError):
            try:
                status = (proc / str(p) / "status").read_text()
            except OSError:
                continue                                  # the process ended as it was read
            rss = [l.split()[1] for l in status.splitlines() if l.startswith("RssAnon:")]
            if rss:
                total += int(rss[0])
                measure = "rss_anon"
    return total / 1024, measure


def running(pid: int, proc: Path = Path("/proc")) -> bool:
    """The process exists and is not a zombie (ended, its parent has not waited for it yet)."""
    try:
        return (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def end_trees(pids: list, grace: float = 10):
    """SIGTERM every process of these trees, SIGKILL what is left after grace seconds."""
    import signal
    procs = {p for pid in pids for p in descendants(pid)}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in procs:
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        t = time.time() + grace
        while sig == signal.SIGTERM and time.time() < t and any(running(p) for p in procs):
            time.sleep(0.2)


def scope_cgroup(unit: str) -> Path:
    """The cgroup directory of a systemd user scope."""
    out = subprocess.run(["systemctl", "--user", "show", "-P", "ControlGroup", unit], capture_output=True,
                         text=True).stdout.strip()
    return Path("/sys/fs/cgroup" + out) if out else None


def scope_memory(d: Path):
    """(held, peak, limit) of a systemd scope in MB: as step_memory, the scope's own cgroup."""
    stat = dict(line.split() for line in (d / "memory.stat").read_text().splitlines())
    current = int((d / "memory.current").read_text())
    peak = int((d / "memory.peak").read_text()) if (d / "memory.peak").exists() else current
    limit = (d / "memory.max").read_text().strip()
    return ((current - int(stat["file"]) + int(stat["shmem"])) / 2 ** 20, peak / 2 ** 20,
            None if limit == "max" else int(limit) / 2 ** 20)


def solver_ranks(pid: int, solver: str, proc: Path = Path("/proc")) -> list:
    """The processes below pid that run the solver itself (argv[0] its name; not mpirun, not apptainer)."""
    out = []
    for p in descendants(pid, proc):
        try:
            argv = (proc / str(p) / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if argv and os.path.basename(argv[0].decode(errors="replace")) == os.path.basename(solver):
            out.append(p)
    return out


def driver_stat(process: Path):
    """Process group and start ticks from a Linux process's stat, excluding zombies."""
    try:
        fields = (process / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] != "Z":
            return int(fields[2]), fields[19]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, IndexError) as error:
        raise SystemExit(f"cannot verify driver at {process}: {error}") from None


def _owns_run(process: Path, run_dir: Path) -> bool:
    """Check the open run lock, or the legacy local lock naming this run."""
    cwd = process / "cwd"
    owns = False
    for entry in (process / "fd").iterdir():
        try:
            target = entry.readlink()
        except FileNotFoundError:
            continue
        if target.name == ".driver.lock":
            if target.parent.resolve() != run_dir:
                return False
            owns = True
        elif target.name == ".local.lock" and target.is_file():
            dirs = [s.removeprefix("run directory ") for s in target.read_text().splitlines()
                    if s.startswith("run directory ")]
            if dirs:
                if (cwd / dirs[-1]).resolve() != run_dir:
                    return False
                owns = True
    # Merely reading a lock (cat, tail) does not identify a driver.
    args = os.fsdecode((process / "cmdline").read_bytes()).rstrip("\0").split("\0")
    if args and Path(args[0]).name.startswith("ld-linux"):
        # The image's extracted hostpython wrapper uses its own loader.
        args = args[1:]
        while args and args[0] in ("--argv0", "--library-path"):
            args = args[2:]
    if args and Path(args[0]).name.startswith("python"):
        args = args[1:]
        while args and args[0] in ("-I", "-B", "-u"):
            args = args[1:]
        if args[:2] == ["-m", "bootlab.cli"]:
            args = args[2:]
        elif args[:1] == ["-c"] and len(args) >= 3 and "from bootlab.cli import main" in args[1]:
            args = args[3:]
        elif args and Path(args[0]).name == "bootlab":
            args = args[1:]
        else:
            return False
    elif args and Path(args[0]).name == "bootlab":
        args = args[1:]
    else:
        return False
    if args[:2] == ["regress", "run"]:
        args = args[1:]
    if len(args) != 2 or args[0] not in ("run", "resume"):
        return False
    # Older resume commands can carry a relative path. Interpret it from the driver's cwd.
    if args[0] == "resume":
        if owns and not Path(args[1]).is_absolute() and not cwd.exists():
            return True
        return (cwd / args[1]).resolve(strict=True) == run_dir
    return owns


def driver_running(run_dir: Path, record: dict, *, for_stop=False, proc: Path = Path("/proc")) -> bool:
    """Validate driver.pid against the live process and run before signalling any ranks or group."""
    pid, pgid = record.get("pid"), record.get("pgid")
    if any(type(value) is not int or value <= 1 for value in (pid, pgid)):
        raise SystemExit(f"{run_dir}: invalid driver.pid")
    process = proc / str(pid)
    identity = driver_stat(process)
    if not identity or identity[0] != pgid:
        return False
    if record.get("starttime") is not None and str(record["starttime"]) != identity[1]:
        return False
    try:
        owns = _owns_run(process, run_dir.resolve())
    except OSError:
        owns = False
    if driver_stat(process) != identity:
        return False
    if not owns or (for_stop and pgid != pid):
        raise SystemExit(f"{run_dir}: cannot verify this run's driver and private process group")
    return True


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
