"""Site and allocation data shared by local and Slurm execution."""
import os
import re
import shutil
import socket
import subprocess
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .layout import node_type_of

RANK_ENV = Path(__file__).resolve().parent / "rank_env.sh"
LAUNCHERS = ("slurm", "local")


@dataclass
class Site:
    """sites/<name>/site.toml (sites/_template/site.toml explains every key)."""
    name: str
    sif: str
    binds: list
    generator: str    # the generator's path in the image
    scratch: object   # a path, or candidates in order ("$VAR/..." expanded on the nodes, "shared": runs/<run>/work)
    runs: str
    pmp2sdp: str
    dynamical_sdp: str
    driver_reserve_mb: int
    bench_dir: Path
    site_dir: Path = None
    rank_env: str = str(RANK_ENV)                    # the wrapper every MPI rank starts through
    python: str = None                               # the driver's Python (>= 3.11) for bootlab submit (site_paths)
    setup: str = None                                # a shell file in the site directory: apptainer on PATH
    env: dict = field(default_factory=dict)          # the driver's environment, every step inherits it
    env_unset: list = field(default_factory=list)
    mpi: dict = field(default_factory=dict)          # transport (ib, tcp-ipoib, tcp-1g), net_devices (rules)
    slurm: dict = field(default_factory=dict)        # partition, account, time, extra: bootlab submit's sbatch
    node_types: dict = field(default_factory=dict)   # [node_types.<type>]: physical_cores, mem_gb, hosts
    multinode: dict = None                           # [multinode]: layout.Multinode's fields
    scratch_basis: str = None                        # why scratch is what it is (site gen: each way's seconds, probe jobs)
    shared_network: dict = None                      # the runs file system as the probe saw it: server, network, basis
    shared_measured_at: list = None                  # the directories the probe measured the shared file system in
    launcher: str = None                             # slurm | local; None: site_launcher decides
    mem_gb: int = None                               # local: the memory bootlab may use at most (else MemAvailable)
    memory_guard: str = None                         # local: rss (the default) | systemd (a scope per pmp2sdp instance)
    # Generators of built-in models by name (site.toml [generators.<name>]): program, the pmp2sdp and sdpb of
    # the PMP format it writes, and its environment (docs/en/interfaces.md, section 19).
    generators: dict = field(default_factory=dict)
    spectrum: str = "spectrum_3.0sky"                # the image's spectrum program (the EFM's candidate zeros)
    sdpb: str = "sdpb_3.0sky"                        # plain sdpb of dynamical_sdp's SDPB (bootlab efm --continue-to)
    generator_wide: str = "/opt/bootlab/bin/generator-wide"
    # Explicit opt-in. Requires shared scratch and a distributed gen5 executable.
    generator_distribution: dict = field(default_factory=dict)
    dual_mu_solver: str | None = None  # explicit capability, independent of the executable's name
    beta_scan_solvers: list[str] = field(default_factory=list)  # binaries with the optional beta scan flags
    dual_mu_beta_solver: str | None = None
    dual_mu_optimized_solver: str | None = None
    sparse_solver: str | None = None
    dynamical_sdp_sha256: str | None = None  # dedicated, externally pinned single-mu site

    @property
    def transfer(self) -> str:
        """How the driver reaches the job's other nodes: srun (a light step), ssh (with copies over IPoIB)."""
        return (self.multinode or {}).get("transfer", "srun")

    @property
    def transport(self) -> str:
        return self.mpi.get("transport", "ib")


def read_install_config(root: Path) -> dict:
    """<install root>/bootlab.toml (bootlab.example.toml): this installation's own
    settings, so no path of a test cluster is in the code or the shipped files. Keys: site (the site when run.toml
    [exec] names none), image (the sif when the site gives none), runs, python. Relative paths are from the
    install root. No file: {}."""
    f = root / "bootlab.toml"
    if not f.exists():
        return {}
    with open(f, "rb") as fh:
        c = tomllib.load(fh)
    for k in ("image", "runs", "python"):
        if k in c:
            c[k] = str(root / os.path.expandvars(c[k])) if not Path(os.path.expandvars(c[k])).is_absolute() \
                else os.path.expandvars(c[k])
    return c


def resolve_site_paths(s: dict, root: Path, c: dict) -> dict:
    """The paths a site.toml may leave out, from the installation, in this order:
    sif: the site's, bootlab.toml's image; runs: $BOOTLAB_RUNS, the site's, bootlab.toml's, <install root>/runs;
    python (the driver's, for bootlab submit and the copies' receiver): the site's, bootlab.toml's,
    <install root>/python/bin/python3 when it exists (the Python copied out of the image), else None."""
    s = dict(s)
    if "sif" not in s:
        if "image" not in c:
            raise SystemExit("no image: the site's sif, or image in <install root>/bootlab.toml")
        s["sif"] = c["image"]
    s["runs"] = os.environ.get("BOOTLAB_RUNS") or s.get("runs") or c.get("runs") or str(root / "runs")
    if "launcher" not in s and c.get("launcher"):
        s["launcher"] = c["launcher"]
    if not s.get("python"):
        own = root / "python" / "bin" / "python3"
        s["python"] = c.get("python") or (str(own) if own.exists() else None)
    return s


def configured_site(name: str, d: Path, s: dict) -> Site:
    """Expand site-local placeholders in a resolved site.toml mapping."""
    bench = d / s.pop("bench", "bench")
    m = s.get("multinode")
    if m:   # {site}: this site's directory
        m["ssh"] = [a.replace("{site}", str(d)) for a in m.get("ssh", [])]
        m["remote_setup"] = m.get("remote_setup", "").replace("{site}", str(d))
    gd = s.get("generator_distribution")
    if isinstance(gd, dict) and isinstance(gd.get("known_hosts"), str):
        gd["known_hosts"] = gd["known_hosts"].replace("{site}", str(d))
    site = Site(name=name, bench_dir=bench.resolve(), site_dir=d, **s)
    if "dynamical_sdp_sha256" in s:
        from .dual_mu_deploy import verify_single
        verify_single(site)
    return site


def with_binds(site: "Site", dirs: list) -> "Site":
    """The site with the run's own directories bound into the container too (a candidate like $TMPDIR is known
    only on the node)."""
    import dataclasses
    have = [Path(b) for b in site.binds]
    extra = []
    for d in dirs:
        top = Path(d)
        if any(top == b or b in top.parents for b in have):
            continue
        while top.parent != top.parent.parent and not top.exists():
            top = top.parent
        if not any(top == b or b in top.parents for b in have + [Path(x) for x in extra]):
            extra.append(str(top))
    return dataclasses.replace(site, binds=site.binds + extra) if extra else site


def site_launcher(site: Site) -> tuple:
    """(launcher, why): the site's or bootlab.toml's launcher when given; else slurm inside a Slurm job
    (SLURM_JOB_ID) or where sbatch is on PATH, local otherwise."""
    if site.launcher:
        if site.launcher not in LAUNCHERS:
            raise SystemExit(f"site {site.name}: launcher {site.launcher!r}: slurm or local")
        return site.launcher, f"the site (or bootlab.toml) says launcher = {site.launcher}"
    if os.environ.get("SLURM_JOB_ID"):
        return "slurm", f"SLURM_JOB_ID is set ({os.environ['SLURM_JOB_ID']}): inside a Slurm job"
    if shutil.which("sbatch"):
        return "slurm", f"sbatch is on PATH ({shutil.which('sbatch')})"
    return "local", "no SLURM_JOB_ID and no sbatch on PATH: a machine without Slurm"


@dataclass
class Node:
    """The node the driver runs on (node 0). A job of several nodes (one type, layout.check_allocation) has
    them in hosts, node 0 first; the others have the same cores and memory. hosts None: a job of one node."""
    host: str
    node_type: str
    cores: int        # physical cores the job may use
    mem_mb: int       # the job's memory on this node
    hosts: list = None
    shared: bool = False   # the run's scratch is on a file system every node sees: nothing is copied between nodes
    launcher: str = "slurm"    # slurm | local (site_launcher)
    cpus: list = None          # local: the first hardware thread of each physical core the driver may use
    launcher_why: str = None   # why that launcher (driver.log)
    scratch_claim: tuple[Path, str] | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def multi(self) -> bool:
        return bool(self.hosts) and len(self.hosts) > 1

    @property
    def all_hosts(self) -> list:
        return self.hosts if self.multi else [self.host]

    def solo(self):
        """The hosts argument of a step on node 0 alone: in a job of several nodes srun without -w may put
        it on another node; None in a job of one node (the step's command as before)."""
        return [self.host] if self.multi else None

    def spread(self):
        """The hosts argument of a step on all the job's nodes: None in a job of one node."""
        return self.hosts if self.multi else None

    @property
    def others(self) -> list:
        """The nodes whose files the driver reaches over srun or ssh: none when the scratch is shared."""
        return [] if self.shared else [h for h in self.all_hosts if h != self.host]

    @staticmethod
    def here(node_types: dict = None, launcher: str = "slurm", mem_gb: int = None) -> "Node":
        if launcher == "local":    # one machine: its physical cores and the memory available now
            host = socket.gethostname().split(".")[0]
            cpus = physical_cpus(os.sched_getaffinity(0))
            return Node(host, node_type_of(host, node_types or {}), len(cpus), local_mem_mb(mem_gb),
                        launcher="local", cpus=cpus)
        host = socket.gethostname().split(".")[0]
        cpus = os.sched_getaffinity(0)
        cores = set()
        for c in cpus:
            topo = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
            cores.add(((topo / "physical_package_id").read_text().strip(), (topo / "core_id").read_text().strip()))
        return Node(host, node_type_of(host, node_types or {}), len(cores), job_mem_mb(), job_hosts(host))


def job_hosts(here: str):
    """The job's nodes, this one first (the batch script runs on the allocation's first node); None for a
    job of one node."""
    if int(os.environ.get("SLURM_JOB_NUM_NODES", "1")) == 1:
        return None
    out = subprocess.run(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                         capture_output=True, text=True, check=True).stdout.split()
    if here not in out:
        raise SystemExit(f"this node {here} is not among the job's nodes {out}")
    return [here] + [h for h in out if h != here]


def job_seconds_left() -> int:
    """Seconds until the Slurm job's time limit, from its EndTime."""
    out = subprocess.run(["scontrol", "show", "job", "-o", os.environ["SLURM_JOB_ID"]],
                         capture_output=True, text=True, check=True).stdout
    end = datetime.strptime(re.search(r"EndTime=(\S+)", out).group(1), "%Y-%m-%dT%H:%M:%S")
    return int((end - datetime.now()).total_seconds())


def job_mem_mb() -> int:
    """The job's memory on this node. --mem=0 (the whole node, as run.sbatch asks) leaves SLURM_MEM_PER_NODE
    unset; the memory is then in the job's AllocTRES (AllocTRES=cpu=256,mem=253089M,...), which is
    the sum over its nodes (one type, the same memory each)."""
    if "SLURM_MEM_PER_NODE" in os.environ:
        return int(os.environ["SLURM_MEM_PER_NODE"])
    out = subprocess.run(["scontrol", "show", "job", "-o", os.environ["SLURM_JOB_ID"]],
                         capture_output=True, text=True, check=True).stdout
    return alloc_mem_mb(out)


def alloc_mem_mb(scontrol_job: str) -> int:
    """A node's memory from `scontrol show job -o`: AllocTRES's mem over NumNodes."""
    amount, unit = re.search(r"AllocTRES=\S*?mem=(\d+(?:\.\d+)?)([MGT])", scontrol_job).groups()
    nodes = int(re.search(r"NumNodes=(\d+)", scontrol_job).group(1))
    return int(float(amount) * {"M": 1, "G": 1024, "T": 1024 * 1024}[unit]) // nodes


def physical_cpus(cpus, sysdir: Path = Path("/sys/devices/system/cpu")) -> list:
    """The first hardware thread (the lowest cpu number) of each physical core among cpus: one rank or worker a
    core, never a core's second thread."""
    first = {}
    for c in sorted(cpus):
        topo = sysdir / f"cpu{c}" / "topology"
        key = ((topo / "physical_package_id").read_text().strip(), (topo / "core_id").read_text().strip())
        first.setdefault(key, c)
    return sorted(first.values())


def local_mem_mb(cap_gb: int = None, meminfo: Path = Path("/proc/meminfo")) -> int:
    """The memory a local run uses: MemAvailable now (a workstation runs other things), at most cap_gb."""
    m = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in meminfo.read_text().splitlines())}
    mb = m["MemAvailable"] // 1024
    return min(mb, cap_gb * 1024) if cap_gb else mb
