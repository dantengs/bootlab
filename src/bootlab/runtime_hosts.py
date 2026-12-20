"""Commands, network diagnostics and scratch selection across allocation nodes."""
import hashlib
import os
import re
import shlex
import shutil
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .errors import StepFailed
from .runtime_site import Node, Site

# The driver runs on node 0. Every node keeps its files under the same paths (the run's scratch directory).
# Work on another node goes through the site's multinode.transfer: "srun" (the default: a light step inside the
# job, --overlap so it never waits for the solver's cores; nothing outside Slurm needed) or "ssh" (to the node's
# name, the bulk copies over IPoIB where ssh into the job's nodes works). Bulk copies run the image's tar on both sides (some nodes have
# no tar). With a shared scratch (Node.shared) nothing goes to another node: every node sees node 0's
# files. Nothing is retried: a failure ends the step (StepFailed).

def ssh_argv(site: Site, host: str, address: str = None) -> list:
    home = os.path.expanduser("~")
    return [a.replace("~/", home + "/") for a in site.multinode["ssh"]] + ["-o", f"HostKeyAlias={host}",
                                                                           address or host]


def srun_light(hosts: list) -> list:
    """A light step on these nodes, one task each, beside whatever runs (--overlap); stdin to every task."""
    return ["srun", "--overlap", f"--nodes={len(hosts)}", f"--ntasks={len(hosts)}", "--ntasks-per-node=1",
            "-w", ",".join(hosts), "--cpu-bind=none", "--input=all"]


def remote_argv(site: Site, node: Node, host: str, command: str, bulk: bool = False) -> list:
    """argv that runs a shell command on another node of the job; bulk (a copy's data): over IPoIB with ssh."""
    if site.transfer == "ssh":
        return ssh_argv(site, host, ib_address(site, node, host) if bulk else None) + [command]
    return srun_light([host]) + ["bash", "-c", command]


def on_host(site: Site, node: Node, host: str, script: str, stdin: bytes = None) -> str:
    """Run a shell script on one of the job's nodes (node 0 locally); its stdout."""
    argv = ["bash", "-c", script] if host == node.host else remote_argv(site, node, host, script)
    r = subprocess.run(argv, input=stdin, capture_output=True)
    if r.returncode != 0:
        raise StepFailed(f"{host}: {script[:200]!r} exit {r.returncode}: {r.stderr.decode(errors='replace')[-800:]}")
    return r.stdout.decode()


def on_hosts(site: Site, node: Node, script: str, hosts: list = None, stdin: bytes = None) -> dict:
    """The script on every node of the job (or on hosts) at once; host -> stdout. With transfer srun the other
    nodes get it in one step (a step costs about a second), each line of its output tagged
    with the node."""
    hosts = node.all_hosts if hosts is None else hosts
    remote = [h for h in hosts if h != node.host]
    out = {}
    if remote and site.transfer == "srun":
        tagged = ('o=$(bash -c "$BOOTLAB_SCRIPT" 2>&1); r=$?; h=$(hostname -s); '
                  'printf "%s\\n" "$o" | sed "s|^|$h\\t|"; exit $r')
        r = subprocess.run(srun_light(remote) + ["bash", "-c", tagged], input=stdin, capture_output=True,
                           env={**os.environ, "BOOTLAB_SCRIPT": script})
        text = r.stdout.decode(errors="replace")
        if r.returncode != 0:
            raise StepFailed(f"{remote}: {script[:200]!r} exit {r.returncode}: {text[-800:]}"
                             f"{r.stderr.decode(errors='replace')[-400:]}")
        for h in remote:
            out[h] = "".join(line.split("\t", 1)[1] + "\n" for line in text.splitlines()
                             if line.startswith(h + "\t") and line.split("\t", 1)[1])
    elif remote:
        with ThreadPoolExecutor(len(remote)) as ex:
            futures = {h: ex.submit(on_host, site, node, h, script, stdin) for h in remote}
        out.update({h: f.result() for h, f in futures.items()})
    if node.host in hosts:
        out[node.host] = on_host(site, node, node.host, script, stdin)
    return out


_OWNER = ".bootlab-scratch-owner"


def _path_parts(path: Path):
    if path == path.parent or ".." in path.parts:
        raise StepFailed(f"unsafe scratch path {path}")
    return [part for part in (*reversed(path.parents), path) if part != part.parent]


def _no_links(path: Path) -> str:
    return "".join(f"test ! -L {shlex.quote(str(part))} || exit 1; " for part in _path_parts(path))


def _legacy_scratch(run_dir, root):
    """Recover only a documented, recognisable pre-marker run's scratch."""
    from .report import CLOCK, item
    log = run_dir / "driver.log"
    if not log.is_file() or log.is_symlink() or not (run_dir / "run.toml").is_file():
        return False
    if root.name != run_dir.name and root != run_dir / "work":
        return False
    with log.open(errors="replace") as stream:
        if not any(line[CLOCK:].rstrip("\n") == item("scratch", str(root)) for line in stream):
            return False
    return all(p.is_dir() and not p.is_symlink() and
               re.fullmatch(r"(?:step|point)_\d+|[0-9a-f]{64}|wide|blocks|pmp|local", p.name)
               for p in root.iterdir())


def prepare_scratch(site: Site, node: Node, run_dir: Path, scratch: Path):
    """Claim a run's scratch on each node before any writes, including after a resume."""
    if node.others and site.transfer == "srun" and not getattr(site, "python", None):
        raise SystemExit("srun transfers require site.python for the receiving nodes")
    root = scratch.absolute()
    run = run_dir.resolve()
    if run.is_relative_to(root) or (root.is_relative_to(run) and root not in (run / "work", run / "scratch")):
        raise SystemExit(f"scratch {root} overlaps run data {run}")
    if any(part.is_symlink() for part in _path_parts(root)):
        raise SystemExit(f"refusing symlink in scratch path {root}")
    owner = hashlib.sha256(os.fsencode(run)).hexdigest()
    marker = root / _OWNER
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if marker.is_symlink():
        raise SystemExit(f"refusing symlink scratch owner in {root}")
    if marker.exists():
        if not marker.is_file() or marker.read_text().strip() != owner:
            raise SystemExit(f"scratch {root} belongs to another run")
        if getattr(node, "scratch_claim", None) == (root, owner):
            return
    else:
        if any(root.iterdir()) and not _legacy_scratch(run, root):
            raise SystemExit(f"refusing non-empty unowned scratch {root}")
        with marker.open("x") as stream:
            stream.write(owner + "\n")
    if node.others:
        d, m = shlex.quote(str(root)), shlex.quote(str(marker))
        script = (_no_links(root) + f"mkdir -p -- {shlex.quote(str(root.parent))} || exit 1; "
                  f"if mkdir -m 700 -- {d} 2>/dev/null; then "
                  f"(set -C; echo {owner} > {m}) || exit 1; fi; "
                  f'test ! -L {m} && test -f {m} && test "$(cat -- {m})" = {owner} || exit 1')
        on_hosts(site, node, script, node.others)
    node.scratch_claim = root, owner


def scratch_guard(node: Node, path: Path) -> str:
    """Shell precondition for a write or cleanup. Validate the peer's path in the same remote step."""
    path = path.absolute()
    script = _no_links(path)
    claim = getattr(node, "scratch_claim", None)
    if claim:
        root, owner = claim
        if not path.is_relative_to(root):
            raise StepFailed(f"{path} is outside scratch {root}")
        m = shlex.quote(str(root / _OWNER))
        script += f'test ! -L {m} && test -f {m} && test "$(cat -- {m})" = {owner} || exit 1; '
    return script


def clear_remote(site: Site, node: Node, d: Path, hosts: list):
    """Delete only the requested path, guarding its parents even on already claimed nodes."""
    if hosts:
        script = scratch_guard(node, d) + f"rm -rf -- {shlex.quote(str(d.absolute()))}"
        on_hosts(site, node, script, hosts)


def clear(site: Site, node: Node, d: Path):
    """Remove scratch on every node. Validate the local owner before any remote deletion."""
    d = Path(d).absolute()
    if any(part.is_symlink() for part in _path_parts(d)):
        raise StepFailed(f"refusing symlink in scratch path {d}")
    claim = getattr(node, "scratch_claim", None)
    if not claim:
        if not node.others and not d.exists():
            return  # a repeated finish has nothing to delete
        raise StepFailed(f"no scratch claim for {d}")
    root, owner = claim
    marker = root / _OWNER
    if not d.is_relative_to(root) or marker.is_symlink() or not marker.is_file() or marker.read_text().strip() != owner:
        raise StepFailed(f"cannot verify scratch ownership of {d}")
    clear_remote(site, node, d, node.others)
    if d.is_dir():
        shutil.rmtree(d)
    if d == root:
        node.scratch_claim = None


_ADDRESSES = {}


def ib_address(site: Site, node: Node, host: str) -> str:
    """The host's IPoIB address (site multinode.ipoib_prefix), read once."""
    if host not in _ADDRESSES:
        prefix = site.multinode["ipoib_prefix"]
        out = on_host(site, node, host, "ip -4 -o addr")
        found = [w.split("/")[0] for line in out.splitlines() for w in line.split() if w.startswith(prefix)]
        if not found:
            raise StepFailed(f"{host}: no IPv4 address in {prefix}")
        _ADDRESSES[host] = found[0]
    return _ADDRESSES[host]


def copy_address(site: Site, node: Node, host: str) -> str:
    """A node's address for copies: on multinode.copy_network (an IPv4 prefix, a fast network), or the
    address its name resolves to."""
    prefix = (site.multinode or {}).get("copy_network")
    if not prefix:
        return socket.gethostbyname(host)
    key = (host, prefix)
    if key not in _ADDRESSES:
        out = on_host(site, node, host, "ip -4 -o addr")
        found = [w.split("/")[0] for line in out.splitlines() for w in line.split() if w.startswith(prefix)]
        if not found:
            raise StepFailed(f"{host}: no IPv4 address in {prefix}")
        _ADDRESSES[key] = found[0]
    return _ADDRESSES[key]


def apply_env(site: Site):
    """The site's environment into the driver's own, once at the start: every step inherits it (as bt's env.sh
    did for the batch script), and the rank wrapper finds the network device rules in BOOTLAB_NET_DEVICES."""
    for k in site.env_unset:
        os.environ.pop(k, None)
    os.environ.update({k: str(v) for k, v in site.env.items()})
    os.environ.update(net_env(site))


def net_env(site: Site) -> dict:
    """What rank_env.sh reads: the device rules, and for ib:auto the site's excluded ports and the address of the
    runs file system's server (its route picks between IB ports of equal rate)."""
    rules = site.mpi.get("net_devices") or []
    if not rules:
        return {}
    env = {"BOOTLAB_NET_DEVICES": " ".join(rules)}
    if "ib:auto" in rules:
        from .probe import mount_of, opt, parse_mountinfo
        m = mount_of(site.runs, parse_mountinfo(Path("/proc/self/mountinfo").read_text())) or {}
        addr = opt(m.get("options", ""), "addr") if m.get("fstype", "").startswith("nfs") else None
        env["BOOTLAB_IB_EXCLUDE"] = " ".join(site.mpi.get("ib_exclude", []))
        if addr:
            env["BOOTLAB_ROUTE_ADDR"] = addr
    return env


def net_report(site: Site, node: "Node") -> list:
    """driver.log lines: each node's network device for MPI and why (rank_env.sh's own choice, so what the ranks
    get). The variables go in the script: a remote shell over ssh does not have the driver's environment."""
    env = net_env(site)
    if not env:
        return []
    assign = " ".join(f"{k}={shlex.quote(v)}" for k, v in {**env, "BOOTLAB_NET_EXPLAIN": "1"}.items())
    out = on_hosts(site, node, f"{assign} bash {shlex.quote(site.rank_env)} true")
    return [f"MPI device {line}" for h in node.all_hosts for line in out[h].splitlines() if line.strip()]


# Each node: the runs file system's type and options, and for NFS the device its server is routed over and that
# device's type (/sys/class/net/<dev>/type: 1 Ethernet, 32 InfiniBand, i.e. IPoIB). The mount is the last line of
# /proc/self/mountinfo on the longest mount point above the path: an automounted NFS sits on its autofs entry at
# the same point (findmnt -T names the autofs one; so does /proc/self/mountstats).
RUNS_NET_SCRIPT = (
    'p=$(realpath -m {runs}); ls "$p" > /dev/null 2>&1; '
    'set -- $(awk -v p="$p" \'{{split($0, h, " - "); split(h[1], a, " "); split(h[2], b, " "); m = a[5]; '
    'if ((p == m || index(p, (m == "/" ? "" : m) "/") == 1) && length(m) >= n) '
    '{{n = length(m); f = b[1]; o = a[6] "," b[3]}}}} END {{print f, o}}\' "${{BOOTLAB_MOUNTINFO:-/proc/self/mountinfo}}"); '
    'f=${{1:-}}; o=,${{2:-}},; a=; pr=; d=; t=; '
    'case $o in *,addr=*) a=${{o##*,addr=}}; a=${{a%%,*}} ;; esac; '
    'case $o in *,proto=*) pr=${{o##*,proto=}}; pr=${{pr%%,*}} ;; esac; '
    'if [ -n "$a" ]; then set -- $(ip route get "$a" 2>/dev/null); '
    'while [ $# -gt 1 ] && [ "$1" != dev ]; do shift; done; d=${{2:-}}; t=$(cat /sys/class/net/$d/type 2>/dev/null); fi; '
    'echo "${{f:--}} ${{a:--}} ${{pr:--}} ${{d:--}} ${{t:--}}"')
NET_KINDS = {"1": "ethernet", "32": "ipoib"}


def runs_network_lines(site: Site, out: dict) -> list:
    """driver.log lines from RUNS_NET_SCRIPT's output (host -> "fstype addr proto dev type"): each node's way to
    the runs file system, and a warning where it is not what the probe saw (site.shared_network): only a
    warning. An autofs map with two server addresses falls back to the slower one when the fast network is down at
    mount time and stays there; whether a run then slows down or hangs is untested."""
    want = site.shared_network or {}
    lines = []
    for h, text in out.items():
        fstype, addr, proto, dev, typ = (text.split() + ["-"] * 5)[:5]
        if not fstype.startswith("nfs"):
            lines.append(f"runs file system on {h}: {fstype}")
            continue
        kind = "rdma" if proto == "rdma" else NET_KINDS.get(typ, f"type {typ}")
        lines.append(f"runs file system on {h}: {fstype} server {addr} over {dev} ({kind})")
        if want and (addr != want.get("server") or kind != want.get("network")):
            lines.append(f"warning: {h}: the runs file system's server is {addr} over {dev} ({kind}); the probe saw "
                         f"{want.get('server')} over {want.get('network')} ({want.get('basis', 'site')}). The mount may "
                         f"have fallen back to another network; whether a run then slows down or hangs is untested; "
                         f"the run goes on")
    return lines


def runs_network(site: Site, node: "Node") -> list:
    out = on_hosts(site, node, RUNS_NET_SCRIPT.format(runs=shlex.quote(site.runs)))
    return runs_network_lines(site, {h: out[h].strip() for h in node.all_hosts})


def runs_measured_note(site: Site) -> list:
    """driver.log at the start: a warning when the runs directory is not in a directory the probe measured the
    shared file system in (site gen's shared_measured_at). On one NFS mount two directories can write 2 GiB
    in 4-9 s and in 0.8 s (two disk arrays behind the server's export), so the scratch choice's shared
    numbers hold only where they were measured. Nothing for a site without the field (hand-written)."""
    if not site.shared_measured_at:
        return []
    runs = os.path.realpath(site.runs)
    if any(runs == m or runs.startswith(m.rstrip("/") + "/") for m in site.shared_measured_at):
        return []
    return [f"warning: the runs directory {runs} is not in the directory the probe measured the shared file system "
            f"in ({', '.join(site.shared_measured_at)}): the scratch choice's shared numbers may not hold for it "
            f"(another disk array behind the same mount); the run goes on"]


def scratch_candidates(value) -> list:
    return [value] if isinstance(value, str) else list(value)


def probe_dirs(site: "Site", node: "Node", candidates: list, hosts: list) -> dict:
    """host -> [(resolved path, writable, free GB)] for each candidate that is not "shared": the path with the
    node's environment ($TMPDIR, $USER, ...), whether a directory and a file can be made in it there, its free
    space. One remote call for all the nodes (an external boundary, checked once at the start)."""
    lines = []
    for c in candidates:
        if c != "shared":
            parts = re.split(r"(\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\}))", c, flags=re.ASCII)
            expr = "".join(f'"{p}"' if i % 2 else shlex.quote(p) for i, p in enumerate(parts))
            lines.append(f'p=$(exec 2>/dev/null; set -u; printf "%s" {expr}) || p=; w=0; '
                         'if test -n "$p" && mkdir -p -- "$p" 2>/dev/null && '
                         't=$(mktemp -d -- "$p/.bootlab-probe-XXXXXXXX" 2>/dev/null); then '
                         'if : > "$t/f" 2>/dev/null; then w=1; rm -f -- "$t/f"; fi; rmdir -- "$t"; fi; '
                         'g=$(df -Pk "$p" 2>/dev/null | awk "NR == 2 {printf \\"%.0f\\", \\$4 / 1048576}"); '
                         'printf "%s|%s|%s\\n" "$p" "$w" "${g:-0}"')
    out = on_hosts(site, node, "\n".join(lines), hosts)
    return {h: [tuple(l.split("|")) for l in out[h].splitlines() if l] for h in hosts}


def choose_scratch(site: "Site", node: "Node", run_dir: Path):
    """The run's scratch directory from site.scratch (one path: as before, no probe); the generator's blocks go
    in it (blocks on /tmp or on NFS made no measurable difference). Candidates in order: the first
    that every node of the job resolves to the same path and can write; "shared" is <run dir>/work on the runs
    file system, which every node sees (nothing copied between nodes, Node.shared). Returns (scratch, shared,
    notes)."""
    cands = scratch_candidates(site.scratch)
    if len(cands) == 1 and cands[0] != "shared":
        scratch = Path(os.path.expandvars(cands[0])) / run_dir.name
        notes = [f"scratch {scratch} (the site's one path)"]
        shared = False
    else:
        found = probe_dirs(site, node, cands, node.all_hosts)
        notes, scratch, shared, i = [], None, False, 0
        for c in cands:
            if c == "shared":
                scratch, shared = run_dir / "work", True
                notes.append(f"scratch {scratch}: shared, on the runs file system every node sees")
                break
            got = [found[h][i] for h in node.all_hosts]
            i += 1
            paths = {p for p, _, _ in got}
            ok = len(paths) == 1 and all(w == "1" for _, w, _ in got)
            notes.append(f"candidate {c}: " + ", ".join(f"{h} {p} {'writable' if w == '1' else 'not writable'} "
                                                        f"{g} GB free" for h, (p, w, g) in zip(node.all_hosts, got)))
            if ok:
                scratch = Path(paths.pop()) / run_dir.name
                notes.append(f"scratch {scratch}")
                break
        if scratch is None:
            raise SystemExit("no scratch candidate is writable on every node:\n  " + "\n  ".join(notes))
    return scratch, shared, notes
