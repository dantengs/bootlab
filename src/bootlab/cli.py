"""bootlab run <run.toml> | resume <run dir> | submit [--resume] [--dry] [--systemd] <run.toml | run dir> | summary
<run dir> | stop <run dir> | bench <run.toml> [--node <host>] | regress [--node <host>] [--dry] [--wait] |
efm [submit | run] <run dir> [--node <host>] | probe ... | site ....

A run is a Skydive, or a scan (one solve per point, one node) when run.toml has [scan] (built-in models,
docs/en/interfaces.md section 19).

Without Slurm (launcher local, execute.site_launcher) submit starts the driver in the background on this machine
and stop ends it (README: a workstation without Slurm).

run and resume work inside a Slurm allocation (sites/<site>/run.sbatch) of one node, or of several of one type
for the solver (run.toml [resources]); submit, on the login node, chooses the nodes and calls sbatch; summary
works anywhere.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import tomllib
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

from . import bench, benchrun, builtin, execute, inputs, layout, probe, regress, report, scan, sitegen, skydive, trajectory
from . import dual_mu_deploy, feasibility, run_identity, search, skydive_journal, solver_io
from .checkpoint_store import CheckpointStore
from .solver_modes import dual_program, option_errors, preflight_program


def _snapshot_run_toml(problem, paths: dict) -> bytes:
    """Use the run's local copies. Keep the example files' comments and spacing."""
    run = problem.run
    changed = {k: v for k, v in paths.items() if run["inputs"][k] != v}
    source = problem.run_toml.read_bytes()
    if run.get("skydive", {}).get("dual_mu") and tomllib.loads(source.decode("utf-8")) != run:
        # Record every inferred option. Resume and replay read the immutable choice literally.
        return sitegen.write_toml({**run, "inputs": {**run["inputs"], **paths}}, {}).encode("utf-8")
    if not changed:
        return source

    # The examples start with comments and string assignments, then [inputs].
    # Follow that layout only up to the last path we need to change.
    lines = source.decode("utf-8").split("\n")
    in_inputs = False
    for i, line in enumerate(lines):
        code = line.partition("#")[0].strip()
        if not code:
            continue
        if code == "[inputs]":
            in_inputs = True
            continue
        field = re.fullmatch(r'''([ \t]*([\w-]+)[ \t]*=[ \t]*)("[^"\\]*"|'[^']*')([ \t]*(?:#.*)?\r?)''', line)
        if not field:
            break
        prefix, key, _, suffix = field.groups()
        if in_inputs and key in changed:
            lines[i] = prefix + sitegen.toml_value(changed.pop(key)) + suffix
            if not changed:
                return "\n".join(lines).encode("utf-8")

    return sitegen.write_toml({**run, "inputs": {**run["inputs"], **paths}}, {}).encode("utf-8")


def _new_run_dir(problem, site, *, locks=None) -> Path:
    name = problem.run["name"]
    d = Path(site.runs) / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    paths = {"model": "model.json", "spectrum": "spectrum.toml", "objective": "objective.toml"}
    snapshot = _snapshot_run_toml(problem, paths)
    d.mkdir(parents=True)
    if locks is not None:
        # Acquire before publishing run.toml, which makes the directory resumable.
        locks.enter_context(run_lock(d))
    # The run keeps its own copy of the inputs; run.toml there points at them, so a resume reads the copies.
    (d / paths["model"]).write_text(json.dumps(problem.model, indent=1) + "\n")
    base = problem.run_toml.parent
    for key in ("spectrum", "objective"):
        shutil.copy(base / problem.run["inputs"][key], d / paths[key])
    (d / "run.toml").write_bytes(snapshot)
    return d


def note_image(r):
    """The image's sha256, once at the start of a run or resume: it fixes every program the run uses, the
    generator among them (result.json versions; the image's /opt/bootlab/MANIFEST lists them)."""
    with open(r.site.sif, "rb") as f:
        r.sif_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    r.log(report.item("image", f"{Path(r.site.sif).name} (sha256 {r.sif_sha256[:12]})"))
    if isinstance(r, builtin.Skydive) or getattr(r.p, "sampled_o2", False):
        r.detail(f"image {r.site.sif} sha256 {r.sif_sha256}; generator {r.gen['program']} "
                 f"{'in it' if r.gen.get('container') else 'on the host'}; pmp2sdp {r.pmp2sdp}, solver {r.dynamical_sdp}")
    else:
        r.detail(f"image {r.site.sif} sha256 {r.sif_sha256}; generator {r.versions()['generator']} in it")


def log_lines(r, lines: list):
    """The start's lines on the site and the nodes: warnings to the job's output too, the rest to driver.log."""
    for line in lines:
        if line.startswith("warning: "):
            r.warn(line[len("warning: "):])
        else:
            r.detail(line)


def log_run_toml(r, run_dir: Path):
    """run.toml into driver.log at a run's start, and at a resume's only when it changed since the last one there."""
    text = (run_dir / "run.toml").read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()[:12]
    log = run_dir / "driver.log"
    before = re.findall(r"run\.toml sha256 ([0-9a-f]{12})", log.read_text()) if log.exists() else []
    if before and before[-1] == sha:
        r.log(report.item("run.toml", f"unchanged since the last start (sha256 {sha})"))
        return
    r.log(report.item("run.toml", ("changed since the last start: " if before else "") + f"sha256 {sha}, in driver.log"))
    r.detail(f"run.toml sha256 {sha}:\n{text}")


def here(problem, site) -> execute.Node:
    """This job's nodes, checked against run.toml [resources] and the site before anything runs; the site's
    environment applied to the driver's first, so every step inherits it."""
    execute.apply_env(site)
    launcher, why = execute.site_launcher(site)
    node = execute.Node.here(site.node_types, launcher, site.mem_gb)
    node.launcher_why = why
    mn = layout.multinode_of({"multinode": site.multinode}) if site.multinode else None
    layout.check_allocation(node.all_hosts, problem.run.get("resources", {}), site.node_types, mn)
    return node


def multinode_note(problem, site) -> list:
    """driver.log: whether several nodes are allowed, when run.toml says allow_multinode (an override is
    written down with the probe's basis and the risk)."""
    res = problem.run.get("resources", {})
    if "allow_multinode" not in res:
        return []
    mn = layout.multinode_of({"multinode": site.multinode}) if site.multinode else None
    return [layout.permitted(res, mn)[1] or f"allow_multinode = {str(res['allow_multinode']).lower()}"]


def make_run(problem, site, node, run_dir: Path, kind: str = "run"):
    """The Run with its scratch chosen (execute.choose_scratch) and those directories bound into the container;
    first the run directory's file system checked for hard links (execute.check_hard_links). Its start block
    begins (kind: run or resume)."""
    execute.check_hard_links(run_dir)
    scratch, shared, notes = execute.choose_scratch(site, node, run_dir)
    node.shared = shared and node.multi
    execute.prepare_scratch(site, node, run_dir, scratch)
    site = execute.with_binds(site, [scratch, run_dir])     # run_dir: the solver's checkpoint/
    runner = builtin.Skydive if problem.builtin else skydive.Run
    if getattr(problem, "sampled_o2", False):
        from .sdpx_skydive import Skydive
        runner = Skydive
    r = runner(problem, site, node, run_dir, scratch)
    r.scratch_info = {"dir": str(scratch), "shared": shared, "transfer":
                      "none" if node.shared else (site.transfer if node.multi else "none")}
    r.log(report.header(kind, run_dir.name))
    r.log(report.item("node", where(node)))
    r.log(report.item("scratch", str(scratch)))
    r.detail(f"site {site.name} ({site.site_dir}); runs {site.runs}; driver python {site.python or 'none'}")
    for n in notes:
        r.detail(n)
    if site.scratch_basis:
        r.detail(site.scratch_basis)
    return r


def start_lines(problem, site, run_site, node) -> list:
    """driver.log at a run's or a resume's start: the multinode rule, each node's MPI device, each node's route to
    the runs file system, and how the copies reach each node."""
    local = [f"physical cores {node.cores} (cpus {','.join(map(str, node.cpus))}), memory {node.mem_mb} MB "
             f"available at the start" + (f" (at most the site's mem_gb {site.mem_gb})" if site.mem_gb else "")] \
        if node.launcher == "local" else []
    return ([f"launcher {node.launcher}: {node.launcher_why}"] + local
            + multinode_note(problem, site) + execute.net_report(run_site, node) + execute.runs_network(run_site, node)
            + execute.copy_report(run_site, node) + execute.runs_measured_note(run_site))


def where(node) -> str:
    each = f"{node.node_type}, {node.cores} physical cores, {node.mem_mb} MB"
    if node.multi:
        return f"{len(node.hosts)} nodes {', '.join(node.hosts)} ({each} each; the driver on {node.host})"
    return f"{node.host} ({each})"


def cmd_check_dual_mu(args):
    site = execute.load_site(args.site or execute.site_name({}))
    options = dict(beta=args.beta_proposals, optimized=args.optimized, sparse=args.sparse)
    key = dual_mu_deploy.site_key(**options)
    program = getattr(site, key, None)
    dual_mu_deploy.check(site, program, probe=True, **options)
    revision, digest = dual_mu_deploy.pin(**options)
    print(f"{program}\nSDPB {revision}\nSHA256 {digest}\nimage {site.sif}")


def cmd_run(args, *, fresh=True):
    problem = inputs.load(args.run_toml, fresh=fresh)
    inputs.require_run(problem)
    site = execute.load_site(execute.site_name(problem.run.get("exec", {})))
    preflight_program(problem, site, probe=True)
    node = here(problem, site)
    if node.launcher == "local":
        if "feasibility" in problem.run:
            search.check_file(Path(site.runs) / ".local.lock")
        execute.local_lock(Path(site.runs), f"run {args.run_toml}")
    with ExitStack() as locks:
        run_dir = _new_run_dir(problem, site, locks=locks)
        return _start_run(problem, site, node, run_dir)


def _start_run(problem, site, node, run_dir):
    if node.launcher == "local" and "feasibility" not in problem.run:
        execute.write_driver_pid(run_dir)
    problem = inputs.load(run_dir / "run.toml")
    if "scan" in problem.run:
        return run_scan(problem, site, node, run_dir, "run")
    if "feasibility" in problem.run:
        return run_feasibility(problem, site, node, run_dir)
    r = make_run(problem, site, node, run_dir)
    log_lines(r, start_lines(problem, site, r.site, node))
    given = problem.run["skydive"].get("block_timings")
    if given:   # the block costs of an earlier run: no timing run, that run's block mapping
        r.ck.mkdir(parents=True, exist_ok=True)
        shutil.copy(given, r.ck / "block_timings")
        r.detail(f"block_timings from {given} (sha256 {hashlib.sha256(Path(given).read_bytes()).hexdigest()}): "
                 f"the solver's first call makes no timing run")
    note_image(r)
    log_run_toml(r, run_dir)
    s = skydive.start_state(problem)
    for line in report.problem_items(problem, s["x"], s["n"], r.watch()):
        r.log(line)
    for w in problem.warnings + inputs.spectrum_warnings(problem, s["x"]):   # the values' warnings at the start
        r.warn(w)
    r.loop(s["x"], s["n"], s["bfgs"], s["boundary_on"], s["procs"])
    write_summary(run_dir)
    return run_dir


def resume_call(problem, run_dir, *, node=None, scratch=None, history=None):
    """Return the committed trajectory and, if proven, the call whose record or ending is pending."""
    if history is None:
        history = skydive.read_records(run_dir, problem=problem)
    completed = skydive.completed_dive(problem, run_dir, history, node=node, scratch=scratch)
    if completed or not history or history[-1]["verdict"] != "optimal":
        return history, completed
    last = history[-1]
    full = last.get("precision", problem.solver_precision()) == problem.solver_precision()
    result = run_dir / "result.json"
    if full and result.is_file() and not (run_dir / "endpoint").exists():
        try:
            end = json.loads(result.read_text())
        except ValueError:
            end = None
        if (isinstance(end, dict) and end.get("status") == "stopped" and
                (end.get("steps"), end.get("x"), end.get("gap")) == (last["step"], last["x"], last.get("gap"))):
            return history, None
    for endpoint in ((True, False) if full else (False,)):
        completed = skydive.completed_dive(problem, run_dir, history[:-1], logged=last, endpoint=endpoint,
                                           node=node, scratch=scratch)
        if completed:
            return history, completed
    return (history[:-1] if full else history), None


def cmd_resume(args):
    run_dir = Path(args.run_dir).resolve()
    with run_lock(run_dir):
        return _resume_run(run_dir)


def _journal_stamp(run_dir):
    # Drivers predating the directory lock may still publish a new record or result.
    stamps = []
    for name in ("solves.jsonl", "result.json"):
        try:
            stat = (run_dir / name).stat()
        except FileNotFoundError:
            stamps.append(None)
        else:
            stamps.append((stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return stamps


def _resume_run(run_dir):
    problem = inputs.load(run_dir / "run.toml")
    inputs.require_run(problem)
    run_identity.check_mode(problem, run_dir)
    site = execute.load_site(execute.site_name(problem.run.get("exec", {})))
    if "skydive" in problem.run:
        run_identity.single_solver(site, run_dir)
    preflight_program(problem, site, probe=True)
    node = here(problem, site)
    if node.launcher == "local":
        old = run_dir / "driver.pid"
        if "feasibility" in problem.run:
            search.check_file(old)
            search.check_file(Path(site.runs) / ".local.lock")
        if old.exists():
            d = json.loads(old.read_text())
            if d.get("host") == node.host and execute.driver_running(run_dir, d):
                raise SystemExit(f"{run_dir}: its driver (process group {d['pgid']}) still runs: bin/bootlab stop first")
        execute.local_lock(Path(site.runs), f"resume {run_dir}")
    if "feasibility" in problem.run:
        return run_feasibility(problem, site, node, run_dir)
    stamp = _journal_stamp(run_dir)
    history = None if "scan" in problem.run else skydive.read_records(run_dir, problem=problem)
    if history is not None:
        run_identity.bind(problem, run_dir, history)
    if node.launcher == "local":
        execute.write_driver_pid(run_dir)
    if history is None:
        return run_scan(problem, site, node, run_dir, "resume")
    r = make_run(problem, site, node, run_dir, "resume")
    original_length = len(history)
    history, completed = resume_call(problem, run_dir, node=node, scratch=r.scratch, history=history)
    log_lines(r, start_lines(problem, site, r.site, node))
    note_image(r)
    log_run_toml(r, run_dir)

    def check_unchanged():
        if _journal_stamp(run_dir) != stamp:
            raise SystemExit(f"{run_dir}: journal or result changed during resume. Check for another driver.")

    check_unchanged()
    last = history[-1] if history else None
    ppn = last.get("procs") if last is not None else None
    if completed:
        prefix = history[:-1] if completed["recorded"] else history
        if trajectory.transition(prefix).rollback_source and not completed["endpoint"]:
            retry_layout(r.ck, prefix, node, ppn)
        if problem.builtin and completed["endpoint"] != "settled":
            logs = run_dir / "steps" / str(completed["call"]["step"])
            bits = completed["layout"]["precision"]
            if not logs.exists():
                logs = logs.with_name(f"{logs.name}-{bits}bits")
            archived = run_dir / "endpoint" / "pmp" / "sdpb.args.json"
            args_file = archived if completed["endpoint"] and archived.is_file() else logs / "sdpb.args.json"
            r.bound_solver = builtin.solver_options(args_file, builtin.pmp_precision(problem, bits))
            errors = option_errors(problem.run, generated=r.bound_solver, builtin=True)
            if errors:
                raise SystemExit("cannot recover generator settings: " + ", ".join(errors))
        if completed["endpoint"] != "settled":
            record = completed["call"]["record"]
            if completed["endpoint"] in ("kept", "rejected"):
                kept = r.ck_store.import_kept(record, run_dir / "endpoint" / "checkpoint")
            else:
                kept = r.ck_store.record_path(record)
            r.ck_store.restore(kept)
            if completed["endpoint"] == "rejected":
                (run_dir / "endpoint").rename(kept / "previous_endpoint")
        s = completed["state"]
    else:
        hot = place_checkpoint(r, run_dir, ppn, lines=history)
        s = skydive.resume_state(problem, run_dir, hot, lines=history)
        if not hot:
            r.detail("resume: cold start: its first solver call gets the gap upper limit (keep it at 1e-12 or below)")
            if last is not None and (r.node.multi or len(last.get("nodes", [last["node"]])) > 1 or
                                     layout.node_type_of(last["node"], site.node_types) != r.node.node_type):
                s["procs"] = None       # another layout: the processes from the bench again
    for line in report.problem_items(problem, s["x"], s["n"], r.watch()):
        r.log(line)
    for w in s.get("warnings", []):
        r.warn(w)
    check_unchanged()
    # Only a deliberately retracted optimum warrants removing a complete row.
    # A new complete append must never be treated as a torn tail.
    keep = len(history) if len(history) < original_length else None
    repaired = skydive.read_records(run_dir, repair_tail=True, problem=problem, keep=keep,
                                    before_truncate=check_unchanged)
    if repaired != history or _journal_stamp(run_dir)[1] != stamp[1]:
        raise SystemExit(f"{run_dir}: journal or result changed during recovery")
    (run_dir / "result.json").unlink(missing_ok=True)
    r.sdp_mem = s["pmp2sdp"]           # pmp2sdp's k, measured anew only on another node type (docs/en/interfaces.md 9)
    r.loop(s["x"], s["n"], s["bfgs"], s["boundary_on"], s["procs"], resume=True, completed=completed)
    write_summary(run_dir)


@contextmanager
def run_lock(run_dir, name=".run.lock"):
    """One driver per directory, including independent Slurm allocations. Never unlink the lock inode."""
    path = Path(run_dir) / name
    with search.open_journal(path, "ab", 0o600) as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            if isinstance(exc, PermissionError) and os.name != "nt":
                raise
            raise SystemExit(f"{run_dir}: another driver already holds the run lock") from None
        yield


def feasibility_lock(run_dir):
    # Keep excluding older feasibility drivers that only know this name.
    return run_lock(run_dir, ".feasibility.lock")


def run_feasibility(problem, site, node, run_dir: Path):
    if node.multi:
        raise SystemExit("feasibility currently supports one node")
    with feasibility_lock(run_dir):
        search.check_run_paths(run_dir)
        if node.launcher == "local":
            execute.write_driver_pid(run_dir)
        scratch, _, _ = execute.choose_scratch(site, node, run_dir)
        execute.prepare_scratch(site, node, run_dir, scratch)
        feasibility.Run(problem, site, node, run_dir, scratch).run()
        write_summary(run_dir)
    return run_dir


def run_scan(problem, site, node, run_dir: Path, how: str):
    """A scan's run or resume: one node; its scratch chosen as a Skydive's (execute.choose_scratch)."""
    if node.multi:
        raise SystemExit(f"a scan runs on one node; this job has {len(node.hosts)}")
    scratch, _, notes = execute.choose_scratch(site, node, run_dir)
    execute.prepare_scratch(site, node, run_dir, scratch)
    site = execute.with_binds(site, [scratch, run_dir])
    s = scan.Scan(problem, site, node, run_dir, scratch)
    s.log(report.header(how, run_dir.name))
    s.log(report.item("node", where(node)))
    s.log(report.item("scratch", str(scratch)))
    for line in [f"launcher {node.launcher}: {node.launcher_why}", *notes]:
        s.detail(line)
    log_run_toml(s, run_dir)
    for w in problem.warnings:
        s.warn(w)
    s.run()
    write_summary(run_dir)
    return run_dir


def records(run_dir: Path) -> list:
    return skydive.read_records(run_dir)


def last_record(run_dir: Path) -> dict | None:
    lines = records(run_dir)
    return lines[-1] if lines else None


def before_kept(ck: Path) -> bool:
    """A run's checkpoint/ from before kept/: then the run's copy of its last call's
    generation, saved after the call."""
    return CheckpointStore(ck).before_kept()


def old_layout(run_dir: Path, site) -> dict:
    """The layout of such a checkpoint/: its layout.json, or for one saved before there was one, one node
    with the last record's node and processes."""
    ck = run_dir / "checkpoint"
    try:
        saved = CheckpointStore(ck).layout(ck)
    except FileNotFoundError:
        pass
    else:
        if "generation" in saved and (type(saved["generation"]) is not int
                                      or saved["generation"] != CheckpointStore(ck).generation()):
            raise SystemExit(f"resume: inconsistent checkpoint generation in {ck}")
        _check_record(saved, last_record(run_dir), site)
        return {k: v for k, v in saved.items() if k != "generation"}
    last = last_record(run_dir)
    return {"nodes": [last["node"]], "node_type": layout.node_type_of(last["node"], site.node_types), "ppn": last["procs"]}


def retry_layout(ck: Path, lines: list, node=None, ppn=None) -> dict:
    """A jump that might still be rejected needs its source, even during a precision change."""
    source, _ = trajectory.origin(lines)
    if ppn is None:
        ppn = lines[-1].get("procs") or lines[source - 1]["procs"]
    store = CheckpointStore(ck)
    lay = store.jump_layout(source, node, ppn)
    _check_record(lay, lines[source - 1], None)
    if lines[-1]["verdict"] == "optimal":
        optimum = store.jump_layout(len(lines), node, ppn)
        _check_record(optimum, lines[-1], None)
        if (len(optimum["nodes"]), optimum["node_type"]) != (len(lay["nodes"]), lay["node_type"]):
            raise SystemExit(f"jump retry: MPI layouts differ for source record {source} and optimum record {len(lines)}")
        return optimum
    return lay


def _check_record(lay, row, site):
    host = row.get("node")
    types = getattr(site, "node_types", None)
    if (row.get("procs") and row["procs"] != lay["ppn"]
            or host and row.get("nodes", [host]) != lay["nodes"]
            or host and types and layout.node_type_of(host, types) != lay["node_type"]
            or "precision" in row and row["precision"] != lay.get("precision", row["precision"])):
        raise SystemExit("resume: invalid checkpoint layout, disagrees with the saved solve or site")


def _resume_snapshot(store, n, lines, site, default_bits=None):
    """A broken saved layout is not evidence that the new allocation needs a cold start."""
    try:
        kept = store.kept_for(n)
        if kept is None:
            return None, None
        row = lines[int(kept.name) - 1]
        lay = store.kept_layout(kept, default_bits=row.get("precision", default_bits))
        _check_record(lay, row, site)
        return kept, lay
    except (OSError, KeyError, TypeError, ValueError) as err:
        raise SystemExit(f"resume: invalid checkpoint in {store.ck}: {err}") from err


def resume_layout(run_dir: Path, site, *, lines=None):
    """The layout {nodes, node_type, ppn} of the generation a resume starts from, or None (none kept)."""
    ck = run_dir / "checkpoint"
    if lines is None:
        lines = records(run_dir)
    if not lines:
        return None
    n, exact = skydive.resume_checkpoint_record(lines)
    if exact:
        return retry_layout(ck, lines)
    if before_kept(ck):
        return old_layout(run_dir, site)
    return _resume_snapshot(CheckpointStore(ck), n, lines, site)[1]


def place_checkpoint(r, run_dir: Path, ppn, *, lines=None) -> bool:
    """Restore the checkpoint for a resume with the same layout (nodes, type and processes per node).
    A pending jump retry requires its exact source generation. Returns hot; driver.log says why."""
    ck = r.ck
    store = r.ck_store if hasattr(r, "ck_store") else CheckpointStore(ck)
    if store is None:
        return False
    if lines is None:
        lines = records(run_dir)
    if isinstance(getattr(r, "p", None), inputs.Problem):
        run_identity.verify(r.p, run_dir, lines)
    plan = trajectory.transition(lines)
    n, exact = plan.checkpoint
    bits = r.p.solver_precision() if hasattr(r, "p") else None
    if lines and not plan.rollback_source and store.before_kept():
        store.keep(len(lines), old_layout(run_dir, r.site), default_bits=bits)
        r.log(report.item("checkpoint", f"from before kept/: its generation {store.generation()} "
                                         f"kept for record {len(lines)}"))
    if exact:
        then = retry_layout(ck, lines, r.node, ppn)
        kept = store.record_path(n)
    else:
        # A first landing can resume its own unfinished solve, but still needs the source if it leaves.
        if plan.rollback_source:
            retry_layout(ck, lines, r.node, ppn)
        kept, then = _resume_snapshot(store, n, lines, r.site, bits) if lines else (None, None)
        if kept is None:
            r.log(report.item("checkpoint", "none kept: cold start"))
            shutil.rmtree(ck, ignore_errors=True)
            return False
    shape = f"{len(then['nodes'])} x {then['node_type']} x {then['ppn']} processes"
    now = (len(r.node.all_hosts), r.node.node_type, ppn)
    if not exact and (len(then["nodes"]), then["node_type"], then["ppn"]) != now:
        if plan.rollback_source:
            raise SystemExit(f"cannot change layout with a pending jump from record {plan.rollback_source}")
        r.log(report.item("checkpoint", f"layout changed: the checkpoint's {shape}, now {len(r.node.all_hosts)} x "
                                        f"{r.node.node_type} x {ppn} processes; the binary checkpoint holds each "
                                        f"rank's local blocks: cold start"))
        if "rank_bytes" in then:
            shutil.rmtree(ck)
        else:
            # A legacy rank might have lost whole blocks. Keep a fallback outside the new solver directory.
            ck.rename(ck.with_name(f"{ck.name}.before-cold-{time.time_ns()}"))
        return False
    g = store.restore(kept)
    r.log(report.item("checkpoint", f"generation {g} kept for record {kept.name}, {shape}: hot start"))
    return True


def sbatch_command(site, plan, what: str, target: Path, time_limit: str = None) -> list:
    """sbatch for one run or resume from the site alone (no batch script of its own): whole nodes, physical
    cores, the site's [slurm] options (time_limit in place of its time), the plan's nodes; the job sources the
    site's setup and starts the driver with the site's python."""
    if not site.python:
        raise SystemExit(f"site {site.name}: no python (the driver needs Python >= 3.11): the site's python, python "
                         f"in bootlab.toml, or <install root>/python (execute.site_paths)")
    s = site.slurm
    cmd = ["sbatch", "--job-name=bootlab", "--exclusive", "--hint=nomultithread", "--mem=0",
           f"--time={time_limit or s.get('time', '48:00:00')}", f"--output={Path(site.runs) / 'slurm-%j.out'}"]
    cmd += [f"--{k}={s[k]}" for k in ("partition", "account", "qos") if s.get(k)] + list(s.get("extra", []))
    cmd += layout.sbatch_args(plan) or ["--nodes=1"]
    setup = f". {shlex.quote(str(site.site_dir / site.setup))}; " if site.setup else ""
    wrap = (f"set -eu; {setup}export PYTHONPATH={shlex.quote(str(execute.REPO / 'src'))}; "
            f"exec {shlex.quote(site.python)} -m bootlab.cli {what} {shlex.quote(str(target))}")
    return cmd + ["--wrap", wrap]


def cmd_submit(args, what: str = None, time_limit: str = None):
    """On the login node: choose the nodes (layout.choose_nodes, or for --resume the checkpoint's layout) and
    sbatch run.sbatch with them; --dry prints the command only. what: the job's bootlab command (run, resume)."""
    if args.resume:
        run_dir = Path(args.target).resolve()
        problem = inputs.load(run_dir / "run.toml")
        run_identity.check_mode(problem, run_dir)
    else:
        problem = inputs.load(args.target, fresh=what in (None, "bench run"))
    inputs.require_run(problem)
    if getattr(args, "nodes", None):          # bootlab bench --node: that node, whatever run.toml says
        problem.run["resources"] = {"nodes": args.nodes}
    resources = problem.run.get("resources", {})
    if what == "bench run" and (problem.builtin or "feasibility" in problem.run or getattr(problem, "sampled_o2", False)):
        raise SystemExit("bench requires a scalar Skydive problem")
    table = "feasibility" in problem.run
    if table or "scan" in problem.run or what == "bench run":
        requested = resources.get("nodes", 1)
        if isinstance(requested, list) and len(requested) != 1:
            if table:
                raise SystemExit("feasibility currently supports one node")
            raise SystemExit("bench runs on one node" if what == "bench run" else "a scan runs on one node")
        resources = {**resources, "max_nodes": 1}
    if problem.run.get("skydive", {}).get("sparse_perturbations"):
        resources = {**resources, "max_nodes": 1}
    site = execute.load_site(execute.site_name(problem.run.get("exec", {})))
    preflight_program(problem, site)
    launcher, why = execute.site_launcher(site)
    sky = args.resume and "skydive" in problem.run
    if table:
        _, program = feasibility.programs(problem, site, run_dir if args.resume else None)
    elif args.resume and not sky:
        scan.read_records(run_dir)
    lines, completed = [], None
    if sky:
        run_identity.single_solver(site, run_dir)
        lines = skydive.read_records(run_dir, problem=problem)
        run_identity.verify(problem, run_dir, lines)
        lines, completed = resume_call(problem, run_dir, history=lines)
    prefix = lines[:-1] if completed and completed["recorded"] else lines
    exact = bool(trajectory.transition(prefix).rollback_source)
    if exact and not (completed and completed["endpoint"]):
        then = retry_layout(run_dir / "checkpoint", prefix, here(problem, site) if launcher == "local" else None)
    if completed:
        print(f"# resume: record {completed['call']['record']} has a completed solve")
    if launcher == "local":
        return local_submit(site, what or ("resume" if args.resume else "run"), Path(args.target).resolve(),
                            args.dry, getattr(args, "systemd", False), why)
    mn = layout.multinode_of({"multinode": site.multinode}) if site.multinode else \
        layout.Multinode(prefer=list(site.node_types), peers=[], max_nodes=1, min_efficiency=1.0, min_gain=1.0,
                         allowed=False, basis="the site has no [multinode]")
    if completed:
        then = completed["layout"]
    elif not exact:
        then = resume_layout(run_dir, site, lines=lines) if sky else None
    out = subprocess.run(["sinfo", "-N", "-h", "-o", "%N %T"], capture_output=True, text=True, check=True).stdout
    snapshot = sorted({tuple(line.split()[:2]) for line in out.splitlines() if line.strip()})
    if then:
        plan = layout.resume_plan(then, site.node_types, mn, snapshot, problem.run.get("resources", {}), exact=exact)
    else:
        benches = {t: bench.load_bench(site.bench_dir, t) for t in site.node_types}
        plan = layout.choose_nodes(resources, site.node_types, mn, benches,
                                   layout.problem_key(problem), snapshot, site.transport,
                                   program=program if table else layout.solver_program(problem, site),
                                   precision=problem.solver_precision())
    cmd = sbatch_command(site, plan, what or ("resume" if args.resume else "run"), Path(args.target).resolve(),
                         time_limit)
    for line in plan.reasons:
        print(f"# {line}")
    print(shlex.join(cmd))
    if not args.dry:
        Path(site.runs).mkdir(parents=True, exist_ok=True)     # sbatch's --output goes there
        subprocess.run(cmd, check=True)


def cmd_bench(args):
    """bootlab bench <run.toml> [--node <host>] [--time] [--dry] (login node): one job of one whole node runs
    `bench run`, which measures the generator, pmp2sdp and the solver on the run's problem (benchrun) and adds
    the rows to the site's bench file of that node type."""
    if len(args.words) > 2 or (len(args.words) == 2 and args.words[0] != "run"):
        raise SystemExit("bootlab bench <run.toml> [--node <host>] | bench run <run.toml>")
    args.action, args.target = ("run", args.words[1]) if len(args.words) == 2 else ("submit", args.words[0])
    if args.action == "submit":
        return cmd_submit(argparse.Namespace(target=args.target, resume=False, dry=args.dry, systemd=False,
                                             nodes=[args.node] if args.node else None),
                          what="bench run", time_limit=args.time)
    if args.dry:
        raise SystemExit("bench run does not support --dry. Use bench <card> --dry to preview submission.")
    problem = inputs.load(args.target, fresh=True)
    inputs.require_run(problem)
    if problem.builtin or "feasibility" in problem.run or getattr(problem, "sampled_o2", False):
        raise SystemExit("bench requires a scalar Skydive problem")
    site = execute.load_site(execute.site_name(problem.run.get("exec", {})))
    preflight_program(problem, site)
    node = here(problem, site)
    if node.multi:
        raise SystemExit("bench runs on one node")
    if node.launcher == "local":
        execute.local_lock(Path(site.runs), f"bench {args.target}")
    work = Path(site.runs) / f"bench-{problem.run['name']}-{time.strftime('%Y%m%d-%H%M%S')}"
    work.mkdir(parents=True)
    scratch, shared, notes = execute.choose_scratch(site, node, work)
    node.shared = shared and node.multi
    execute.prepare_scratch(site, node, work, scratch)
    site = execute.with_binds(site, [scratch, work])

    def log(msg):
        line = f"{execute.now()} {msg}"
        print(line, flush=True)
        with open(work / "bench.log", "a") as f:
            f.write(line + "\n")
    for n in notes:
        log(n)
    log(f"bench of {problem.model_name} Lambda {problem.numerics['lambda']} on {node.host} "
        f"({node.node_type}, {node.cores} physical cores)")
    try:
        rows = benchrun.measure(problem, site, node, work, Path(scratch), log)
    except execute.StepFailed as e:
        raise SystemExit(f"bench: {e}") from None
    finally:
        execute.clear(site, node, Path(scratch))
    if not rows["solver"]:
        raise SystemExit(f"bench: no solver row measured (see {work})")
    path = benchrun.append_rows(site.bench_dir, node.node_type, node.cores, rows)
    log(f"rows added to {path}: " + ", ".join(f"{len(v)} {k}" for k, v in rows.items()))


def cmd_regress(args):
    """bootlab regress: on the login node, the regression's inputs (examples/ising, three
    steps) in <runs>/regress-input-<time>-<pid>/ (two in the same second apart) and a job of one whole node that runs them and checks them against
    bt r3.8's steps (regress.check); in the job (run), the run and the check; check, a run directory anywhere.
    PASS or FAIL in the job's output and in <run dir>/regress.json; FAIL exits 1."""
    if getattr(args, "dry", False) and (args.action != "submit" or args.wait):
        raise SystemExit("regress --dry is only for submission and cannot be combined with --wait")
    if args.action == "check" or args.action == "run":
        if not args.target:
            raise SystemExit(f"regress {args.action} needs a target")
        card = Path(args.target) / "run.toml" if args.action == "check" else Path(args.target)
        if card.is_file() and "feasibility" in tomllib.loads(card.read_text(encoding="utf-8")):
            raise SystemExit("regress requires a Skydive problem")
        run_dir = Path(args.target) if args.action == "check" else cmd_run(argparse.Namespace(run_toml=args.target),
                                                                          fresh=False)
        ok, lines, report = regress.check(run_dir.resolve())
        print("\n".join(lines))
        (run_dir / "regress.json").write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(0 if ok else 1)
    site = execute.load_site(execute.site_name({"site": args.site} if args.site else {}))
    run_toml = regress.input_dir(Path(site.runs) / f"regress-input-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}",
                                 args.site,
                                 args.node and [args.node])
    print(f"# inputs {run_toml.parent}")
    if args.wait:              # local mode: run it here and print PASS or FAIL
        if execute.site_launcher(site)[0] != "local":
            raise SystemExit("--wait is for local mode (on a cluster the job runs it)")
        return cmd_regress(argparse.Namespace(action="run", target=str(run_toml)))
    cmd_submit(argparse.Namespace(target=str(run_toml), resume=False, dry=args.dry), what="regress run",
               time_limit=args.time)


def cmd_selftest(args):
    """bootlab selftest: every unit test under the install root's tests/ with this Python (no cluster needed);
    exits 1 when one fails. install.sh runs it after its own checks and only warns on a failure."""
    import unittest
    os.chdir(execute.REPO)
    prog = unittest.main(module=None, exit=False, verbosity=1,
                         argv=["bootlab selftest", "discover", "-s", str(execute.REPO / "tests")])
    raise SystemExit(0 if prog.result.wasSuccessful() else 1)


BOOT = "import sys; sys.path.insert(0, sys.argv.pop(1)); from bootlab.cli import main; main(sys.argv[1:])"


def local_submit(site, what: str, target: Path, dry: bool, systemd: bool, why: str):
    """bootlab submit on a machine without Slurm: the driver started in the background in
    a session of its own (setsid; its process group is what bootlab stop reaches), output to
    <runs>/local-<what>-<time>.log; with systemd, as a transient user unit (it outlives the login only with
    loginctl enable-linger; some systems end a session's processes at logout, KillUserProcesses)."""
    runs = Path(site.runs)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = runs / f"local-{what.replace(' ', '-')}-{stamp}.log"
    cmd = [site.python or sys.executable, "-I", "-c", BOOT, str(execute.REPO / "src"), *what.split(), str(target)]
    if systemd:
        keep = {k: v for k, v in os.environ.items()
                if k in ("PATH", "HOME", "USER", "LANG", "MODULEPATH", "BOOTLAB_RUNS") or k.startswith("APPTAINER")}
        cmd = (["systemd-run", "--user", "--quiet", "--collect", "--unit", f"bootlab-{stamp}",
                "-p", f"WorkingDirectory={os.getcwd()}", "-p", f"StandardOutput=append:{log}",
                "-p", f"StandardError=append:{log}"] + [a for k, v in keep.items() for a in ("--setenv", f"{k}={v}")]
               + cmd)
    print(f"# launcher local: {why}")
    print(" ".join(shlex.quote(c) for c in cmd))
    if dry:
        return
    runs.mkdir(parents=True, exist_ok=True)
    held = execute.lock_holder(runs)
    if held:
        raise SystemExit(f"another local run is going: {held}")
    if systemd:
        subprocess.run(cmd, check=True)
        print(f"started as the user unit bootlab-{stamp}; log {log}")
        return
    with open(log, "ab") as out:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True)
    print(f"started: process group {p.pid}, log {log}; bin/bootlab stop <run dir> ends it")


def cmd_stop(args):
    """bootlab stop <run dir> (local mode): while the solver runs, SIGTERM to its ranks only, which write the
    checkpoint and end the call ("SIGTERM signal received"), so the driver records the step as unfinished and
    ends (mpirun given a SIGTERM would SIGKILL the ranks a few seconds later); before that, SIGTERM to the
    driver's process group (the step is done again from the last checkpoint on resume). Waits up to --wait
    seconds for the driver's group to end."""
    run_dir = Path(args.run_dir).resolve()
    d = json.loads((run_dir / "driver.pid").read_text())
    host = socket.gethostname().split(".")[0]
    if d["host"] != host:
        raise SystemExit(f"{run_dir}: its driver runs on {d['host']}, this is {host}")
    if not execute.driver_running(run_dir, d, for_stop=True):
        print(f"{run_dir}: no driver runs (process group {d['pgid']})")
        return
    problem = inputs.load(run_dir / "run.toml")
    site = execute.load_site(execute.site_name(problem.run.get("exec", {})))
    program = site.dynamical_sdp
    if "feasibility" in problem.run:
        _, program = feasibility.programs(problem, site, run_dir, for_stop=True)
    elif problem.builtin and "scan" not in problem.run:
        program = site.generators[problem.model["generator"]].get("dynamical_sdp", program)
    ranks = execute.solver_ranks(d["pid"], dual_program(problem, site) or program)
    if not execute.driver_running(run_dir, d, for_stop=True):
        return
    if ranks:
        for p in ranks:
            os.kill(p, signal.SIGTERM)
        print(f"SIGTERM to the solver's {len(ranks)} ranks: they write the checkpoint and end the call")
    else:
        os.killpg(d["pgid"], signal.SIGTERM)
        print(f"SIGTERM to the driver's process group {d['pgid']} (no solver running)")
    t = time.time() + args.wait
    while time.time() < t and execute.group_alive(d["pgid"]):
        time.sleep(1)
    print(f"{run_dir}: " + ("still running after the wait" if execute.group_alive(d["pgid"]) else "stopped;"
                            " bin/bootlab submit --resume continues it"))


def short(v, digits=8):
    """A number of the records cut to `digits` significant digits for summary.md (docs/en/interfaces.md section 12)."""
    if v is None:
        return ""
    s = str(v)
    return s if len(s) <= digits + 2 else f"{float(s):.{digits}g}"


def write_summary(run_dir: Path, *, echo=False):
    run_dir = Path(run_dir)
    with open(run_dir / "run.toml", "rb") as f:
        run = tomllib.load(f)
    if "scan" in run:
        return scan.write_summary(run_dir, run)
    if "feasibility" in run:
        search.check_file(run_dir / "summary.md")
        text = feasibility.write_summary(run_dir)
        if echo:
            print(text, end="")
        return text
    lines = records(run_dir)
    result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").exists() else None
    ending = skydive.ending(result["status"], result["reason"], result.get("n_bound")) if result else "not finished"
    if result:
        result["position"] = report.end_position(lines, result["x"], run_dir)
    out = report.summary_md(run_dir.name, run, lines, result, ending)    # report: the step table, events, time
    out += efm_summary(run_dir, result=result)
    (run_dir / "summary.md").write_text("\n".join(out) + "\n")
    if echo:
        if result:
            coords = run["coords"]["names"]
            watch = report.watched(coords, inputs.boundary_direction(run))
            print("\n".join(report.end_items(result, lines, coords, watch, ending)))
        else:
            print(f"{run_dir.name}: not finished, {len(lines)} records")


def cmd_summary(args):
    """bootlab summary <run dir>: summary.md written again from the records, and the end block printed."""
    run_dir = Path(args.run_dir)
    ending = write_summary(run_dir, echo=True)
    if ending is not None:
        print(f"{run_dir.name}: {ending}")
    print(run_dir / "summary.md")


def endpoint_spectrum(run_dir: Path, result, data: dict):
    """The first still matching spectrum registered by the converged run. Older runs can show the
    automatic spectrum made directly from the retained endpoint, when its paths and solve agree."""
    if not result or result["status"] != "converged":
        return None
    if "endpoint_efm" in result:
        coords, point, fixed = result["coords"], result["x"], {}
        marker = run_dir / ".physics.json"
        if marker.exists():
            try:
                fixed = json.loads(marker.read_text())["fixed"]
                if not isinstance(fixed, dict):
                    return None
            except (OSError, ValueError, TypeError, AttributeError, KeyError):
                return None
        for ref in result["endpoint_efm"]:
            stage, solve = ref["stage"], ref["solve"]
            s = data.get(stage)
            if not s or s["class"] == "incomplete" or s["meta"].get("solve") != solve:
                continue
            n = len(coords)
            if (len(solve["coords"]) == n + len(fixed)
                    and (solve["coords"][:n], solve["x"][:n]) == (coords, point)
                    and dict(zip(solve["coords"][n:], solve["x"][n:])) == fixed
                    and s["meta"].get("stage") == stage
                    and (s["meta"].get("precision (bits)"), s["gap"]) == (solve["precision"], solve["gap"])):
                return stage
        return None

    lines = records(run_dir)
    if not lines:
        return None
    last = lines[-1]
    if (last.get("verdict"), last["step"], last["x"], last.get("gap")) != (
            "optimal", result["steps"], result["x"], result["gap"]):
        return None
    end = run_dir.resolve() / "endpoint"
    out, pmp = end / "out", end / "pmp"
    if (out / "out.txt").is_file() and (pmp / "pmp.nsv").is_file() and (pmp / "precision").is_file():
        bits = int((pmp / "precision").read_text())
        stage = f"low-{bits}bits-step{last['step']}"
        s = data.get(stage)
        if s is None or s["class"] == "incomplete":
            return None
        meta = s["meta"]
        o = execute.read_kv(out / "out.txt")
        if ("solve" not in meta and meta.get("stage") == stage
                and (meta.get("pmp"), meta.get("solution")) == (str(pmp), str(out))
                and bits == last.get("precision") == meta.get("precision (bits)")
                and o.get("dualityGap") == result["gap"] == s["gap"]
                and o.get("terminateReason") == meta.get("terminateReason")
                and skydive.reached_gap(o.get("terminateReason"), s["gap"], last.get("gap_threshold"))):
            return stage
    return None


def efm_summary(run_dir: Path, per_channel: int = 3, *, result=None) -> list:
    """Each EFM stage on one line, then the lowest zeros and Ward check of the confirmed endpoint's spectrum."""
    stages = sorted((run_dir / "efm").glob("*/spectrum.json"))
    skipped = run_dir / "efm" / "high-skipped.txt"
    note = [f"- {skipped.read_text().strip()}"] if skipped.exists() else []
    if not stages and not note and not (run_dir / "efm").is_dir():
        return []
    out = ["", "EFM (efm/<stage>/spectrum.md has every zero):", ""] + note
    data = {}
    for path in stages:
        name = path.parent.name
        try:
            s = skydive_journal.read_spectrum(path)
            solve = s["meta"].get("solve", {})
            point = ", ".join(f"{c} = {v}" for c, v in zip(solve.get("coords", []), solve.get("x", [])))
            out.append(f"- {name}: {s['meta'].get('precision (bits)')} bits, gap {short(s['gap'])}, {s['class']}, "
                       f"{len(s['rows'])} zeros, thresholds agree {s['thresholds_agree']}"
                       + (f"; {point}" if point else ""))
            data[name] = s
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            out.append(f"- {name}: unreadable spectrum.json ({error})")
    result_file = run_dir / "result.json"
    if result is None and result_file.exists():
        result = json.loads(result_file.read_text())
    stage = endpoint_spectrum(run_dir, result, data)
    if stage is None:
        return out + ["", "No EFM spectrum for the confirmed endpoint."]
    s = data[stage]
    # the 3.1 route (meta.route with "efm31", built-in models) gives M in its generator's normalization only
    efm31 = "efm31" in str(s["meta"].get("route", ""))
    norm = "the generator's normalization and structure basis" if efm31 else "C1 normalization"
    out += ["", f"Lowest zeros per channel and spin (endpoint, {stage}; {norm}, M = sum of lambda lambda^T):", "",
            "| channel | spin | Delta | Delta / OPE reliable | flags | diag M |", "|---|---|---|---|---|---|"]
    groups = {}
    for r in s["rows"]:
        groups.setdefault((r["channel"], r["spin"]), []).append(r)
    for (ch, spin), rs in sorted(groups.items()):
        for r in sorted(rs, key=lambda r: float(r["delta"]))[:per_channel]:
            m = r["M"] if efm31 or "M_c1" not in r else r["M_c1"]
            diag = ", ".join(short(m[i][i]) for i in range(len(m)))
            out.append(f"| {ch} | {spin} | {short(r['delta'])} | {r.get('delta_reliability', '')} / {r.get('ope_reliability', '')} | "
                       f"{' '.join(r['flags'])} | {diag} |")
    for w in s.get("stress", []):
        if w.get("kind") == "ward":      # the 3.1 route's check of an external matrix: its own line
            out.append("\nWard check: " + ", ".join(f"{k} {v}" for k, v in w.items() if k != "kind"))
            continue
        out.append(f"\nWard check ({w['channel']}, spin 2, Delta {short(w['delta'])}): M_aa/Delta_a^2 {w['ratios']}, "
                   f"relative spread {w['spread']}, c = {w['ward_c']}")
    return out


def cmd_efm(args):
    """bootlab efm [submit] <run dir> [options] (login node: sbatch of one node) | run <run dir> [options] (in a job,
    or anywhere with --workers): the EFM of one optimal solve of a run, by hand (docs/*/interfaces.md section 20).
    The solve: the run's endpoint/ (its PMP parts and solution, kept by a converged run), or --solution <out dir>
    with --pmp <directory with pmp.nsv>. Into --out, else a new <run dir>/efm/manual-<time>; nothing that is
    already in the run directory is changed (summary.md included). --z the thresholds (main first; default the
    run's [efm] z), --minima an earlier call's minima.json of the same solve (then the spectrum program, which
    needs a job, is not run)."""
    if args.action == "run" and args.dry:
        raise SystemExit("efm run does not support --dry. Use efm submit --dry to preview submission.")
    run_dir = Path(args.run_dir).resolve()
    problem = inputs.load(run_dir / "run.toml")
    if getattr(problem, "sampled_o2", False):
        raise SystemExit("efm needs a polynomial matrix program. This O(2) run only retains sampled SDPs.")
    if "feasibility" in problem.run:
        raise SystemExit("efm requires a Skydive endpoint")
    site = execute.load_site(args.site or execute.site_name(problem.run.get("exec", {})))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = Path(args.out).resolve() if args.out else run_dir / "efm" / f"manual-{stamp}"
    if args.action == "submit":
        if not site.python:
            raise SystemExit("efm submit requires site.python on the compute node")
        s = site.slurm or {}
        cmd = ["sbatch", "--job-name=bootlab-efm", "--exclusive", "--hint=nomultithread", "--mem=0", "--nodes=1",
               f"--time={args.time}", f"--output={Path(site.runs) / 'slurm-%j.out'}"]
        cmd += [f"--{k}={s[k]}" for k in ("partition", "account", "qos") if s.get(k)] + list(s.get("extra", []))
        cmd += [f"--nodelist={args.node}"] if args.node else []
        setup = f". {shlex.quote(str(site.site_dir / site.setup))}; " if site.setup else ""
        opts = [("--site", args.site), ("--solution", args.solution), ("--pmp", args.pmp), ("--z", args.z),
                ("--minima", args.minima), ("--continue-to", args.continue_to), ("--out", str(dest))]
        wrap = (f"set -eu; {setup}export PYTHONPATH={shlex.quote(str(execute.REPO / 'src'))}; exec "
                f"{shlex.quote(site.python)} -m bootlab.cli efm run {shlex.quote(str(run_dir))}"
                + "".join(f" {k} {shlex.quote(str(Path(v).resolve()) if k in ('--solution', '--pmp', '--minima') else v)}"
                          for k, v in opts if v))
        cmd += ["--wrap", wrap]
        print(" ".join(shlex.quote(c) for c in cmd))
        if not args.dry:
            subprocess.run(cmd, check=True)
        return
    if args.continue_to and (args.solution or args.workers or args.minima):
        raise SystemExit("efm: --continue-to goes on from the run's endpoint/ in a job: not with --solution, --workers "
                         "or --minima")
    if (args.solution is None) != (args.pmp is None):
        raise SystemExit("efm: give --solution and --pmp together (the solver's out directory and its PMP), or neither "
                         "(the run's endpoint/)")
    if args.solution:
        out_dir, pmp_dir = Path(args.solution).resolve(), Path(args.pmp).resolve()
        if pmp_dir.name == "pmp.nsv":
            pmp_dir = pmp_dir.parent
    else:
        out_dir, pmp_dir = run_dir / "endpoint" / "out", run_dir / "endpoint" / "pmp"
    if not (out_dir / "out.txt").exists() or not (pmp_dir / "pmp.nsv").exists():
        raise SystemExit(f"efm: no solution at {out_dir} or no pmp.nsv in {pmp_dir} (a run keeps endpoint/ only when it "
                         "converged)")
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"efm: {dest} is not empty; give a new --out")
    if args.workers and not args.minima:
        raise SystemExit("efm: --workers runs here, where the spectrum program (an MPI program of the image) is not "
                         "started; give --minima, or run in a job (bootlab efm submit)")
    from . import efm          # mpmath only here (efm.py: the installation's pylib)
    try:
        efm.check_available()
    except ImportError as e:
        raise SystemExit(f"efm: {e}") from None
    end = run_dir / "endpoint"
    at_endpoint = (pmp_dir.resolve(), out_dir.resolve()) == ((end / "pmp").resolve(), (end / "out").resolve())
    solver = None
    x = {}
    if at_endpoint:
        if "skydive" not in problem.run:
            raise SystemExit("efm: the retained endpoint requires its original [skydive] run card")
        x = run_identity.endpoint_point(problem, run_dir, skydive.read_records(run_dir, problem=problem))
        solver = solver_io.solver_settings(problem, run_dir)
        if args.continue_to:
            solver["dualityGapThreshold"] = args.continue_to
    dest.mkdir(parents=True)
    if args.minima:
        shutil.copy(args.minima, dest / "minima.json")
    if args.workers:              # here, whatever this machine is: no Slurm step
        node = SimpleNamespace(cores=args.workers, mem_mb=0, host=socket.gethostname(), launcher="none")
    else:
        execute.apply_env(site)
        launcher, why = execute.site_launcher(site)
        node = execute.Node.here(site.node_types, launcher, site.mem_gb)
        node.launcher_why = why
    model_file = run_dir / "model.json"
    model = problem.model if at_endpoint else (
        json.loads(model_file.read_text()) if model_file.exists() else {})
    o = inputs.efm_options(problem.run)
    z = [v.strip() for v in args.z.split(",")] if args.z else o["z"]

    def log(msg):
        line = f"{execute.now()} {msg}"
        print(line, flush=True)
        with open(dest / "log.txt", "a") as f:
            f.write(line + "\n")
    try:
        if args.continue_to:
            efm.read_pmp(pmp_dir)  # fail before an expensive solve for unsupported sampling
            log(f"efm by hand: the end point continued to gap {args.continue_to} from endpoint/checkpoint, on {node.host}")
            out_dir = skydive.continue_endpoint(problem, site, node, run_dir, dest / "continue", args.continue_to, log)
        log(f"efm by hand of {out_dir} with {pmp_dir} on {node.host} ({node.cores} workers): the solve's own PMP parts "
            f"and solution, no block table generated again (docs/en/interfaces.md section 20)")
        efm.run(site, node, pmp_dir, out_dir, dest, model, x, z, o["rank_factor"], stage=f"manual {stamp}", log=log,
                **({"solver": solver} if solver is not None else {}))
    except (execute.StepFailed, execute.SolverFormatError, OSError, ValueError) as e:
        raise SystemExit(f"efm: {e}") from None


def main(argv=None):
    from . import navigator_cli, sdpx_navigator
    ap = argparse.ArgumentParser(prog="bootlab")
    sub = ap.add_subparsers(required=True)
    sdpx_navigator.add_parser(sub)
    navigator_cli.add_parser(sub)
    p = sub.add_parser("check-dual-mu", help="verify the pinned solver and its flags inside the site image")
    p.add_argument("--site")
    kernels = p.add_mutually_exclusive_group()
    kernels.add_argument("--beta-proposals", action="store_true", help="check the low-mu beta proposal kernel")
    kernels.add_argument("--optimized", action="store_true", help="check the paired response and block-screen kernel")
    kernels.add_argument("--sparse", action="store_true", help="check the sparse perturbation kernel")
    p.set_defaults(fn=cmd_check_dual_mu)
    p = sub.add_parser("run")
    p.add_argument("run_toml")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("resume")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_resume)
    p = sub.add_parser("submit", help="choose the nodes and sbatch run.sbatch (on the login node)")
    p.add_argument("target", help="run.toml, or with --resume the run directory")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true", help="print the sbatch command only")
    p.add_argument("--systemd", action="store_true", help="local mode: start the driver as a transient user unit")
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser("stop", help="local mode: end a run (its solver writes the checkpoint)")
    p.add_argument("run_dir")
    p.add_argument("--wait", type=int, default=600, help="seconds to wait for the driver to end")
    p.set_defaults(fn=cmd_stop)
    p = sub.add_parser("summary")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_summary)
    p = sub.add_parser("bench", help="measure the solver on a run's problem on one node: bin/bootlab bench "
                                     "<run.toml> [--node H] (login node) | run <run.toml> (in the job)")
    p.add_argument("words", nargs="+", metavar="[run] run.toml",
                   help="the run.toml whose problem (model, Lambda, start point) is measured; run: in the job")
    p.add_argument("--node", help="the node to measure (default: where Slurm puts the job); waits when busy")
    p.add_argument("--time", default="02:00:00", help="the job's time limit")
    p.add_argument("--dry", action="store_true", help="print the sbatch command only")
    p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("regress", help="Ising Lambda 11, three steps, against bt r3.8: bin/bootlab regress "
                                       "[submit] (login node) | run (in the job) | check <run dir>")
    p.add_argument("action", nargs="?", default="submit", choices=["submit", "run", "check"])
    p.add_argument("target", nargs="?", help="run: the run.toml; check: the run directory")
    p.add_argument("--site", help="the site (default: bootlab.toml's)")
    p.add_argument("--node", help="the node to run on (default: where Slurm puts the job)")
    p.add_argument("--time", default="01:00:00", help="the job's time limit")
    p.add_argument("--dry", action="store_true", help="print the sbatch command only")
    p.add_argument("--wait", action="store_true", help="local mode: run here and wait for PASS or FAIL")
    p.set_defaults(fn=cmd_regress)
    p = sub.add_parser("efm", help="the extremal functional spectrum of a converged run's endpoint: bin/bootlab "
                                   "efm [submit] <run dir> [--node H] (login node) | run <run dir> (in the job)")
    p.add_argument("action", nargs="?", default="submit", choices=["submit", "run"])
    p.add_argument("run_dir")
    p.add_argument("--site", help="the site (default: the run's)")
    p.add_argument("--node", help="the node to run on (default: where Slurm puts the job)")
    p.add_argument("--time", default="04:00:00", help="the job's time limit")
    p.add_argument("--out", help="where the EFM goes (default a new <run dir>/efm/manual-<time>)")
    p.add_argument("--solution", help="the solver's out directory of the solve (default the run's endpoint/out)")
    p.add_argument("--pmp", help="that solve's PMP: a directory with pmp.nsv (default the run's endpoint/pmp)")
    p.add_argument("--z", help="the det/det'' thresholds, comma separated, the main one first (default [efm] z)")
    p.add_argument("--minima", help="an earlier call's minima.json of the same solve: the spectrum program not run")
    p.add_argument("--workers", type=int, help="run here with this many processes, outside a job (needs --minima)")
    p.add_argument("--continue-to", dest="continue_to", metavar="GAP",
                   help="first solve the end point on to this duality gap from endpoint/checkpoint (same point and "
                        "precision, plain sdpb on endpoint/pmp), then its EFM")
    p.add_argument("--dry", action="store_true", help="print the sbatch command only")
    p.set_defaults(fn=cmd_efm)
    p = sub.add_parser("selftest", help="every unit test of the installation (no cluster needed)")
    p.set_defaults(fn=cmd_selftest)
    p = sub.add_parser("probe", help="the cluster probe: plan | node | merge (bootlab.probe)", add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=lambda a: probe.main(a.rest))
    p = sub.add_parser("site", help="a site from the probe: gen | diff (bootlab.sitegen)", add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=lambda a: sitegen.main(a.rest))
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
