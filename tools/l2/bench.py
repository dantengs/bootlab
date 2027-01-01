"""Single-node L2 benchmarks. The E2E run also supplies immutable inputs for component measurements."""
import argparse
from decimal import Decimal as D
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from time import perf_counter_ns
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import quick_bench as quick
from tools.l2 import efm as l2_efm, ising
from tools.quick_bench import require
from bootlab import dual_mu_backend, dual_mu_deploy, efm, execute, inputs, navigator, skydive

SCHEMA = "bootlab-l2/1"


def trace():
    """Trace a plane section of a four-dimensional ellipsoid, independently check the ellipse."""
    task = navigator.Task("trace", {"x": 1}, plane=("x", "y"), segments=8)
    result = navigator.run(quick.Ellipsoid(), task)
    points = [p["point"] for p in result["verified"]]
    require(len(points) == 9 and result["status"] == "numerically_verified" and
            all(p["z"] == 1 and p["w"] == 2 and abs(p["x"]**2 + (p["y"]/2)**2 - D("0.875")) < D("1e-8")
                for p in points) and len({(p["x"], p["y"]) for p in points}) == len(points),
            "wrong ellipse or frozen coordinates")
    return dict(segments=8, evaluations=result["search_evaluations"])


def replay(source):
    """No solver. Reconstruct the call after the second committed move of each run."""
    runs = {}
    for name in ("single", "dual", "resumed"):
        folder = source / name
        rows = ising.trajectory(folder, name != "single")
        state = skydive.resume_state(inputs.load(folder / "run.toml"), folder, True, lines=rows[:2])
        bfgs = state["bfgs"]
        require(state["n"] == 2 and list(state["x"].values()) == rows[2]["x"]
                and bfgs["total_iterations"] == rows[1]["iterations"] and not bfgs["first_call"]
                and bfgs["prev_gradient"] == rows[1]["gradient"]
                and bfgs["prev_hessian"] == sum(rows[1]["hessian"], []), "wrong BFGS continuation")
        runs[name] = rows
    return ising.compare(runs["dual"], runs["resumed"]) | {"records": 9}


def fingerprint(source):
    files = []
    for arm in ("single", "dual", "resumed"):
        folder = source / arm
        files.extend(folder / name for name in ("run.toml", *inputs.INPUT_FILES.values(), "solves.jsonl", "result.json"))
        for i in range(1, 4):
            files.extend(folder / "steps" / str(i) / name for name in
                         ("out.txt", "dynamical_sdp.cmd", "dynamical_sdp.out"))
    snapshot, _ = ising.snapshot_layout(source)
    for folder in (snapshot, source / "analytic/pmp", source / "analytic/out"):
        require(folder.is_dir() and folder.resolve() == folder, f"invalid component input {folder}")
        files.extend(p for p in folder.rglob("*") if p.is_file())
    files.append(source / "analytic/efm/minima.json")
    return inputs.digest({p.relative_to(source).as_posix(): inputs.file_sha256(p) for p in files})


def hops(source):
    """Independently replay the cache transitions from the paired solver's stdout."""
    folder = source / "dual"
    mode = ising.DualMu.configured(inputs.load(folder / "run.toml").run["skydive"])
    rows = skydive.read_records(folder, allow_torn=False)
    require(len(rows) == 3, "missing dual steps")
    for i, row in enumerate(rows, 1):
        dual_mu_backend.check_hop(folder / "steps" / str(i) / "dynamical_sdp.out",
                                  SimpleNamespace(**row), ising.BITS, mode, "1e-20")
    return dict(hops=len(rows), high=mode.high, low=mode.low)


def components(source, out, measure):
    measure("components", "navigator_trace", trace)
    measure("components", "journal", replay, source)
    measure("components", "dual_mu", hops, source)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        measure("components", "checkpoint", ising.checkpoint, source, Path(scratch))
    measure("components", "efm_fit", l2_efm.analyse_saved, source / "analytic")


def compact(out, storage=None):
    """Only called after a successful fresh E2E run. Keep the genuine second checkpoint for components."""
    def usage():
        # Count hard-linked files once, by logical size.
        files = {}
        for path in out.rglob("*"):
            if path.is_file() and not path.is_symlink():
                stat = path.stat()
                files[stat.st_dev, stat.st_ino] = stat.st_size
        return sum(files.values())

    paths = [out / name for name in ("single/checkpoint", "resumed/checkpoint", "analytic/sdp",
                                     "analytic/checkpoint", "scratch", "navigate/out/blocks")]
    paths.append(out / "cold-start/blocks")
    for run in ("cold-start", "cold-single", "cold-dual"):
        paths.extend(out / run / name for name in ("sdp", "checkpoint"))
    for name in ("cold-single", "cold-dual", "navigate/out/00001", "navigate/out/00002"):
        paths.extend(out / name / item for item in ("pmp/parts", "pmp/json", "blocks"))
    # Check every candidate, including parents of missing paths, before deleting the first one.
    targets = []
    for path in paths:
        require(path.resolve() == path and path.is_relative_to(out), f"unexpected link in {path}")
        if path.exists():
            require(path.is_dir() and not path.is_mount(), f"unexpected cleanup target {path}")
            targets.append(path)
    if storage is None:
        storage = {}
    storage.update(before_bytes=usage(), removed=[])
    for path in targets:
        shutil.rmtree(path)
        storage["removed"].append(path.relative_to(out).as_posix())
    storage["after_bytes"] = usage()
    return storage


def environment(root, args):
    kernel, image = args.kernel.resolve(), args.image.resolve()
    program, sha = args.sdpx
    require(inputs.file_sha256(program) == sha and os.access(program, os.X_OK), "wrong SDPX executable")
    require(all(not any(c in str(p) for c in ",:\n") for p in (root, kernel, image)), "unsupported bind path")
    settings = dict(sif=str(image), binds=[str(root), str(kernel.parent)], launcher="local",
                    generator="/opt/bootlab/bin/generator", pmp2sdp="pmp2sdp_3.0sky",
                    scratch=str(root / "scratch"), runs=str(root), mem_gb=8, driver_reserve_mb=1024,
                    dynamical_sdp=str(kernel), dual_mu_solver=str(kernel))
    (root / "site.toml").write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in settings.items()))
    os.environ.update(BOOTLAB_RUNS=str(root), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMPI_MCA_pml="ob1", OMPI_MCA_btl="vader,self", OMPI_MCA_mtl="^ofi")
    site = execute.load_site(str(root))
    node = execute.Node.here(launcher="local", mem_gb=site.mem_gb)
    require(node.cores >= ising.RANKS, "allocate at least four physical cores")
    execute.check_hard_links(root)
    dual_mu_deploy.check(site, site.dual_mu_solver, probe=True)
    return site, node


def end_to_end(out, args, report, measure):
    site, node = environment(out, args)
    report["conditions"].update(cpus=node.cpus, cores=node.cores, ranks=ising.RANKS, image_sha256=inputs.file_sha256(site.sif),
                                kernel_sha256=dual_mu_deploy.SHA256, sdpx_sha256=args.sdpx[1])

    def run(name, func, *params):
        return measure("e2e", name, func, *params)

    (out / "analytic").mkdir()
    run("analytic", l2_efm.run, out / "analytic", site, node)
    arms = ["dual", "single"] if args.dual_first else ["single", "dual"]
    rows = {name: run(name, ising.run_arm, out, name)["trajectory"] for name in arms}
    run("resumed", ising.run_arm, out, "resumed")
    start = run("cold_start", ising.cold, out, site, node, "start", rows["single"][0])
    run("ising_efm", ising.ising_spectrum, out, site, node)
    for name in arms:
        run("cold_" + name, ising.cold, out, site, node, name, rows[name][-1])

    def navigator_check():
        nav = ising.navigate(out, Path(args.sdpx[0]).resolve(), args.sdpx[1])
        for name in arms:
            ising.cross_check(rows[name][0], start, nav)
        return nav

    run("navigator", navigator_check)
    arm = {name: report["e2e"][name]["wall_ns"] for name in arms}
    cold = {name: report["e2e"]["cold_"+name]["wall_ns"] for name in arms}
    report["comparison"] = dict(order=arms, target=str(ising.TARGET), first_crossing=3,
                                arm_ns=arm, cold_ns=cold, arm_with_cold_ns={k: arm[k]+cold[k] for k in arms},
                                dive_seconds={k: round(sum(r["seconds"]["dive"] for r in rows[k]), 1) for k in arms})
    report["component_input_sha256"] = fingerprint(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "e2e", "components"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="completed L2 E2E directory, for --suite components only")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--kernel", type=Path, help="ca0ff57 dynamical_sdp_dual_mu_3.0sky")
    parser.add_argument("--sdpx", nargs=2, metavar=("BOOTLAB_MODEL", "SHA256"))
    parser.add_argument("--dual-first", action="store_true")
    parser.add_argument("--keep-work", action="store_true", help="keep intermediate E2E data for diagnosis")
    args = parser.parse_args(argv)
    if args.suite == "components":
        if not args.source or args.image or args.kernel or args.sdpx or args.dual_first or args.keep_work:
            parser.error("components needs --source and no launch options")
    elif args.source or not (args.image and args.kernel and args.sdpx):
        parser.error("all and e2e need --image, --kernel and --sdpx PROGRAM SHA256, without --source")
    out = args.out.resolve()
    if args.source and out.is_relative_to(args.source.resolve()):
        parser.error("component output must be outside the source run")
    out.mkdir(parents=True)
    start = perf_counter_ns()
    report = dict(schema=SCHEMA, suite=args.suite, passed=False, e2e={}, components={},
                  conditions=dict(host=platform.node(), python=platform.python_version(), job=os.getenv("SLURM_JOB_ID")))

    def save():
        report["total_ns"] = perf_counter_ns()-start
        report["within_300s"] = report["total_ns"] <= 300_000_000_000
        report["case_totals_ns"] = {group: sum(e["wall_ns"] for e in report[group].values())
                                    for group in ("e2e", "components")}
        temp = out / "report.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        temp.replace(out / "report.json")

    def measure(group, name, func, *params):
        entry = report[group][name] = {"passed": False}
        t = perf_counter_ns()
        try:
            entry["result"] = func(*params)
            entry["passed"] = True
            return entry["result"]
        finally:
            entry["wall_ns"] = perf_counter_ns()-t
            print(f"{group} {name} {entry['wall_ns']/1e9:.3f} s passed={entry['passed']}", flush=True)
            save()

    try:
        efm.check_available()
        report["conditions"].update(mpmath=efm.mpmath.__version__,
                                    code_sha256=quick.digest((quick.ROOT / "src/bootlab").glob("*.py")),
                                    suite_sha256=quick.digest([Path(f.__file__) for f in (ising, l2_efm, quick)]
                                        + [Path(__file__), quick.ROOT / "examples/navigator/ellipsoid.py",
                                           quick.ISING / "navigate.toml", *(quick.ISING / f for f in inputs.INPUT_FILES.values())]))
        if args.suite != "components":
            end_to_end(out, args, report, measure)
        else:
            source = args.source.resolve()
            data = ising.read(source / "report.json")
            require(data["schema"] == SCHEMA and data["passed"] is True and data["suite"] in ("all", "e2e")
                    and fingerprint(source) == data["component_input_sha256"], "incomplete or changed source")
            report["component_input_sha256"] = data["component_input_sha256"]
        if args.suite != "e2e":
            components(args.source.resolve() if args.source else out, out, measure)
        source = args.source.resolve() if args.source else out
        require(fingerprint(source) == report["component_input_sha256"], "component inputs changed before cleanup")
        if not args.source and not args.keep_work:
            report["storage"] = {"complete": False}
            compact(out, report["storage"])
            require(fingerprint(out) == report["component_input_sha256"], "component inputs changed during cleanup")
            report["storage"]["complete"] = True
        report["passed"] = True
    except (Exception, SystemExit) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(report["error"], file=sys.stderr)
    finally:
        save()
    print(f"total {report['total_ns']/1e9:.3f} s, {out / 'report.json'}")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
