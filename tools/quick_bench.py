"""Short, correctness-gated BootLab workloads. Run from a source checkout with Python 3.12+."""
import argparse
from dataclasses import asdict, replace
from decimal import Decimal as D, localcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples" / "navigator")]
from ellipsoid import Ellipsoid

from bootlab import adaptive_mu, bench, builtin, efm, inputs, navigator, pmp, point, precision, regress
from bootlab import report, scan, skydive_state, skydive_step, solver_io, trajectory
from bootlab.checkpoint_store import CheckpointStore, convert_rank_file, limbs
from bootlab.replay_backend import ReplayBackend, recorded_request
from bootlab.runtime_process import local_env
from bootlab.runtime_site import physical_cpus
from bootlab.solver_contract import Capabilities
from bootlab.solver_modes import DualMu

FIX = ROOT / "tests" / "fixtures"
ISING = ROOT / "examples" / "ising"
ARCHIVE = FIX / "solver_contract" / "ising_l11"
LIMITS = dict(dualityGapThreshold="1e-24", primalErrorThreshold="1e-30", dualErrorThreshold="1e-30")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def requests(work):
    """Exercise both PMP request writers, including sub-double finite differences."""
    problem = inputs.load(ISING / "run-single-mu.toml")
    opts = problem.run["skydive"]
    x = dict(zip(problem.coords, opts["start"], strict=True))
    points = skydive_step.points(problem.coords, x, opts["infinitesimal"])
    path = pmp.write_request(problem, ISING / "model.json", points, work / "scalar", work / "blocks", 1)
    rows = json.loads(path.read_text(), parse_float=D)["points"]
    center = list(map(D, ["0.519", "1.4", "0.956"]))
    require(problem.solver_precision() == 785 and problem.coords == ["deltaSig", "deltaEps", "theta"],
            "wrong Ising card or axis order")
    require([row["name"] for row in rows] == ["c", "plus_0", "plus_1", "plus_2"], "wrong stencil")
    for i, row in enumerate(rows):
        expected = [v + (D("1e-20") if j == i - 1 else 0) for j, v in enumerate(center)]
        require(row["coords"] == expected, f"wrong exact coordinates at {i}")
        require([(g["channel"], g["gap"]) for g in row["spectrum"]["gaps"]] == [("rep1+", 3), ("rep2+", 3)],
                "wrong Ising spectrum")
    demo = inputs.load(FIX / "runs" / "builtin-demo" / "run.toml")
    pts = {str(i): {"x": v} for i, (v,) in enumerate(demo.run["scan"]["points"])}
    req = builtin.write_request(demo, pts, work / "builtin", work / "tables", 1)
    data = json.loads(req.read_text(), parse_float=D)
    require([r["objective"]["lambda"] for r in data["points"]] == [[1, 0], [1, -1], [1, 1]],
            "wrong built-in scan objectives")
    return {"ising_points": len(rows), "scan_points": len(pts)}


def support(work):
    """Independent support function and minimizer of the four-dimensional ellipsoid."""
    direction = {"x": 3, "y": -2, "w": "1.25"}
    result = navigator.run(Ellipsoid(), navigator.Task("extremum", direction))
    best, = result["verified"]
    length = D(125).sqrt()
    require(result["status"] == "numerically_verified" and abs(best["linear_objective"] + length) < D("1e-8"),
            "incorrect support value")
    for axis, value in zip("xyzw", (-3, 8, 0, -80)):
        require(abs(best["point"][axis] - value / length) < D("1e-7"), f"wrong minimizer on {axis}")
    return {"objective": str(best["linear_objective"]), "evaluations": result["search_evaluations"]}


def replay(work):
    """Two separate archived calls, not a simulated trajectory or a new certification."""
    for name, iterations in (("stepped", 147), ("optimal", 679)):
        case = ARCHIVE / name
        request = recorded_request(case)
        base = request.out_dir.parent
        dest = work / name
        request = replace(request, center=dest / request.center.relative_to(base),
                          neighbors=tuple(dest / p.relative_to(base) for p in request.neighbors),
                          out_dir=dest / "out", checkpoint=dest / "ck", log=dest / "log")
        backend = ReplayBackend(case, Capabilities.current_single_mu("0.1"), from_receipt=name == "stepped")
        result = backend.solve(request)
        dive = asdict(result.dive)
        require(result.replay and result.exit_code == 0 and result.dive.verdict == name
                and result.dive.iterations == iterations and request.precision == 785, f"invalid {name} replay")
        require(dive == json.loads((case / "solve.json").read_text())["dive"], f"changed {name} output")
        if name == "stepped":
            ref = json.loads(regress.REFERENCE.read_text())["steps"][1]
            row = regress.compare(dict(dive, step=request.step, x=list(request.x)), ref, measure=regress.raw_digits)
            require(row.pop("step") == ref["step"] == 2, "wrong archived step")
            for key, value in row.items():
                ok = value >= max(130, regress.MIN_DIGITS) if isinstance(value, D) else value in ("all", "same")
                require(ok, f"bt step 2 mismatch in {key}: {value}")
            least = min((v for v in row.values() if isinstance(v, D)), default=None)
    return {"bt_min_digits": format(least, ".8f") if least is not None else "all", "iterations": [147, 679]}


def decisions(work):
    """Synthetic retries and low-state evidence; real reference coordinates and BFGS data."""
    steps = json.loads(regress.REFERENCE.read_text())["steps"]
    source = dict(steps[0], verdict="stepped", jump=8)
    history = [source, {"jump_retry": {"record": 1, "step": 1, "m": 4}}, {"verdict": "aborted"}]
    plan = trajectory.transition(history, 785)
    require(plan.checkpoint == (1, True) and plan.multiplier == 4, "lost pending jump retry")
    coords = ["deltaSig", "deltaEps", "theta"]
    x, state = skydive_state.source_state(coords, history, plan)
    with localcontext() as ctx:
        ctx.prec = 500
        for k, v, dv in zip(coords, source["x"], source["ext_step"], strict=True):
            require(D(x[k]) == D(v) + 4 * D(dv), "wrong rollback point")
    require(state["prev_gradient"] == source["gradient"], "wrong gradient source")
    require(precision.choose(785, "0.1") == 512 and
            trajectory.transition([dict(verdict="optimal", precision=512)], 785).action == trajectory.Action.REFINE,
            "low precision accepted as final")
    opts = inputs.load(ISING / "run-dual-mu.toml").run["skydive"]
    targets = DualMu.configured(opts).initial_targets()
    dive = solver_io.Dive(**json.loads((ARCHIVE / "stepped" / "solve.json").read_text())["dive"])
    for dual, expected in (("0.01", "feedback"), ("0", "near_zero")):
        low = dict(primal=str(D(dual) + D("1e-12")), dual=dual, trace="1e-12", primal_error="0", dual_error="0")
        adaptive_mu.validate_low_state(low, targets["low_gap"], "1e-20", {})
        choice = adaptive_mu.feedback(opts, targets, dive, low)
        require(choice["reason"] == expected and (choice["next"] == adaptive_mu.SINGLE) == (dual == "0"),
                f"wrong dual-mu transition for {dual}")
    return {"retry": plan.multiplier, "full_bits": 785, "dual_mu": ["feedback", "near_zero"]}


def acceptance(work):
    """Boundary controls: a crossing interval is undecided, a failed exit is never a decision."""
    raw = dict(terminateReason=solver_io.PRIMAL_DUAL_OPTIMAL, primalError="0", dualError="0")
    for p, d, g, expected in (("-0.1", "-0.1", "0", "allowed"), ("0.1", "0.1", "0", "excluded"),
                             ("1e-26", "-1e-26", "2e-26", "undecided"), ("1e-24", "0", "1e-24", "aborted"),
                             ("-1", "1", "0", "aborted")):
        data = dict(raw, primalObjective=p, dualObjective=d, dualityGap=g, **{"Solver runtime": "0"})
        require(point.assess(data, LIMITS, "sign")[0] == expected, f"wrong decision for {p}, {d}")
        require(point.assess(data, LIMITS, "sign", exit_code=1)[0] == "aborted", "ignored exit")
        require(point.assess(dict(data, primalError="1e-29"), LIMITS, "sign")[0] == "aborted", "ignored residual")

    problem = inputs.load(FIX / "runs" / "builtin-demo" / "run.toml")
    problem.run["solver"].update(LIMITS)
    row = dict(solve_key="A", precision=problem.solver_precision(), verdict="optimal", reason=raw["terminateReason"],
               primal="1e-26", dual="0", gap="1e-26", primal_error="0", dual_error="0", exit_code=0)
    lines = [dict(row, point=0, x=["0"]), dict(row, point=1, x=["-1"], solve_key="old"),
             dict(row, point=2, x=["1"], limits={"gap_threshold": "1e-27"}), dict(row, point=1, x=["1"])]
    require(scan.completed_points(lines, problem, "A", {}) == {0: 0}, "invalid scan reuse")
    return {"point_checks": 15, "scan_reused": [0]}


def checkpoint(work):
    """One real rank in a synthetic generation. No MPI process is being resumed."""
    ck = work / "ck"
    ck.mkdir()
    store = CheckpointStore(ck)
    layout = dict(nodes=["node"], node_type="example", ppn=1, precision=785)
    src = FIX / "checkpoint-785"
    rank = ck / "checkpoint_1_0"
    shutil.copyfile(src, rank)
    (ck / "block_timings").write_text("1\n")
    report.save_json(ck / "checkpoint.json", {"current": 1, "backup": 0})
    store.keep(1, layout)
    new = ck / "checkpoint_2_0"
    convert_rank_file(rank, new, limbs(785), limbs(512))
    # Independently unpacked 644 GMP numbers and retained their top ten 64-bit limbs.
    require(inputs.file_sha256(new) == "c7a4eca7f1a64949ec3a565bbae82e896b6eeb36a1ae378c8e64116b8082e9a1",
            "wrong 512-bit rank")
    report.save_json(ck / "checkpoint.json", {"current": 2, "backup": 1})
    rank.unlink()
    store.restore(store.record_path(1))
    require(store.generation() == 1 and not new.exists() and rank.read_bytes() == src.read_bytes(),
            "rollback did not restore exact original rank")
    return {"restored_bytes": rank.stat().st_size, "conversion_bits": [785, 512]}


def planning(work):
    """Exercise the resource planner on the packaged table, without publishing measurements."""
    table = bench.load_bench(FIX / "sites" / "lab" / "bench", "amd1")
    procs, _ = bench.solver_procs(table, 128, 274, 46, precision=1024)
    require(procs == 128, "wrong 1024-bit benchmark row")
    for r in table["solver"]:
        if r.get("procs_per_node") == 128:
            r["s_per_iter"] = 0
    fallback, _ = bench.solver_procs(table, 128, 274, 46, precision=1024)
    require(fallback == 64, "invalid benchmark time selected")
    return {"ranks": procs, "fallback": fallback}


CASES = {"requests": requests, "navigator": support, "replay": replay, "decisions": decisions,
         "acceptance": acceptance, "checkpoint": checkpoint, "planning": planning}


def polynomial():
    # Normalized coefficients (1, y, z). Minima at x=1,2 imply y+z <= 2 and y-z <= 3.
    def block(coefficients, sign):
        prefactor = {"base": "0.5", "constant": "1", "poles": ["-1"]}
        return {"DampedRational": prefactor, "polynomials": [[[coefficients, ["-1"], [sign]]]]}

    return {"objective": ["0", "2", "0"], "normalization": ["1", "0", "0"],
            "PositiveMatrixWithPrefactorArray": [block(["3", "-2", "1"], "-1"), block(["7", "-4", "1"], "1")]}


def positive_optimum(out, limits):
    raw = point.parse_output((out / "out.txt").read_text())
    require(raw["terminateReason"] == solver_io.PRIMAL_DUAL_OPTIMAL, "solver did not reach optimality")
    verdict, reason = point.assess(raw, limits, "sign")
    require(verdict == "excluded", f"positive optimum not resolved: {reason}")
    return raw


def verify_solution(out, limits=LIMITS):
    raw = positive_optimum(out, limits)
    rows, cols, values = solver_io.read_matrix(out / "y.txt")
    require((rows, cols) == (2, 1), "invalid dual vector shape")
    with localcontext() as ctx:
        ctx.prec = 100
        primal, dual = D(raw["primalObjective"]), D(raw["dualObjective"])
        y, z = map(D, values)
        require(dual <= 5 <= primal and primal - dual < D("1e-23"), "wrong optimum bracket")
        require(abs(2 * y - dual) < D("1e-30") and 0 <= 2 - y - z < D("1e-23") and 0 <= 3 - y + z < D("1e-23"),
                "inconsistent dual solution")
    return {**raw, "y": values}


def native(work, image, sample):
    """Each invocation has a fresh SDP, checkpoint and solution. Time each external launch as well."""
    p = work / "pmp.json"
    p.write_text(json.dumps(polynomial()))
    env = local_env()
    mpi = ("OMPI_MCA_plm=isolated,OMPI_MCA_pml=ob1,OMPI_MCA_btl=self,OMPI_MCA_mtl=^ofi,"
           "OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1")
    prefix = ["apptainer", "exec", "--cleanenv", "--env", mpi, "--bind", str(work), str(image)]

    def invoke(name, *args, stage=None):
        stage = stage or name
        cmd = [*prefix, name + "_3.0sky", *args]
        with (work / (stage + ".log")).open("wb") as log:
            start = perf_counter_ns()
            try:
                subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            finally:
                sample.setdefault("stages_ns", {})[stage] = perf_counter_ns() - start

    invoke("pmp2sdp", "--precision", "256", "--input", p, "--output", "sdp")
    flags = solver_io.sdpb_args(dict(precision=256, **LIMITS, writeSolution="x,y", maxSharedMemory=67108864))
    invoke("sdpb", "--sdpDir", "sdp", "--outDir", "out", "--checkpointDir", "ck", *flags)
    evidence = verify_solution(work / "out")
    invoke("sdpb", "--sdpDir", "sdp", "--outDir", "warm", "--initialCheckpointDir", "ck",
           "--checkpointDir", "warm-ck", *flags, stage="resume")
    require("Loading binary checkpoint from" in (work / "resume.log").read_text(), "no warm-start evidence")
    warm = verify_solution(work / "warm")
    invoke("spectrum", "-i", p, "--solution", "out", "--threshold", "1e20", "--precision", "256",
           "--lambda", "0", "-o", "minima.json")
    zeros = efm.spectrum_candidates(work / "minima.json", 2)
    require(all(len(row) == 1 and abs(D(row[0]) - i) < D("1e-15") for i, row in enumerate(zeros, 1)),
            f"unexpected spectrum candidates: {zeros}")
    return {"cold": evidence, "warm": warm, "zeros": zeros}


def sampled(work, generator, sample):
    """Three real 512-bit O(2) exports. The split JSON is disposable; keep the receipts."""
    from bootlab import sdpx_o2, sdpx_sampled

    problem = inputs.load(ROOT / "examples/o2-sdpx/run-single-mu.toml")
    opts = problem.run["skydive"]
    x = dict(zip(problem.coords, opts["start"], strict=True))
    pts = skydive_step.points(problem.coords, x, opts["infinitesimal"])
    require(list(pts) == ["c", "plus_0", "plus_1"], "wrong O(2) stencil")
    with localcontext() as ctx:
        ctx.prec = 60
        for i, pt in enumerate(pts.values()):
            for j, (axis, v) in enumerate(zip(sdpx_o2.AXES, ("0.519088", "1.51136"))):
                require(D(pt[axis]) == D(v) + (D("1e-30") if i == j + 1 else 0), "O(2) coordinate mismatch")
    logs = work / "logs"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        base = Path(tmp)
        t = perf_counter_ns()
        sdpx_sampled.generate(generator, pts, base / "raw", logs, 3)
        built = perf_counter_ns()
        lists = {k: base / "raw" / k / "sdp.nsv" for k in pts}
        sdps, layout = sdpx_sampled.build(lists, base / "sdp", logs)
        sample["stages_ns"] = {"generate": built - t, "convert": perf_counter_ns() - built}
        require(layout == "0f60f102e4b704895ef678729c4a62d41af2690a0bf199e859904852df551d8d", "O(2) basis changed")
        require(all(solver_io.sdp_size(sdps[k]) == (146, 34) for k in pts), "wrong SDPX dimensions")
        panels = inputs.digest(json.loads((logs / "panels.json").read_text())["files"])
        require(panels == "d4be5acd85ece05294bc072f80a26916071eefc9a06b3f953ea6f09ed643df48", "O(2) files changed")
        hashes = [json.loads((logs / f"{k}.input.json").read_text())["sha256"] for k in pts]
        require(len(set(hashes)) == 3, "SDPX neighbours collapsed")
    return {"layout": layout, "panels": panels, "inputs": hashes}


def digest(paths):
    return inputs.digest({p.relative_to(ROOT).as_posix(): inputs.file_sha256(p) for p in paths if p.is_file()})


def conditions(args, out):
    files = [Path(__file__), regress.REFERENCE, FIX / "checkpoint-785", FIX / "sites/lab/bench/amd1.json",
             ROOT / "examples/navigator/ellipsoid.py"]
    files.extend(ARCHIVE.rglob("*"))
    for folder in (ISING, FIX / "runs/builtin-demo", ROOT / "examples/o2-sdpx"):
        files.extend(folder.glob("*.toml"))
        files.append(folder / "model.json")
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    cpus = len(affinity) if affinity else os.cpu_count()
    try:
        cores = len(physical_cpus(affinity)) if affinity else None
    except OSError:
        cores = None
    if args.sdpx:
        require((cores or cpus or 0) >= 3, "allocate three cores for the SDPX stencil")
    return dict(suite_sha256=digest(files), host=platform.node(), machine=platform.machine(), cores=cores,
                python=platform.python_version(), cpus=cpus, optimize=sys.flags.optimize,
                device=out.stat().st_dev, repeat=args.repeat, image_sha256=inputs.file_sha256(args.image) if args.image else None,
                sdpx_sha256=args.sdpx[1] if args.sdpx else None)


def summarize(samples):
    times = [s["wall_ns"] for s in samples]
    median = statistics.median(times)
    return {"median_ns": median, "mad_ns": statistics.median(abs(t-median) for t in times)}


def compare(current, baseline):
    require(baseline["format"] == current["format"] == "bootlab-quick/1"
            and baseline["passed"] is True and current["passed"] is True,
            "need two successful reports of the same format")
    require(current["conditions"] == baseline["conditions"], "benchmark conditions differ")
    n = current["conditions"]["repeat"]
    require(type(n) is int and n >= 3 and current["cases"].keys() == baseline["cases"].keys() >= CASES.keys(),
            "need same tasks and >=3 repeats")
    ratios = {}
    for key, case in current["cases"].items():
        previous = baseline["cases"][key]
        fields = case["samples"][0]["result"].keys()
        stages = {"sdpb": {"pmp2sdp", "sdpb", "resume", "spectrum"}, "sdpx": {"generate", "convert"}}.get(key, set())
        for entry in (previous, case):
            require(len(entry["samples"]) == n and ("warmup" in entry) == (key in CASES), f"invalid samples: {key}")
            samples = ([entry["warmup"]] if key in CASES else []) + entry["samples"]
            for s in samples:
                times = s.get("stages_ns", {})
                require(s["passed"] is True and type(s["wall_ns"]) is int and s["wall_ns"] > 0
                        and fields and isinstance(s.get("result"), dict) and s["result"].keys() == fields
                        and times.keys() == stages and all(type(t) is int and t > 0 for t in times.values())
                        and sum(times.values()) <= s["wall_ns"], f"invalid sample: {key}")
        ratios[key] = summarize(previous["samples"])["median_ns"] / summarize(case["samples"])["median_ns"]
    return ratios


def measure(out, cases, repeats, data):
    for key, fn in cases.items():
        entry = data["cases"][key] = {"samples": []}
        # Portable work warms interpreter paths once. Every external launch is charged.
        for i in range(0 if key in CASES else 1, repeats + 1):
            work = out / key / str(i)
            work.mkdir(parents=True)
            sample = {"passed": False}
            if i:
                entry["samples"].append(sample)
            else:
                entry["warmup"] = sample
            t = perf_counter_ns()
            try:
                sample["result"] = fn(work) if key in CASES else fn(work, sample)
                sample["passed"] = True
            except (Exception, SystemExit) as error:
                sample["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                sample["wall_ns"] = perf_counter_ns() - t
        entry.update(summarize(entry["samples"]))
        if "stages_ns" in sample:
            entry["stage_medians_ns"] = {name: statistics.median(s["stages_ns"][name] for s in entry["samples"])
                                         for name in sample["stages_ns"]}
        print(f"{key:12} {entry['median_ns']/1e6:10.3f} ms   MAD {entry['mad_ns']/1e6:8.3f} ms", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory (default: unique directory under the system temp dir)")
    parser.add_argument("--repeat", type=int, default=3, help="timed samples per task (default: 3)")
    parser.add_argument("--image", type=Path, help="add the analytic cold and warm SDPB solve with a BootLab SIF")
    parser.add_argument("--sdpx", nargs=2, metavar=("GENERATOR", "SHA256"), help="add three sampled O(2) exports")
    parser.add_argument("--baseline", type=Path, help="compare against a successful matching report.json")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.baseline and args.repeat < 3:
        parser.error("--baseline requires at least three repeats")
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True)
    else:
        out = Path(tempfile.mkdtemp(prefix="bootlab-quick-"))
    path = out / "report.json"
    print(path, flush=True)
    data = dict(format="bootlab-quick/1", passed=False, cases={}, job=os.environ.get("SLURM_JOB_ID"))
    start = perf_counter_ns()
    try:
        cases = CASES.copy()
        if args.image:
            image = args.image.resolve(strict=True)
            cases["sdpb"] = lambda w, s: native(w, image, s)
        if args.sdpx:
            from bootlab.sdpx_o2 import executable
            generator = executable(*args.sdpx)
            cases["sdpx"] = lambda w, s: sampled(w, generator, s)
        data.update(conditions=conditions(args, out), source_sha256=digest((ROOT / "src/bootlab").glob("*.py")))
        measure(out, cases, args.repeat, data)
        data["passed"] = True
        if args.baseline:
            raw = args.baseline.read_bytes()
            data["baseline_sha256"] = hashlib.sha256(raw).hexdigest()
            data["baseline_over_current"] = compare(data, json.loads(raw))
            print("Baseline / current medians:", {k: round(v, 3) for k, v in data["baseline_over_current"].items()})
    except (Exception, SystemExit) as error:
        data.update(passed=False, error=f"{type(error).__name__}: {error}")
        print("FAIL", data["error"], file=sys.stderr)
        return 1
    finally:
        data["elapsed_ns"] = perf_counter_ns() - start
        report.save_json(path, data)
    print(f"PASS  {len(cases)} tasks, {args.repeat} repeats, {data['elapsed_ns']/1e9:.3f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
