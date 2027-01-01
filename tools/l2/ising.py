"""The L2 mixed sigma-epsilon workload. Keep all runs, including failures, separate."""
from decimal import Decimal as D
import json
from multiprocessing import get_context
import os
import shlex
import shutil
import subprocess
import sys
from time import perf_counter_ns

from tools.quick_bench import ISING, ROOT, positive_optimum, require
from bootlab import cli, dual_mu_deploy, efm, execute, inputs, pmp, point, regress, skydive, solver_io
from bootlab.checkpoint_store import CheckpointStore, kept_layout, rank_files
from bootlab.numbers import frac
from bootlab.solver_modes import DualMu

AXES = ["deltaSig", "deltaEps", "theta"]
START = ["0.519", "1.4", "0.956"]
TARGET = D("0.00752975")
RANKS = 4
BITS = 320
# Measured on the Lambda-5, four-rank dual run (71009). Fix the MPI block
# assignment before either cold start so timer jitter cannot reorder reductions.
BLOCK_TIMINGS = "0\n0\n0\n0\n0\n0\n4\n4\n6\n0\n"
COLD = dict(precision=384, dualityGapThreshold="1e-34", primalErrorThreshold="1e-40",
            dualErrorThreshold="1e-40", writeSolution="x,y", maxSharedMemory=67108864)
# Fixed work, common stopping test on the third evaluated point. The fourth point is only a proposal.
CARD = """format = "bootlab-run/1"
name = "ising-l5"
[inputs]
model = "model.json"
spectrum = "spectrum.toml"
objective = "objective.toml"
[numerics]
lambda = 5
block_preset = "simpleboot"
block_precision = {bits}
solver_precision = {bits}
[coords]
names = {names}
[skydive]
start = {start}
box_min = ["0.517", "1.2", "0.90"]
box_max = ["0.530", "1.5", "0.99"]
hessian_guess = ["1000000", "10000", "1000"]
infinitesimal = "1e-20"
max_steps = 3
stop_on_negative = false
gap_threshold_tighten = false
gap_upper_limit = "1e-10"
gap_upper_limit_track = "off"
{mode}
[solver]
dualityGapThreshold = "1e-15"
[exec]
site = {site}
"""


def read(path):
    return json.loads(path.read_bytes())


def prepare(root, folder, dual, bits=BITS):
    folder.mkdir()
    for name in inputs.INPUT_FILES.values():
        shutil.copyfile(ISING / name, folder / name)
    mode = ('dual_mu = true\ndual_mu_high_gap = "1e-10"\ndual_mu_low_gap = "1e-12"'
            if dual else 'dual_mu = false')
    card = folder / "run.toml"
    card.write_text(CARD.format(names=json.dumps(AXES), start=json.dumps(START), site=json.dumps(str(root)),
                                mode=mode, bits=bits))
    problem = inputs.load(card)
    inputs.require_run(problem)
    return problem


class _Interrupted(skydive.Run):
    def record(self, line, **kwargs):
        super().record(line, **kwargs)
        if line["step"] == 2 and line["verdict"] == "stepped":
            # Abruptly end this isolated driver after publication, before cleanup or a result.
            os._exit(75)


def _start(folder, interrupt):
    problem = inputs.load(folder / "run.toml")
    site = execute.load_site(problem.run["exec"]["site"])
    node = cli.here(problem, site)
    run = (_Interrupted if interrupt else skydive.Run)(problem, site, node, folder)
    run.ck.mkdir()
    (run.ck / "block_timings").write_text(BLOCK_TIMINGS)
    state = skydive.start_state(problem)
    run.loop(state["x"], state["n"], state["bfgs"], state["boundary_on"], RANKS)


def command(log, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    with log.open("x") as output:
        code = subprocess.call([sys.executable, "-B", "-m", "bootlab.cli", *args],
                               stdout=output, stderr=subprocess.STDOUT, env=env)
    require(code == 0, f"{args[0]} exit {code}, see {log}")


def check_options(cmd, **settings):
    for flag, value in {"-np": RANKS, **{"--"+k: v for k, v in settings.items()}}.items():
        require(cmd.count(flag) == 1 and cmd[cmd.index(flag)+1:cmd.index(flag)+2] == [str(value)]
                and not any(s.startswith(flag+"=") for s in cmd), f"wrong or repeated {flag}")


def descent(gradient, step):
    # Products can nearly cancel at the solver's precision.
    return sum(frac(a)*frac(b) for a, b in zip(gradient, step, strict=True)) < 0


def trajectory(folder, dual):
    problem = inputs.load(folder / "run.toml")
    rows = skydive.read_records(folder, problem=problem, allow_torn=False)
    result = read(folder / "result.json")
    require(len(rows) == result["steps"] == 3 and result["status"] == "unfinished"
            and result["reason"] == "unfinished: max steps", "expected exactly three finite-gap moves")
    x, count = START, 0
    for i, row in enumerate(rows, 1):
        require(row["step"] == i and row["verdict"] == "stepped" and row["find_minimum"] is True
                and row["x"] == x and row["precision"] == BITS and row["procs"] == RANKS
                and row["iterations"] > count and "iterations_unknown" not in row and "replay" not in row,
                f"wrong solve or coordinate at step {i}")
        path = folder / "steps" / str(i)
        cmd = shlex.split((path / "dynamical_sdp.cmd").read_text())
        stdout = path / "dynamical_sdp.out"
        log = stdout.read_text()
        require(("Loading binary checkpoint from" in log) == (i > 1) and "Start timing run" not in log
                and cmd[cmd.index("--sdpDir")-1] == result["versions"]["dynamical_sdp"], "wrong solver or restart")
        check_options(cmd, precision=BITS, numExternalParams=len(AXES), centeringRThreshold="1e-20",
                      dualityGapThreshold="1e-15", primalErrorThreshold="1e-12", dualErrorThreshold="1e-12",
                      finiteDualityGapTarget="1e-10" if dual else "0", totalIterationCount=count,
                      dualityGapUpperLimit="1e-3" if dual else ("1e-10" if i == 1 else "0"))
        require(type(row["iterations"]) is int and solver_io.call_iterations(stdout) == row["iterations"]-count,
                f"inconsistent iteration count at step {i}")
        count = row["iterations"]
        require(any(s.split("=")[0] == "--dualCacheLowGap" for s in cmd) == dual, "wrong mu mode")
        if dual:
            check_options(cmd, dualCacheLowGap="1e-12")
            require(row["solver_mode"] == DualMu.configured(problem.run["skydive"]).settings()
                    and row["dual_mu_sha256"] == dual_mu_deploy.SHA256, "wrong paired targets")
        raw = point.parse_output((path / "out.txt").read_text())
        require(all(0 <= D(raw[k]) <= D("1e-12") for k in ("primalError", "dualError")),
                "finite-gap residual above threshold")
        require(all(raw[key] == row[k] for key, k in (("primalObjective", "primal"), ("dualObjective", "dual"),
                                                       ("dualityGap", "gap"), ("terminateReason", "reason")))
                and row["reason"] in solver_io.STEPPED
                and solver_io.objective_gap_consistent(row["primal"], row["dual"], row["gap"])
                and 0 < D(row["gap"]) < D("1e-8"), "bad finite-gap bracket")
        require((D(row["dual"]) > TARGET if i < 3 else D(row["primal"]) < TARGET),
                "wrong first crossing of common target")
        g, dx, h = row["gradient"], row["ext_step"], row["hessian"]
        require(len(g) == len(dx) == 3 and regress.row_lengths(h) == [3]*3
                and solver_io.finite_values([row["navigator"], *g, *dx, *sum(h, [])])
                and D(row["dual"]) <= D(row["navigator"]) <= D(row["primal"])
                and descent(g, dx), "bad derivatives or non-descent step")
        require(all(abs(D(h[j][k])-D(h[k][j])) < D("1e-40") for j in range(3) for k in range(j)),
                "asymmetric Hessian")
        x = list(skydive.moved(dict(zip(AXES, x)), dx, 1).values())
    require(result["x"] == x and rows[1]["hessian"] != rows[0]["hessian"], "proposal or BFGS update missing")
    return rows


def run_arm(root, name):
    folder = root / name
    interrupt = name == "resumed"
    dual = name != "single"
    prepare(root, folder, dual)
    process = get_context("spawn").Process(target=_start, args=(folder, interrupt))
    process.start()
    process.join()
    require(process.exitcode == (75 if interrupt else 0), f"{name} driver exit {process.exitcode}")
    require((folder / "checkpoint/block_timings").read_text() == BLOCK_TIMINGS,
            "block assignment was not fixed at startup")
    extra = {}
    if interrupt:
        before = (folder / "solves.jsonl").read_bytes()
        kept = CheckpointStore(folder / "checkpoint").record_path(2)
        require(len(before.splitlines()) == 2 and not (folder / "result.json").exists(), "wrong interruption")
        generation = kept_layout(kept)["generation"]
        t = perf_counter_ns()
        command(folder / "resume.log", "resume", folder)
        extra = dict(interrupted_after=2, exit_code=75, generation=generation, resume_ns=perf_counter_ns()-t)
        require((folder / "solves.jsonl").read_bytes().startswith(before)
                and f"generation {generation} kept for record 2" in (folder / "driver.log").read_text(),
                "not a hot continuation of record 2")
    rows = trajectory(folder, dual)
    if interrupt:
        extra.update(compare(trajectory(root / "dual", True), rows))
    return dict(iterations=rows[-1]["iterations"], evaluated_x=rows[-1]["x"], proposed_x=read(folder / "result.json")["x"],
                trajectory=[{k: r[k] for k in ("step", "x", "navigator", "gradient", "primal", "dual", "gap", "iterations", "seconds")}
                            for r in rows], **extra)


def compare(reference, resumed):
    require(len(reference) == len(resumed) == 3, "truncated trajectory")
    for a, b in zip(reference, resumed):
        check = regress.compare(b, a, measure=regress.raw_digits)
        bad = [k for k, v in check.items() if k != "step" and v not in ("same", "all")]
        require(a["step"] == b["step"] and a["solver_mode"] == b["solver_mode"] and not bad,
                f"resumed trajectory differs at step {a['step']}, fields {bad}")
    return {"identical_steps": len(reference)}


def verify_cold(row, raw, point):
    require(point == row["x"], "cold solve is not at the evaluated coordinate")
    lower, upper = map(D, (raw["dualObjective"], raw["primalObjective"]))
    require(D(row["dual"]) <= lower <= upper <= D(row["primal"]), "cold optimum outside Skydive bracket")
    require(upper < TARGET if row["step"] == 3 else lower > TARGET, "cold target check failed")


def cold(root, site, node, label, row):
    """Regenerate just the evaluated point. Plain SDPB, no dynamic state or warm checkpoint."""
    d = root / ("cold-" + label)
    problem = prepare(root, d, False, COLD["precision"])
    x = dict(zip(AXES, row["x"], strict=True))
    t = perf_counter_ns()
    request = pmp.write_request(problem, d / "model.json", {"c": x}, d / "pmp", d / "blocks", node.cores)
    pmp.generate(site, node, request, d / "generate")
    manifest = pmp.pmp_lists(d / "pmp", {"c": x})["c"]
    (manifest.parent / "precision").write_text(str(COLD["precision"]))
    stages = {"pmp": perf_counter_ns()-t}
    t = perf_counter_ns()
    sdps, _ = execute.build_sdps(site, node, {"c": manifest}, d / "sdp", COLD["precision"], d / "logs", 1, RANKS)
    stages["sdp"] = perf_counter_ns()-t
    t = perf_counter_ns()
    (d / "checkpoint").mkdir()
    (d / "checkpoint/block_timings").write_text(BLOCK_TIMINGS)
    code = execute.run_sdpb(site, node, site.sdpb, RANKS, sdps["c"], d / "out", d / "checkpoint",
                            solver_io.sdpb_args(COLD), d / "logs/solve")
    require(code == 0, f"cold SDPB exit {code}, see {d / 'logs/solve.err'}")
    check_options(shlex.split((d / "logs/solve.cmd").read_text()), **COLD)
    log = (d / "logs/solve.out").read_text()
    require("Loading binary checkpoint from" not in log and "Start timing run" not in log
            and (d / "checkpoint/block_timings").read_text() == BLOCK_TIMINGS, "not a fixed-layout cold solve")
    solution = positive_optimum(d / "out", COLD)
    require(solver_io.read_matrix(d / "out/y.txt")[:2] == (29, 1), "wrong Ising dual vector")
    point = json.loads(request.read_text(), parse_float=str)["points"][0]["coords"]
    verify_cold(row, solution, point)
    stages["solve_check"] = perf_counter_ns()-t
    return dict(x=point, stages_ns=stages, **{k: solution[k] for k in
                ("terminateReason", "primalObjective", "dualObjective", "dualityGap", "primalError", "dualError")})


def ising_spectrum(root, site, node):
    """A negative control. The known finite-cutoff spectrum leaves unsupported primal weight."""
    d = root / "cold-start"
    p = inputs.load(d / "run.toml")
    table = efm.run(site, node, d / "pmp/c", d / "out", d / "efm", p.model, dict(zip(AXES, START)), solver=COLD)
    saved = read(d / "efm/spectrum.json")
    expected = {"rep2-": [1, 3, 5], "rep2+": [0, 2], "rep1+": [0, 0, 2, 2, 4, 4, 4]}
    require(table["class"] == "incomplete" and len(table["rows"]) == 12 and table["thresholds_agree"] is True
            and set(table["rows_by_z"]) == set(efm.Z_DEFAULT) and saved["rows_by_z"] == table["rows_by_z"]
            and len(saved["blocks"]) == 10 and saved["rows"] == table["rows"]
            and table["issues"] == [f"block {i}: unexplained primal support" for i in range(3, 9)],
            "unexpected Ising spectrum diagnosis, inspect spectrum.json")
    for rows in table["rows_by_z"].values():
        require(len(rows) == 12 and all(sorted(r["spin"] for r in rows if r["channel"] == c) == spins
                                        for c, spins in expected.items())
                and all(r["rank"] == 1 and D(r["delta"]).is_finite()
                        and solver_io.finite_values(sum(r["M"], []) + sum(r["lambda"], [])) for r in rows),
                "invalid Ising spectrum rows")
    return {k: table[k] for k in ("class", "gap", "issues", "thresholds_agree")} | {"zeros": len(table["rows"])}


def navigate(root, program, sha):
    """Use the public polynomial model adapter and its full three-axis verification."""
    d = root / "navigate"
    d.mkdir()
    for name in inputs.INPUT_FILES.values():
        shutil.copyfile(ISING / name, d / name)
    card = d / "navigate.toml"
    source = (ISING / "navigate.toml").read_text()
    card.write_text(source.replace("lambda = 11", "lambda = 5").replace("block_precision = 1024", "block_precision = 512"))
    out = d / "out"
    command(d / "navigate.log", "navigate", "point", card, "--program", program, "--sha256", sha,
            "--threads", "4", "--site", root, "--output", out, "--start", *(f"{k}={v}" for k, v in zip(AXES, START)))
    result = read(out / "result.json")
    history = [json.loads(s) for s in (out / "history.jsonl").read_text().splitlines()]
    checked, = result["verified"]
    n = result["request"]["model"]["numerics"]
    require(result["status"] == "numerically_verified" and result["mode"] == "point"
            and result["threads"] == RANKS and result["request"]["model"]["program_sha256"] == sha
            and not result["verification_only"] and result["axes"] == AXES and checked["side"] == "outside"
            and [D(checked["point"][k]) for k in AXES] == list(map(D, START))
            and (n["lambda"], n["solver_precision"], n["block_precision"]) == (5, 512, 512)
            and result["history_sha256"] == inputs.file_sha256(out / "history.jsonl")
            and [(h["cold"], len(h["samples"])) for h in history] == [(False, 1), (True, 13)],
            "incomplete Navigator verification")
    samples = [s for h in history for s in h["samples"]]
    center = dict(zip(AXES, map(D, START)))
    expected = [center, center]
    for scale in (1, 2):
        for axis, step in zip(AXES, ("1e-9", "1e-8", "1e-8")):
            for sign in (1, -1):
                expected.append({**center, axis: center[axis] + sign*D(step)/scale})
    for sample, coords in zip(samples, expected, strict=True):
        evidence = sample["evidence"]
        require({k: D(v) for k, v in sample["point"].items()} == coords
                and sample["status"] == "Solved" and evidence["accepted"] is True
                and evidence["attempts"][-1]["accepted"] is True, "wrong Navigator point or unaccepted solve")
    attempts = [a for s in samples for a in s["evidence"]["attempts"]]
    return dict(value=checked["value"], noise=checked["noise"], gradient=checked["gradient"], side=checked["side"],
                solves=14, attempts=len(attempts), iterations=sum(a["iterations"] for a in attempts),
                scaled_gradient_error=checked["scaled_gradient_error"])


def cross_check(first, cold_start, nav):
    verify_cold(first, cold_start, cold_start["x"])
    require(abs(D(nav["value"])-D(cold_start["dualObjective"])) < D("1e-23"), "SDPX and SDPB disagree")
    require(all(abs(D(nav["gradient"][k])-D(g)) < D("1e-7") for k, g in zip(AXES, first["gradient"], strict=True)),
            "Skydive and independent cold differences disagree")


def snapshot_layout(source):
    snapshot = CheckpointStore(source / "dual/checkpoint").record_path(2)
    lay = kept_layout(snapshot)
    solve = read(snapshot / "solve.json")
    record = skydive.read_records(source / "dual", allow_torn=False)[1]
    require(solve["generation"] == lay["generation"] and record["step"] == 2
            and solve["record_sha256"] == skydive.record_digest(record), "snapshot does not match dual step 2")
    require((lay["precision"], lay["ppn"], len(lay["nodes"])) == (BITS, RANKS, 1)
            and (snapshot / "block_timings").read_text() == BLOCK_TIMINGS, "unexpected checkpoint layout")
    return snapshot, lay


def checkpoint(source, work):
    """Measure restoration on a private copy, never the source run."""
    snapshot, lay = snapshot_layout(source)
    store = CheckpointStore(work / "checkpoint")
    copy = store.record_path(2)
    shutil.copytree(snapshot, copy)
    t = perf_counter_ns()
    g = store.restore(copy)
    elapsed = perf_counter_ns()-t
    names = [*rank_files(lay, g), "block_timings", "checkpoint.json"]
    require(g == lay["generation"] and all(inputs.file_sha256(store.ck / name) == inputs.file_sha256(snapshot / name)
                                           for name in names), "checkpoint restoration mismatch")
    size = sum((snapshot / name).stat().st_size for name in names)
    return dict(generation=g, ranks=RANKS, bytes=size, restore_ns=elapsed)
