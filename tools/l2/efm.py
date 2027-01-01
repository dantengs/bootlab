"""A cold native solve and a complete EFM on an analytically solvable PMP."""

from decimal import Decimal as D, localcontext
import json
from pathlib import Path
from time import perf_counter_ns

from tools import quick_bench as quick

from bootlab import efm, execute, pmp, solver_io


BITS = 256
LIMITS = dict(dualityGapThreshold="1e-32", primalErrorThreshold="1e-36", dualErrorThreshold="1e-36")
CHANNELS = ("c1", "c2")
MODEL = {"dimension": 3, "channels": [{"name": name, "basis": ["s s"]} for name in CHANNELS]}
EXPECTED = dict(zip(CHANNELS, ((1, 2, D(1)), (2, 3, D("0.75"))), strict=True))
ROOT_TOLERANCE = D("1e-15")
WEIGHT_TOLERANCE = D("1e-12")


def write_pmp(dest: Path) -> Path:
    """Write the established two-block PMP in the production split-file format."""
    parts = dest / "parts"
    parts.mkdir(parents=True)
    data = quick.polynomial()
    files = {f"{key}.json": {key: data[key]} for key in ("objective", "normalization")}
    for name, block in zip(CHANNELS, data["PositiveMatrixWithPrefactorArray"], strict=True):
        files[f"continuum_{name}_l0_d1.0_mat_scalar.json"] = {"PositiveMatrixWithPrefactorArray": [block]}
    for name, content in files.items():
        (parts / name).write_text(json.dumps(content) + "\n")
    manifest = dest / "pmp.nsv"
    manifest.write_text("".join(f"{parts / name}\0" for name in files))
    (dest / "precision").write_text(f"{BITS}\n")
    pmp.write_labels(dest)
    return manifest


def verify(candidates: list, table: dict, primal_check: str) -> dict:
    """The active constraints at x=1,2 have primal masses mu_1=mu_2=1.

    The y and z moment equations give mu_1+mu_2=2 and -mu_1+mu_2=0.
    For a continuum block, Delta=1+x and the scalar weight is
    mu / (4**x * chi(x)), with chi(x)=(1/2)**x/(1+x).
    """
    quick.require(len(candidates) == len(CHANNELS), "wrong number of spectrum blocks")
    quick.require(table["class"] == "final" and table["thresholds_agree"] is True and not table["issues"]
                  and not table["unlocalized"] and not table["fixed"], "incomplete EFM spectrum")
    quick.require(set(table["rows_by_z"]) == set(efm.Z_DEFAULT)
                  and table["rows"] == table["rows_by_z"][efm.Z_DEFAULT[0]], "wrong EFM thresholds")

    def check(value, expected, tolerance, label):
        actual = D(value)
        quick.require(actual.is_finite() and abs(actual - expected) <= tolerance,
                      f"{label}: got {actual}, expected {expected} within {tolerance}")

    with localcontext() as ctx:
        ctx.prec = 100
        check(primal_check, 0, D("1e-30"), "primal moment residual")
        for name, zeros in zip(CHANNELS, candidates, strict=True):
            quick.require(len(zeros) == 1, f"{name}: expected one spectrum candidate, got {zeros}")
            check(zeros[0], EXPECTED[name][0], ROOT_TOLERANCE, f"{name} spectrum candidate")
        for threshold, rows in table["rows_by_z"].items():
            quick.require(len(rows) == len(CHANNELS) and {r["channel"] for r in rows} == set(CHANNELS),
                          f"wrong EFM channels at {threshold}")
            for row in rows:
                name = row["channel"]
                x, delta, weight = EXPECTED[name]
                quick.require(row["rank"] == 1 and row["spin"] == 0 and row["basis"] == ["s s"]
                              and not row["flags"] and len(row["M"]) == len(row["lambda"]) == 1
                              and len(row["M"][0]) == len(row["lambda"][0]) == 1, f"{name}: wrong scalar row")
                check(row["x"], x, ROOT_TOLERANCE, f"{name} EFM zero")
                check(row["delta"], delta, ROOT_TOLERANCE, f"{name} Delta")
                check(row["M"][0][0], weight, WEIGHT_TOLERANCE, f"{name} spectral weight")
                check(D(row["lambda"][0][0]) ** 2, weight, WEIGHT_TOLERANCE, f"{name} squared OPE coefficient")
    return {"class": table["class"], "candidates": candidates, "primal_moment_residual": primal_check,
            "thresholds": list(efm.Z_DEFAULT), "expected_weights": {k: str(v[2]) for k, v in EXPECTED.items()},
            "rows": [{k: r[k] for k in ("channel", "x", "delta", "M", "lambda")} for r in table["rows"]]}


def run(root: Path, site, node) -> dict:
    """Run the real conversion, cold solve, spectrum executable, fitting, and table export."""
    efm.check_available()
    root = root.resolve()
    start = perf_counter_ns()
    pmp_dir, solution, dest = root / "pmp", root / "out", root / "efm"
    manifest = write_pmp(pmp_dir)
    stages = {"prepare": perf_counter_ns() - start}

    start = perf_counter_ns()
    sdps, waves = execute.build_sdps(site, node, {"center": manifest}, root / "sdp", BITS, root / "logs", 1, 1)
    stages["convert"] = perf_counter_ns() - start

    start = perf_counter_ns()
    settings = dict(precision=BITS, **LIMITS, writeSolution="x,y", maxSharedMemory=67108864)
    code = execute.run_sdpb(site, node, site.sdpb, 1, sdps["center"], solution, root / "checkpoint",
                            solver_io.sdpb_args(settings), root / "logs" / "solve")
    stages["solve"] = perf_counter_ns() - start
    quick.require(code == 0, f"SDPB exit {code}, see {root / 'logs' / 'solve.err'}")
    start = perf_counter_ns()
    solve = quick.verify_solution(solution, LIMITS)
    stages["verify_solve"] = perf_counter_ns() - start

    start = perf_counter_ns()
    table = efm.run(site, node, pmp_dir, solution, dest, MODEL, {}, stage="quick-benchmark", solver=LIMITS)
    stages["efm"] = perf_counter_ns() - start

    start = perf_counter_ns()
    saved = json.loads((dest / "spectrum.json").read_text())
    markdown = (dest / "spectrum.md").read_text()
    quick.require(all(saved[k] == table[k] for k in ("rows", "rows_by_z", "gap", "class", "issues", "thresholds_agree"))
                  and len(saved["blocks"]) == len(CHANNELS) and "## Zeros" in markdown
                  and all(markdown.count(f"| {c} | 0 | {delta}.0 |") == 1 for c, (_, delta, _) in EXPECTED.items()),
                  "missing or inconsistent EFM exports")
    candidates = efm.spectrum_candidates(dest / "minima.json", len(CHANNELS))
    result = verify(candidates, table, saved["meta"]["primal check (-b')"])
    stages["verify_efm"] = perf_counter_ns() - start
    return {**result, "stages_ns": stages, "efm_seconds": table["meta"]["seconds"], "solve": solve,
            "conversion_waves": waves}


def analyse_saved(root: Path) -> dict:
    """Measure the analysis and table generation on a fixed saved solve, with no subprocess launcher."""
    efm.check_available()
    pmp_dir, solution = root / "pmp", root / "out"
    start = perf_counter_ns()
    quick.verify_solution(solution, LIMITS)
    problem, out = efm.read_pmp(pmp_dir), efm.read_out(solution, LIMITS)
    candidates = efm.spectrum_candidates(root / "efm" / "minima.json", len(CHANNELS))
    stages = {"read": perf_counter_ns() - start}

    start = perf_counter_ns()
    analysis = efm.analyse(pmp_dir, solution, candidates, workers=2, pmp=problem, out=out)
    stages["analyse"] = perf_counter_ns() - start

    start = perf_counter_ns()
    table = efm.tables(analysis, MODEL, {})
    markdown = efm.markdown(table, {"stage": "quick-benchmark"})
    stages["table"] = perf_counter_ns() - start

    start = perf_counter_ns()
    result = verify(candidates, table, analysis["primal_check"])
    stages["verify"] = perf_counter_ns() - start
    return {**result, "stages_ns": stages, "markdown_bytes": len(markdown.encode("utf-8"))}
