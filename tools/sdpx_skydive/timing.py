"""Validate and summarize stage records from a Skydive solver's stderr.

Each percentage uses total mean iteration time across ranks, including
communication waits. The nested direction details divide their parent
stage, so never add them to the top-level totals.
"""
import argparse
import json
import math
from pathlib import Path

PARENTS = ("predictor", "corrector")
DETAILS = ("preparation forward transpose_mv reduce q_solve broadcast normal_mv "
           "backward schur_rhs x_solve remainder").split()
STAGES = ("total objectives xy_cholesky pairings residuals s_assembly s_cholesky "
          "p_trsm q_syrk q_cholesky predictor corrector recovery step_length "
          "update grid external other").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    return math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10)


def summarize(item):
    n, ranks = item["iterations"], item["ranks"]
    require(type(n) is int and n > 0 and type(ranks) is int and ranks > 0, "invalid update or rank count")
    detailed = "detail_sum_s" in item or "detail_mean_s" in item
    for key in ("sum_s", "mean_s"):
        t = item[key]
        require(set(t) == set(STAGES), f"{key} missing or unknown stages: {set(t)^set(STAGES)}")
        require(all(math.isfinite(v) and v >= 0 for v in t.values()), f"invalid duration in {key}")
        require(t["total"] > 0 and close(math.fsum(t[k] for k in STAGES[1:]), t["total"]),
                f"stages do not sum to total in {key}")
        if detailed:
            d = item.get("detail_"+key, {})
            require(set(d) == set(PARENTS), f"missing or unknown directions in detail_{key}")
            for p in PARENTS:
                require(set(d[p]) == set(DETAILS), f"missing or unknown {p} details in {key}")
                require(all(math.isfinite(v) and v >= 0 for v in d[p].values()),
                        f"invalid {p} duration in detail_{key}")
                require(close(math.fsum(d[p].values()), t[p]),
                        f"{p} details do not sum to parent in {key}")
    for k in STAGES:
        require(close(item["sum_s"][k], ranks*item["mean_s"][k]), f"inconsistent rank mean for {k}")
    if detailed:
        for p in PARENTS:
            for k in DETAILS:
                require(close(item["detail_sum_s"][p][k], ranks*item["detail_mean_s"][p][k]),
                        f"inconsistent rank mean for {p}.{k}")
    seconds = item["mean_s"]
    result = {"iterations": n, "ranks": ranks, "stages": stages(seconds, n)}
    if detailed:
        result["details"] = details(seconds, item["detail_mean_s"], n)
    return result


def stages(seconds, n):
    return {k: dict(ms_per_iter=1000*seconds[k]/n, share_pct=100*seconds[k]/seconds["total"])
            for k in STAGES}


def details(seconds, parts, n):
    return {p: {k: dict(ms_per_iter=1000*t/n, share_pct=100*t/seconds["total"],
                        parent_share_pct=100*t/seconds[p] if seconds[p] else None)
                for k, t in parts[p].items()} for p in PARENTS}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    args = cli.parse_args()
    prefix = "BOOTLAB_STAGE_TIMING "
    with args.log.open(encoding="utf-8") as stream:
        rows = [summarize(json.loads(line[len(prefix):])) for line in stream if line.startswith(prefix)]
    if not rows:
        cli.error("no stage records in the log, set BOOTLAB_STAGE_TIMING=1 before solving")
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
