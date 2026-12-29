"""Compare fresh O(2) runs, separating the solver lifetime from its individual calls."""
from argparse import ArgumentParser
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from . import transport as tx
else:
    import transport as tx

from bootlab.sdpx_o2 import require


def one(text, prefix):
    rows = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
    require(len(rows) == 1, f"expected exactly one {prefix}record")
    return rows[0]


def span(start, end):
    require(type(start) is int and type(end) is int and 0 <= start <= end, "inconsistent monotonic clocks")
    return (end-start)*1e-9


def lifecycle(text, t, call, session):
    """Charge startup and teardown once. Idle time between requests is already in the driver."""
    life = json.loads(one(text, "BOOTLAB_LIFETIME_NS "))
    start = t["launch_ns"]
    entry, initialized, ready, finish, exit_time = [life[k] for k in ("entry", "initialized", "ready", "finish", "exit")]
    if session:
        require(ready <= session["ready_ns"] <= t["send_ns"] <= call["begin"], "session not ready")
        stop = session["stop_ns"]
        end = session["exit_ns"]
    else:
        require(ready <= call["begin"] < call["end"] <= finish, "call outside process lifetime")
        stop, end = call["end"], t["return_ns"]
    # The node wrapper timestamps are wall times. Only subdivide the
    # monotonic launch interval when the stamp lies inside that interval.
    node = start
    if "BOOTLAB_NODE_START " in text:
        stamp = int(Decimal(one(text, "BOOTLAB_NODE_START "))*10**9)
        node += stamp-t["launch_wall_ns"]
    return dict(to_node=span(start, node), launcher=span(node, entry),
                mpi_init=span(entry, initialized), precision=span(initialized, ready),
                dispatch=span(ready, call["begin"]), stop=span(stop, finish),
                mpi_finalize=span(finish, exit_time), reap=span(exit_time, end))


def body(c, s, mode, first, last, durable):
    """All durations here are disjoint rank-zero intervals, in seconds."""
    reuse = mode in ("state", "resident")
    source = "cold" if first else ("memory" if reuse else "disk")
    output = "summary" if mode == "resident" and not last else "matrices"
    check = ["write_begin", "write_end"] if durable else []
    order = "begin parameters blocks grid input load_begin".split() + [source]
    order += "constructor setup workspace_create initialized updates_begin updates_end loop_end".split()
    order += ([] if reuse else check) + [output, "output"]
    if reuse:
        order += ["decision", *check] + ([] if last else ["snapshot"])
    order += ["cleanup", "diagnostics", "end"]
    require(list(c) == order and (durable or (reuse and not first and not last)), "unexpected solver events")
    dt = {b: span(c[a], c[b]) for a, b in zip(order, order[1:])}
    inputs, updates, final = (s[k] for k in ("root_input_outside_s", "root_updates_s", "root_termination_s"))
    require(updates + final <= dt["updates_end"], "overlapping solver loop intervals")
    parts = dict(parameters=dt["parameters"], blocks=dt["blocks"]+dt["grid"],
                 read=inputs, input_setup=dt["input"]-inputs, cold=dt.get("cold", 0),
                 disk=dt.get("disk", 0), memory=dt.get("memory", 0),
                 constructor=dt["load_begin"]+dt["constructor"]+dt["setup"]+dt["workspace_create"],
                 initialize=dt["initialized"]+dt["updates_begin"],
                 updates=updates, termination=final, loop=dt["updates_end"]-updates-final+dt["loop_end"],
                 output=dt["output"], write=dt.get("write_end", 0),
                 decision=dt.get("decision", 0), snapshot=dt.get("snapshot", 0),
                 cleanup=dt["cleanup"]+dt["diagnostics"]+dt["end"]+dt[output]+dt.get("write_begin", 0))
    require(all(v >= 0 and math.isfinite(v) for v in parts.values())
            and math.isclose(math.fsum(parts.values()), span(c["begin"], c["end"]), abs_tol=1e-8),
            "overlapping or incomplete rank-zero intervals")
    return parts


def checkpoint(root, ranks):
    ck = root/"endpoint/checkpoint"
    layout = tx.read(ck/"layout.json")
    generation = tx.read(ck/"checkpoint.json")["current"]
    require((layout["generation"], layout["ppn"], layout["precision"], len(layout["nodes"]))
            == (generation, ranks, 512, 1), "wrong endpoint checkpoint layout")
    files = [ck/f"checkpoint_{generation}_{r}" for r in range(ranks)]
    require(layout["rank_bytes"] == [f.stat().st_size for f in files], "wrong rank file sizes")
    return dict(generation=generation, bytes=sum(layout["rank_bytes"]),
                sha256=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files])


def profile(output, run):
    data, history, _, steps, _ = run
    root, = output.glob("runs/*/result.json")
    root = root.parent
    pin = tx.read(root/".sdpx-o2.json")
    mode, stride = pin["execution"], pin["checkpoint_stride"]
    v = data["versions"]
    require(mode in ("process", "mpi", "state", "resident")
            and type(stride) is int and stride >= 1 and (mode in ("state", "resident") or stride == 1)
            and (mode, stride) == (v["sdpx_execution"], v["checkpoint_stride"]), "wrong execution mode")
    require(pin["transport"] == "memory" and pin["sha256"] == v["generator_sha256"],
            "unmatched sampled input")
    ranks = history[0]["procs"]
    require(all(r["procs"] == ranks and r["node"] == data["node"] for r in history), "MPI placement changed")
    if mode != "process":
        require(pin["weights"] == data["weights_sha256"], "unmatched resident weights")
    check = checkpoint(root, ranks)
    session = None
    shutdown, writes, rows, previous = 0., 0, [], 0
    teardown = {}
    for i, row in enumerate(steps, 1):
        first, last = i == 1, i == len(steps)
        folder = root/"steps"/str(i)
        t = tx.read(folder/"generator/timing.json")
        err = (folder/"dynamical_sdp.err").read_text(encoding="utf-8")
        s = json.loads(one(err, "BOOTLAB_STAGE_TIMING "))
        c = json.loads(one(err, "BOOTLAB_CALL_NS "))
        durable = first or last or i % stride == 0
        writes += int(durable)
        require(t["execution"] == mode and t["solve_begin_ns"] >= previous
                and math.isclose(span(t["solve_begin_ns"], t["solve_end_ns"]), row["solve_s"]),
                f"invalid driver clocks at {i}")
        previous = t["solve_end_ns"]
        launch = mode == "process" or first
        require(launch == ("launch_ns" in t), f"unexpected process launch at {i}")
        text = err
        if mode != "process":
            name = t["session"]
            require(re.fullmatch(r"session-\d+", name) and t["call"] == i and t["durable"] is durable,
                    f"wrong request or disposition at {i}")
            if first:
                session = tx.read(root/(name+".json"))
                session["name"] = name
                text = (root/(name+".err")).read_text(encoding="utf-8")
                require(session["calls"] == len(steps) and session["mode"] == mode and not session["failed"]
                        and session["code"] == 0 and session["procs"] == ranks, "incomplete MPI session")
                shutdown = span(session["stop_ns"], session["exit_ns"])
            require(name == session["name"] and t["solve_begin_ns"] <= t["send_ns"] <= c["begin"] < c["end"]
                    <= t["return_ns"] <= t["solve_end_ns"] <= session["stop_ns"], f"invalid session boundary at {i}")
            if mode == "mpi":
                require(c["end"] <= t["response_ns"] <= t["return_ns"], f"invalid acknowledgement at {i}")
            else:
                require(c["output"] <= t["response_ns"] <= t["decision_ns"] <= c["decision"],
                        f"invalid checkpoint handshake at {i}")
        parts = body(c, s, mode, first, last, durable)
        life = lifecycle(text, t, c, session) if launch else dict.fromkeys(
            ("to_node", "launcher", "mpi_init", "precision", "stop", "mpi_finalize", "reap"), 0.)
        if not launch:
            life["dispatch"] = span(t["send_ns"], c["begin"])
        if session and first:
            teardown = {k: life[k] for k in ("stop", "mpi_finalize", "reap")}
            life.update(dict.fromkeys(teardown, 0.))
        if session and last:
            life.update(teardown)
        parts.update(life)
        after = t["response_ns"] if mode == "mpi" else t["return_ns"]
        parts["reply"] = 0. if mode == "process" else span(c["end"], after)
        parts["driver"] = span(t["solve_begin_ns"], t["launch_ns" if launch else "send_ns"]) + span(
            after, t["solve_end_ns"])
        require(math.isclose(math.fsum(parts.values()), row["solve_s"] + (shutdown if last else 0),
                             abs_tol=1e-8), f"solve timing does not close at {i}")
        rows.append(dict(step=i, launches=int(launch), writes=int(durable), updates_count=row["updates"],
                         **parts, generate=row["generate_s"], prepare=row["prepare_s"],
                         materialize=row["materialize_s"], retain=t.get("retain_s", 0.)))
    require(check["generation"] == writes, "unaccounted checkpoint generations")
    durations = {k: math.fsum(row[k] for row in rows) for k in rows[0]
                 if k not in ("step", "launches", "writes", "updates_count")}
    raw = data["totals"]
    # Keep the previous rank-mean convention as an exact cross-check.
    excluded = raw["read_s"] - raw["nested_read_s"]
    overhead = raw["solve_s"] - raw["inner_total"] - excluded
    adjustment = durations["updates"] + durations["read"] - raw["inner_total"] - excluded
    m = tx.read(output/"measurement.json")
    driver = tx.read(root/"sdpx-driver.json")
    durations.update(startup=span(m["start_ns"], driver["first_step_ns"]),
                     tail=span(driver["loop_end_ns"], m["end_ns"]))
    for name in ("receipt", "journal", "discard", "endpoint"):
        durations[name] = driver.get(name+"_s", 0.)
    durations["other"] = m["real"] - math.fsum(durations.values())
    require(math.isclose(span(m["start_ns"], m["end_ns"]), m["real"])
            and all(math.isfinite(v) and v >= 0 for v in durations.values()), "overlapping driver phases")
    report = dict(execution=mode, stride=stride, launches=sum(row["launches"] for row in rows),
                  writes=writes, reads=sum(row["disk"] > 0 for row in rows), checkpoint=check,
                  overhead_s=overhead, root_minus_mean_s=adjustment, shutdown_s=shutdown,
                  wall_s=m["real"], durations_s=durations,
                  percent={k: 100*v/m["real"] for k, v in durations.items()})
    return report, rows


def compare(baseline, candidate, csv_path=None):
    first, second = (tx.inspect(path, "memory") for path in (baseline, candidate))
    tx.require_same(first, second)
    a, x = profile(baseline, first)
    b, y = profile(candidate, second)
    require(a["execution"] == "process" and b["execution"] != "process", "expected process then session")
    require(a["checkpoint"]["sha256"] == b["checkpoint"]["sha256"], "endpoint checkpoint differs")
    if csv_path:
        with csv_path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["execution", *x[0]])
            writer.writeheader()
            for result, rows in ((a, x), (b, y)):
                writer.writerows(dict(execution=result["execution"], **r) for r in rows)
    return dict(calls=len(x), updates=first[0]["updates"], endpoint=first[0]["endpoint"], gap=first[0]["gap"],
                speedup=a["wall_s"]/b["wall_s"], saved_s=a["wall_s"]-b["wall_s"], process=a, session=b)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate, args.csv), indent=2))
