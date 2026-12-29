"""Run and check the experimental O(2) SDPX Sigma navigator, without the Skydive solver."""
import json
import time
from decimal import Decimal as D, localcontext
from pathlib import Path

from . import sdpx_o2 as o2
from .sdpx_o2 import number, require

MODES = ("point", "center", "slice", "check", "profile", "taylor", "panels", "trace", "left")
# The two small replays reproduce the five-point sign profile and the Taylor remainder experiment.
REPLAYS = {
    "profile": [(0.519088, s) for s in (1.49, 1.50, 1.51, 1.515, 1.519)],
    "taylor": [(0.519088, 1.51136), (0.519089, 1.51136), (0.5190885, 1.51136), (0.51908825, 1.51136),
               (0.519088, 1.51137), (0.519088, 1.511365), (0.519088, 1.5113625)],
}


def sign(row):
    proof = row.get("proof")
    inside = number(row["dual_objective"]) < 0
    side = "inside" if inside else "outside"
    require(proof and proof["certified"] is True and proof["side"] == side, "missing or inconsistent sign test")
    if inside:
        require(proof["test"] == "primal_gram" and number(proof["upper"]) < 0 and
                number(proof["scaled_min_margin"]) > 0, "invalid inside witness")
    else:
        require(proof["test"] in ("dual_gram", "bernstein_pmp") and number(proof["lower"]) > 0,
                "invalid outside witness")
    if "candidate_initial" in proof or "candidate_tolerances" in proof:
        prior = proof.get("candidate_initial")
        targets = proof.get("candidate_tolerances")
        require(not inside and isinstance(prior, dict) and prior.get("certified") is False
                and type(prior.get("candidate_iterations")) is int and type(proof.get("candidate_iterations")) is int
                and 0 <= prior["candidate_iterations"] < proof["candidate_iterations"]
                and isinstance(targets, list) and len(targets) == 3, "invalid candidate retry")
        for value, limit in zip(targets, ("1e-20", "1e-20", "1e-28")):
            v = number(value)
            require(v > 0 and v - D(limit) <= D(limit) * D("1e-149"), "invalid candidate tolerance")
    if any(k in proof for k in ("candidate_iterations", "functional", "support", "trace_penalty")):
        first = proof.get("initial")
        require(type(proof.get("candidate_iterations")) is int and proof["candidate_iterations"] > 0
                and isinstance(first, dict) and first.get("certified") is False, "invalid witness fallback")
        if inside:
            require(number(proof["trace_penalty"]) > 0 and "functional" not in proof and "support" not in proof,
                    "invalid interior candidate")
        else:
            require(proof["test"] == "bernstein_pmp" and proof["support"] == "phi" and "trace_penalty" not in proof
                    and proof["subintervals"] > 0, "invalid mixed polynomial witness")
            check_functional(proof, row["sampled"])
    return side


def check_functional(proof, sampled):
    """Check the shape of a lifted functional. SDPX verifies positivity on the mixed polynomials."""
    # At odd Lambda, each of the seven rows has the same triangular number of derivatives.
    dimensions = {}
    for cutoff in o2.CUTOFFS:
        k = (cutoff + 1) // 2
        blocks = o2.block_count(cutoff, False)
        dimensions[2 * blocks - 1] = (blocks, k * (k + 1) // 2)
    require(sampled in dimensions, "unknown mixed block count")
    blocks, n = dimensions[sampled]
    a = list(map(number, proof["functional"]))
    require(proof["blocks"] == blocks and proof["components"] == 3 * n and len(a) == 7 * n
            and any(a[:3 * n]) and not any(a[3 * n:]), "invalid lifted functional")


def check_direct(row, gap, feas, vector):
    require(row["precision"] == 512 and row["cached"] is False and row["cruise"] is False, "incomplete solve")
    check_solve(row, gap, feas, vector)


def check_row(row, gap, feas, vector):
    check_direct(row, gap, feas, vector)
    if row.get("proof"):
        sign(row)


def check_solve(row, gap, feas, vector, *, trace=False):
    require(row["accepted"] is True and row["status"] == "Solved" and row["attempts"], "incomplete solve")
    o2.validate_point(row["point"], vector)
    require(not vector or "candidate_iterations" not in (row.get("proof") or {}), "mixed candidate in vector run")
    require(len(row["gradient"]) == 2 and all(number(v).is_finite() for v in row["gradient"]), "invalid gradient")
    r = row["residuals"]
    attempts = row["attempts"]
    require(attempts[-1]["accepted"] is True and attempts[-1]["status"] == "Solved" and
            attempts[-1]["residuals"] == r and row["iterations"] == sum(a["iterations"] for a in attempts),
            "solve and retry history disagree")
    rounding = D("1e-72") if row["precision"] == 256 else D("1e-149")
    for key, tol in (("tol_gap", gap), ("tol_feas", feas)):
        require(abs(number(row[key]) / D(tol) - 1) < rounding, "wrong solver tolerance")
    p, d, limit = number(row["objective"]), number(row["dual_objective"]), number(r["gap_limit"])
    # A trace root may have a gap straddling zero. Only the two offset solves supply signs.
    require((trace or p * d > 0) and row["nav"] == float(d), "primal and dual objectives disagree")
    require(all(0 <= number(r[k]) <= number(row["tol_feas"]) for k in ("primal", "dual")), "infeasible solve")
    # benchmarks/audit.rs scales the relative gap before adding the constant
    # from eliminating the normalization coordinate. The sign uses that constant.
    offset = number(row["objective_offset"])
    bound = number(row["tol_gap"]) * max(1, min(abs(p - offset), abs(d - offset)))
    error = rounding * max(1, abs(offset), abs(p), abs(d))
    require(0 < limit and limit - bound <= rounding * bound and
            all(0 <= number(r[k]) <= limit for k in ("gap", "complementarity")) and
            abs(abs(p - d) - number(r["gap"])) <= error and abs(p - d) - limit <= error,
            "gap or complementarity over tolerance")


def check_gradient(rows, cutoff):
    """Recompute the optimized central differences from the four recorded solves."""
    require(len(rows) == 5 and rows[0]["phase"] == "CHECK" and all(r["phase"] == "OPTIMUM" for r in rows[1:]),
            "incomplete gradient stencil")
    g = rows[0]["gradient_check"]
    opt = g["optimized"]
    h = D("1e-8" if cutoff == 11 else "1e-9")
    require(g["analytic"] == rows[0]["gradient"] and g["cached"] is False and opt["accepted"] is True
            and abs(number(opt["step"]) - h) < D("1e-151"), "wrong gradient target or displacement")
    for i in range(2):
        pair = rows[1 + 2*i:3 + 2*i]
        for row, step in zip(pair, (h, -h)):
            delta = number(row["point"][i]) - number(rows[0]["point"][i])
            require(abs(delta - step) < D("1e-151") and row["point"][1-i] == rows[0]["point"][1-i],
                    "wrong gradient stencil point")
        a, b = (number(r["dual_objective"]) for r in pair)
        require(abs((a - b) / (2*h) - number(opt["centered"][i])) < D("1e-130") * max(1, abs(a), abs(b)),
                "optimized difference disagrees with solved objectives")
    for check, limit in ((g, "1e-38"), (opt, "1e-4")):
        err = number(check["relative_error"])
        norm2 = sum(number(x)**2 for x in check["centered"])
        diff2 = sum((number(x) - number(y))**2 for x, y in zip(g["analytic"], check["centered"], strict=True))
        require(0 <= err < D(limit) and diff2 <= D(limit)**2 * norm2 and
                abs(diff2.sqrt() - err * norm2.sqrt()) < D("1e-130") * max(1, norm2.sqrt()),
                "failed gradient check")
    return dict(fixed_error=g["relative_error"], optimized_error=opt["relative_error"])


def taylor_ratios(rows):
    result = []
    base = rows[0]
    for axis in range(2):
        errors = []
        for row in rows[1 + 3 * axis:4 + 3 * axis]:
            require(row["point"][1-axis] == base["point"][1-axis], "both axes moved")
            h = number(row["point"][axis]) - number(base["point"][axis])
            errors.append(abs(number(row["dual_objective"]) - number(base["dual_objective"])
                              - h * number(base["gradient"][axis])))
        require(all(errors), "zero Taylor remainder")
        ratios = [float(x / y) for x, y in zip(errors, errors[1:])]
        require(all(3.95 < r < 4.05 for r in ratios), "non-quadratic Taylor remainder")
        result.append(ratios)
    return result


def check_point(folder, report, point, vector):
    o2.check_export(folder / "input.sdpxb", report, point, vector)
    solution = json.loads((folder / "solution.json").read_bytes())
    require(len(solution["x"]) == report["n"] and len(solution["s"]) == len(solution["z"]) == report["m"],
            "wrong solution dimensions")
    for value in solution["x"]:
        number(value)
    comp = abs(sum(number(a) * number(b) for a, b in zip(solution["s"], solution["z"], strict=True)))
    r = report["history"][0]["residuals"]
    delta = abs(comp - number(r["complementarity"]))
    require(comp <= number(r["gap_limit"]) and delta < D("1e-140"), "solution complementarity mismatch")
    return str(delta)


def summary(row):
    return dict(point=row["point"], navigator=row["dual_objective"], gradient=row["gradient"],
                side=sign(row), test=row["proof"]["test"])


def check_slice_attempts(rows, gap, feas, vector):
    """A failed sign check can only trigger a strict cold pair at the original endpoints."""
    replay = rows[-1]["phase"] == "CERT_REPLAY"
    count = 4 if replay else 2
    phases = ["CERT", "CERT"] + (["CERT_REPLAY"] * 2 if replay else [])
    require(len(rows) >= count + 2 and [r["phase"] for r in rows[-count:]] == phases
            and not any(r["phase"].startswith("CERT") for r in rows[:-count]), "invalid slice sign sequence")
    for r in rows[:-count]:
        check_row(r, gap, feas, vector)
    if replay:
        unresolved = False
        for side, first, second in zip(("inside", "outside"), rows[-4:-2], rows[-2:]):
            require(first["tag"] == second["tag"] == f"0_{side}" and first["point"] == second["point"]
                    and second["reused"] is False and second["warm_start"] is False, "invalid slice replay")
            proof = first.get("proof")
            require(isinstance(proof, dict) and type(proof.get("certified")) is bool, "missing first slice check")
            if proof["certified"]:
                require(sign(first) == side, "contradictory slice witness")
            else:
                unresolved = True
            check_direct(first, gap, feas, vector)
            require((number(first["dual_objective"]) < 0) == (side == "inside"), "slice sign changed")
            o2.cold_difference(first["dual_objective"], second["dual_objective"], side)
        require(unresolved, "unnecessary slice replay")
        gap, feas = o2.tolerances("point", strict=True)
    for row in rows[-2:]:
        check_row(row, gap, feas, vector)
    return replay


def validate(folder, report, *, mode, cutoff, threads, vector, point, outside, strict):
    """Check SDPX's own witnesses and receipts. This does not reconstruct polynomial positivity proofs."""
    o2.check_model(report, cutoff, vector)
    gap, feas = o2.tolerances(mode, strict)
    rows = report["history"]
    expected = {"center": "Interior", "slice": "Bracketed"}.get(mode, "Solved")
    require(report["accepted"] is True and report["status"] == expected and report["threads"] == threads and
            report["mode"] == ("replay" if mode in REPLAYS else mode) and
            report["iterations"] == sum(row["iterations"] for row in rows), "unexpected solve status or totals")
    info = dict(status=expected, evaluations=len(rows), iterations=report["iterations"],
                retries=sum(len(row["attempts"]) - 1 for row in rows), solve_seconds=report["solve_s"])
    with localcontext() as ctx:
        ctx.prec = 185
        if mode == "slice":
            replay = check_slice_attempts(rows, gap, feas, vector)
        else:
            for row in rows:
                check_row(row, gap, feas, vector)
        if mode in ("point", "check"):
            require(all(abs(number(a) - number(b)) < D("1e-151") for a, b in zip(rows[0]["point"], point, strict=True)),
                    "wrong starting point")
            info.update(summary(rows[0]))
            if mode == "point":
                require(rows[0]["warm_start"] is False and report["proof"] == rows[0]["proof"], "expected cold solve")
                info["complementarity_delta"] = check_point(folder, report, point, vector)
            else:
                info.update(check_gradient(rows, cutoff))
        elif mode == "center":
            require(rows[0]["phase"] == "BFGS" and list(map(float, rows[0]["point"])) == report["sigma_anchor"]
                    and rows[-1]["phase"] == "CENTER" and sign(rows[-1]) == "inside", "invalid interior search")
            info.update(summary(rows[-1]), used_reference=any(r["tag"] == "reference" for r in rows))
        elif mode == "slice":
            phi, s = map(float, point)
            lo, hi = sorted((s, float(outside)))
            cert, = report["certificates"]
            require(len(rows) >= 4 and all(float(row["point"][0]) == phi and lo <= float(row["point"][1]) <= hi
                                           for row in rows)
                    and [float(r["point"][1]) for r in rows[:2]] == [s, float(outside)]
                    and rows[0]["nav"] < 0 < rows[1]["nav"]
                    and not report["closed"] and not cert.get("conflict")
                    and cert["certified"] is True, "missing slice endpoints")
            for row, side in zip(rows[-2:], ("inside", "outside")):
                witness = cert[side]
                require(sign(row) == side and witness["accepted"] is True and witness.get("replayed", False) is replay
                        and witness["proof"] == row["proof"]
                        and witness["point"] == list(map(float, row["point"])) and witness["nav"] == row["nav"],
                        "slice certificate disagrees with evaluation")
            ends = sorted((summary(row) for row in rows[-2:]), key=lambda v: number(v["point"][1]))
            a, b = (number(r["point"][1]) for r in ends)
            require(0 < b - a <= D("1e-6"), "slice too wide")
            info.update(bracket=ends, width=str(b - a))
        else:
            require([tuple(map(float, r["point"])) for r in rows] == REPLAYS[mode], "incomplete replay")
            if mode == "taylor":
                info["ratios"] = taylor_ratios(rows)
            else:
                info["profile"] = [summary(row) for row in rows]
    return info


def solve(folder, program, settings):
    mode = settings["mode"]
    if mode == "left":
        from . import sdpx_left
        return sdpx_left.run(folder, program, settings)
    if mode == "trace":
        from . import sdpx_trace
        return sdpx_trace.run(folder, program, settings)
    point = settings["point"]
    args = o2.command(program, settings["threads"], settings["cutoff"], settings["vector"], mode, settings["strict"])
    if mode in REPLAYS:
        replay = folder / "points.json"
        write(replay, dict(history=[dict(ds=p, de=s) for p, s in REPLAYS[mode]], **{"lambda": settings["cutoff"]}))
        args.extend(["--replay", str(replay)])
    else:
        args.extend(["--mode", mode])
    if mode != "taylor":
        args.append("--certify")
    if point:
        args.extend(["--start-ds", point[0], "--start-de", point[1]])
    if mode == "point":
        args.extend(["--solve", "--export", str(folder / "input.sdpxb"), "--point", str(folder / "solution.json")])
    if mode == "slice":
        args.extend(["--slice-outside", settings["outside"]])
    if mode == "check":
        args.append("--check-optimum")
    result = folder / "result.json"
    args.extend(["--result", str(result)])
    write(folder / "argv.json", args)
    o2.launch(args, folder / "sdpx")
    return validate(folder, json.loads(result.read_bytes()), **settings)


def panels(folder, program, settings):
    from . import sdpx_sampled, skydive_step
    points = skydive_step.points(o2.AXES, dict(zip(o2.AXES, settings["point"])), "1e-30")
    raw, logs = folder / "export", folder / "generator"
    sdpx_sampled.generate(program, points, raw, logs, settings["threads"])
    paths = {name: raw / name / "sampled.nsv" for name in points}
    _, layout = sdpx_sampled.build(paths, folder / "point", logs)
    return dict(status="Generated", layout=layout, points=points)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digests(folder):
    paths = (p for p in folder.rglob("*") if p.is_file() and p != folder / "run.json")
    return {p.relative_to(folder).as_posix(): o2.file_sha256(p) for p in sorted(paths)}


def options(args):
    mode = args.mode
    require(args.threads > 0, "expected positive --threads")
    require(not args.strict or mode == "point", "--strict is for cold point solves")
    require(mode == "slice" or args.outside is None, "--outside is for slice")
    require(mode != "panels" or (not args.vector_only and args.cutoff == 11), "panels needs mixed Lambda 11")
    from . import sdpx_trace
    if mode == "trace":
        return sdpx_trace.options(args)
    require(all(getattr(args, key, None) is None for key in sdpx_trace.TRACE_OPTIONS),
            "boundary tracing options require trace")
    point, outside = None, None
    if mode == "left":
        require(not args.vector_only, "left requires the mixed model with a free Delta_s")
        require((args.phi is None) == (args.singlet is None), "left needs both initial coordinates or neither")
    if mode in ("point", "slice", "check", "panels", "left"):
        point = [args.phi if args.phi is not None else o2.REFERENCE[0],
                 args.singlet if args.singlet is not None else o2.REFERENCE[1]]
        o2.validate_point(point, args.vector_only)
    else:
        require(args.phi is None and args.singlet is None, f"{mode} has fixed starting coordinates")
    if mode == "slice":
        outside = args.outside if args.outside is not None else "1.72"
        o2.validate_point([point[0], outside], args.vector_only)
        require(float(outside) != float(point[1]), "slice endpoints coincide in binary64")
    return dict(mode=mode, cutoff=args.cutoff, threads=args.threads, vector=args.vector_only,
                point=point, outside=outside, strict=args.strict)


def run(args, *, quiet=False):
    """Output belongs to one invocation, including a failed or interrupted one."""
    folder = Path(args.output).absolute()
    try:
        settings = options(args)
        if args.site:
            from .execute import load_site
            require(args.sha256 is None, "--site reads sha256 from the site")
            gen = o2.generator(load_site(args.site))
            program, digest = gen["program"], gen["sha256"]
        else:
            require(args.sha256, "--program requires --sha256")
            program, digest = o2.executable(args.program, args.sha256), args.sha256
        folder.mkdir(parents=True)
    except (OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    record = dict(schema="bootlab.sdpx-o2/1", program=program, sha256=digest, settings=settings,
                  verified=False)
    write(folder / "run.json", record)
    start = time.monotonic()
    try:
        action = panels if args.mode == "panels" else solve
        data = action(folder, program, settings)
        record.update(verified=True, summary=data, files=digests(folder))
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        record["error"] = str(exc)
        raise SystemExit(f"Navigator failed in {folder}: {exc}") from exc
    finally:
        record["wall_seconds"] = time.monotonic() - start
        write(folder / "run.json", record)
    if not quiet:
        print(json.dumps({"run": str(folder / "run.json"), **data}, indent=2))


def add_parser(sub):
    p = sub.add_parser("navigator", help="experimental O(2) Sigma navigator using SDPX.rs on this host")
    p.add_argument("mode", choices=MODES, help="left minimizes Delta_phi from an interior point with Delta_s free")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--program", help="absolute path to the O(2) executable")
    source.add_argument("--site", help="read program and sha256 from the site's [generators.sdpx-o2]")
    p.add_argument("--sha256", help="expected digest from the build, required with --program")
    p.add_argument("--output", type=Path, required=True, help="new directory for this experiment")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--lambda", type=int, dest="cutoff", choices=sorted(o2.CUTOFFS), default=11)
    p.add_argument("--vector-only", action="store_true", help="use only the phi four-point function")
    p.add_argument("--phi", help="Delta_phi as a decimal (default 0.519088)")
    p.add_argument("--singlet", help="Delta_s as a decimal (default 1.51136)")
    p.add_argument("--outside", help="outside Delta_s for a slice, above or below --singlet (default 1.72)")
    p.add_argument("--strict", action="store_true", help="point only, set gap 1e-20 and feasibility 1e-28")
    from . import sdpx_trace
    sdpx_trace.add_options(p)
    p.set_defaults(fn=run)
