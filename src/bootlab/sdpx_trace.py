"""Trace N=0 in SDPX's scaled O(2) plane. Check every recorded root and its two sign witnesses."""
import json
import math
from decimal import Decimal as D, localcontext

from . import sdpx_navigator as nav, sdpx_o2 as o2
from .sdpx_o2 import number, require

TRACE_OPTIONS = ("prediction", "cheb_nodes", "direction", "max_phi", "arc_steps", "wide")
LOCAL_ARC = 0.36
EDGE = 0.0005


def add_options(parser):
    group = parser.add_argument_group("trace only")
    group.add_argument("--prediction", choices=("full", "relaxed", "mixed"),
                       help="512-bit direct, looser 512-bit or 256-bit prediction. Correct and verify at 512 bits")
    group.add_argument("--cheb-nodes", type=int, help="Chebyshev nodes for prediction only (0 or 2..512)")
    group.add_argument("--direction", type=int, choices=(-1, 1), help="orientation in the scaled plane")
    group.add_argument("--wide", action="store_true", default=None,
                       help="follow smooth arcs beyond the local window until closure or the scan domain edge")
    group.add_argument("--max-phi", help="upper Delta_phi window, default 0.535 or 3 with --wide")
    group.add_argument("--arc-steps", type=int, help="request a segment with this many tangent advances")


def options(args):
    require(args.cutoff in o2.CUTOFFS and type(args.threads) is int and type(args.vector_only) is bool,
            "invalid trace model or thread count")
    require(args.prediction in (None, "full", "relaxed", "mixed") and args.direction in (None, -1, 1),
            "invalid prediction or direction")
    require((args.phi is None) == (args.singlet is None), "trace needs both seed coordinates or neither")
    seed = None if args.phi is None else [args.phi, args.singlet]
    if seed:
        o2.validate_point(seed, args.vector_only)
    nodes = args.cheb_nodes if args.cheb_nodes is not None else 0
    require(type(nodes) is int and (nodes == 0 or 2 <= nodes <= 512), "expected 0 or 2..512 Chebyshev nodes")
    require(args.arc_steps is None or (type(args.arc_steps) is int and args.arc_steps > 0),
            "expected positive --arc-steps")
    wide = getattr(args, "wide", None) is True
    default = "3" if wide else "0.535"
    limit = float(number(args.max_phi if args.max_phi is not None else default))
    require((0.5 < limit < 3 or (wide and limit == 3)) and (seed is None or float(seed[0]) <= limit),
            "invalid upper Delta_phi window")
    return dict(mode="trace", threads=args.threads, cutoff=args.cutoff, vector=args.vector_only, seed=seed,
                prediction=args.prediction or "full", cheb_nodes=nodes, direction=args.direction or 1,
                max_phi=limit, arc_steps=args.arc_steps, **({"wide": True} if wide else {}))


def command(program, cfg):
    args = o2.command(program, cfg["threads"], cfg["cutoff"], cfg["vector"])
    args[args.index("--cheb-nodes") + 1] = str(cfg["cheb_nodes"])
    if cfg["prediction"] != "full":
        args.remove("--no-cascade")
        args.extend(["--cruise-precision", "256" if cfg["prediction"] == "mixed" else "512"])
    args.extend(["--mode", "trace", "--certify", "--dir", str(cfg["direction"]), "--max-ds", str(cfg["max_phi"])])
    if cfg["arc_steps"] is not None:
        args += ["--max-steps", str(cfg["arc_steps"])]
    if cfg.get("wide"):
        args.append("--wide")
        if cfg["arc_steps"] is None:
            args += ["--max-steps", str(2**32 - 1)]
    if cfg["seed"]:
        args += ["--trace-only", "--start-ds", cfg["seed"][0], "--start-de", cfg["seed"][1]]
    return args


SCALES = {11: (0.020, 0.0010), 19: (0.0014, 0.000045), 27: (0.0042, 0.00014)}


def chart(cutoff):
    """The two scaled axes used by the Rust trace (trace.rs::chart)."""
    major, minor = SCALES[cutoff]
    a, b = (x / math.hypot(0.001, 0.010) for x in (major, minor))
    return ((a * 0.001, -b * 0.010), (a * 0.010, b * 0.001))


def mv(matrix, v):
    return [x * v[0] + y * v[1] for x, y in matrix]


def normal(matrix, gradient):
    g = mv(zip(*matrix), gradient)
    norm = math.hypot(*g)
    require(math.isfinite(norm) and norm > 0, "degenerate boundary normal")
    return [a / norm for a in g], norm


def clearance(point):
    phi, singlet = point[:2]
    return min(phi - 0.5, singlet - phi, 3 - singlet)


def approaching_edge(previous, point):
    return clearance(point) <= EDGE and clearance(point) < clearance(previous)


def check_step(cfg, roots, i, scaled, z, last, current):
    u, v = scaled[-1]
    dx, dy = z[0] - u, z[1] - v
    advance = cfg["direction"] * (-last[1] * dx + last[0] * dy)
    length = math.hypot(dx, dy)
    require(advance > 0, "wrong direction")
    if length < 2 * LOCAL_ARC:
        return
    before, after = roots[i - 1], roots[i]
    growth = min(250 * (before[0] - 0.535), 0.4 * (math.dist(scaled[0], scaled[-1]) - 1))
    cap = min(10., LOCAL_ARC + max(0., growth))
    require(cfg.get("wide") and length <= 1.2 * cap and advance > 0.8 * length and
            sum(a * b for a, b in zip(last, current)) > 0.95 and
            abs(after[0] - before[0]) <= 0.015 and abs(after[1] - before[1]) <= 0.05,
            "excessive or sharply turning step")


def check_loop(points, normals, direction):
    """Close only a simple polygon with one oriented winding about the search center."""
    first, last = points[0], points[-1]
    def turn(a, b):
        return math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])

    angle = math.fsum(turn(a, b) for a, b in zip(points, points[1:]))
    join = turn(last, first)
    require(len(points) >= 6 and direction * angle > 1.75 * math.pi
            and abs(direction * (angle + join) - math.tau) < 1e-8
            and math.dist(first, last) <= 1.15 * LOCAL_ARC
            and sum(a * b for a, b in zip(normals[0], normals[-1])) > 0.65, "closure criteria not met")
    if first == last:
        points = points[:-1]
    else:
        dx, dy = first[0] - last[0], first[1] - last[1]
        require(all(direction * (nx * dy - ny * dx) > 0 for nx, ny in (normals[0], normals[-1])),
                "closing chord reverses direction")
    require(len(set(map(tuple, points))) == len(points), "repeated point in loop")

    def side(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    edges = list(zip(points, points[1:] + points[:1]))
    for i, (a, b) in enumerate(edges):
        require(side(a, b, (0., 0.)) != 0 or a[0] * b[0] + a[1] * b[1] > 0, "loop touches center")
        for j in range(i + 2, len(edges) - (i == 0)):
            c, d = edges[j]
            if any(max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k]) for k in (0, 1)):
                continue
            require(side(a, b, c) * side(a, b, d) > 0 or side(c, d, a) * side(c, d, b) > 0,
                    "self-intersecting boundary")


def check_evaluations(rows, cfg):
    """A failed prediction must be followed by a direct solve at the same binary64 coordinates."""
    fallback = 0
    for i, row in enumerate(rows):
        phase, tag = row["phase"], row["tag"]
        require(phase in ("BFGS", "RAY", "TRACE", "CERT", "CERT_REPLAY"), "unexpected trace phase")
        predict = (phase == "BFGS" and tag != "reference") or (phase == "TRACE" and tag.endswith("_0"))
        fast, cached = row["cruise"], row["cached"]
        require((fast is False or (fast is True and predict and cfg["prediction"] != "full")) and
                (cached is False or (cached is True and predict and cfg["cheb_nodes"] > 0)), "unexpected prediction")
        if cfg["prediction"] != "full" and predict and not fast:
            require(i > 0 and not rows[i - 1]["accepted"] and rows[i - 1]["cruise"], "missing prediction")
        bits = 256 if fast and cfg["prediction"] == "mixed" else 512
        require(row["precision"] == bits, "wrong evaluation precision")
        xy = [row["ds"], row["de"]]
        require(all(math.isfinite(x) for x in xy) and len(row["point"]) == 2 and
                all(abs(number(x) - D.from_float(y)) < (D("1e-74") if bits == 256 else D("1e-151"))
                    for x, y in zip(row["point"], xy)), "wrong trace evaluation coordinates")
        if row["accepted"] is not True:
            require(row["accepted"] is False and row["attempts"] and row["attempts"][-1]["accepted"] is False
                    and row["iterations"] == sum(a["iterations"] for a in row["attempts"]),
                    "rejected boundary evaluation")
            if phase.startswith("CERT"):
                # Only check_arc can substitute a successful solve at this exact point.
                require(not row.get("proof") and "nav" not in row, "evidence from a rejected solve")
                continue
            require((fast or cached) and i + 1 < len(rows), "rejected boundary evaluation")
            retry = rows[i + 1]
            require([retry[k] for k in ("phase", "tag", "ds", "de")] == [phase, tag, *xy]
                    and retry["accepted"] is True and not retry["cruise"] and not retry["cached"],
                    "missing direct fallback")
            fallback += 1
            continue
        gap, feas = o2.tolerances("trace")
        if fast:
            gap, feas = ("1e-8", "1e-12") if cfg["cutoff"] == 11 else ("1e-12", "1e-18")
        nav.check_solve(row, gap, feas, cfg["vector"], trace=not phase.startswith("CERT"))
        if phase.startswith("CERT"):
            proof = row.get("proof")
            require(isinstance(proof, dict) and type(proof.get("certified")) is bool, "missing sign attempt")
            if proof["certified"]:
                require(nav.sign(row) == tag.split("_")[-1], "contradictory certified sign")
        require(row["grad"] == [float(g) for g in row["gradient"]] and all(math.isfinite(g) for g in row["grad"]),
                "incorrect tangent gradient")
    return fallback


def check_arc(report, cfg, tol):
    rows = report["history"]
    roots, proofs = report["boundary_pts"], report["certificates"]
    require(len(roots) == len(proofs) >= 2, "missing paired boundary points")
    matrix = chart(cfg["cutoff"])
    (a, b), (c, d) = matrix
    det = a * d - b * c
    inverse = ((d / det, -b / det), (-c / det, a / det))
    certs = {(r["phase"], r["tag"]): i for i, r in enumerate(rows) if r["phase"].startswith("CERT")}
    expected = {f"{i}_{side}" for i in range(len(roots)) for side in ("inside", "outside")}
    require(len(certs) == sum(r["phase"].startswith("CERT") for r in rows)
            and {k for phase, k in certs if phase == "CERT"} == expected
            and all(k in expected for _, k in certs), "wrong or duplicate sign test")
    def good(row):
        return row["accepted"] is True and row["proof"]["certified"] is True

    # Retry unresolved pairs after tracing, at exactly the old coordinates.
    # A failed replay cannot displace a previously successful witness.
    replay = [r for r in rows if r["phase"] == "CERT_REPLAY"]
    if replay:
        require(rows[-len(replay):] == replay, "unexpected witness replay")
        which = sorted({int(r["tag"].split("_")[0]) for r in replay})
        require([r["tag"] for r in replay] == [f"{i}_{s}" for i in which for s in ("inside", "outside")],
                "unpaired witness replay")
        for i in which:
            first = [rows[certs["CERT", f"{i}_{s}"]] for s in ("inside", "outside")]
            require(not all(map(good, first)), "unnecessary witness replay")
            reset = rows[certs["CERT_REPLAY", f"{i}_inside"]]
            require(reset["reused"] is False and reset["warm_start"] is False, "expected fresh replay scaling")
        for row in replay:
            first = rows[certs["CERT", row["tag"]]]
            require(first["point"] == row["point"], "replay moved the witness")
            index, side = row["tag"].split("_")
            require(proofs[int(index)][side]["replayed"] is good(row), "wrong replay selection")
    require(rows[-1]["phase"] in ("CERT", "CERT_REPLAY"), "unfinished correction")
    if cfg["seed"]:
        require(rows[0]["phase"] == "TRACE" and [rows[0]["ds"], rows[0]["de"]] == list(map(float, cfg["seed"])),
                "wrong boundary seed")
        center = list(map(float, o2.REFERENCE))
    else:
        require(rows[0]["phase"] == "BFGS" and [rows[0]["ds"], rows[0]["de"]] == report["sigma_anchor"],
                "trace did not start at the anchor")
        trials = [r for r in rows if r["phase"] == "BFGS" and r["accepted"]]
        require(trials and report["bfgs_path"], "missing BFGS path")
        path = []
        for r in trials:
            if r["tag"] != "reference" and (not path or r["nav"] < path[-1][2]):
                path.append([r["ds"], r["de"], r["nav"]])
        require(path == report["bfgs_path"], "inconsistent BFGS history")
        # A solved but rejected line-search trial need not be the center.
        phi, singlet, value = report["bfgs_path"][-1]
        if trials[-1]["tag"] == "reference":
            require(value >= 0, "unexpected reference fallback")
            phi, singlet, value = (trials[-1][key] for key in ("ds", "de", "nav"))
            require([phi, singlet] == list(map(float, o2.REFERENCE)), "invalid reference fallback")
        center = [phi, singlet]
        require(value < 0, "BFGS did not find an interior seed")
        first_ray = next((r for r in rows if r["phase"] == "RAY"), None)
        offset = {11: 0.0008, 19: 0.00005, 27: 0.00025}[cfg["cutoff"]]
        require(first_ray and first_ray["tag"] == "0_0" and
                [first_ray["ds"], first_ray["de"]] == [phi + offset, singlet], "wrong initial boundary ray")
    arc, normals, scaled = [], [], []
    previous = -1
    for i, (point, pair) in enumerate(zip(roots, proofs)):
        j = certs["CERT", f"{i}_inside"]
        require(previous < j - 1 and certs["CERT", f"{i}_outside"] == j + 1, "out-of-order sign pair")
        previous = j + 1
        root = rows[j - 1]
        phase = "TRACE" if i or cfg["seed"] else "RAY"
        require(root["phase"] == phase and root["tag"].startswith(f"{i}_") and root["accepted"]
                and not root["cruise"] and not root["cached"] and root["precision"] == 512
                and point == [root["ds"], root["de"], root["nav"]], "root is not a direct correction")
        n, norm = normal(matrix, root["grad"])
        err = abs(root["nav"]) / norm
        require(abs(root["nav"]) <= tol and err <= 0.005, "trace correction out of tolerance")
        shift = mv(matrix, [x * max(4 * err, 0.0001) for x in n])
        require(pair["index"] == i and pair["certified"] is True and not pair.get("conflict"),
                "missing boundary sign certificate")
        entry = dict(index=i, evaluation=j - 1, point=root["point"], navigator=root["dual_objective"],
                     gradient=root["gradient"])
        for side, sign in (("inside", -1), ("outside", 1)):
            witness = pair[side]
            require(type(witness["replayed"]) is bool, "invalid witness origin")
            key = "CERT_REPLAY" if witness["replayed"] else "CERT", f"{i}_{side}"
            require(key in certs, "missing sign replay")
            row = rows[certs[key]]
            require(good(row) and witness["accepted"] is True and row["precision"] == 512 and not row["cached"]
                    and not row["cruise"] and nav.sign(row) == side and row["proof"] == witness["proof"]
                    and witness["nav"] == row["nav"] and witness["point"] == [row["ds"], row["de"]]
                    and witness["point"] == list(map(float, row["point"])), "mismatched boundary witness")
            require(all(abs(y - (x + sign * h)) <= 4 * math.ulp(y)
                        for x, h, y in zip(point[:2], shift, witness["point"])), "wrong normal offset")
            entry[side] = dict(evaluation=certs[key], **nav.summary(row))
        z = mv(inverse, [point[k] - center[k] for k in range(2)])
        if i:
            check_step(cfg, roots, i, scaled, z, normals[-1], n)
        normals.append(n)
        scaled.append(z)
        arc.append(entry)
    if report["closed"]:
        check_loop(scaled, normals, cfg["direction"])
    require(all(p[0] <= cfg["max_phi"] for p in roots[1:-1]), "trace crossed the window before the last step")
    return arc


def validate(report, cfg):
    o2.check_model(report, cfg["cutoff"], cfg["vector"])
    rows = report["history"]
    status = report["status"]
    closed = status == "Closed"
    count = len(report["boundary_pts"])
    limit = cfg["arc_steps"]
    tol = 1e-8 if cfg["cutoff"] == 11 else 1e-10
    require(report["mode"] == cfg["mode"] == "trace" and report["threads"] == cfg["threads"]
            and report["nav_tol"] == tol and report["closed"] is closed and report["accepted"] is closed
            and report["cruise_precision"] == (256 if cfg["prediction"] == "mixed" else 512)
            and report["iterations"] == sum(r["iterations"] for r in rows)
            and report["cached"] == sum(r["cached"] for r in rows)
            and report["reused"] == sum(r["reused"] for r in rows), "wrong trace settings, status or totals")
    wide = cfg.get("wide", False)
    require(report.get("wide", False) is wide, "wrong trace window mode")
    require(2 <= count <= 1 + (limit or (2**32 - 1 if wide else 96)), "wrong boundary sample count")
    roots = report["boundary_pts"]
    if wide:
        require(not any(approaching_edge(u, v) for u, v in zip(roots, roots[1:-1])), "passed domain edge")
    if roots[-1][0] > cfg["max_phi"]:
        require(status == "WindowExit", "wrong window exit status")
    elif wide and approaching_edge(*roots[-2:]):
        require(status == "DomainEdge", "wrong domain edge status")
    else:
        require(closed or (status == "StepLimit" and limit == count - 1), "unexpected or incomplete boundary trace")
    with localcontext() as ctx:
        ctx.prec = 185
        fallback = check_evaluations(rows, cfg)
        arc = check_arc(report, cfg, tol)
    summary = dict(status=status, closed=closed, points=count, sign_witnesses=2 * count,
                   evaluations=len(rows), iterations=report["iterations"], warm=sum(r["warm_start"] for r in rows),
                   cached=report["cached"], predictions=sum(r["cruise"] for r in rows), fallbacks=fallback,
                   retries=sum(len(r["attempts"]) - 1 for r in rows), solve_seconds=report["solve_s"])
    return summary, arc


def run(folder, program, cfg):
    path = folder / "result.json"
    args = command(program, cfg) + ["--result", str(path)]
    nav.write(folder / "argv.json", args)
    # Upstream returns 2 for an open arc. Accept only an independently
    # checked window or domain edge, or the exact segment explicitly requested.
    code = o2.launch(args, folder / "sdpx", exit_codes=(0, 2))
    report = json.loads(path.read_bytes())
    summary, arc = validate(report, cfg)
    require(code == (0 if summary["closed"] else 2), "inconsistent native trace exit status")
    nav.write(folder / "arc.json", dict(axes=o2.AXES, status=summary["status"], closed=summary["closed"], points=arc))
    return dict(summary, native_exit=code)
