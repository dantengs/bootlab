"""Minimize Delta_phi at free Delta_s on the mixed O(2) Sigma navigator.

Constrained BFGS after Reehorst et al., arXiv:2104.09518, Sec. 6.1, Alg. 2.
Use the reported decimal gradients, never an interpolated trace or a saved extremum.
"""
import json
import subprocess
import time
from contextlib import contextmanager
from decimal import Context, Decimal as D, localcontext

from . import sdpx_navigator as nav, sdpx_o2 as o2
from .sdpx_o2 import number, require
from .sdpx_trace import SCALES

ROOT_TOL = D("1e-16")
PHI_TOL = D("1e-13")


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def subtract(a, b):
    return a[0]-b[0], a[1]-b[1]


def initial_inverse(scales, value, grad):
    # Use the local level-set tangent as the long axis, the gradient as
    # the short axis. At a stationary seed keep the original chart axes.
    x, y = grad
    size = (x*x + y*y).sqrt()
    major, minor = scales
    # Start cautiously across the local level set. This affects the
    # initial inverse Hessian only. Secants determine subsequent curvature.
    if size:
        minor /= 4
    a, b = major*major, minor*minor
    tx, ty = (y, -x) if size else (D(1), D(10))
    gain = (a-b)/(tx*tx + ty*ty)
    h, u, v = b + gain*tx*tx, gain*tx*ty, b + gain*ty*ty
    scale = max(2*abs(value), minor*size)
    return h/scale, u/scale, v/scale


def update(inverse, step, change):
    """Inverse BFGS, the three entries H_11, H_12, H_22."""
    h, u, v = inverse
    x, y = step
    a, b = change
    q = dot(step, change)
    if q <= 0:
        return None
    i, j = h*a + u*b, u*a + v*b
    k = (1 + (a*i + b*j)/q)/q
    return h + k*x*x - 2*x*i/q, u + k*x*y - (x*j + y*i)/q, v + k*y*y - 2*y*j/q


def direction(inverse, value, grad):
    # Eliminate the unconstrained singlet from the quadratic model. The
    # smaller phi root maximizes (-1,0).p. Rationalize it near stationarity.
    h, u, v = inverse
    require(h > 0 and h*v > u*u, "lost positive curvature")
    r = u/h
    d = v - r*u
    b = grad[0] + r*grad[1]
    c = value - d*grad[1]**2/2
    disc = b*b - 2*c/h
    if disc < 0:
        x = -h*b  # No model zero. Go to its minimum.
    elif b < 0:
        x = -2*c/(b - disc.sqrt())
    else:
        x = -h*(b + disc.sqrt())
    return x, r*x - d*grad[1]


def shrink(f, slope, trial, trial_slope):
    """Safeguarded cubic Hermite backtrack on a rejected segment of unit length."""
    a = 2*(f-trial) + slope + trial_slope
    b = 3*(trial-f) - 2*slope - trial_slope

    def cubic(t):
        return f + t*(slope + t*(b + t*a))

    lo, hi = D("0.1"), D("0.8")
    if f < 0:
        # The endpoints straddle zero. Only propose a step, never infer a sign from the cubic.
        left, right = D(0), D(1)
        while right-left > D("1e-12"):
            mid = (left+right)/2
            if cubic(mid) > 0:
                right = mid
            else:
                left = mid
        return max(lo, min(hi, right))
    disc = b*b - 3*a*slope
    candidates = [lo, hi]
    if a and disc >= 0:
        candidates.append((-b + disc.sqrt())/(3*a))
    elif not a and b > 0:
        candidates.append(-slope/(2*b))
    return min((t for t in candidates if lo <= t <= hi), key=cubic)


def search(seed, cutoff, evaluate):
    """Deterministic path, including rejected line-search trials, for online solve or offline replay."""
    with localcontext(Context(prec=80)):
        point = tuple(map(number, seed))
        scales = tuple(D(str(s)) for s in SCALES[cutoff])
        f, g = evaluate(point, True)
        require(f < 0, "left needs a negative navigator at the initial point")
        inverse = initial_inverse(scales, f, g)
        base, gradient = point, g
        path, i = [0], 0
        while not (g[0] < 0 and abs(f) <= ROOT_TOL and abs(f/g[0]) <= PHI_TOL
                   and abs(g[1]) <= min(D("1e-10"), D("1e-8")*abs(g[0]))):
            p, q = direction(inverse, f, g)
            # Limit extrapolation to two chart units. Backtrack without clipping either coordinate.
            norm = (((p+10*q)/scales[0])**2 + ((q-10*p)/scales[1])**2).sqrt()/D(101).sqrt()
            alpha = 2/max(D(2), norm)
            while True:
                x = point[0] + alpha*p, point[1] + alpha*q
                require(x != point, "no representable progress towards the left boundary")
                if not 0.5 < float(x[0]) < float(x[1]) < 3:
                    alpha /= 2
                    continue
                next_f, next_g = evaluate(x, False)
                i += 1
                if next_f <= 2*abs(f):
                    break
                step = subtract(x, point)
                alpha *= shrink(f, dot(g, step), next_f, dot(next_g, step))
            new = update(inverse, subtract(x, base), subtract(next_g, gradient))
            if new is not None:
                inverse, base, gradient = new, x, next_g
            point, f, g = x, next_f, next_g
            path.append(i)
        require(point[0] < number(seed[0]), "left did not improve on the initial point")
        return path


def checked(row, index, point, first):
    with localcontext(Context(prec=185)):
        require(row["phase"] == "QUERY" and row["tag"] == str(index) and row["precision"] == 512 and
                row["cached"] is False and row["cruise"] is False and
                all(abs(number(a)-b) < D("1e-150") for a, b in zip(row["point"], point, strict=True)),
                "wrong constrained search trial")
        gap, feas = o2.tolerances("left")
        nav.check_solve(row, gap, feas, False, trace=not first)
        if first:
            require(row["warm_start"] is False and row["reused"] is False and nav.sign(row) == "inside",
                    "left needs a cold, verified interior point")
        return number(row["dual_objective"]), tuple(map(number, row["gradient"]))


@contextmanager
def oracle(folder, program, threads, cutoff):
    """Stream exact coordinates and optional sign requests to one native process."""
    args = o2.command(program, threads, cutoff, mode="left")
    args += ["--mode", "oracle", "--result", str(folder / "result.json")]
    nav.write(folder / "argv.json", args)
    with (folder / "sdpx.err").open("wb") as err, (folder / "sdpx.out").open("wb") as out, \
            subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                             env=o2.generator_env()) as proc:
        replies = []

        def query(point, witness):
            request = [list(map(str, point)), witness]
            proc.stdin.write(json.dumps(request).encode() + b"\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            require(line, f"oracle stopped, see {err.name}")
            out.write(line)
            out.flush()
            row = json.loads(line)
            replies.append(row)
            return len(replies)-1, row

        try:
            yield query
            tail, _ = proc.communicate(b"null\n")
            require(proc.returncode == 0 and json.loads(tail) == read(folder / "result.json"),
                    "incomplete oracle report")
            report = json.loads(tail)
            o2.check_model(report, cutoff, False)
            require(report["history"] == replies and report["accepted"] is True and report["mode"] == "oracle"
                    and report["status"] == "Evaluated" and report["threads"] == threads
                    and report["iterations"] == sum(r["iterations"] for r in replies), "wrong oracle history")
        finally:
            if proc.poll() is None:
                proc.kill()


def optimize(folder, program, settings):
    with oracle(folder, program, settings["threads"], settings["cutoff"]) as query:
        def evaluate(point, first):
            index, row = query(point, first)
            return checked(row, index, point, first)
        return search(settings["point"], settings["cutoff"], evaluate)


def read(path):
    return json.loads(path.read_bytes())


def endpoints(point):
    """Cold normal and tangent probes, independent of the inverse Hessian."""
    x, y = map(number, point)
    with localcontext(Context(prec=80)):
        dx, dy = D("1e-8"), D("1e-5")
        return (("outside", [str(x-dx), point[1]]), ("inside", [str(x+dx), point[1]]),
                ("below", [point[0], str(y-dy)]), ("above", [point[0], str(y+dy)]))


def validate_search(folder, report, settings):
    cutoff = settings["cutoff"]
    o2.check_model(report, cutoff, False)
    rows = report["history"]
    require(settings["mode"] == "left" and settings["vector"] is False and report["accepted"] is True
            and report["mode"] == "oracle" and report["status"] == "Evaluated"
            and report["threads"] == settings["threads"] and report["iterations"] == sum(r["iterations"] for r in rows),
            "wrong oracle report")
    with (folder / "sdpx.out").open("rb") as stream:
        require(all(json.loads(line) == row for line, row in zip(stream, rows, strict=True)),
                "oracle replies disagree with recorded history")
    index = 0

    def replay(point, first):
        nonlocal index
        require(index < len(rows), "truncated constrained search")
        pair = checked(rows[index], index, point, first)
        index += 1
        return pair

    path = search(settings["point"], cutoff, replay)
    require(index == len(rows), "unexpected trailing evaluation")
    last = rows[-1]
    with localcontext(Context(prec=185)):
        error = max(abs(number(last[k])) for k in ("objective", "dual_objective"))
        require(error <= ROOT_TOL and error <= PHI_TOL * abs(number(last["gradient"][0])),
                "primal and dual values must both resolve the boundary")
    return path


def validate(folder, report, settings):
    path = validate_search(folder, report, settings)
    last = report["history"][-1]
    checks = {}
    for name, point in endpoints(last["point"]):
        data = nav.validate(folder / name, read(folder / name / "result.json"), mode="point", cutoff=settings["cutoff"],
                            threads=settings["threads"], vector=False, point=point, outside=None, strict=True)
        expected = "inside" if name == "inside" else "outside"
        require(data["side"] == expected, "wrong sign at an independent left-boundary probe")
        checks[name] = data
    # At a regular minimum phi''(s) = -N_ss / N_phi > 0. Probe the
    # singlet on both sides to reject stationary maxima and flat directions.
    require(number(checks["below"]["gradient"][1]) < 0 < number(checks["above"]["gradient"][1]),
            "could not establish positive singlet curvature")
    return dict(status="LeftBoundaryEstimate", point=last["point"], navigator=last["dual_objective"],
                gradient=last["gradient"], path=path, steps=len(path)-1, evaluations=len(report["history"]),
                iterations=report["iterations"], solve_seconds=report["solve_s"], probes=checks)


def run(folder, program, settings):
    start = time.monotonic()
    path = optimize(folder, program, settings)
    elapsed = time.monotonic()-start
    report = read(folder / "result.json")
    for name, point in endpoints(report["history"][-1]["point"]):
        (folder / name).mkdir()
        nav.solve(folder / name, program, dict(settings, mode="point", point=point, strict=True))
    checked_result = validate(folder, report, settings)
    require(path == checked_result["path"], "constrained search replay disagrees")
    return dict(checked_result, search_seconds=elapsed)
