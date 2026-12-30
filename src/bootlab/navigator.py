"""Model-independent, decimal Navigator search and cold numerical checks.

N < 0 is the allowed side. Coordinates and directions in the API are physical.
All vector operations inside the optimizer use the selected, scaled chart.
"""
from dataclasses import dataclass, field
from decimal import Context, Decimal as D, InvalidOperation, localcontext
from typing import Protocol


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(v):
    require(type(v) in (D, int, str), f"need an exact decimal string or integer, got {v!r}")
    try:
        x = D(v)
    except InvalidOperation:
        raise ValueError(f"invalid decimal {v!r}") from None
    require(x.is_finite(), "nonfinite number")
    return x


@dataclass(frozen=True)
class Axis:
    start: D
    lower: D
    upper: D
    scale: D
    step: D

    def __post_init__(self):
        for k, v in vars(self).items():
            object.__setattr__(self, k, number(v))
        require(self.lower < self.start < self.upper and self.scale > 0 and self.step > 0, "bad axis or start")


@dataclass(frozen=True)
class Sample:
    """One solve in original units. noise is an estimated value uncertainty, not a rigorous bound."""
    point: dict
    value: D
    noise: D
    status: str
    evidence: dict
    gradient: dict | None = None


class Model(Protocol):
    axes: dict[str, Axis]
    has_gradient: bool

    def contains(self, point: dict) -> bool:
        """Any additional domain conditions, beyond the open box."""
        ...

    def evaluate(self, points: list[dict], *, gradient: tuple[str, ...], cold: bool,
                 witness: bool) -> list[Sample]:
        """Solve in order. With cold=True do not reuse iterates or cached answers.

        gradient lists the requested partials for a single point. An empty
        tuple requests values only. witness requests the model's sign check.
        Raise on an unsuccessful model-specific audit.
        """
        ...


@dataclass(frozen=True)
class Tolerances:
    value: D = D("1e-12")
    position: D = D("1e-8")
    angle: D = D("1e-5")
    gradient_abs: D = D("1e-10")
    gradient_rel: D = D("1e-4")
    repeat: D = D("1e-15")
    probe: D = D("0.002")
    digits: int = 80
    max_evaluations: int = 120

    def __post_init__(self):
        for k, v in vars(self).items():
            if k in ("digits", "max_evaluations"):
                require(type(v) is int and v > 0, f"bad {k}")
            else:
                object.__setattr__(self, k, number(v))
                require(getattr(self, k) > 0, f"bad {k}")
        require(self.digits >= 32 and self.angle < 1 and self.gradient_rel < 1
                and self.position < self.probe and self.repeat <= self.value, "inconsistent tolerances")


@dataclass(frozen=True)
class Task:
    mode: str
    direction: dict = field(default_factory=dict)
    maximize: bool = False
    plane: tuple = ()
    segments: int = 0
    step: D = D("0.1")
    reverse: bool = False
    close: bool = False


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def norm(x):
    return dot(x, x).sqrt()


def mul(k, a):
    return tuple(k*v for v in a)


def add(a, b, k=1):
    return tuple(x + k*y for x, y in zip(a, b, strict=True))


def unit(a):
    n = norm(a)
    require(n > 0, "zero direction or singular level set")
    return mul(1/n, a)


def eye(n, i):
    return tuple(D(j == i) for j in range(n))


def matvec(h, v):
    return tuple(dot(row, v) for row in h)


def update(h, s, y):
    """Positive-curvature inverse BFGS update in arbitrary dimension."""
    sy = dot(s, y)
    if sy <= 0:
        return h
    hy = matvec(h, y)
    k = (1 + dot(y, hy)/sy)/sy
    return tuple(tuple(v + k*s[i]*s[j] - (s[i]*hy[j]+s[j]*hy[i])/sy for j, v in enumerate(row))
                 for i, row in enumerate(h))


def stencil(point, axes, names, divisor=1):
    """Positive then negative displacements in each named physical coordinate."""
    for k in names:
        h, v = axes[k].step/divisor, point[k]
        plus, minus = v+h, v-h
        # Crossing a power of ten can drop the final digit of an otherwise
        # exactly representable step. Preserve the carry, then test the step.
        if v and max(plus.adjusted(), minus.adjusted()) == v.adjusted()+1:
            with localcontext() as ctx:
                ctx.prec += 1
                plus, minus = v+h, v-h
        require(plus > v > minus and plus-v == v-minus == h, f"unresolved step in {k}")
        yield point | {k: plus}
        yield point | {k: minus}


@dataclass(frozen=True)
class _Point:
    x: tuple
    f: D
    error: D
    g: tuple

    def side(self):
        return -1 if self.f < -self.error else 1 if self.f > self.error else 0


class _Search:
    def __init__(self, model, task, tol, record):
        self.model, self.task, self.tol, self.record = model, task, tol, record
        self.axes = model.axes
        self.start = {k: a.start for k, a in self.axes.items()}
        self.calls = 0
        require(self.start and all(isinstance(k, str) and k for k in self.start), "missing coordinate names")
        require(task.mode in ("point", "interior", "slice", "extremum", "trace"), "unknown search mode")
        require(all(type(f) is bool for f in (task.maximize, task.reverse, task.close)), "invalid flag")
        trace = task.mode == "trace"
        require(not task.maximize or task.mode == "extremum", "maximize only applies to an extremum")
        require(type(task.segments) is int and number(task.step) > 0, "invalid segment count or step")
        require(task.mode in ("slice", "trace") or number(task.step) == D("0.1"), "unexpected ray step")
        if trace:
            require(len(task.plane) == 2 and len(set(task.plane)) == 2 and set(task.plane) <= self.axes.keys()
                    and task.segments > 0, "trace needs two distinct axes and a positive segment count")
        else:
            require(not (task.plane or task.segments or task.reverse or task.close), "trace options outside trace")
        self.names = tuple(task.plane) if trace else tuple(self.axes)
        self.scales = tuple(self.axes[k].scale for k in self.names)
        self.n = len(self.names)
        self.zero = (D(0),)*self.n
        self.step = number(task.step)
        require(isinstance(task.direction, dict) and set(task.direction) <= set(self.names), "unknown direction axes")
        v = tuple(number(task.direction.get(k, 0)) for k in self.names)
        if task.mode == "extremum":
            # A linear objective pulls back as a covector. A ray is a vector.
            self.a = unit(tuple((-1 if task.maximize else 1)*s*d for s, d in zip(self.scales, v)))
        elif task.mode in ("slice", "trace"):
            self.ray = unit(tuple(d/s for s, d in zip(self.scales, v)))
        else:
            require(not task.direction, "unexpected direction")
        require(all(+v == v for v in self.start.values()), "start requires more decimal digits")
        require(self.valid(self.start), "start outside model domain")

    def physical(self, x):
        return self.start | {k: self.start[k] + s*t for k, s, t in zip(self.names, self.scales, x, strict=True)}

    def valid(self, point):
        return all(a.lower < point[k] < a.upper for k, a in self.axes.items()) and self.model.contains(point)

    def batch(self, points, *, gradient=(), cold=False, witness=False):
        require(all(self.valid(p) for p in points), "point or difference stencil outside model domain")
        rows = list(self.model.evaluate([p.copy() for p in points], gradient=gradient, cold=cold, witness=witness))
        require(len(rows) == len(points), "incomplete evaluation batch")
        for p, r in zip(points, rows):
            require(isinstance(r, Sample) and r.status == "Solved" and r.point == p
                    and isinstance(r.evidence, dict) and r.evidence, "wrong point, status or missing audit")
            require(type(r.value) is D and type(r.noise) is D and r.value.is_finite() and r.noise.is_finite()
                    and 0 <= r.noise < self.tol.value, "nonfinite or unresolved solve")
            if gradient:
                require(isinstance(r.gradient, dict) and r.gradient.keys() == set(gradient)
                        and all(type(g) is D and g.is_finite() for g in r.gradient.values()), "invalid gradient")
        if self.record:
            self.record(rows, cold=cold, witness=witness, gradient=gradient)
        return rows

    def difference(self, rows, divisor):
        out = []
        for i, k in enumerate(self.names):
            a, b = rows[2*i:2*i+2]
            factor = self.scales[i]*divisor/(2*self.axes[k].step)
            v = (a.value-b.value)*factor
            require((a.noise+b.noise)*factor <= self.tol.gradient_abs + self.tol.gradient_rel*abs(v),
                    f"solve uncertainty too large for the step in {k}")
            out.append(v)
        return tuple(out)

    def evaluate(self, x, *, trial=False):
        """Backtrack an out-of-domain trial without spending a solve."""
        p = self.physical(x)
        fits = self.valid(p) and all(self.valid(q) for q in stencil(p, self.axes, self.names))
        if trial and not fits:
            return None
        require(self.calls < self.tol.max_evaluations, "search evaluation budget exhausted")
        require(fits, "no room for the gradient stencil")
        self.calls += 1
        if self.model.has_gradient:
            r, = self.batch([p], gradient=self.names)
            g = tuple(r.gradient[k]*s for k, s in zip(self.names, self.scales))
        else:
            r, *rows = self.batch([p, *stencil(p, self.axes, self.names)])
            g = self.difference(rows, 1)
        return _Point(x, r.value, r.noise, g)

    def root(self, p):
        return (abs(p.f) + p.error <= self.tol.value
                and norm(p.g) > 0 and abs(p.f) + p.error <= self.tol.position*norm(p.g))

    def optimal(self, p):
        if not self.root(p):
            return False
        proj = dot(p.g, self.a)
        return proj < 0 and norm(add(p.g, self.a, -proj)) <= self.tol.angle*norm(p.g)

    def optimize(self, p, boundary):
        """Descent to N<0, or the quadratic subproblem of Reehorst et al., Alg. 2."""
        if not boundary and p.side() < 0:
            return p
        size = max(2*abs(p.f), norm(p.g))
        require(size > 0, "stationary starting point")
        h = tuple(mul(1/size, eye(self.n, i)) for i in range(self.n))
        while not (self.optimal(p) if boundary else p.side() < 0):
            hg = matvec(h, p.g)
            d = mul(-1, hg)
            if boundary:
                # Minimize a.d on f + g.d + d'H^-1 d/2 <= 0. If the
                # ellipsoid is empty, take the model's minimizer instead.
                ha = matvec(h, self.a)
                curvature = dot(self.a, ha)
                require(curvature > 0, "lost positive curvature")
                disc = dot(p.g, hg) - 2*p.f
                if disc > 0:
                    d = add(d, ha, -(disc/curvature).sqrt())
            length = norm(d)
            require(length > 0, "stationary point before convergence")
            alpha = min(D(1), 1/length)
            while True:
                x = add(p.x, d, alpha)
                require(x != p.x and self.physical(x) != self.physical(p.x),
                        "no representable progress within the domain")
                q = self.evaluate(x, trial=True)
                if q is not None:
                    ceiling = (2*abs(p.f) + self.tol.value if boundary
                               else p.f + D("0.0001")*alpha*dot(p.g, d))
                    if q.f <= ceiling:
                        break
                alpha /= 2
            h = update(h, add(q.x, p.x, -1), add(q.g, p.g, -1))
            p = q
        return p

    def slice(self, seed):
        """Find an outward transverse crossing on a positive ray from an interior seed."""
        require(seed.side() < 0, "slice and trace require an interior start")
        left, lo = seed, D(0)
        right, hi = None, None
        t = self.step
        while True:
            x = mul(t, self.ray)
            require(t > lo and x != left.x, "ray leaves domain without a resolved crossing")
            p = self.evaluate(x, trial=True)
            if p is None:
                shorter = (t+lo)/2
                require(shorter < t, "ray reaches the domain edge")
                t = shorter
                continue
            slope = dot(p.g, self.ray)
            if self.root(p) and slope > 0 and abs(p.f) + p.error <= self.tol.position*slope:
                return p
            require(p.side(), "ambiguous ray sign")
            if p.side() < 0:
                left, lo = p, t
            else:
                right, hi = p, t
            if right is None:
                t *= 2
                continue
            # Safeguard a Newton step against jumping to another branch.
            base, u = (left, lo) if abs(left.f) < abs(right.f) else (right, hi)
            slope = dot(base.g, self.ray)
            t = u-base.f/slope if slope > 0 else lo
            if not lo < t < hi or self.physical(mul(t, self.ray)) == self.physical(base.x):
                t = (lo+hi)/2
                require(lo < t < hi, "unresolved ray bracket")

    def tangent(self, p):
        a, b = unit(p.g)
        return (b, -a) if self.task.reverse else (-b, a)

    def arc(self, p, length):
        """Predict along the tangent. Correct on the old normal within a local chart."""
        t, n = self.tangent(p), unit(p.g)
        while length > 4*self.tol.position:
            predicted = add(p.x, t, length)
            x = predicted
            while norm(add(x, predicted, -1)) <= length/2:
                q = self.evaluate(x, trial=True)
                if q is None or not norm(q.g) or dot(n, unit(q.g)) < D("0.8"):
                    break
                if self.root(q):
                    return q, length
                new = add(x, n, -q.f/dot(q.g, n))
                if self.physical(new) == self.physical(x):
                    break
                x = new
            length /= 2
        raise ValueError("trace reached a domain edge or singular arc")

    def returning(self, points):
        if len(points) < 6:
            return False
        first, prev, last = points[0], points[-2], points[-1]
        t = self.tangent(first)
        d = add(last.x, first.x, -1)
        return (dot(t, self.tangent(last)) > D("0.9")
                and dot(t, add(prev.x, first.x, -1)) < 0 <= dot(t, d)
                and norm(d) <= norm(add(last.x, prev.x, -1))
                and any(dot(t, self.tangent(p)) < 0 for p in points))

    def close_arc(self, points):
        # Intersect the last chord with the starting section. A nearby
        # crossing on a different component must not count as a return.
        first, prev, last = points[0], points[-2], points[-1]
        t, n = self.tangent(first), unit(first.g)
        d = add(last.x, prev.x, -1)
        x = add(prev.x, d, dot(t, add(first.x, prev.x, -1))/dot(t, d))
        while norm(add(x, first.x, -1)) <= norm(d):
            p = self.evaluate(x)
            require(norm(p.g) and dot(n, unit(p.g)) > D("0.9"), "singular return section")
            if self.root(p):
                require(norm(add(p.x, first.x, -1)) <= self.tol.position, "returned to another root")
                return p
            x = add(x, n, -p.f/dot(n, p.g))
        raise ValueError("missed the starting section")

    def search(self):
        p = self.evaluate(self.zero)
        mode = self.task.mode
        if mode == "point":
            return [p]
        if mode in ("interior", "extremum"):
            p = self.optimize(p, False)
            return [self.optimize(p, True) if mode == "extremum" else p]
        points = [self.slice(p)]
        if mode == "trace":
            length = self.step
            for _ in range(self.task.segments):
                p, length = self.arc(points[-1], length)
                points.append(p)
                if self.task.close and self.returning(points):
                    points[-1] = self.close_arc(points)
                    return points
                length = min(self.step, length*D("1.5"))
            require(not self.task.close, "segment budget exhausted before closure")
        return points

    def describe(self, p, point=None):
        return dict(point=self.physical(p.x) if point is None else point, value=p.f, noise=p.error,
                    gradient={k: v/s for k, v, s in zip(self.names, p.g, self.scales)})

    def restore(self, row):
        pt = {k: number(v) for k, v in row["point"].items()}
        require(self.axes.keys() == pt.keys() and self.valid(pt)
                and all(pt[k] == self.start[k] for k in self.axes if k not in self.names),
                "candidate outside the selected domain or slice")
        require(set(row["gradient"]) == set(self.names), "wrong gradient axes")
        x = tuple((pt[k]-self.start[k])/s for k, s in zip(self.names, self.scales))
        grad = {k: number(row["gradient"][k]) for k in self.names}
        g = tuple(grad[k]*s for k, s in zip(self.names, self.scales))
        p = _Point(x, number(row["value"]), number(row["noise"]), g)
        return p, dict(point=pt, value=p.f, noise=p.error, gradient=grad)

    @staticmethod
    def curvature(n, terms):
        """Check the projected Hessian including mixed terms by shifted LDL'.

        Each directional second difference carries its propagated solve noise.
        Subtract the maximum row sum of the error matrix before factorization.
        """
        pairs = iter(terms)
        h = [[D(0)]*n for _ in range(n)]
        err = [[D(0)]*n for _ in range(n)]
        for i in range(n):
            h[i][i], err[i][i] = next(pairs)
        for i in range(n):
            for j in range(i):
                v, e = next(pairs)
                h[i][j] = h[j][i] = (v-h[i][i]-h[j][j])/2
                err[i][j] = err[j][i] = (e+err[i][i]+err[j][j])/2
        shift = max(map(sum, err), default=D(0))
        pivots = []
        for i in range(n):
            pivot = h[i][i]-shift
            require(pivot > 0, "unresolved or negative tangential curvature")
            pivots.append(pivot)
            for j in range(i+1, n):
                for k in range(i+1, j+1):
                    h[j][k] -= h[j][i]*h[k][i]/pivot
        return pivots

    def probes(self, p, normal):
        """Check both sides, plus tangent and mixed probes at a support point."""
        dirs = [("inside", mul(-1, normal), -1), ("outside", normal, 1)]
        tangents = []
        if self.task.mode == "extremum":
            j = max(range(self.n), key=lambda i: abs(self.a[i]))
            for i, name in enumerate(self.names):
                if i != j:
                    t = unit(add(eye(self.n, i), eye(self.n, j), -self.a[i]/self.a[j]))
                    tangents.append((name, t))
            mixed = [(k+"+"+l, add(t, u)) for i, (k, t) in enumerate(tangents) for l, u in tangents[:i]]
            for name, t in tangents+mixed:
                dirs += [(name+"+", t, 1), (name+"-", mul(-1, t), 1)]
        radius = self.tol.probe
        positions = [self.physical(add(p.x, d, radius)) for _, d, _ in dirs]
        positions += [self.physical(add(p.x, d, radius/2)) for _, d, _ in dirs[2:]]
        rows = self.batch(positions, cold=True, witness=True)
        checks = self.signed(dirs, rows[:len(dirs)])
        result = dict(probes=checks, curvature_pivots=[])
        if tangents:
            half = rows[len(dirs):]
            result["half_probes"] = self.signed(dirs[2:], half)

            def seconds(samples, h):
                return [((a.value+b.value-2*p.f)/h**2, (a.noise+b.noise+2*p.error)/h**2)
                        for a, b in zip(samples[::2], samples[1::2], strict=True)]

            # Extrapolate away the leading h^2 truncation term, which can
            # conceal the wrong curvature even at both finite probe radii.
            full = seconds(rows[2:len(dirs)], radius)
            fine = seconds(half, radius/2)
            limit = [((4*f-c)/3, (4*ef+ec)/3) for (c, ec), (f, ef) in zip(full, fine, strict=True)]
            for key, terms in (("curvature_pivots", full), ("half_curvature_pivots", fine),
                               ("extrapolated_curvature_pivots", limit)):
                result[key] = self.curvature(len(tangents), terms)
        return result

    @staticmethod
    def signed(dirs, rows):
        checks = []
        for (label, _, sign), r in zip(dirs, rows, strict=True):
            require(sign*r.value > r.noise, f"unresolved or reversed sign at {label} probe")
            checks.append(dict(label=label, point=r.point, value=r.value, noise=r.noise))
        return checks

    def segment(self, predictor, prev, q):
        d = add(q.x, prev.x, -1)
        t0, t1 = self.tangent(prev), self.tangent(q)
        n0, n1 = unit(prev.g), unit(q.g)
        # The predictor chose the step using its own tangent. The cold
        # tangent can differ slightly even for an accepted gradient.
        length = dot(t0, d)
        require(0 < dot(self.tangent(predictor), d) <= self.step + self.tol.position
                and dot(self.tangent(predictor), t0) >= D("0.8") and length > 0
                and abs(dot(n0, d)) <= length/2 + self.tol.position
                and dot(n0, n1) >= D("0.8"), "disconnected or reversed trace")
        # Match the exact midpoint for a circular arc. Probe across it to
        # detect a switch between nearby components with similar normals.
        normals = add(n0, n1)
        mid = add(mul(D("0.5"), add(prev.x, q.x)), add(t0, t1, -1), norm(d)/(4+2*norm(normals)))
        n = unit(normals)
        dirs = [("midpoint inside", mul(-1, n), -1), ("midpoint outside", n, 1)]
        pts = [self.physical(add(mid, v, self.tol.probe)) for _, v, _ in dirs]
        rows = self.batch(pts, cold=True, witness=True)
        try:
            return self.signed(dirs, rows)
        except ValueError as exc:
            raise ValueError("disconnected or unresolved trace midpoint, reduce step") from exc

    def verify_point(self, p, pos, first):
        coarse = list(stencil(pos, self.axes, self.names))
        fine = list(stencil(pos, self.axes, self.names, 2))
        r, *rows = self.batch([pos, *coarse, *fine], cold=True)
        require(0 <= p.error < self.tol.value and abs(r.value-p.f) <= self.tol.repeat,
                "cold navigator value disagrees")
        g = self.difference(rows[:2*self.n], 1)
        g2 = self.difference(rows[2*self.n:], 2)
        for k, claimed, v, w in zip(self.names, p.g, g, g2):
            limit = self.tol.gradient_abs + self.tol.gradient_rel*abs(w)
            require(abs(v-w) <= limit and abs(claimed-w) <= limit, f"cold gradient mismatch in {k}")
        q = _Point(p.x, r.value, r.noise, g2)
        check = self.describe(q, pos)
        check["scaled_gradient_error"] = {k: abs(u-v) for k, u, v in zip(self.names, p.g, g2)}
        check["gradient_full_step"] = {k: v/s for k, v, s in zip(self.names, g, self.scales)}
        mode = self.task.mode
        if mode in ("slice", "trace") and first:
            slope = dot(q.g, self.ray)
            require(dot(p.g, self.ray) > 0 and slope > 2*abs(slope-dot(g, self.ray))
                    and slope > self.tol.gradient_abs, "unresolved transverse slope")
        if mode == "point":
            require(pos == self.start, "wrong point")
            # Near a zero both solves can pass the repeat test yet disagree
            # on the side. A sign must be resolved in both solves.
            side = q.side() if p.side() == q.side() else 0
            check["side"] = {-1: "inside", 0: "unresolved", 1: "outside"}[side]
        if mode == "interior":
            require(p.side() == q.side() == -1, "unresolved interior point")
            sign, = self.batch([pos], cold=True, witness=True)
            require(sign.value < -sign.noise and abs(sign.value-q.f) <= self.tol.repeat, "interior sign failed")
        if mode in ("extremum", "slice", "trace"):
            require(self.root(p) and self.root(q), "unresolved boundary")
            normal = unit(q.g)
            if mode == "extremum":
                require(self.optimal(p) and self.optimal(q), "failed constrained stationarity")
                normal = mul(-1, self.a)
                check["linear_objective"] = sum(pos[k]*number(v) for k, v in self.task.direction.items())
                check["relative_tangent"] = norm(add(q.g, self.a, -dot(q.g, self.a)))/norm(q.g)
            elif mode == "slice":
                normal = self.ray
            check.update(self.probes(q, normal))
        return q, check

    def verify(self, records):
        points = [p for p, _ in records]
        trace = self.task.mode == "trace"
        if trace:
            count = len(points)-1
            require(0 < count <= self.task.segments and (self.task.close or count == self.task.segments),
                    "incomplete trace")
        else:
            require(len(points) == 1, "wrong candidate count")
        mode = self.task.mode
        if mode in ("slice", "trace", "extremum"):
            seed, = self.batch([self.start], cold=True, witness=mode != "extremum")
            if mode != "extremum":
                require(seed.value < -seed.noise, "missing interior seed")
            elif seed.value < -seed.noise:
                require(dot(points[0].x, self.a) < 0, "extremum did not improve on the feasible seed")
        checked, details = [], []
        for p, saved in records:
            q, row = self.verify_point(p, saved["point"], not checked)
            if not checked and mode in ("slice", "trace"):
                t = dot(q.x, self.ray)
                off = norm(add(q.x, self.ray, -t))
                # Projecting a slightly off-ray candidate back onto a near
                # tangent ray can amplify a tiny normal error into a large
                # displacement of the intersection along the ray.
                require(t > 0 and off <= self.tol.position
                        and dot(q.g, self.ray)*self.tol.position >= abs(q.f)+q.error+norm(q.g)*off,
                        "wrong ray or non-transverse crossing")
            if checked:
                row["midpoint_probes"] = self.segment(points[len(checked)-1], checked[-1], q)
            checked.append(q)
            details.append(row)
        if self.task.close:
            first, last = checked[0], checked[-1]
            t = self.tangent(first)
            require(len(points) >= 6 and dot(t, self.tangent(last)) > D("0.9")
                    and any(dot(t, self.tangent(q)) < 0 for q in checked)
                    and norm(add(first.x, last.x, -1)) <= self.tol.position, "trace did not return to its root")
        return details


def run(model: Model, task: Task, tolerances=Tolerances(), *, record=None, candidates=None):
    """Search and verify, or independently re-solve a supplied list of candidates.

    Every successful result includes fresh two-step solution differences, even
    when the search used analytic derivatives. Failures raise, never change sign.
    """
    with localcontext(Context(prec=tolerances.digits)):
        search = _Search(model, task, tolerances, record)
        # Derive all cold checks from the published physical decimals. The
        # optimizer's internal scaled coordinates can have extra guard digits
        # which are lost on export and would change the last digit of probes.
        if candidates is None:
            candidates = [search.describe(p) for p in search.search()]
        records = [search.restore(r) for r in candidates]
        verified = search.verify(records)
        frozen = {k: v for k, v in search.start.items() if k not in search.names}
        return dict(mode=task.mode, axes=list(search.names), frozen=frozen, search_evaluations=search.calls,
                    candidates=[row for _, row in records], verified=verified,
                    closed=task.close, status="numerically_verified")
