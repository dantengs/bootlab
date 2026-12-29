"""Recompute a sampled SDP solution from its SDPB input and text matrices.

This is a decimal numerical check. It does not provide interval bounds.
"""
import argparse
from decimal import Decimal as D, localcontext
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes(), parse_float=D)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), D(0))


def matrix(path, height, width):
    fields = path.read_text(encoding="utf-8").split()
    require(len(fields) == height * width + 2 and list(map(int, fields[:2])) == [height, width],
            f"unexpected matrix dimensions in {path}")
    return [list(map(D, fields[i:i + width])) for i in range(2, len(fields), width)]


def min_pivot(a):
    """Smallest pre-square-root Cholesky pivot in a symmetric matrix."""
    factors, pivots = [], []
    for i, row in enumerate(a):
        v = []
        for j in range(i):
            require(row[j] == a[j][i], "asymmetric solution matrix")
            v.append((row[j] - dot(v, factors[j][:j])) / factors[j][j])
        p = row[i] - dot(v, v)
        require(p > 0, f"nonpositive pivot at row {i}")
        pivots.append(p)
        factors.append(v + [p.sqrt()])
    return min(pivots)


def gram_residuals(data, dim, points, x, out, block):
    """Check A(x) = X, accumulate A*(Y) and sum the two parity traces."""
    adjoint = [D(0)] * len(x)
    primal = trace = D(0)
    pivots = []
    for parity, key in enumerate(("bilinear_bases_even", "bilinear_bases_odd")):
        rows = data[key]
        h = len(rows)
        if not h:
            continue
        require(all(len(row) == points for row in rows), f"invalid basis in block {block}")
        basis = [list(map(D, col)) for col in zip(*rows, strict=True)]
        X, Y = (matrix(out / f"{tag}_matrix_{2 * block + parity}.txt", h * dim, h * dim) for tag in "XY")
        pivots.append((min_pivot(X), min_pivot(Y)))
        trace += sum(dot(a, b) for a, b in zip(X, Y, strict=True))
        for j in range(dim):
            for i in range(j + 1):
                start = (j * (j + 1) // 2 + i) * points
                # Off-diagonal basis matrices put half the weight on each
                # transpose. Their two equal contributions cancel this factor in A*.
                coeff = [v / (1 if i == j else 2) for v in x[start:start + points]]
                for u in range(h):
                    left = [a * q[u] for a, q in zip(coeff, basis, strict=True)]
                    for v in range(h):
                        expected = dot(left, (q[v] for q in basis))
                        primal = max(primal, abs(expected - X[i*h + u][j*h + v]))
                for k, q in enumerate(basis):
                    adjoint[start + k] += dot(q, (dot(row[j*h:(j+1)*h], q) for row in Y[i*h:(i+1)*h]))
    require(pivots, f"block {block} has no Gram matrices")
    return primal, adjoint, trace, pivots


def audit(source, out):
    """Stream SDPB 3.0sky blocks and use the input's own objective offset."""
    report = dict(line.strip().rstrip(";").split("=", 1) for line in
                  (out / "out.txt").read_text().splitlines() if "=" in line)
    report = {k.strip(): v.strip().strip('"') for k, v in report.items()}
    require(report["terminateReason"] == "found primal-dual optimal solution", "expected a solved fixed point")
    objective = load(source / "objectives.json")
    b = list(map(D, objective["b"]))
    y = [row[0] for row in matrix(out / "y.txt", len(b), 1)]
    px = D(objective["constant"])
    dy = px + dot(b, y)
    btx = [D(0)] * len(b)
    primal = dual = trace = D(0)
    pivots = []
    blocks = load(source / "control.json")["num_blocks"]
    require(blocks > 0 and b, "empty problem")
    for j in range(blocks):
        info = load(source / f"block_info_{j}.json")
        data = load(source / f"block_data_{j}.json")
        d, k = info["dim"], info["num_points"]
        require(d > 0 and k > 0, "invalid block size")
        x = [row[0] for row in matrix(out / f"x_{j}.txt", d * (d+1) // 2 * k, 1)]
        c = list(map(D, data["c"]))
        px += dot(c, x)
        rx, adj, tr, ps = gram_residuals(data, d, k, x, out, j)
        primal = max(primal, rx)
        trace += tr
        pivots.extend(ps)
        for xi, ci, ai, row in zip(x, c, adj, data["B"], strict=True):
            values = list(map(D, row))
            dual = max(dual, abs(ci - dot(values, y) - ai))
            for col, value in enumerate(values):
                btx[col] += xi * value
    eq = max(abs(z - v) for z, v in zip(btx, b, strict=True))
    deviation = max(abs(px - D(report["primalObjective"])), abs(dy - D(report["dualObjective"])))
    return dict(blocks=blocks, matrix_pairs=len(pivots), primal=px, dual=dy,
                eq_inf=eq, slack_inf=primal, dual_inf=dual, abs_gap=abs(px - dy), abs_trace=abs(trace),
                objective_deviation=deviation, min_X=min(p[0] for p in pivots), min_Y=min(p[1] for p in pivots))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdp", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--digits", type=int, default=185)
    parser.add_argument("--gap", type=D, default=D("1e-16"))
    parser.add_argument("--residual", type=D, default=D("1e-24"))
    parser.add_argument("--objective", type=D, default=D("1e-80"))
    args = parser.parse_args()
    if args.digits < 2 or not all(v.is_finite() and v > 0 for v in (args.gap, args.residual, args.objective)):
        parser.error("expected positive finite tolerances and at least two decimal digits")
    with localcontext() as context:
        context.prec = args.digits
        values = audit(args.sdp, args.out)
    ok = (max(values[k] for k in ("eq_inf", "slack_inf", "dual_inf")) <= args.residual
          and max(values["abs_gap"], values["abs_trace"]) <= args.gap
          and values["objective_deviation"] <= args.objective)
    print(json.dumps(dict(values, passed=ok), default=str, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
