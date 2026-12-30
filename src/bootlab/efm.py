"""The extremal functional spectrum (EFM) of an optimal solution (docs/en/interfaces.md section 20).

Inputs: the solve's PMP (SDPB 3 JSON parts listed in pmp.nsv, with labels.json and precision next to it) and
the solver's output directory (out.txt, y.txt, x_<block>.txt). For each block j of the PMP (a positive
matrix with prefactor; the objective and normalization parts are not blocks):

1. Sample points and scalings as pmp2sdp makes them when the PMP gives none: the rescaled Laguerre points
   x_k = pi^2 (4k - 1)^2 / (-64 K log(3 - 2 sqrt 2)), k < K = degree + 1, and the block's damped rational
   chi at them. The normalization n is taken out as SDPB does (its component of largest |n_i|, i0): a vector v
   becomes (v_i0 / n_i0, v_i - n_i v_i0 / n_i0 for i != i0). Checked against the solution itself: the primal
   equations sum_j sum_(r<=s) sum_k x_jrsk s_jk P'_jrs,i(x_k) = -b'_i (b' the objective taken out the same
   way), relative residual written as primal_check.
2. The functional alpha = (1, y) on the block, M(x) = alpha . P'(x) (a symmetric polynomial matrix), d = det M.
3. Candidate zeros: the positive local minima of d that the image's spectrum program (MPSolve) finds when its
   own test is switched off (a threshold no minimum fails), each refined by Newton steps on d'.
4. A candidate is a zero for threshold z when d/d'' < z (d'' > 0), x = 0 when d(0) = 0 (d nonconstant)
   or |d(0)/d'(0)| < z (d'(0) > 0). The zeros' amplitudes are fitted together to the block's scaled primal
   values x_jrsk s_jk by Lagrange interpolation at the zeros (least squares). The whole symmetric fit matrix
   is archived separately. Its eigen-components sqrt(a_m) e_m whose size in the data is
   above rank_factor times the block's noise level (the residual of the fit) are kept, as is the first
   positive component. At a fixed dimension the fit is at x = 0 and the component's dual pairing must
   fit within the objective gap. A constant determinant on a continuum only gives a trial fit at x = 0;
   if the determinant vanishes identically the support is unlocalized by the determinant.
5. Delta = x + the block's shift (labels.json: the gap, or the unitarity bound plus the offset), and
   lambda = component / sqrt(4^x chi(x)): the coefficient of the model's own block (identity coefficient 1).
   The blocks are Hyperion's, normalized as (4 rho_c)^Delta (scalar-blocks' readBlockTable), and a continuum
   part's damped rational is written with its base divided by 4, the numerator unchanged (bootstrap-bounds'
   divideBaseBy4): the block is 4^x times the written chi times the polynomials. Fixed (isolated) parts are
   constants, as written.
   lambda_c1 = lambda / sqrt(|c1(d, l)|) is the same in the C1 block normalization (scalar_blocks_mod's
   get_normalization_factor, (-1/2)^l Gamma(nu) Gamma(l + 2 nu) / (Gamma(2 nu) Gamma(l + nu)), nu = d/2 - 1).

Reliability (the thresholds' behaviour measured on 3d endpoints, docs/en/interfaces.md section 20): a true zero's d/d'' scales
with the duality gap g (up to about 1e15 g), a spurious minimum stays above about 1e-6. g <= 1e-30: final,
the thresholds should give the same zeros; 1e-30 < g <= 1e-21: provisional, each zero classed real
(d/d'' <= 1e15 g), spurious (>= 1e-6) or uncertain; g > 1e-21: candidates only. The flags record zeros
at x = 0 (the start of a continuum) and retained matrices with rank > 1.
"""
import json
import math
import multiprocessing
import sys
import time
from copy import deepcopy
from pathlib import Path

# mpmath (pure Python) is the only package outside the standard library: the driver's Python may have it, else
# <install root>/pylib holds it (README: the EFM).
_PYLIB = Path(__file__).resolve().parents[2] / "pylib"
if _PYLIB.is_dir() and str(_PYLIB) not in sys.path:
    sys.path.insert(0, str(_PYLIB))

try:
    import mpmath  # noqa: E402
    from mpmath import mp, mpf  # noqa: E402
except ImportError:
    mpmath = None
    mp = None
    mpf = None

Z_DEFAULT = ("1e-12", "1e-10", "1e-8")
RANK_FACTOR = "1e6"
# Each zero's own reliability from its d/d'', the dimension and the OPE coefficients apart (docs/en/interfaces.md section 20).
# Measured on a 3d mixed-correlator end point of a bootlab Skydive (duality gap 2.3e-31, 1024 bits) against an
# independent solve of the same point in another normalization (gap 3.4e-31, whose true zeros all had d/d'' below
# 1e-13): bootlab's zeros with d/d'' below 1e-12 had their amplitudes to 1e-7 (median), in [1e-12, 1e-11) to
# 2e-5 (69% within 1%), from 1e-11 up to 1e-3 and worse (from 1e-10 up useless); the dimensions were good to
# 1e-7 for every d/d'' below 1e-7. A nominal duality gap does not carry over between normalizations: these
# limits are on d/d'' itself.
# Parse at the precision of the *analysis*, never at import-time binary64 precision.
OPE_RELIABLE, OPE_DOUBTFUL, DELTA_RELIABLE = "1e-12", "1e-11", "1e-7"
GAP_FINAL, GAP_PROVISIONAL = "1e-30", "1e-21"
TRUE_RATIO, SPURIOUS_RATIO = "1e15", "1e-6"
PRIMAL_TOLERANCE, SUPPORT_TOLERANCE = "1e-6", "1e-3"
HUGE_THRESHOLD = "1e300"        # the spectrum program's own test off: every minimum is listed
NEWTON_STEPS = 3


def check_available():
    """Raise ImportError if mpmath is not available."""
    if mpmath is None:
        raise ImportError("bootlab.efm requires mpmath: install mpmath or provide it in <install root>/pylib")


# ------------------------------------------------------------------ inputs

def read_out(out_dir: Path, solver=None) -> dict:
    """An optimal solve's out.txt fields and y (strings), and its x files."""
    from .execute import StepFailed
    from . import solver_io

    res = {}
    for field in (out_dir / "out.txt").read_text().split(";"):
        if "=" in field:
            k, v = field.split("=", 1)
            res[k.strip().split()[-1]] = v.strip().strip('"')
    reason = res.get("terminateReason")
    if reason != "found primal-dual optimal solution":
        raise StepFailed(f"EFM requires a primal-dual optimal solution ({out_dir / 'out.txt'}: {reason!r})")
    solver = solver or {}
    try:
        solver_io.check_residuals(res, reason, solver, required=True)
    except solver_io.SolverFormatError as exc:
        raise StepFailed(f"EFM: {exc}") from exc
    if not solver_io.objective_gap_consistent(res.get("primalObjective"), res.get("dualObjective"),
                                              res.get("dualityGap"), max_gap_raw=solver.get("dualityGapThreshold"),
                                              strict_upper=True):
        raise StepFailed("EFM: missing, inconsistent or excessive objective gap")
    res["y"] = read_column(out_dir / "y.txt")
    xs = []
    while (path := out_dir / f"x_{len(xs)}.txt").exists():
        xs.append(path)
    res["x_files"] = xs
    return res


def read_column(path: Path) -> list:
    lines = path.read_text().split()
    rows, cols = int(lines[0]), int(lines[1])
    if cols != 1 or len(lines) - 2 != rows:
        raise ValueError(f"{path}: header {rows} x {cols}, {len(lines) - 2} values")
    return lines[2:]


def resolve_pmp_parts(pmp_dir: Path) -> list[Path]:
    """A copied archive owns its parts, even while paths from the old host are reachable."""
    manifest = pmp_dir / "pmp.nsv"
    root = pmp_dir / "parts"
    archived = root.exists() or pmp_dir.parent.name == "endpoint"
    parts = []
    for item in manifest.read_text().split("\0"):
        if not item:
            continue
        path = Path(item)
        if archived and (root.exists() or path.parent.resolve() != pmp_dir.resolve()):
            names = item.replace("\\", "/").split("/")
            if "parts" not in names:
                raise ValueError(f"{manifest}: missing archived parts directory in {item}")
            tail = names[len(names) - names[::-1].index("parts"):]
            path = root.joinpath(*tail)
            if (not tail or ".." in tail or root.is_symlink()
                    or not path.resolve().is_relative_to(root.resolve())):
                raise ValueError(f"{manifest}: invalid archived part {item}")
        if not path.is_file():
            raise FileNotFoundError(path)
        parts.append(path)
    if len({p.resolve() for p in parts}) != len(parts):
        raise ValueError(f"{manifest}: duplicate PMP part")
    return parts


def local_manifest(pmp_dir: Path, dest: Path, parts) -> Path:
    """Point the external reader at the same parts the Python analysis validated."""
    source = pmp_dir / "pmp.nsv"
    text = "".join(f"{p}\0" for p in parts)
    if text == source.read_text():
        return source
    path = dest / "pmp-local.nsv"
    path.write_text(text)
    return path


def read_pmp(pmp_dir: Path) -> dict:
    """The parts in pmp.nsv order: the objective, the normalization, and the blocks (part file, index in it)."""
    from .pmp import labels as part_labels

    parts = resolve_pmp_parts(pmp_dir)
    label_file = pmp_dir / "labels.json"
    labels = {l["part"]: l for l in (json.loads(label_file.read_text()) if label_file.exists()
                                    else part_labels(pmp_dir / "pmp.nsv"))}
    objective = normalization = None
    blocks = []
    for p in parts:
        d = json.loads(p.read_text())
        if "objective" in d:
            objective = d["objective"]
        if "normalization" in d:
            normalization = d["normalization"]
        for i, entry in enumerate(d.get("PositiveMatrixWithPrefactorArray", [])):
            if "reducedPrefactor" in entry or "DampedRational" not in entry:
                raise ValueError(f"{p} block {i}: EFM supports DampedRational sampling only. "
                                 "SDPB 3.1 prefactor or reducedPrefactor sampling is unsupported")
            blocks.append({"file": str(p), "index": i, "label": labels.get(p.name)})
    if objective is None or normalization is None:
        raise ValueError(f"{pmp_dir}: the PMP has no objective or no normalization")
    return {"objective": objective, "normalization": normalization, "blocks": blocks, "parts": list(map(str, parts)),
            "precision": int((pmp_dir / "precision").read_text()) if (pmp_dir / "precision").exists() else None}


# ------------------------------------------------------------------ the numbers

def sample_points(k: int) -> list:
    """pmp2sdp's default sample points for polynomials of degree k - 1 (rescaled Laguerre)."""
    c = -64 * k * mp.log(3 - 2 * mp.sqrt(2))
    return [mp.pi ** 2 * (4 * i - 1) ** 2 / c for i in range(k)]


def damped(dr: dict):
    """The damped rational constant * base^x / prod(x - p) as a function."""
    const, base = mpf(dr["constant"]), mpf(dr["base"])
    poles = [mpf(p) for p in dr["poles"]]

    def chi(x):
        v = const * base ** x
        for p in poles:
            v /= (x - p)
        return v
    return chi


def take_out(n: list) -> int:
    """SDPB's choice of the normalization's component: the largest |n_i| (the first of equals)."""
    return max(range(len(n)), key=lambda i: abs(n[i]), default=0)


def reshuffled(v: list, n: list, i0: int) -> list:
    """(v_i0 / n_i0, v_i - n_i v_i0 / n_i0 for i != i0)."""
    c = v[i0] / n[i0]
    return [c] + [v[i] - n[i] * c for i in range(len(v)) if i != i0]


def poly_eval(c: list, x):
    v = mpf(0)
    for a in reversed(c):
        v = v * x + a
    return v


def poly_mul(a: list, b: list) -> list:
    if not a or not b:
        return []
    out = [mpf(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def poly_add(a: list, b: list, s=1) -> list:
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + s * (b[i] if i < len(b) else 0) for i in range(n)]


def poly_der(a: list) -> list:
    return [i * a[i] for i in range(1, len(a))]


def det(m: list) -> list:
    """The determinant of a square matrix of polynomials (cofactors along the first row)."""
    if len(m) == 1:
        return m[0][0]
    out = []
    for j in range(len(m)):
        minor = [row[:j] + row[j + 1:] for row in m[1:]]
        term = poly_mul(m[0][j], det(minor))
        out = poly_add(out, term, 1 if j % 2 == 0 else -1)
    return out


def trim(a: list) -> list:
    end = len(a)
    while end and a[end - 1] == 0:
        end -= 1
    return a if end == len(a) else a[:end]


def c1_factor(d, spin: int):
    """scalar_blocks_mod's get_normalization_factor at dimension d: (-1/2)^l G(nu) G(l+2nu) / (G(2nu) G(l+nu)),
    nu = d/2 - 1; at d = 2 (nu = 0) the limit (-1/2)^l 2 / (delta_l0 + 1)."""
    nu = mpf(d) / 2 - 1
    sign = -1 if spin % 2 else 1
    if nu == 0:
        return sign * mpf(2) ** -spin * (1 if spin == 0 else 2)
    return sign * mpf(2) ** -spin * mp.gamma(nu) * mp.gamma(spin + 2 * nu) / (mp.gamma(2 * nu) * mp.gamma(spin + nu))


def lagrange_at(points: list, zeros: list):
    """L[k][i] = l_k(zero_i), l_k the Lagrange basis polynomial of the points."""
    L = mp.matrix(len(points), len(zeros))
    for i, z in enumerate(zeros):
        for k, xk in enumerate(points):
            v = mpf(1)
            for m, xm in enumerate(points):
                if m != k:
                    v *= (z - xm) / (xk - xm)
            L[k, i] = v
    return L


def pseudo_inverse(a):
    U, S, V = mp.svd_r(a)
    top = max(S, default=0)
    cutoff = top * mpf(10) ** min(-1, 10 - mp.dps)
    inv = [1 / s if s > cutoff else 0 for s in S]
    return V.T * mp.diag(inv) * U.T


def components(m) -> tuple:
    """Eigenvalues of the symmetric m, largest first, and sqrt(e) v of the positive ones in that order."""
    e, q = mp.eigsy(m)
    order = sorted(range(len(e)), key=lambda i: e[i], reverse=True)
    comps = []
    for i in order:
        if e[i] > 0:
            scale = mp.sqrt(e[i])
            c = [scale * q[r, i] for r in range(m.rows)]
            comps.append([-v for v in c] if c[take_out(c)] < 0 else c)  # largest entry positive
    return [e[i] for i in order], comps


# ------------------------------------------------------------------ one block

def analyse_block(job: tuple) -> dict:
    """Everything of one block (runs in a worker)."""
    j, block, x_file, cand, shared = job
    mp.dps = shared["dps"]
    t0 = time.time()
    entry = json.loads(Path(block["file"]).read_text())["PositiveMatrixWithPrefactorArray"][block["index"]]
    P = entry["polynomials"]
    rows = len(P)
    if any(len(r) != rows for r in P):
        raise ValueError(f"block {j}: not square")
    K = max(len(c) for r in P for v in r for c in v)
    pts = sample_points(K)
    chi = damped(entry["DampedRational"])
    scal = [chi(x) for x in pts]
    xs = [mpf(v) for v in read_column(x_file)]
    pairs = [(r, s) for s in range(rows) for r in range(s + 1)]      # x_j's order: r <= s, column by column
    if len(xs) != len(pairs) * K:
        raise ValueError(f"block {j}: x_{j}.txt has {len(xs)} values, expected {len(pairs) * K}")
    scaled = [[scal[k] * xs[p * K + k] for k in range(K)] for p in range(len(pairs))]
    moments = [[] for _ in pairs]
    for c in range(K):
        powers = [x ** c for x in pts]
        for row, mom in zip(scaled, moments):
            mom.append(sum(v * power for v, power in zip(row, powers)))
    y, nvec, i0 = shared["y"], shared["n"], shared["i0"]
    N = len(nvec)
    # alpha . P' = P_i0 (1 - sum_{i != i0} y_i n_i) / n_i0 + sum_{i != i0} y_i P_i, with y in P''s order
    w = list(y)
    w.insert(i0, mpf(0))
    w[i0] = (1 - sum(w[i] * nvec[i] for i in range(N))) / nvec[i0]
    M = [[None] * rows for _ in range(rows)]
    primal = [mpf(0)] * N          # sum over the block's (pair, k) of x s P_i(x_k), per component i
    for p, (r, s) in enumerate(pairs):
        vec = P[r][s]
        if len(vec) != N:
            raise ValueError(f"block {j}: a polynomial vector of length {len(vec)}, not {N}")
        acc = [mpf(0)] * K
        mom = moments[p]
        for i, coeffs in enumerate(vec):
            wi = w[i]
            tot = mpf(0)
            for c, a in enumerate(coeffs):
                a = mpf(a)
                acc[c] += wi * a
                tot += a * mom[c]
            primal[i] += tot
        M[r][s] = M[s][r] = trim(acc)
    d = trim(det(M))
    constant = len(d) <= 1
    label = block["label"]
    fixed = K == 1 if label is None else label["kind"] == "isolated"
    unlocalized = not fixed and not d
    cands, zero_ratio, boundary = [], None, False
    if not fixed and not constant:
        d1 = poly_der(d)
        d2 = poly_der(d1)
        boundary = d[0] == 0
        if d1[0] > 0:
            zero_ratio = d[0] / d1[0]
        for x0 in cand:
            x = mpf(x0)
            if x <= 0:
                continue
            for _ in range(NEWTON_STEPS):
                dd = poly_eval(d2, x)
                if dd == 0:
                    break
                x = x - poly_eval(d1, x) / dd
            dd = poly_eval(d2, x)
            if x > 0 and dd > 0:
                cands.append((x, poly_eval(d, x) / dd))
        cands.sort(key=lambda t: t[0])
        tol = mpf(10) ** (-(mp.dps // 2))
        cands = [c for i, c in enumerate(cands) if i == 0 or abs(c[0] - cands[i - 1][0]) > tol * (1 + abs(c[0]))]
    fixed_dual = ([[p[0] if p else 0 for p in row] for row in M], shared["objective_gap"]) if fixed else None
    xs_norm = mp.sqrt(sum(v ** 2 for row in scaled for v in row))
    norm = mpmath.nstr(xs_norm, mp.dps + 5)
    results, fitted = {}, {}
    for z in shared["z"]:
        zf = mpf(z)
        zeros = [x for x, ratio in cands if ratio < zf]
        if fixed or constant or boundary or (zero_ratio is not None and abs(zero_ratio) < zf):
            zeros.insert(0, mpf(0))
        # The fit depends on the whole ordered support, before rounding any roots for display.
        support = tuple(zeros)
        if support in fitted:
            results[z] = deepcopy(fitted[support])
            continue
        f = fit(zeros, pts, scaled, rows, pairs, xs_norm, mpf(shared["rank_factor"]), fixed_dual)
        if not fixed and constant:
            f["err_spectrum"] = norm
        for r in f["roots"]:
            if not fixed and constant:
                r["trial_x"], r["x"] = r["x"], None
                r["status"] = "unlocalized" if unlocalized else "constant nonzero determinant"
            elif r["rank"]:
                r["status"] = "operator"
            else:
                r["status"] = "incompatible dual slack" if r.get("dual_pairings") else "no positive amplitude"
        results[z] = fitted[support] = f
    candidates = [(mpmath.nstr(x, 40), mpmath.nstr(r, 6)) for x, r in cands]
    return {"j": j, "rows": rows, "K": K, "degree": len(d) - 1, "constant": constant,
            "fixed": fixed, "unlocalized": unlocalized, "xs_norm": norm, "candidates": candidates,
            "zero_ratio": mpmath.nstr(zero_ratio, 6) if zero_ratio is not None else None,
            "primal": primal,
            "chi_at": {mpmath.nstr(x, 40): mpmath.nstr(chi(x), 40) for z in results for x in results[z]["x"]},
            "ratios": dict(candidates),
            "fits": {z: {k: v for k, v in f.items() if k != "x"} for z, f in results.items()},
            "seconds": round(time.time() - t0, 1)}


def fit(zeros: list, pts: list, scaled: list, rows: int, pairs: list, xs_norm, rank_factor, fixed_dual=None) -> dict:
    """Each zero's symmetric matrix from the scaled primal values (least squares over the Lagrange basis), its
    eigen-components and which of them the data need."""
    if not zeros:
        norm = mpmath.nstr(xs_norm, mp.dps + 5)
        return {"x": [], "roots": [], "err_full": norm, "err_spectrum": norm}
    samples = mp.matrix(scaled)
    interp = lagrange_at(pts, zeros)
    coef = samples * pseudo_inverse(interp).T
    err_full = mp.norm(samples - coef * interp.T)
    noise = max(err_full, mpf(10) ** min(-1, 20 - mp.dps) * xs_norm)
    retained = mp.matrix(len(pairs), len(zeros))
    if fixed_dual is not None:
        dual, gap = fixed_dual
        dual = mp.matrix(dual)
    roots = []
    for i, x in enumerate(zeros):
        matrix = mp.matrix(rows, rows)
        for p, (r, s) in enumerate(pairs):
            matrix[r, s] = matrix[s, r] = coef[p, i] / (1 if r == s else 2)
        evals, comps = components(matrix)
        kept, decisions, significance, pairings = [], [], [], []
        col_norm = mp.norm(interp[:, i])
        for comp in comps:
            weight = mp.matrix([comp[r] * comp[s] * (1 if r == s else 2) for r, s in pairs])
            sig = mp.norm(weight) * col_norm / noise if noise else mp.inf
            significance.append(mpmath.nstr(sig, 6))
            if fixed_dual is not None:
                terms = [weight[p] * dual[r, s] for p, (r, s) in enumerate(pairs)]
                pairing = mp.fsum(terms)
                pairings.append(mpmath.nstr(pairing, 12))
                if abs(pairing) > gap + 2 * mp.eps * mp.fsum(abs(v) for v in terms):
                    decisions.append("incompatible dual slack")
                    continue
            if kept and sig <= rank_factor:
                decisions.append("below significance threshold")
                continue
            decisions.append("kept")
            kept.append([mpmath.nstr(v, 40) for v in comp])
            retained[:, i] += weight
        roots.append({"x": mpmath.nstr(x, 40), "fit_matrix": matrix_strings(matrix, 30),
                      "fit_eigenvalues": [mpmath.nstr(e, 12) for e in evals], "components": kept,
                      "component_status": decisions, "significance": significance, "rank": len(kept)})
        if fixed_dual is not None:
            roots[-1]["dual_pairings"] = pairings
    return {"x": zeros, "roots": roots, "err_full": mpmath.nstr(err_full, mp.dps + 5),
            "err_spectrum": mpmath.nstr(mp.norm(samples - retained * interp.T), mp.dps + 5)}


# ------------------------------------------------------------------ the whole spectrum

def unitarity(d, spin: int):
    return mpf(d - 2) / 2 if spin == 0 else mpf(spin + d - 2)


def shift_of(label: dict, d) -> mpf:
    if label is None:
        return None
    s = mpf(label["delta"])
    return s + mpf(unitarity(d, label["spin"])) if label["relative_to_unitarity"] else s


def gap_class(gap) -> str:
    if gap <= mpf(GAP_FINAL):
        return "final"
    if gap <= mpf(GAP_PROVISIONAL):
        return "provisional"
    return "candidates only"


def reliability(ratio) -> tuple:
    """(dimension, OPE) reliability from d/d'' (d/d' at x = 0; None for a fixed dimension or exact boundary
    zero without a ratio): reliable | doubtful | not usable (OPE only)."""
    if ratio is None:
        return "reliable", "reliable"
    r = abs(ratio)
    delta = "reliable" if r < mpf(DELTA_RELIABLE) else "doubtful"
    ope = "reliable" if r < mpf(OPE_RELIABLE) else "doubtful" if r < mpf(OPE_DOUBTFUL) else "not usable"
    return delta, ope


def root_class(ratio, gap, x) -> str:
    """real | spurious | uncertain from the determinant ratio against the gap."""
    if ratio is None or ratio <= mpf(TRUE_RATIO) * gap:
        return "real"
    if ratio >= mpf(SPURIOUS_RATIO):
        return "spurious"
    return "uncertain"


def analyse(pmp_dir: Path, out_dir: Path, candidates: list, workers: int, z=Z_DEFAULT,
            rank_factor=RANK_FACTOR, dps: int = None, log=print, *, pmp=None, out=None) -> dict:
    """candidates: per block, the x of every positive minimum (spectrum_candidates)."""
    if pmp is None:
        pmp = read_pmp(pmp_dir)
    if out is None:
        out = read_out(out_dir)
    bits = pmp["precision"] or 1024
    # Guard digits for the fit, independent of the number of significant digits in the SDPB solve.
    dps = max(30, dps or min(200, int(bits * math.log10(2)) - 10))
    mp.dps = dps
    if len(out["x_files"]) != len(pmp["blocks"]):
        raise ValueError(f"{len(pmp['blocks'])} blocks in the PMP, {len(out['x_files'])} x files")
    if len(candidates) != len(pmp["blocks"]):
        raise ValueError(f"candidates for {len(candidates)} blocks, the PMP has {len(pmp['blocks'])}")
    n = [mpf(v) for v in pmp["normalization"]]
    i0 = take_out(n)
    if len(out["y"]) + 1 != len(n):
        raise ValueError(f"y has {len(out['y'])} values, the normalization {len(n)} components")
    # SDPB divides |P - D| by max(1, |P| + |D|) in out.txt.
    objective_gap = mpf(out["dualityGap"]) * max(1, abs(mpf(out["primalObjective"])) + abs(mpf(out["dualObjective"])))
    shared = {"dps": dps, "y": [mpf(v) for v in out["y"]], "n": n, "i0": i0, "z": list(z),
              "objective_gap": objective_gap,
              "rank_factor": rank_factor}
    jobs = [(j, b, out["x_files"][j], candidates[j], shared) for j, b in enumerate(pmp["blocks"])]
    t = time.time()
    how = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    with multiprocessing.get_context(how).Pool(max(1, min(workers, len(jobs)))) as pool:
        res = sorted(pool.imap_unordered(analyse_block, jobs), key=lambda r: r["j"])
    log(f"efm: {len(res)} blocks analysed in {time.time() - t:.0f} s with {workers} workers")
    # the primal equations, taken out as the normalization: -b' = sum of the blocks' contributions
    tot = [mp.fsum(mpf(r["primal"][i]) for r in res) for i in range(len(n))]
    lhs = reshuffled(tot, n, i0)[1:]
    b = reshuffled([mpf(v) for v in pmp["objective"]], n, i0)[1:]
    scale = max(abs(v) for v in b) or 1
    check = max(abs(lv + bv) for lv, bv in zip(lhs, b)) / scale
    check_other = max(abs(lv - bv) for lv, bv in zip(lhs, b)) / scale
    return {"blocks": res, "pmp": pmp, "out": {k: v for k, v in out.items() if k not in ("y", "x_files")},
            "out_files": [str(out_dir / f) for f in ("out.txt", "y.txt")] + list(map(str, out["x_files"])),
            "dps": dps, "bits": bits, "primal_check": mpmath.nstr(check, dps + 5),
            "primal_check_other_sign": mpmath.nstr(check_other, dps + 5)}


def spectrum_candidates(path: Path, nblocks: int) -> list:
    """The spectrum program's output (one entry per block, in order): the x of every zero it lists."""
    data = json.loads(path.read_text())
    if len(data) != nblocks:
        raise ValueError(f"{path}: {len(data)} blocks, the PMP has {nblocks}")
    return [[z["zero"] for z in b["zeros"]] for b in data]


def matrix_strings(matrix, digits):
    return [[mpmath.nstr(v, digits) for v in row] for row in matrix.tolist()]


def amplitudes(root, prefactor):
    """One row per retained OPE vector; their outer products give the spectral weight in this normalization."""
    vectors = mp.matrix(root["components"]) / mp.sqrt(prefactor)
    return vectors, vectors.T * vectors


def tables(result: dict, model: dict, x: dict, z=Z_DEFAULT) -> dict:
    """The spectrum per (channel, spin) at each threshold (rows_by_z; rows: the main one's): operators with Delta,
    its matrix, lambda in the model's block normalization and in C1's, d/d'', the thresholds it appears at, class
    and flags."""
    d = model.get("dimension", 3)
    gap = mpf(result["out"]["dualityGap"])
    names = {c["name"].replace("+", "p").replace("-", "m"): c for c in model.get("channels", [])}
    main = z[0]
    blocks = result["blocks"]
    parts = result["pmp"]["blocks"]
    operators = [{t: {r["x"]: r for r in b["fits"][t]["roots"] if r["status"] == "operator"} for t in z}
                 for b in blocks]
    ext = []
    for b, blk, roots in zip(blocks, parts, operators):
        if blk["label"] is None and b["fixed"] and roots[main]:
            fixed_roots = []
            for r in roots[main].values():
                vectors, matrix = amplitudes(r, mpf(b["chi_at"][r["x"]]))
                fixed_roots.append({"x": r["x"], "rank": r["rank"], "matrix": matrix_strings(matrix, 30),
                                    "components": matrix_strings(vectors, 30)})
            ext.append({"part": Path(blk["file"]).name, "roots": fixed_roots})
    unlocalized = [{"j": b["j"], "part": Path(blk["file"]).name}
                   for b, blk in zip(blocks, parts) if b["unlocalized"]]
    rows_by_z = {}
    for zz in z:
        rows = []
        for b, blk, roots in zip(blocks, parts, operators):
            label = blk["label"]
            if label is None:
                continue
            ch = names.get(label["channel"], {"name": label["channel"]})
            shift = shift_of(label, d)
            for r in roots[zz].values():
                xv = mpf(r["x"])
                # the block's own prefactor: a continuum part's damped rational is written with its base divided by
                # 4 (bootstrap-bounds' divideBaseBy4, the numerator unchanged), so the block is 4^x times it
                chi = mpf(b["chi_at"][r["x"]]) * (mpf(4) ** xv if label["kind"] == "continuum" else 1)
                ratio = mpf(b["ratios"][r["x"]]) if r["x"] in b["ratios"] else (
                    mpf(b["zero_ratio"]) if xv == 0 and b["zero_ratio"] is not None else None)
                c1 = abs(c1_factor(d, label["spin"]))
                lam, matrix = amplitudes(r, chi)
                flags = (["x=0"] if xv == 0 and label["kind"] == "continuum" else []) + (["rank>1"] if r["rank"] > 1 else [])
                delta_rel, ope_rel = reliability(ratio)
                rows.append({
                    "delta_reliability": delta_rel, "ope_reliability": ope_rel,
                    "channel": ch["name"], "spin": label["spin"], "basis": ch.get("basis"),
                    "delta": mpmath.nstr(shift + xv, 20), "x": r["x"],
                    "ratio": mpmath.nstr(ratio, 4) if ratio is not None else None,
                    "thresholds": [t for t in z if r["x"] in roots[t]],
                    "class": root_class(ratio, gap, xv) if gap > mpf(GAP_FINAL) else "real",
                    "flags": flags, "rank": r["rank"],
                    "M": matrix_strings(matrix, 20), "M_c1": matrix_strings(matrix / c1, 20),
                    "lambda": matrix_strings(lam, 20), "lambda_c1": matrix_strings(lam / mp.sqrt(c1), 20),
                    "eigenvalues": [mpmath.nstr(mp.fdot(row, row), 12) for row in lam.tolist()]
                                   + ["0.0"] * (matrix.rows - lam.rows)})
        rows_by_z[zz] = rows
    rows = rows_by_z[main]
    same = all(roots[main].keys() == roots[zz].keys() for roots in operators for zz in z)
    hist = {}
    for b in blocks:          # positive minima by decade
        for _, r in b["candidates"]:
            ratio = float(r)
            k = math.floor(math.log10(ratio)) if ratio > 0 else -99
            hist[k] = hist.get(k, 0) + 1
    cls = gap_class(gap)
    if cls == "final" and not same:     # the gap's rule is from runs where the thresholds then agreed
        cls = "provisional (gap small enough, but the thresholds disagree)"
    issues = []
    if not any(abs(mpf(result[key])) <= mpf(PRIMAL_TOLERANCE)
               for key in ("primal_check", "primal_check_other_sign")):
        issues.append("primal equations fail for both signs")
    for b in blocks:
        limit = mpf(SUPPORT_TOLERANCE) * mpf(b["xs_norm"])
        if not b["fixed"] and not all(mpf(b["fits"][main][k]) <= limit for k in ("err_full", "err_spectrum")):
            issues.append(f"block {b['j']}: unexplained primal support")
    if issues:
        cls = "incomplete"
    return {"gap": result["out"]["dualityGap"], "class": cls, "thresholds_agree": same, "issues": issues,
            "ratio_decades": dict(sorted(hist.items())), "rows": rows, "rows_by_z": rows_by_z, "fixed": ext,
            "unlocalized": unlocalized, "stress": stress_checks(rows, model, x, d)}


def stress_checks(rows: list, model: dict, x: dict, d) -> list:
    """Ward identity at a spin-2 zero at Delta = d whose basis is all pairs (a a): M_aa / Delta_a^2 equal for
    every a, and c of M ~ c w w^T, w = (Delta_a), by least squares; in the C1 normalization."""
    ext = {e["name"]: x.get(e["delta"]) for e in model.get("externals", [])}
    out = []
    for r in rows:
        basis = r.get("basis") or []
        pairs = [b.split() for b in basis]
        if r["spin"] != 2 or abs(mpf(r["delta"]) - d) > mpf("1e-8") or not pairs or \
                any(len(p) != 2 or p[0] != p[1] or ext.get(p[0]) is None for p in pairs):
            continue
        w = [mpf(ext[p[0]]) for p in pairs]
        M = [[mpf(v) for v in row] for row in r["M_c1"]]
        ratios = [M[i][i] / w[i] ** 2 for i in range(len(w))]
        ww = sum(v * v for v in w)
        c = sum(w[i] * M[i][j] * w[j] for i in range(len(w)) for j in range(len(w))) / ww ** 2
        out.append({"channel": r["channel"], "delta": r["delta"],
                    "ratios": {basis[i]: mpmath.nstr(ratios[i], 8) for i in range(len(w))},
                    "spread": mpmath.nstr((max(ratios) - min(ratios)) / (sum(ratios) / len(ratios)), 3),
                    "ward_c": mpmath.nstr(c, 8)})
    return out


def run(site, node, pmp_dir: Path, out_dir: Path, dest: Path, model: dict, x: dict, z=Z_DEFAULT,
        rank_factor=RANK_FACTOR, stage: str = "endpoint", log=print, *, call: dict = None, solver=None) -> dict:
    """The EFM of one solution into dest: the spectrum program for the candidates (the whole node), the analysis
    (a worker per core), spectrum.json and spectrum.md. For an automatic stage, call is the Skydive record,
    original center list, precision and gap supplied by the driver that ran the solve."""
    from . import execute

    out = read_out(out_dir, solver)
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pmp = read_pmp(pmp_dir)        # the step's own parts (or endpoint/'s copies): nothing is generated again
    bits = pmp["precision"] or 1024
    if call is not None:
        if (pmp["precision"], out.get("dualityGap"), out.get("terminateReason")) != (
                call["precision"], call["gap"], call["reason"]):
            raise ValueError(f"{pmp_dir} and {out_dir}: expected {call['precision']} bits, {call['reason']}, "
                             f"gap {call['gap']}; got {pmp['precision']} bits, {out.get('terminateReason')}, "
                             f"gap {out.get('dualityGap')}")
    cand_file = dest / "minima.json"
    t = time.time()
    seconds = {"read pmp": round(t - t0, 1)}
    if cand_file.exists():      # an earlier call's minima of the same solution (dest is the solution's)
        log(f"efm: minima from {cand_file} (kept from an earlier call)")
    else:
        manifest = local_manifest(pmp_dir, dest, pmp["parts"])
        argv = [getattr(site, "spectrum", None) or "spectrum_3.0sky", "-i", manifest, "--solution",
                out_dir, "--threshold", HUGE_THRESHOLD, "--precision", bits, "--lambda", 0, "-o", cand_file]
        procs = max(1, min(node.cores, len(pmp["blocks"])))
        code = execute.launch(site, node, argv, procs, 1, node.mem_mb - site.driver_reserve_mb, True,
                              dest / "spectrum", hosts=node.solo()).wait()
        if code != 0 or not cand_file.exists():
            raise execute.StepFailed(f"the spectrum program failed (exit {code}), see {dest / 'spectrum.err'}")
        log(f"efm: minima from the spectrum program in {time.time() - t:.0f} s ({procs} processes)")
    seconds["minima"] = round(time.time() - t, 1)
    cands = spectrum_candidates(cand_file, len(pmp["blocks"]))
    t = time.time()
    res = analyse(pmp_dir, out_dir, cands, node.cores, z, rank_factor, log=log, pmp=pmp, out=out)
    seconds["analysis"] = round(time.time() - t, 1)
    t_ = tables(res, model, x, list(z))
    solve = {**(call or {}), "coords": list(x), "x": list(x.values()), "pmp_nsv": str(pmp_dir / "pmp.nsv"),
             "parts": pmp["parts"], "out_files": res["out_files"], "precision": pmp["precision"], "gap": t_["gap"]}
    meta = {"stage": stage, "pmp": str(pmp_dir), "solution": str(out_dir), "precision (bits)": bits,
            "working digits": res["dps"], "terminateReason": res["out"].get("terminateReason"),
            "primalObjective": res["out"].get("primalObjective", "")[:24],
            "dualObjective": res["out"].get("dualObjective", "")[:24],
            "primal check (-b')": res["primal_check"], "primal check (+b')": res["primal_check_other_sign"],
            "thresholds": list(z), "rank_factor": rank_factor, "seconds": seconds, "solve": solve}
    pending = dest / "spectrum.json.new"
    pending.write_text(json.dumps({"meta": meta, **t_, "blocks": [
        {k: v for k, v in b.items() if k != "primal"} for b in res["blocks"]]}, indent=1) + "\n")
    (dest / "spectrum.md").write_text(markdown(t_, meta))
    pending.replace(dest / "spectrum.json")
    seconds["total"] = round(time.time() - t0, 1)
    log(f"efm: {seconds}; {len(t_['rows'])} zeros, gap {t_['gap'][:10]} ({t_['class']}), thresholds agree "
        f"{t_['thresholds_agree']}, primal check {res['primal_check']} -> {dest}")
    return {"meta": meta, **t_}


def markdown(t: dict, meta: dict, dmax: float = 8.0) -> str:
    """spectrum.md: the header and, per (channel, spin), the zeros below dmax (C1 normalization)."""
    lines = [f"# EFM spectrum ({meta.get('stage', '')})", ""]
    for k, v in meta.items():
        lines.append(f"- {k}: {v}")
    lines += [f"- duality gap: {t['gap']} ({t['class']})",
              f"- thresholds agree: {t['thresholds_agree']}",
              f"- d/d'' of every positive minimum, count per decade: {t['ratio_decades']}", ""]
    if t.get("issues"):
        lines += ["## Incomplete reconstruction", "", *(f"- {issue}" for issue in t["issues"]), ""]
    if t["stress"]:
        lines += ["## Ward identity at spin 2, Delta = d (C1 normalization)", ""]
        for s in t["stress"]:
            lines.append(f"- {s['channel']} Delta {s['delta']}: M_aa/Delta_a^2 {s['ratios']}, relative spread "
                         f"{s['spread']}, c = {s['ward_c']}")
        lines.append("")
    if t["fixed"]:
        lines += ["## Fixed blocks (scalar amplitude: the square of the fixed OPE vector's overall scale)", ""]
        for f in t["fixed"]:
            lines.append(f"- {f['part']}: " + "; ".join(f"x={r['x'][:12]} M={r['matrix']}" for r in f["roots"]))
        lines.append("")
    if t["unlocalized"]:
        lines += ["## Unlocalized continuum candidates", "",
                  "The determinant vanishes throughout these blocks. The trial matrices and residuals are in "
                  "`spectrum.json` under `blocks`.", ""]
        lines += [f"- Block {b['j']} (`{b['part']}`)" for b in t["unlocalized"]] + [""]
    lines += ["## Zeros (Delta < %g)" % dmax, "",
              "| channel | spin | Delta | d/d'' | Delta / OPE reliable | flags | diag M (C1) | leading lambda (C1) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in sorted(t["rows"], key=lambda r: (r["channel"], r["spin"], mpf(r["delta"]))):
        if mpf(r["delta"]) >= dmax:
            continue
        diag = ", ".join(mpmath.nstr(mpf(r["M_c1"][i][i]), 8) for i in range(len(r["M_c1"])))
        lead = ", ".join(mpmath.nstr(mpf(v), 8) for v in r["lambda_c1"][0]) if r["lambda_c1"] else ""
        lines.append(f"| {r['channel']} | {r['spin']} | {mpmath.nstr(mpf(r['delta']), 12)} | {r['ratio']} | "
                     f"{r['delta_reliability']} / {r['ope_reliability']} | {' '.join(r['flags'])} | {diag} | {lead} |")
    return "\n".join(lines) + "\n"
