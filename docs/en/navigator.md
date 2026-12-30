# Standalone Navigator

[中文](../zh/navigator.md) · [Models, spectra and objectives](interfaces.md#3-physics-layer) · [Original O(2) commands](../../tools/sdpx_navigator/README.md)

`bootlab navigate` searches the negative region and zero set of a scalar function $N(p)$ for a given spectrum and truncation. The entries of $p$ are named physical coordinates. The convention is $N<0$ on the allowed side and $N>0$ on the excluded side. Each evaluation solves a semidefinite program (SDP). `bootlab run` and `bootlab navigator` retain their existing algorithms, cards and output formats.

- For a scalar `bt-model/2` model with Σ or generalized free field (GFF) normalization, start from the [Ising card](../../examples/ising/navigate.toml).
- For another type of model, implement the [Python interface](#adding-a-model-in-python). This [four-dimensional ellipsoid](../../examples/navigator/ellipsoid.py) checks a known extremum and a fixed slice without an SDP solver.

```bash
PYTHONPATH="$PWD/src" python3 examples/navigator/ellipsoid.py
```

## Build and run

Follow the [quick start](../../README.md#quick-start) to install BootLab and configure a site with a scalar generator. Use Bash from a BootLab checkout on Linux. The host needs Python 3.12+, Git, Rust/Cargo, a C toolchain for GMP and MPFR and OpenBLAS development files. For a custom OpenBLAS installation, set `OPENBLAS_LIB_DIR` and make the matching library available on compute nodes.

```bash
pin=7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563
up="$HOME/src/SDPX.rs"
solver="$HOME/bin/bootlab-model-512"
mkdir -p "$(dirname "$up")" "$(dirname "$solver")"
git clone https://github.com/yongjunx23-del/SDPX.rs.git "$up"
git -C "$up" checkout --detach "$pin"
(cd "$up" && cargo fetch --locked)
bash tools/sdpx_navigator/build-model.sh "$up" "$solver" 512
digest=$(sha256sum "$solver" | cut -d' ' -f1)
```

With the Git object and locked dependencies already cached, start at the build command. The script builds offline in a temporary directory and refuses to replace a file. Save the digest from the trusted build for subsequent runs. Match the build precision to `solver_precision`. The script accepts multiples of 64 from 128 to 2048 bits. These examples use 512 bits. `block_precision` controls the separate conformal block calculation.

Use one driver process on a single node. Replace `example` with your configured site and keep `--threads` within the allocated physical cores. The generator uses the allocation recognized by the site. Choose output paths visible to the image and a new directory per command. The commands are independent except that `verify` needs an existing successful run.

The scalar generator writes concurrent `timing` and `workers` logs in a temporary directory. Set `TMPDIR` to writable node-local space. Apptainer must support subdirectory binds. Avoid commas and colons in temporary and output paths. The driver saves the logs to `generate.tar.gz` in each batch directory, including available logs if the generator returns an error. Physics inputs, matrices and solver records stay in the output directory.

```bash
site=example
common=(--site "$site" --program "$solver" --sha256 "$digest" --threads 16)
card=examples/ising/navigate.toml
bin/bootlab navigate point "$card" "${common[@]}" --output point
bin/bootlab navigate interior "$card" "${common[@]}" --output inside \
    --start deltaSig=0.519 deltaEps=1.4 theta=0.956
bin/bootlab navigate slice "$card" "${common[@]}" --output ray \
    --direction deltaSig=-1 deltaEps=2 theta=-4 --step 0.1
bin/bootlab navigate extremum "$card" "${common[@]}" --output left --axis deltaSig
bin/bootlab navigate extremum "$card" "${common[@]}" --output support --maximize \
    --direction deltaSig=-1 deltaEps=0.05 theta=-0.012
bin/bootlab navigate trace "$card" "${common[@]}" --output arc \
    --plane deltaSig deltaEps --direction deltaSig=-1 --segments 2 --step 0.08
bin/bootlab navigate verify "$card" "${common[@]}" --source ray --output ray-check
```

| Command | Calculation |
|---|---|
| `point` | Compute $N$, the physical gradient and the side. The side is `unresolved` if either solve has an ambiguous sign or the initial and cold solves disagree on the sign. |
| `interior` | Start on either side and use a quasi-Newton search (BFGS) with backtracking to find a checked point with $N<0$. |
| `slice` | Start inside and find an outward transverse crossing on $p=p_0+t d$, $t>0$, using bracketing and safeguarded Newton steps. |
| `extremum` | Find an interior point if necessary, then locally minimize $a\cdot p$ on $N=0$. Use `--maximize` for a maximum. All free coordinates participate. |
| `trace` | Start at a ray crossing in the chosen plane. Predict along the tangent and correct along the normal. Other coordinates stay fixed at the seed throughout, including differences and checks. |
| `verify` | Re-solve from cold at the saved candidates and check settings, history digest and numerical conditions. This skips the optimization. |

`--start` can override a subset of seed coordinates. `--axis x` means `--direction x=1`. A direction describes physical displacements for a ray or trace and coefficients of the linear objective for an extremum. Missing components are zero. Thus `extremum --axis deltaSig` lets `deltaEps` and `theta` vary, while `slice --axis deltaSig` holds both fixed. Internally $u_i=(p_i-p_{0i})/s_i$, so ray components scale as $d_i/s_i$ and objective coefficients as $a_i s_i$. `--step` is the initial ray step and maximum predictor step in these scaled coordinates.

`--plane X Y` sets the oriented plane. `--reverse` reverses the trace. `--segments n` returns the starting crossing and n more points by default. With `--close`, n becomes a limit. The trace must return to the initial section with matching orientation and correct to the same root or the command fails. Multiple crossings and local extrema can exist. A short arc gives evidence only for the sampled section. First crossings, global optimality and completeness of an island require separate analysis.

## Configure another card

1. Point `[inputs]` to the existing model, spectrum and objective. Keep BootLab's exact expressions and normalization conventions. Set the cutoff, block preset, optional explicit spins and both precisions in `[numerics]`. List free `[coords].names` in model order followed by any new spectrum parameters. Fix model variables in `[coords.fixed]` if needed.
2. In `[navigator.axes]` give each free axis a `start`, open `lower` and `upper` bounds, typical variation `scale` and physical difference `step`. Quote decimal values. Leave room for two-sided stencils and probes. Include any additional physical limits of the generator's expressions in the domain.
3. In `[navigator.sdpx]` select `gradient = "envelope"` or `"difference"`. The former holds the central solution $(x,z)$ fixed and takes centered differences of $c_0+q^T x+z^T(Ax-b)$. Here $c_0$ is the objective offset after eliminating the normalization and $q,A,b$ come from the resampled SDP at each perturbation. The pivot, cone layout and constraint order must stay stable. Use `"difference"` to solve every perturbed problem independently when that assumption is unsafe.
4. Set `gap`, `feasibility` and `max_iter`. The checks cover the original objective gap, complementarity and both relative and absolute primal and dual residuals. SDPX's internal absolute gap defaults to `gap`. An explicit `inner_gap` can tighten it. The relative gap tolerance is zero and the internal feasibility threshold tightens with the data scale. A `Solved` result failing the original equations can trigger one tighter, fresh solve. Both attempts are recorded.
5. Start with `point` and cross-check signs, normalization, differences and an independent solver at known points. Repeat after changing the cutoff, spectrum or normalization. `[navigator.tolerances]` controls search and verification separately from solver settings.

The [four-coordinate variant](../../examples/ising-gap/navigate.toml) replaces the even-scalar gap in the [spectrum](../../examples/ising-gap/spectrum.toml) with `gapEven`. Run `point` with this card to differentiate the same problem at `gapEven=3` along a fourth direction. Varying this parameter also changes the Σ samples tied to the gap. An extremum on this card lets the gap vary. Keep the original card for a fixed-gap bound.

The [3D Ising example](../../examples/ising/navigate.toml) retains both scalar gaps at 3 and uses Σ normalization at $\Lambda=11$. The angle `theta` in radians sets the direction $(\cos\theta,\sin\theta)$ of $(\lambda_{\sigma\sigma\epsilon},\lambda_{\epsilon\epsilon\epsilon})$. The [fixed-angle example](../../examples/ising-gff/navigate.toml) uses GFF normalization, $\Lambda=5$ and full solution differences. Its values have a different scale.

```bash
bin/bootlab navigate point examples/ising-gff/navigate.toml "${common[@]}" --output gff
```

The [compiled O(2) example](../../examples/o2-sdpx/navigate.toml) reuses the [original build](../../tools/sdpx_navigator/README.md) of `sdpx-o2`. Set `nav` and `o2_digest` to its absolute path and trusted digest. This adapter has its own model checks, fixed precision and relative residual limits. It can reuse state during search. Verification uses a fresh process per point and the original sign witnesses.

```bash
bin/bootlab navigate extremum examples/o2-sdpx/navigate.toml \
    --program "$nav" --sha256 "$o2_digest" --threads 16 --axis Delta_phi --output o2-left
```

## Adding a model in Python

Implement [`bootlab.navigator.Model`](../../src/bootlab/navigator.py) and call `run(model, Task(...), Tolerances(...))`. The search API only needs the standard library. The model owns its equations, normalization, domain, precision and acceptance rules.

- `axes` is an ordered `dict[str, Axis]`. `contains(point)` checks any extra conditions in the open box. Use decimal strings, integers or `Decimal` for inputs.
- `evaluate(points, *, gradient, cold, witness)` returns one `Sample` per point in order. Include the original coordinates, decimal value, nonnegative error estimate, `"Solved"` status, nonempty audit data and optional gradient. Check model constraints, residuals and termination in the provider. Raise on failure. A large penalty value would fabricate a sign.
- With `has_gradient=True` supply the requested physical partials named by `gradient`. An empty tuple requests values only. Use `False` to have the searcher take centered differences. `cold=True` requires fresh solutions. `witness=True` requests the model's sign check as well. Supply a `record=` callback to store evidence. Pass `result["candidates"]` as `candidates=` to a new call for a separate check.

## Acceptance and records

The original checks and `verify` both derive all displacements from the saved physical coordinates. For each candidate the driver re-solves the center and both sides at $h_i$ and $h_i/2$. This alone takes $1+4d$ independent solves for d active coordinates. The center has to repeat within `repeat`. Both step sizes and the search derivative are compared in scaled coordinates using `gradient_abs + gradient_rel * abs(g_fine)`, with a propagated solve uncertainty check. For a boundary, $|N|+\mathrm{noise}$ must be at most both `value` and `position` times the scaled gradient norm. Probes at distance `probe` test opposite signs. For a ray, the test also accounts for transverse displacement when estimating the position error along the ray.

An extremum must pass orientation and relative tangential gradient (`angle`) checks. The code measures tangential curvature including mixed directions at `probe` and half that step. After a conservative shift for propagated solve noise, the two curvature matrices and their Richardson extrapolation must all be positive definite. The tangent tests cost $2d(d-1)$ additional solves. The result records the probes and the three sets of factorization pivots when $d>1$.

For each trace segment the code uses the endpoint tangents to estimate the midpoint of the arc. Two additional cold solves test opposite signs across the estimated midpoint. If this fails, reduce `--step` and check the segment again. These tests help detect jumps between nearby components. Finite samples cannot establish connectivity everywhere.

Outer decimal precision `digits` defaults to 80. `max_evaluations` defaults to 120 search evaluations. Increase it for long arcs. Verification solves are additional.

`request.json` records input and executable digests, normalization, precision, coordinates and task. `history.jsonl` records batches of solves and cumulative time. Card-level constants are in `request.model.fixed` for scalar models. `frozen` lists the other free axes held at their seed for a trace. Numbered directories keep inputs, generator and solver logs. Allow disk space for them. On success `result.json` includes `candidates`, `verified`, frozen axes, closure status and wall time. On failure read `failure.json` and the last numbered directory. `numerically_verified` means the stated tests passed for this finite problem. Error estimates, numerical curvatures and sampled signs provide local evidence with finite precision.

Special thanks to **Yongjun Xu** for [the paper](https://arxiv.org/pdf/2612.33256) and the open-source [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563). The Navigator and the local quadratic model for constrained extrema follow [Reehorst et al.](https://arxiv.org/abs/2104.09518). See [BibTeX](../../tools/sdpx_navigator/references.bib) and the [license and attribution notes](../../tools/sdpx_navigator/README.md).
