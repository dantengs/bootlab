# The 3D O(2) Σ-navigator experiment

[中文](README.zh-CN.md) · [Results and checks](VALIDATION.md) · [Single-μ kernels](../sdpx_skydive/README.md)

**Special thanks to Yongjun Xu** for the paper
[SDPX.rs: A High-Precision Conic Solver in Rust for the Numerical Bootstrap](https://arxiv.org/pdf/2612.33256)
(arXiv:2612.33256) and for releasing [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563).
Section 4.6 and Appendix B describe the Ising benchmark with sampled updates, warm starts, tangent prediction and normal correction. The O(2) equations, parameters and measurements here belong to the BootLab adaptation.

The [BibTeX file](references.bib) includes the paper and the [upstream software entry](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563#citation-and-attribution).
The Σ-navigator method follows [Reehorst et al.](https://arxiv.org/abs/2104.09518).
The patches target the [Ising benchmark](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/benchmarks/pmp_ising3d/ising3d_navigator_rs).
The solver and arithmetic crates use [Apache-2.0](LICENSE-SDPX). The external converter crate
[`sdpx-pmp` uses MIT](https://github.com/yongjunx23-del/SDPX.rs/blob/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/crates/pmp/LICENSE).

The same finite mixed-correlator problem supports two independent paths.

- `bootlab navigator` calls the experimental [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563) benchmark. Each evaluation solves a semidefinite program (SDP). A search can warm-start from a previous solution. Each separate `point` command starts cold.
- `bootlab run` uses [Skydive](https://arxiv.org/abs/2307.13046) with one barrier parameter μ. SDPX generates the sampled data for a center and two positive perturbations. BootLab converts these data to SDPB inputs. The usual driver and `dynamical_sdp` retain the interior-point state, external moves, checkpoints and resume logic.

[Single-node memory transfer and end-to-end timings](TRANSPORT.md) covers the optional direct path. The file path remains the default.

For the sampled Skydive path, [one MPI session per Run](RESIDENT.md) can keep
the solver processes alive and reuse the interior-point variables between calls.
It also supports an explicit checkpoint interval in external steps.

For arbitrary named coordinates and the scalar PMP adapter, see [Standalone Navigator](../../docs/en/navigator.md). This page describes the compiled O(2) program.

## Use the prebuilt program

After [installing r9](../../docs/en/image-r9.md), run the following in the checkout and skip the source build section.

```bash
export PYTHONPATH="$PWD/src"
export PATH="$PWD/python/bin:$PATH"
nav="$PWD/sdpx/bin/sdpx-o2"
digest=$(awk '$2=="bin/sdpx-o2" {print $1}' sdpx/MANIFEST)
```

## Build the host program

Run from a BootLab checkout on Linux. Use Python 3.12+, Git, Rust/Cargo, a C toolchain for GMP and MPFR, and OpenBLAS development files. Set `OPENBLAS_LIB_DIR` for a nonstandard OpenBLAS location. The build and runtime libraries must be compatible with the compute host.

```bash
export PYTHONPATH="$PWD/src"
up="$HOME/src/SDPX.rs"
nav="$HOME/bin/sdpx-o2"
pin=7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563
mkdir -p "$(dirname "$up")" "$(dirname "$nav")"
git clone https://github.com/yongjunx23-del/SDPX.rs.git "$up"
git -C "$up" checkout --detach "$pin"
(cd "$up" && cargo fetch --locked)
bash tools/sdpx_navigator/build.sh "$up" "$nav"
digest=$(sha256sum "$nav" | cut -d' ' -f1)
```

With the Git object and dependencies already cached, start at the build command. The script exports that object to a temporary directory, checks the notices, applies [the O(2) patch](o2.patch) and [the scalar generator patch](stream.patch), includes [the Linux data bridge](skydive.rs), builds offline against the lock file and refuses to replace an existing output. Keep the SHA-256 from the reviewed build for later runs. This leaves the SDPX solver library and the BootLab image unchanged.

## Run the direct navigator

Use a compute allocation with one process and enough CPUs for the requested threads. Each command needs a fresh output directory. This example uses Bash.

```bash
cmd=(python3 -m bootlab.cli navigator)
opts=(--program "$nav" --sha256 "$digest" --threads 24)
"${cmd[@]}" point  "${opts[@]}" --output mixed
"${cmd[@]}" point  "${opts[@]}" --vector-only --output vector
"${cmd[@]}" check  "${opts[@]}" --output gradient
"${cmd[@]}" center "${opts[@]}" --output center
"${cmd[@]}" slice  "${opts[@]}" --output upper
"${cmd[@]}" slice  "${opts[@]}" --singlet 1.50 --outside 1.49 --output lower
"${cmd[@]}" slice  "${opts[@]}" --vector-only --output vector-upper
"${cmd[@]}" panels "${opts[@]}" --output panels
```

- `point` uses `--phi 0.519088 --singlet 1.51136` by default. These are the dimensions Δφ and Δs of the vector and lowest singlet scalar. The domain is 1/2 < Δφ < Δs < 3. When Δs − Δφ is 1/2, 1, 3/2 or 2, the mixed radial recursion keeps the zero residues to use the same denominator and sampling rule as at neighboring points.
- `center` uses a BFGS quasi-Newton search from (0.515, 1.508). `used_reference` records any fallback to the reference point. `Interior` means the endpoint has a negative witness. Its gradient can still be nonzero.
- [`left`](#minimize-delta-phi-from-one-interior-point) minimizes Δφ with Δs free from one verified interior point.
- `slice` fixes Δφ and uses safeguarded Newton steps from an inside `--singlet` to an outside `--outside` on either side (default 1.72). Both final endpoints have sign checks. A bracket locates an observed sign change. It establishes neither uniqueness nor a closed island.
- `check` compares analytic derivatives to fixed-solution differences and four reoptimized solves. `taylor` halves displacements on both axes to test the first-order Taylor remainder. `profile` replays five fixed points. A failed check exits nonzero and preserves the raw report.
- `panels` generates `point/{c,plus_0,plus_1}` in the format used by the [single-point benchmark](../sdpx_skydive/bench.py). Use `--weights tools/sdpx_skydive/weights/L11.txt` with that benchmark. Each displacement is 10⁻³⁰ in the coordinate order above. No optimization runs in this mode.

`run.json` contains the request, executable digest, file hashes, timing and verification outcome. The native `result.json` retains the evaluation history, retries, residuals and sign tests. Point solves also keep `input.sdpxb`, its metadata and `solution.json`. Add `--strict` to tighten a cold point solve. `point` and `left` read decimal strings. The contour, center, slice and replay drivers use binary64 outer coordinates. For an independent solve reuse the full strings in `history[i].point`.

Reproduce the 18 experiments with eight independent cold comparisons. The second command checks the archived files and reports offline.

```bash
python3 tools/sdpx_navigator/reproduce.py "${opts[@]}" --output suite
python3 tools/sdpx_navigator/reproduce.py --verify --output suite
```

## Minimize Delta phi from one interior point

`left` minimizes Δφ subject to N(Δφ, Δs) ≤ 0. The singlet dimension Δs is free. This single command includes the search and all four cold checks. It uses one multithreaded SDPX process at a time, with no MPI, Skydive or contour tracing. Use a new output directory.

For an installed site called `experiment`, set `program` and `sha256` in `[generators.sdpx-o2]` in the site's `site.toml`. On a node with 32 allocated cores run

```bash
bin/bootlab navigator left --site experiment --lambda 19 --threads 32 \
  --phi 0.519088 --singlet 1.51136 --output minimum19
```

Read `minimum19/run.json`. A successful search has `verified=true`, `summary.status="LeftBoundaryEstimate"` and `summary.point=[Δφ, Δs]`. The following example runs from a checkout at Λ = 11 with the executable built above. The second command is an optional offline check.

```bash
python3 -m bootlab.cli navigator left --program "$nav" --sha256 "$digest" \
  --phi 0.519088 --singlet 1.51136 --lambda 11 --threads 24 --output left11
python3 tools/sdpx_navigator/check_left.py left11
```

Supply both starting coordinates or omit both to use the values above. The first solve must independently verify N < 0. A failed start stops the search. The command reads no saved contour, Skydive endpoint or outside point. Use `--lambda 19` and a fresh directory for the larger truncation.

[BootLab's constrained BFGS search](../../src/bootlab/sdpx_left.py) follows [Reehorst et al., §6.1, Algorithm 2](https://arxiv.org/pdf/2104.09518#page=38) with direction (−1, 0). BFGS uses successive gradients to estimate the inverse Hessian of N. The optimizer eliminates the singlet displacement from the local quadratic model and selects the smaller Δφ root. If the model has no zero, the next trial is its minimum. Trials are limited to two scaled chart units. If N at the trial exceeds twice the previous |N|, a safeguarded cubic interpolation shortens the step.

At a nonstationary start the long axis of the initial inverse Hessian follows the tangent to the local level set. The normal length scale is one quarter of the short chart scale. A zero initial gradient keeps the original chart axes and scales. These choices initialize BFGS and leave both coordinates free.

Python uses 80 decimal digits for the external moves. One [SDPX.rs](https://arxiv.org/pdf/2612.33256) process reuses the sampled solver between evaluations, with direct 512-bit recursion, gap tolerance 10⁻²⁴ and feasibility tolerance 10⁻³¹. The offline command replays all proposals, including rejected trials, against the recorded responses and checks the hashes and probe files. It launches no solver.

For g = ∇N the stopping tests require gφ < 0, |gₛ| ≤ 10⁻¹⁰ and |gₛ/gφ| ≤ 10⁻⁸. Both primal and dual estimates must satisfy |N| ≤ 10⁻¹⁶ and |N/gφ| ≤ 10⁻¹³. Four new cold solves then test the local geometry.

| Displacement from the estimate | Required outcome |
| --- | --- |
| Δφ − 10⁻⁸, fixed Δs | Outside, positive witness |
| Δφ + 10⁻⁸, fixed Δs | Inside, negative witness |
| Δs − 10⁻⁵ and Δs + 10⁻⁵, fixed Δφ | Both outside, with negative and positive singlet derivatives respectively |

In `run.json`, `summary.point` is a numerical `LeftBoundaryEstimate` and can have a tiny positive N. For a verified interior point use `summary.probes.inside.point`. The probe signs and local curvature test give evidence for a local minimum at this truncation. Other components or minima may exist. `summary.path` indexes accepted iterates in `result.json` from zero. Counts and `search_seconds` refer to the search. The four separate probe reports and the whole invocation's `wall_seconds` include the cost of verification.

### Measured left searches

Each run started at (0.519088, 1.51136) on a shared AMD EPYC 9755 node. The ranges span two runs per cutoff. Within each pair the trial coordinates, acceptance decisions, solve histories and four probe histories agreed after removing timings. Search evaluations include the initial solve and rejected trials. The last column includes all four probes and command overhead.

| Λ | Cores | Δφ estimate | Free Δs | Steps / evaluations | Search iterations | Search (s) | Total (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 24 | 0.516956844254 | 1.476536176946 | 14 / 22 | 1,251 | 137.89–155.45 | 224.16–251.10 |
| 19 | 32 | 0.518315580505 | 1.499399878040 | 15 / 19 | 1,597 | 797.01–916.50 | 1,433.73–1,656.62 |

The final (N, ∂N/∂Δs) was (−3.11 × 10⁻²⁸, −2.11 × 10⁻¹⁵) at Λ = 11 and (+1.69 × 10⁻²⁴, −3.75 × 10⁻¹⁴) at Λ = 19. At Λ = 11 the absolute differences from the independent [Skydive endpoint](VALIDATION.md#complete-single-μ-search) were 1.04 × 10⁻¹⁶ in Δφ and 1.71 × 10⁻¹⁵ in Δs.

As a separate check we started cold at each estimate with gap and feasibility tolerances 10⁻²⁷ and 10⁻³⁴. Four additional solves per cutoff gave centered gradient differences at displacements 10⁻⁸ and 10⁻⁹ for Λ = 11 and 19 respectively. The relative errors were 5.11 × 10⁻⁷ and 6.23 × 10⁻⁸. The two singlet probes gave positive local curvature estimates for Δφ as a function of Δs in both cases. These checks measure numerical consistency at fixed truncation.

## Follow a boundary

This separate command samples a contour. The Λ = 19 examples give settings for exploratory scans. The measured left endpoints and slice brackets do not establish a closed loop.

Use the same pinned program or a site's registered one. [Tracing and verification](TRACE.md) covers the prediction policies, tracing from a known point, open segments, independent cold sign comparisons and measurements.

```bash
"${cmd[@]}" trace "${opts[@]}" --prediction relaxed --output trace
python3 tools/sdpx_navigator/check_trace.py trace
```

The mixed example exits the requested window with an open arc. Use [`--wide` in both directions](TRACE.md#run-a-trace) to continue beyond the default Δφ limit. A `DomainEdge` result is still open. Check `closed` and `status` before interpreting a verified result.

## Use the mixed model with Skydive

Add this table to the `site.toml` of a separate site. For the accelerated kernels, add it to a copy of the base site **before** [registering](../sdpx_skydive/README.md#register-a-dedicated-site) separate `off` and `next` sites. Editing a registered site invalidates the registration receipt.

```toml
[generators.sdpx-o2]
program = "/absolute/path/to/sdpx-o2"
sha256 = "REPLACE_WITH_BUILD_SHA256"
transport = "files"  # or "memory" with the matching patched solver
```

Select the site in `bootlab.toml`. Run on allocated compute resources. The left search moves toward smaller Δφ once inside, letting Δs vary. To compare two kernel modes set `block_timings` in each card's `[skydive]` table to the same absolute path to [the 34 block costs](../sdpx_skydive/weights/L11.txt). Start each run in a separate directory.

```bash
site_name=$(python3 -c 'from bootlab.execute import site_name; print(site_name({}))')
python3 -m bootlab.cli navigator point --site "$site_name" --threads 24 --output site-point
python3 -m bootlab.cli run examples/o2-sdpx/run-left.toml
# To resume an interrupted run
python3 -m bootlab.cli resume "$run_dir"
# After convergence
python3 tools/sdpx_skydive/audit.py "$run_dir/endpoint/sdp/c" "$run_dir/endpoint/out"
```

[The original small box](../../examples/o2-sdpx/run-single-mu.toml) reproduces the first-update benchmark parameters. Free minimization exits this box. Use [the left search](../../examples/o2-sdpx/run-left.toml) for a converged example. A sampled endpoint contains the SDP for audit. It lacks the polynomial input needed for extremal functional method (EFM) spectra. The Skydive adapter accepts the fixed mixed model, Λ = 11, 512 bits and two coordinate perturbations.

## Conventions and scope

The patch implements the N = 2 specialization of [Kos et al.](https://arxiv.org/abs/1504.07997) with external φ and s. The reference coordinates come from [Chester et al.](https://arxiv.org/abs/1912.03324). The singlet S and traceless symmetric T have even spins, the antisymmetric A odd spins and the vector V all spins. Operators of spin ℓ > 0 start at ℓ + 1. S and V have the isolated scalars s and φ respectively, then scalar continua from 3. The T scalar starts at 1/2. The shared operator product coefficient obeys λφφs = λφsφ. The ratio λsss/λφφs is free in the positive semidefinite relaxation. `--vector-only` keeps only the φ four-point function with the exchanged s.

Λ bounds the derivative order m + 2n. At Λ = 11 the radial cutoff is 14 and the maximum spin is 12. The Σ weights use the anchor (0.515, 1.508) and shifts 0.05, 0.4, 1.5, 4, 10 and 22. Interpolation and lower-precision cruising are off by default. Trace offers both for predictions. The direct command also exposes the upstream cutoffs 19 and 27. The [independent slice checks](TRACE.md#independent-slice-checks) include Λ = 19, with radial cutoff 20 and maximum spin 24. The end-to-end checks do not cover Λ = 27.

A negative feasible primal upper bound supports allowance. A positive feasible dual lower bound supports exclusion. The two correlator systems have different Σ normalizations. Verification checks numerical receipts and recomputes point complementarity. It does not independently reconstruct every positivity proof or bound physical truncation errors. See the [SDPX license](LICENSE-SDPX) and [notice](NOTICE-SDPX).
