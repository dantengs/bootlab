# Follow a zero of the O(2) Σ-navigator

[Build and basic commands](README.md) · [中文说明](README.zh-CN.md) · [Receipt checker](check_trace.py)

This trace adapts the three-dimensional Ising example in [Yongjun Xu, SDPX.rs, §4.6](https://arxiv.org/pdf/2612.33256#page=38) and [Fig. 8](https://arxiv.org/pdf/2612.33256#page=39).
[Appendix B](https://arxiv.org/pdf/2612.33256#page=47) gives the original scan settings.
Special thanks to Yongjun Xu for publishing the paper and the [source code](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/benchmarks/pmp_ising3d/ising3d_navigator_rs).
For the Σ-navigator and O(2) crossing equations see [Reehorst et al.](https://arxiv.org/abs/2104.09518) and [Kos et al.](https://arxiv.org/abs/1504.07997).
The measurements below use BootLab's O(2) adaptation. [BibTeX for the paper, software and methods](references.bib).

The navigator value N depends on Δφ and Δs. In this convention a negative certified primal upper bound supports an allowed point. A positive certified dual lower bound supports an excluded point. The tangent follows the numerical contour N ≈ 0 using the two derivatives of N. The two offset solves provide the sign checks.

## Run a trace

Build the pinned program with this branch's [build.sh](build.sh). In a compute allocation use one process and the requested number of threads. Set `nav` and `digest` to the reviewed executable and its SHA-256. Every output directory must be new.

```bash
export PYTHONPATH="$PWD/src"
cmd=(python3 -m bootlab.cli navigator trace)
opts=(--program "$nav" --sha256 "$digest" --threads 24)
"${cmd[@]}" "${opts[@]}" --output trace --prediction relaxed

# Independent traces from the same interior search, without the local window.
for direction in -1 1; do
  "${cmd[@]}" "${opts[@]}" --prediction relaxed --wide --direction "$direction" --output "wide_${direction}"
  python3 tools/sdpx_navigator/check_trace.py "wide_${direction}"
done

# Optional short cross-check at an independently computed Skydive endpoint.
"${cmd[@]}" "${opts[@]}" --output from-left --direction -1 --arc-steps 3 \
  --phi 0.51695684425377168041465 --singlet 1.476536176945699815077314

# Separate phi-only example, seeded near the upper slice crossing.
"${cmd[@]}" "${opts[@]}" --output vector-arc --vector-only --direction -1 \
  --arc-steps 3 --prediction relaxed --phi 0.519088 --singlet 1.5187952008853944
```

For an existing site, `--site NAME` replaces `--program ... --sha256 ...`. It uses the registered `[generators.sdpx-o2]` executable. A trace runs the SDPX navigator directly. Skydive's MPI process grid and barrier state are independent of this command.

### From one interior point to a full contour

Start with [the constrained search](README.md#minimize-delta-phi-from-one-interior-point). It minimizes Δφ with Δs free. Only a verified result supplies the initial coordinates for the trace. Use the same executable, fields and truncation in both commands. The trace re-evaluates the first point in binary64 scan coordinates.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src"
common=(--program "$nav" --sha256 "$digest" --threads 32 --lambda 19)
python3 -m bootlab.cli navigator left "${common[@]}" --phi 0.519088 --singlet 1.51136 --output left19
seed=$(python3 tools/sdpx_navigator/check_left.py left19 --seed)
read -r phi singlet <<< "$seed"
python3 -m bootlab.cli navigator trace "${common[@]}" --phi "$phi" --singlet "$singlet" \
  --direction -1 --prediction relaxed --wide --output from-left19
python3 tools/sdpx_navigator/check_trace.py from-left19
```

### Starting coordinates and stopping conditions

Without a seed the program searches for an interior point using BFGS (a quasi-Newton method) from (0.515, 1.508), then corrects a ray to the first root. If the search ends with a nonnegative value after at most 14 updates, the code tries the reference coordinates directly. It proceeds only if that solve succeeds with a negative value. The history records this fallback with the tag `reference`. Specifying both coordinates starts near a root and skips BFGS. After scaling the axes using [the native chart](o2.patch), it predicts along the tangent and corrects along the normal. In the default local window the step is at most 0.36 in chart units. `--direction -1` reverses orientation. The seed and search coordinates use binary64, even with 512-bit solves. For a high-precision point evaluation use `navigator point` with decimal strings.

Use `--wide` to follow a branch that leaves the default window. The scan stays in 1/2 < Δφ < Δs < 3 and uses 3 as its default upper Δφ limit. Beyond Δφ = 0.535 the step can grow to 10 chart units, subject to distance from the first point, tangent rotation and correction size. Predicted steps are capped at 0.012 in Δφ and 0.04 in Δs. Each longer step must also pass the displacement and smoothness checks after correction. The program halves a rejected step and retries. Near an edge it must still fit both sign witnesses in the domain.

In wide mode only, if the first root needs more than ten evaluations, the initial correction continues as long as the larger normalized error falls by at least 5% per evaluation. The two errors are the absolute residual divided by its target (10⁻⁸ at Λ = 11, 10⁻¹⁰ at Λ = 19 or 27) and the scaled normal displacement divided by 0.005. The acceptance tests are unchanged. Later tangent corrections keep the ten-evaluation limit and can retry with a shorter step.

| `--prediction` | Prediction at Λ = 11 | Gap / feasibility |
|---|---|---|
| `full` (default) | 512 bits | 10⁻¹⁶ / 10⁻²⁴ |
| `relaxed` | 512 bits | 10⁻⁸ / 10⁻¹² |
| `mixed` | 256 bits | 10⁻⁸ / 10⁻¹² |

Only BFGS trials and the initial prediction of each correction permit cruise settings or interpolation. `--cheb-nodes` defaults to 0. Set 2 to 512 nodes to allow Chebyshev interpolation inside its window. A rejected fast trial must have a direct fallback at identical coordinates. At Λ = 19 or 27, the relaxed and mixed prediction targets are 10⁻¹² and 10⁻¹⁸ for the gap and feasibility. Every retained root and both sign tests require direct evaluation at 512 bits with the target tolerances. At Λ = 11 the allowed root residual is 10⁻⁸ and the scaled normal correction is at most 0.005. The signed offset magnitude in the chart is the larger of 10⁻⁴ and four times the estimated correction. Both the gradient and the displacement use the scaled chart.

## Check and interpret

```bash
checker=tools/sdpx_navigator/check_trace.py
python3 "$checker" trace
# Optionally solve the first, leftmost sampled and last sign pairs again.
# Provide a separate directory outside the trace and an explicitly trusted executable.
python3 "$checker" trace --cold cold-pairs "${opts[@]}"
# Recheck these same outputs offline, without the executable.
python3 "$checker" trace --cold cold-pairs
```

The file `run.json` records the requested options, program digest, output hashes and verification. `result.json` is the raw report and `arc.json` contains the ordered roots with decimal coordinates, gradients, navigator values and both witnesses. Each evaluation index is zero-based in `result.json/history`. If a witness fails, the native code can recheck the pair with fresh scaling at the same coordinates after tracing. The first replay solve in each pair starts with fresh scaling and no warm start. A rejected solve can never supply a sign. An independent successful attempt at the identical coordinates can replace it. The checker inspects every certified sign, including discarded attempts. A sign opposite to the requested side fails the trace even if a later replay passes. Cold comparisons start independent point solves at gap 10⁻²⁰ and feasibility 10⁻²⁸. They require the same point, side and an absolute difference below 10⁻¹⁵. Repeated selected indices are checked once.

- `Closed` requires the native closure checks, including orientation, distance, winding and matching normals. Unless the endpoints coincide, the closing segment must advance along both endpoint tangents. BootLab also checks that the resulting polygon is simple and winds once around the search center (the reference point for a seeded run). Even then this is a numerically traced contour at finite cutoff.
- `WindowExit` ends after a corrected point exceeds `--max-phi` (default 0.535). It is an **open arc**.
- `DomainEdge` requires `--wide` and a decreasing distance min(Δφ − 1/2, Δs − Δφ, 3 − Δs) at most 5 × 10⁻⁴. The last point is still inside the scan domain. The arc stays **open**. Never connect endpoints along a scan limit.
- `StepLimit` is accepted as a verified segment only when the user explicitly requested `--arc-steps N` and the result contains the seed root plus N advances. An accidental default step limit fails verification.

For the three permitted open results, the native process reports exit 2 and `accepted=false`. BootLab can report success for a verified segment while preserving `closed=false`, the original status and the exit code. A failed correction, missing proof, rejected final solve or inconsistent geometry fails the command. Keep failed output for inspection. The witness checker validates numerical receipts and does not reconstruct interval proofs.

## Sign checks on nearly singular faces

The original mixed solve supplies every reported value and gradient. If its usual sign check fails, SDPX can try a second candidate at the very same point. A fresh sign check against the original mixed problem must succeed.

- On the allowed side, a trace penalty of 10⁻³² can help select a less singular primal candidate. The equality correction, spectral margins and negative objective upper bound use the unmodified problem.
- On the excluded side, the φ four-point equations may already suffice. Undo the auxiliary pivot scaling, pad the functional with exact zeros and apply the mixed pivot scaling. Check its positive normalization, positive lower bound and polynomial positivity on **all** mixed blocks, including the isolated operators. A structural zero requires every product to vanish. The polynomial check never discards an eigenvalue just because it is small. At Λ = 11 the lifted functional has 63 active coordinates out of 147 and the model has 34 blocks.

An endpoint of a slice can lie extremely close to zero. If the first φ candidate does not pass, the solver may repeat that auxiliary solve with absolute and relative gap tolerances at most 10⁻²⁰ and feasibility at most 10⁻²⁸. This changes neither the point nor the mixed optimization. The second candidate must pass the same full mixed sign check. The report keeps the first auxiliary attempt under `candidate_initial` and the tighter targets under `candidate_tolerances`.

The report keeps the first failed mixed check under `initial` when a replacement succeeds. The point solver counts its interior-point iterations under `iterations`. The separate `candidate_iterations` count includes all attempts for the auxiliary candidate. Their time is included in `cert_s`. The Python checker validates the recorded signs and the shape of each replacement witness. To reproduce a sign independently, run the strict cold comparison above.

## Independent slice checks

An unsuccessful sign check at a slice endpoint triggers a fresh solve of **both** endpoints if the original solves succeeded and neither witness contradicted the requested sign. Each new solve starts without a warm start or reused scaling, at gap 10⁻²⁰ and feasibility 10⁻²⁸. The coordinates stay fixed. Both new witnesses must pass. BootLab checks the original solves, the history of sign checks and the agreement in N to within 10⁻¹⁵. The `CERT` and `CERT_REPLAY` entries remain in `result.json`. A failed or contradictory replay cannot certify a bracket.

The mixed model uses the same gaps at both cutoffs. Increasing Λ from 11 to 19 also changes the radial cutoff from 14 to 20 and the maximum spin from 12 to 24. The following independent `slice` calls begin at (0.519088, 1.51136). With the options above, run both sides in separate directories.

```bash
for target in 11/1.49 11/1.515 19/1.505 19/1.52; do
  python3 -m bootlab.cli navigator slice "${opts[@]}" --lambda "${target%/*}" \
    --phi 0.519088 --singlet 1.51136 --outside "${target#*/}" --output "slice_${target#*/}"
done
```

| Λ | Lower crossing in Δs (outside, inside) | Upper crossing in Δs (inside, outside) |
|---|---|---|
| 11 | 1.491744222, 1.491744722 | 1.513732031, 1.513732531 |
| 19 | 1.505241190, 1.505241690 | 1.511862599, 1.511863166 |

These are rounded endpoints. Use the strings in `run.json` for replay. The signs were checked at the two ends of each bracket. The separation between the observed crossings at Λ = 19 is about 30.1% of the separation at Λ = 11 along this particular slice. A slice alone cannot establish uniqueness or closure. At Λ = 19 the analytic gradient at the reference point agreed with four separate re-optimizations at displacements of ±10⁻⁹ to a relative error of 1.07 × 10⁻¹⁰ or less.

### Five sections at Lambda 19

These separate runs hold Δφ fixed. Each entry lists the observed bracket in increasing Δs, rounded to nine decimal places. The left and right sections near the tips test regions where straight segments are especially sensitive to the spacing of points.

| Δφ | Lower (outside, inside) | Upper (inside, outside) |
|---:|---|---|
| 0.51835 | 1.499458580, 1.499459080 | 1.500084166, 1.500084708 |
| 0.51890 | 1.503715231, 1.503715754 | 1.508972356, 1.508972856 |
| 0.519088 | 1.505241190, 1.505241690 | 1.511862599, 1.511863166 |
| 0.51940 | 1.507827390, 1.507827890 | 1.515096114, 1.515096761 |
| 0.52060 | 1.519061224, 1.519061724 | 1.520033830, 1.520034330 |

The lower bracket at Δφ = 0.51940 needed two fresh endpoint solves. The original attempts remain in the output. The independent and replayed strict solves at each endpoint agreed on the sign, objective and gradient. The change in N relative to the original solves was less than 2.48 × 10⁻²³.

```bash
while read -r phi inside lo hi; do
  for outside in "$lo" "$hi"; do
    python3 -m bootlab.cli navigator slice --program "$nav" --sha256 "$digest" \
      --threads 32 --lambda 19 --phi "$phi" --singlet "$inside" --outside "$outside" \
      --output "section_${phi}_${outside}"
  done
done <<'POINTS'
0.51835  1.49975  1.49920  1.50035
0.51890  1.507    1.498    1.513
0.519088 1.51136  1.505    1.52
0.51940  1.513    1.504    1.520
0.52060  1.51950  1.51860  1.52030
POINTS
```

## Wide traces at Lambda 11

The mixed model with `--wide --prediction relaxed` gave two open arcs starting at the same corrected point, approximately (0.519837973, 1.524978930). The internal scan domain is 1/2 < Δφ < Δs < 3.

| Direction | Samples | Sign checks | Last Δφ | Last Δs | Stopping condition |
|---:|---:|---:|---:|---:|---|
| −1 | 65 | 130 | 0.919572075 | 2.999725171 | 3 − Δs ≈ 0.000275 |
| +1 | 105 | 210 | 0.992955567 | 0.993280440 | Δs − Δφ ≈ 0.000325 |

Both runs ended with `DomainEdge`. The 169 distinct points form an open polygonal path without self-intersections. There is no closing segment along the domain edge. These runs do not establish that no other component exists.

The installed `bootlab navigator trace` command reproduced both `arc.json` files byte for byte. All recorded evaluations also agreed after excluding timing fields. A separate pair using `--prediction full` reached the same two stopping conditions with the same counts. Its largest absolute pointwise differences from relaxed prediction were below 9.73 × 10⁻⁹ in Δφ and 3.26 × 10⁻⁸ in Δs. These differences compare the two sampled paths, without controlling for physical truncation error.

| Direction | Full, native (s) | Relaxed, native (s) | Relaxed, installed CLI (s) |
|---:|---:|---:|---:|
| −1 | 7,902.90 | 7,364.57 | 7,339.72 |
| +1 | 1,950.30 | 1,822.62 | 1,714.74 |

Each entry is one run on 24 physical EPYC 9755 cores. The two native columns use `total_s` with the node assignments exchanged. The installed runs were timed separately from process start to exit. All times include the search for an interior point, corrections and both sign checks. Queue time, builds and additional cold solves are excluded.

## Optional wide trace commands at Λ = 19

To obtain the minimum of Δφ with Δs free, run [`navigator left`](README.md#minimize-delta-phi-from-one-interior-point) alone. The commands below illustrate a separate contour calculation. No Λ = 19 closure result is claimed here.

The forward run searches from the Σ anchor. The reverse run corrects a different starting point near the boundary. Neither has a prescribed number of steps. Use the indicated numbers of physical cores or adjust `--threads` to match each allocation.

```bash
export PYTHONPATH="$PWD/src"
run19=(python3 -m bootlab.cli navigator trace --program "$nav" --sha256 "$digest" --wide --prediction relaxed --lambda 19)
"${run19[@]}" --threads 48 --direction 1 --output forward19
"${run19[@]}" --threads 32 --direction -1 --phi 0.51897 --singlet 1.51136 --output reverse19

for run in forward19 reverse19; do
  python3 tools/sdpx_navigator/check_trace.py "$run" --cold "${run}-cold" \
    --program "$nav" --sha256 "$digest" --threads 32
done
```

## Measured local-window example

On the same mixed Λ = 11 problem, 24 physical cores of an EPYC 9755, no interpolation, the two policies each traced 42 points and 84 witnesses. Both crossed the Δφ window. The two machines exchanged roles for the second pair. The first pair used the native driver and the second used the BootLab CLI. Times use the native report's `total_s` in both pairs, excluding the Python wrapper. The optional open-arc replay was unnecessary for these mixed runs.

| Policy | Pair A | Pair B | Evaluations | Interior-point iterations |
|---|---:|---:|---:|---:|
| Full | 745.41 s | 742.97 s | 249 | 7,885 |
| Relaxed | 705.24 s | 701.30 s | 249 | 7,274 |

The relaxed mean was 5.50% lower. The largest absolute differences by sample index were 4.59 × 10⁻¹⁰ in Δφ and 5.75 × 10⁻⁹ in Δs (rounded up). These measure differences between sampled points. They are not bounds on the true curve. The six extra strict solves agreed in sign with differences in N below 1.27 × 10⁻²¹. Single trials of `mixed` took 834.89 s with no interpolation and 831.22 s with 24 nodes. These needed eight and six fallbacks, respectively. The faster choice may change with the model, hardware or cutoff.

The separate four-point vector-only segment required two pair rechecks after a primal spectral margin failure. All four roots stayed fixed and all eight witnesses passed. The first point was also the leftmost sample, so there were four distinct strict comparisons. The leftmost point on a sampled arc need not minimize Δφ continuously.
