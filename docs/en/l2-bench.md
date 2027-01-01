# L2 numerical benchmarks

The default suite targets five minutes for a small live workload, including verification and recovery. Run from a source checkout on one Linux compute node with Python 3.12+, mpmath, Apptainer and a local directory supporting hard links. Allocate eight physical cores and at least 8 GiB available memory. The local launcher uses CPUs in the process affinity mask. Each Skydive and independent Ising SDPB solve uses four MPI ranks.

Reuse existing tools. Supply absolute paths for these three programs.

- `SIF` points to an image with the scalar generator and the 3.0sky versions of pmp2sdp, SDPB and spectrum. Tested with r8.
- `KERNEL` is the [legacy dual-μ kernel](interfaces.md#dual-mu-minimization) at ca0ff57. Both modes use this same executable after digest and in-image version checks.
- `MODEL` is the 512-bit [bootlab-model polynomial adapter](navigator.md) for standalone Navigator. Set `SHA` to its trusted build digest.

```sh
# Inside the CPU allocation. Use new output directories.
python3 -B tools/l2/bench.py --out run-a --image "$SIF" --kernel "$KERNEL" --sdpx "$MODEL" "$SHA"

# End to end only, in reverse order
python3 -B tools/l2/bench.py --suite e2e --dual-first --out run-b \
  --image "$SIF" --kernel "$KERNEL" --sdpx "$MODEL" "$SHA"

# Components only, using validated files. No external solver or image required.
python3 -B tools/l2/bench.py --suite components --source run-a --out parts
```

## End to end

1. **Ising Skydive** uses the example's mixed σ and ε correlators, gaps and Sigma objective with Λ=5 and spins 0–5. Both arms start cold at (Δσ, Δε, θ) = (0.519, 1.4, 0.956). Generate the central point and three forward perturbations of 10⁻²⁰ at 320 bits, convert, solve, checkpoint and move. Check the objective interval, residuals, descent direction and symmetric quasi-Newton updates. All three trajectories use one measured four-rank block timing table to keep MPI block assignments fixed without reusing a solution.
2. **Single-μ and Dual-μ** use different strategies for the central path parameter μ. The initial single-μ gap limit is 10⁻¹⁰. Dual-μ enters at 10⁻³ and targets raw tr(XY) of 10⁻¹⁰ and 10⁻¹². For both arms, require dual bounds above N = 0.00752975 at steps 1 and 2, then a primal bound below it at step 3. This regression threshold was selected from short pilots. The driver retains `unfinished: max steps`. These runs do not establish convergence to a minimum.
3. **Independent verification** regenerates the initial point and each third evaluated coordinate. Cold plain SDPB at 384 bits must reach primal-dual optimality with gap below 10⁻³⁴ and residuals at most 10⁻⁴⁰. Its bracket must fit inside the corresponding Skydive bracket. Store the proposed next point separately. The two evaluated points can differ.
4. **Interrupted run** ends a separate Dual-μ driver abruptly with exit 75 immediately after committing the second record. Use the production `bootlab resume` command. Require identical journal prefix, correct generation and a binary checkpoint load. Compare coordinates, objectives, derivatives, Hessian, external steps, damping, iterations and decisions exactly at all three steps. This tests an interruption between committed calls.
5. **Generic Navigator** uses `navigate point` at the common Ising start, with a 512-bit envelope gradient followed by an independent cold center and two central-difference scales on each of three axes. All 14 solves must satisfy the card checks. Require an outside point, objective agreement with SDPB to absolute error below 10⁻²³ and gradient agreement with both first moves to below 10⁻⁷ per component.
6. **Extremal functional method (EFM)** runs conversion, cold solve, spectrum, fitting and export on the [analytic polynomial problem](quick-bench.md). Both active constraints carry unit mass by the moment equations. Continuum weights are 1/(4ˣχ(x)), with χ(x)=2⁻ˣ/(1+x). Require `final` and recover x=(1,2), Δ=(2,3) and weights (1,0.75) at all three thresholds. Root and weight tolerances are 10⁻¹⁵ and 10⁻¹² respectively. A separate negative control analyzes the real Ising cold start. Its 10 blocks give 12 rows with unexplained primal support in blocks 3–8. The expected classification is `incomplete`. Review the saved spectrum before changing this diagnostic.

## Components and measurements

The components suite checks the source digest and times five isolated workloads. It traces eight segments of a planar ellipse in a four-dimensional model, reconstructs driver state from nine records, audits three Dual-μ cache transitions and movements, restores four rank files on a private copy with digest checks, and refits and tabulates the analytic spectrum. Each case includes setup and validation. The checkpoint case also reports the inner `restore_ns` time.

Read correctness from `passed` and elapsed-time compliance from `within_300s` in `report.json`. The `e2e` and `components` sections have separate case totals. Total wall time includes preflight, validation and cleanup, excluding queueing, interpreter startup and final report publication.

Under `comparison`, use `arm_ns` for the three moves, `cold_ns` for the independent endpoint solve and `arm_with_cold_ns` for their sum. The three moves include startup, generation, conversion, checkpointing and validation, including the extra kernel digest check in Dual-μ. The driver records each solve stage to 0.1 seconds. Their sum is `dive_seconds`. Cold solves use the same fixed block assignment, but the endpoints can differ. The shared initial solve, interruption and Navigator are separate. The suite checks rank counts, precision and thresholds against the commands and iteration counts against the solver logs. Repeat with the same hardware, resources, image and binaries in both orders. Short trajectories cannot predict full-search speedups.

Use a new output directory outside any component source. Site calibration stays untouched. Before cleanup the suite rechecks input digests, matches the Dual-μ snapshot to record two and checks all cleanup paths. Successful runs discard temporary block tables, conversions, Navigator and endpoint PMP panels and redundant checkpoints. Logs, spectra, the starting PMP and component inputs remain available. Use `--keep-work` to retain additional intermediates. The `storage` section lists completed removals, cleanup status and logical bytes before and after cleanup, counting hard links once. Failed validation or path checks preserve the working files. A filesystem error during deletion stops the run with nonzero status. Completed removals cannot be undone.
