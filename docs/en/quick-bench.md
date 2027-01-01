# Quick benchmarks

For real Ising trajectories, independent cold solves and full spectral analysis, see [L2 benchmarks](l2-bench.md).

Run from a source checkout with Python 3.12 or newer. The default seven workloads use the standard library and files in this repository. Choose a fresh output directory on a filesystem with hard links. Omit `--out` to get a unique temporary directory.

```sh
python3 tools/quick_bench.py --out run-a
python3 tools/quick_bench.py --out run-b --baseline run-a/report.json
```

Add either or both external workloads on a compute node. Use a BootLab image containing the 3.0sky tools, the absolute path to a file-export capable [SDPX O(2) generator](../../tools/sdpx_navigator/README.md) and its previously verified SHA256. The SDPX panel uses three physical cores on one node. Use `--repeat 1` for a single pass.

```sh
srun -N1 -n1 -c3 --hint=nomultithread python3 tools/quick_bench.py \
  --image "$SIF" --sdpx "$GEN" "$SHA" --out run-full
```

## Acceptance checks

| Task | Work and expected result |
|---|---|
| requests | Ising Λ=11, 785 bits. Check the serialized center, three ordered 10⁻²⁰ differences, and gaps. Check objectives for a three-point built-in scan. |
| navigator | Minimize 3x−2y+1.25w on the ellipsoid with semiaxes 1,2,4,8 using finite differences. Check the value −√125 to absolute error below 10⁻⁸ and each coordinate of (−3,8,0,−80)/√125 to below 10⁻⁷. |
| replay | Replay [two independent archived Ising calls](../../tests/fixtures/solver_contract/ising_l11/README.md), including reconstructed metadata. Match saved fields and cumulative iteration counts 147 and 679. Compare step 2 independently with bt r3.8 to at least 130 digits before rounding and check discrete fields exactly. |
| decisions | Combine the reference first step with synthetic records. Check interrupted jump retry 8→4, rollback point, a 512→785 bit confirmation decision, dual-μ feedback and handoff. |
| acceptance | Exercise five synthetic intervals, each with a successful exit, a failed exit and an excessive residual. Reject stale scan keys, changed coordinates and violated saved limits. |
| checkpoint | Convert a real Ising rank from 785 to 512 bits in a synthetic generation. Check the digest from independent limb truncation, then restore all 85,104 original bytes. |
| planning | Select 128 ranks on the packaged 1024-bit measurement table, then 64 after zeroing the 128-rank times in memory. |
| sdpb (optional) | Single-process Apptainer run of PMP conversion, cold solve, binary checkpoint restart and spectrum extraction. |
| sdpx (optional) | Generate three 512-bit O(2) mixed Λ=11 problems at (0.519088, 1.51136) and two 10⁻³⁰ shifts. Check distinct exports, identical bases, dimensions (146, 34 blocks) and an aggregate digest of 210 split JSON files. |

## Analytic SDPB problem

Maximize 2y subject to (x−1)²+2−y−z ≥ 0 and (x−2)²+3−y+z ≥ 0 for every x ≥ 0. Evaluating at x=1 and 2 respectively gives y+z ≤ 2 and y−z ≤ 3. Adding gives 2y ≤ 5, attained at (y,z)=(2.5,−0.5). The positive damping factor leaves feasibility unchanged.

Both 256-bit calls must exit successfully at primal-dual optimality with gap below 10⁻²⁴ and both residuals at most 10⁻³⁰. Check that the objective bracket contains 5 with width below 10⁻²³, that the dual vector reproduces the objective and that both slacks are in [0,10⁻²³). Require the binary checkpoint load message on restart and cold spectrum zeros 1 and 2 within 10⁻¹⁵.

## Reading the results

- `report.json` records source and fixture digests, host, Python, resources, Slurm job if present, checks and individual samples. The output directory retains solver inputs, outputs, logs and SDPX receipts. Temporary SDPX panels are removed.
- Three timed samples per task by default. Portable cases warm up once. Every external call starts in a fresh directory. Times use a monotonic nanosecond clock and include file operations and validation. External stages are also timed separately. MAD is the median absolute deviation from the median. Total time includes warmup and hashing, excluding queueing, interpreter startup and final report writing.
- A failure stops the run with a nonzero status and preserves the failed sample. Compare two passing reports with equal conditions and at least three samples. Ratios are baseline divided by current median. Reverse the order on the same node before interpreting small differences. External times include container and MPI startup.
- The SDPX digest is a byte-level regression reference from the file export path at BootLab `bde1f6a`. Inspect differences before changing it. This stage ends at conversion. The SDPB spectrum check covers candidate roots only.
- Keep using `bin/bootlab bench` for site calibration, `bin/bootlab regress` for a live three-step Ising comparison and `bin/bootlab selftest` for the full test suite. Quick benchmarks leave site data untouched. Replay cannot establish a new physical result or convergence.
