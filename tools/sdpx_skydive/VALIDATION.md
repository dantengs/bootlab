# Fixed-point O(2) benchmark

[Build](README.md) · [中文构建说明](README.zh-CN.md)

These checks exercise single-μ Skydive on the three-dimensional O(2) mixed φ, s
correlator problem with Σ normalization. The fixed-point test holds the two external
dimensions at (0.519088, 1.51136). A second test stops at the first external move.
For a complete navigator search and a separate cold endpoint check, see the
[end-to-end O(2) validation](../sdpx_navigator/VALIDATION.md).

## Inputs

Supply three precomputed SDPB 3.0sky directories. At Λ = 11 you can use
[`bootlab navigator panels`](../sdpx_navigator/README.md#run-the-direct-navigator)
and set `data` to the resulting `point` directory. Build the generator and solver
separately. Large problem files are external to this benchmark. The repository includes
the common block scheduling weights, which determine how blocks are distributed
and contain no crossing equations.

- `$data/c` is the central problem.
- `$data/plus_0` increases Δφ by `1e-30` and leaves Δs fixed.
- `$data/plus_1` increases Δs by `1e-30` and leaves Δφ fixed.

Each directory needs `control.json`, `objectives.json`, `block_info_i.json` and
`block_data_i.json` for every block, with indices starting at zero. Use identical
block order and metadata. Preserve the decimal strings and objective constant
of each point. Matching file shapes alone cannot establish the normalization,
coordinates or sign of the finite differences.

| Λ | Maximum spin | Pole cutoff | Blocks | Q dimension | Scheduling weights |
|---:|---:|---:|---:|---:|---|
| 11 | 12 | 14 | 34 | 146 | [L11](weights/L11.txt) |
| 19 | 24 | 20 | 64 | 384 | [L19](weights/L19.txt) |
| 27 | 30 | 26 | 79 | 734 | [L27](weights/L27.txt) |

## Run a comparison

Use the [build instructions](README.md) to set `tool`, `work` and `binary`.
Set `data` to the parent of the Λ = 11 input directories and `sif` to a compatible
Apptainer image with MPI and the solver libraries. Run inside a single-node allocation.
Omit `--image "$sif"` when running with the dependencies on the host. Give each run a
new output directory. Set the same rank binding and MPI options for each run.

```bash
weights="$tool/weights/L11.txt"
for mode in off next wide window; do
  python3 "$tool/bench.py" "$data" "$binary" "$work/$mode" --mode "$mode" \
    --ranks 24 --image "$sif" --weights "$weights"
  python3 "$tool/timing.py" "$work/$mode/solver.log"
  python3 "$tool/audit.py" "$data/c" "$work/$mode/out"
done

python3 "$tool/bench.py" "$data" "$binary" "$work/qcheck" --mode window \
  --ranks 24 --image "$sif" --weights "$weights" --verify-q
python3 "$tool/bench.py" "$data" "$binary" "$work/move" --mode next \
  --ranks 24 --image "$sif" --weights "$weights" --first-update
```

`bench.py` uses BootLab's `solver_defaults(6)`, 512-bit arithmetic, 4 GiB of shared
workspace, gap threshold `1e-16` and primal and dual error thresholds `1e-24`.
The upper limit for switching to external updates is `1e-40` at a fixed point
and `1e-3` for `--first-update`. That mode checks a different termination reason.
Reserve `audit.py` for solutions at a fixed point. `--verify-q` recomputes the
Schur product and checks every optimized entry. It requires a run that actually
takes the optimized path. Exclude verification runs from performance comparisons.

- `benchmark.json` stores the command, switches, input and binary hashes, weights,
  elapsed time and stage statistics. Check input hashes, stopping conditions, MPI
  placement and compiler settings before comparing runs.
- `iter_ms` averages the solver's millisecond-truncated `iter_time` entries.
  `timing.py` uses the higher-resolution mean of per-rank timers. It reports
  milliseconds per step and the percentage of total measured time. Detail timers
  are contained in their parent stages. `elapsed_s` also covers startup and I/O.
- `audit.py` independently evaluates the primal and dual objectives, the maximum
  absolute entries of Bᵀx − b, A(x) − X and c − By − A*(Y), the complementarity
  trace and positive pivots of X and Y using 185 decimal digits. These are numerical
  regression checks on the sampled SDP. They provide no rigorous interval certificate.

## Observations from the release checks

One 24-physical-core comparison on an AMD EPYC 9755 at Λ = 11 took 181 updates for
every mode. The β-corrected reference took 258.78 ms per update, `off` took 260.87 ms,
`next` 55.28 ms, `wide` 55.73 ms and `window` 55.45 ms. The reference and `off` had
identical solution files. The three optimized modes agreed with each other on all 169
solution files and every non-timing iteration field. Their rounding differs from the
reference. These measurements describe one machine and run order. The small differences
among optimized modes do not establish a ranking. In a separate Λ = 11 run, sharing
reciprocals reduced divisions from 4,964 to 146 per update.

The following fixed-point runs checked `window` against native Schur products.
All reported entries agreed. All matrix pairs had positive numerical pivots.

| Λ | Steps | Q entries checked | X,Y pairs | Absolute objective gap | Largest residual |
|---:|---:|---:|---:|---:|---:|
| 11 | 181 | 1,942,311 | 67 | 9.6012e-17 | 3.1640e-115 |
| 19 | 217 | 16,040,640 | 127 | 4.7031e-17 | 1.6135e-82 |
| 27 | 238 | 64,199,310 | 157 | 7.5045e-17 | 8.2794e-76 |

The Λ = 11 first-update comparison reached an external move on step 150 with β = 0.5.
The two optimized paths `next` and `window` agreed on the displacement, derivatives
and solver output. Test another precision or architecture independently before using
these numbers to estimate its cost.
