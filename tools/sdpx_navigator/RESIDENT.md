# Reuse one MPI job across O(2) Skydive steps

[中文说明](README.zh-CN.md#让-skydive-在一次-run-内常驻) · [Memory input](TRANSPORT.md) · [Solver build](../sdpx_skydive/README.md)

## Run

This option belongs to `bootlab run`. It solves the fixed three-dimensional mixed O(2) example with a single barrier parameter μ, Λ = 11, 512-bit precision and two forward perturbations. The native [`bootlab navigator`](README.md) commands use the SDPX solver directly and do not enter this code.

1. Use the single-node Linux environment and host executable in [TRANSPORT.md](TRANSPORT.md). Rebuild the [patched solver](../sdpx_skydive/README.md) from this branch. The driver and solver need the same user ID, Unix socket namespace and paths inside the allocation.
2. Configure a new base site's `site.toml` as below. Register the rebuilt solver in a fresh site with `register.py create`, verify it and select that site in `bootlab.toml`. Pin the binary digests and the same MPI layout for the run. The registration check rejects a solver without the session protocol.
3. In [run-left.toml](../../examples/o2-sdpx/run-left.toml), set `block_timings` under the existing `[skydive]` table to the absolute path of [L11.txt](../sdpx_skydive/weights/L11.txt). Keep the other files next to that card. Run `bin/bootlab run examples/o2-sdpx/run-left.toml` inside a compute allocation. Use `bin/bootlab resume /path/to/run` on a compatible allocation after interruption.

```toml
[generators.sdpx-o2]
program = "/absolute/path/to/sdpx-o2"
sha256 = "REPLACE_WITH_BUILD_SHA256"
transport = "memory"
execution = "resident"
checkpoint_stride = 1
```

| execution | MPI launches | Start of next call | Intermediate x, y, X, Y output | checkpoint_stride |
|---|---|---|---|---|
| `process` (default) | Once per call | Binary checkpoint | As requested | 1 |
| `mpi` | Once per Run | Binary checkpoint | As requested | 1 |
| `state` | Once per Run | Memory | As requested | ≥ 1 |
| `resident` | Once per Run | Memory | Summaries on `UpdateSDPs` | ≥ 1 |

All modes retain the requested solution matrices at a converged endpoint. The intermediate matrices normally live in temporary step directories. Set `checkpoint_stride = 8` to trade at most seven completed intermediate steps of replay for fewer writes. Use 1 (the default) for a durable snapshot at every step. Sessions require final checkpoints. Jump rollback, external corrector directories, dual μ, changes of precision, multiple nodes and extremal functional spectra are outside this adapter.

## State and recovery

- A [driver session](../../src/bootlab/sdpx_session.py) starts the usual launcher on the first solve. It sends a length-prefixed, NUL-delimited argument vector over a private local socket. The [MPI root](../sdpx_skydive/session.hxx) broadcasts it. Waiting ranks yield CPU time while the host workers generate the next three panels. Logging and timing restart for each call. No service survives the Run.
- Each rank retains a [copy of its own checkpoint variables](../sdpx_skydive/resident.hxx) x, X, y and Y in the original precision plus checkpoint generation counters. The next call checks block indices, local and global sizes, distribution and shifts. The SDP, MPI grids, factors, derivatives and solver workspace are rebuilt. The driver continues to supply the external coordinates and quasi-Newton history through the standard arguments.
- BootLab reads and validates the step summary before authorizing an in-memory continuation. It requires a full checkpoint on step 1, every stride boundary and every normal stopping edge, including the step limit or leaving the box. If SDPB independently saves during a call because `checkpointInterval` (seconds) elapsed, that external step is also committed.
- Between saves the numerical state and pending journal rows live in memory. A durable step retains and validates all rank files before replacing the journal with the previous prefix and the complete batch. When a batch ends at a converged optimum, its publication waits for the endpoint copy. A process interruption before that copy leaves the previous checkpoint and journal aligned. Existing receipts allow reuse after the copy. Ordinary output, the solve journal, checkpoints and final sampled SDP still use files.
- After interruption, resume from the published state with the same binaries, weights, transport, execution mode and stride. A new MPI job first restores the retained binary checkpoint, then resumes in-memory transfers. The previous session is never attached to a new Run. A disconnect while a solve is active is checked at the solver's existing checkpoint broadcast. Keep the failed logs. Power loss or a failed storage device was not simulated.

## Measure a pair

Use two fresh sites differing only in `execution` and `checkpoint_stride`, both with `transport = "memory"`. Keep the same pinned image, kernels, host executable, weights, card, thread count and MPI layout. In a Linux allocation, start in the BootLab root and use fresh output paths.

```bash
export PYTHONPATH="$PWD/src"
dir=/path/to/new-pair
tool=tools/sdpx_navigator
card=examples/o2-sdpx/run-left.toml
# Select the process site in bootlab.toml.
python3 "$tool/transport.py" run "$card" "$dir/process"
# Select the resident site in bootlab.toml.
python3 "$tool/transport.py" run "$card" "$dir/resident"
python3 "$tool/session_timing.py" "$dir/process" "$dir/resident" \
  --csv "$dir/steps.csv" > "$dir/comparison.json"
```

The clock spans the fresh BootLab process, including its own startup, the MPI shutdown and the endpoint copy. Queueing, compilation and the subsequent independent decimal audit are excluded. The comparison checks the full journal except host and time, the digests of all three panels per call, all 169 solution files and every endpoint rank file. It expects uninterrupted runs with one final optimum, the fixed card's normal checkpoint schedule and no additional timed checkpoints.

`durations_s` partitions the elapsed seconds. The C++ boundaries are gathered on rank zero and joined to Python's monotonic clock on the same node. The optional shell stamp subdivides launch time. The first request carries startup and the last carries shutdown. `read` excludes reads nested in `updates`. `other` is the unassigned driver time computed by subtraction. The rank-mean inner timers are a separate breakdown. Do not add them to these wall intervals.

For comparison with earlier transport measurements, `overhead_s = solve_s − inner_total − (read_s − nested_read_s)` uses the old rank-mean convention. For a session, add `shutdown_s` once because exit follows the last call. The equivalent sum from the rank-zero intervals excludes `read` and `updates` and includes the signed `root_minus_mean_s` correction. Driver-side retention, receipts and journal updates are accounted for outside the solver.
