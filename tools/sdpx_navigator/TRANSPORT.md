# Pass sampled O(2) data to Skydive in memory

[Build the host program](README.md#build-the-host-program) · [Build and register the solver](../sdpx_skydive/README.md) · [中文说明](README.zh-CN.md)

## Scope and setup

This is an opt-in path for the fixed three-dimensional mixed O(2) example at Λ = 11 and 512 bits. Use a **single Linux node**, a host SDPX program built with this branch's `build.sh` and a `dynamical_sdp` built with this branch's `sdpx_skydive` patches. The host driver needs access to its workers' `/proc/<pid>/fd` entries. Driver and solver need the same user ID and Linux abstract Unix socket namespace. The solver can be inside a container. Give it the usual scratch bind. Three active panels occupy approximately 82.3 MiB in sealed buffers, in addition to worker and solver memory.

Configure a **new** base site before running `register.py` and select the resulting site in `bootlab.toml`.

```toml
[generators.sdpx-o2]
program = "/absolute/path/to/sdpx-o2"
sha256 = "REPLACE_WITH_BUILD_SHA256"
transport = "memory"
```

The default is `"files"`. Existing sites, direct `bootlab navigator` commands and unrelated generators keep their file interfaces. The driver rejects transport changes on resume. Complete older trajectories with their original binaries and site. A failed handoff stops the step. Select the file path in a separate site for a fresh comparison.

[Resident execution](RESIDENT.md) optionally extends this transport to reuse an MPI allocation and checkpoint state between external steps. The two comparisons below use a fresh solver process per step.

## What moves

1. At most three Rust workers live for one Run. Each fixes the Σ anchor once. For each center and positive displacement in the order `Delta_phi, Delta_s`, they evaluate the same crossing equations and pivot 119. The generator uses scalar values in place of derivative jets. The separate native navigator still uses the jets.
2. SDPX's `SampledColumns` already have the coefficients by block. Each sparse equality column becomes a row of SDPB's `B`. The two bases are transposed in parity order. This bypasses the global compressed sparse column matrix, the intermediate SDPX JSON export and its Python conversion. The checks cover 146 free coordinates, 1,493 columns, 14,404 implicit rows and 34 blocks.
3. Rust writes SDPB's usual decimal JSON members directly to an uncompressed archive in a sealed anonymous Linux `memfd`. Python pins a read-only descriptor, verifies membership, SHA-256 digests and invariant layout, then sends the descriptor over a local socket with `SCM_RIGHTS`. Every solver process maps its own read-only view. The normal SDPB parser reads the decimal data. This retains the exact decimal representation and still costs serialization and parsing time.
4. For path dispatch the driver makes three transient zero-length markers per call. The perturbation manifest, timing records, digests, ordinary logs, solver output and checkpoints still use files. On convergence the exact final center is written once to `endpoint/sdp/c` for the ordinary independent audit. The bridge does not provide the polynomial data needed by EFM.

## Reproduce a pair

Use the same pinned host executable, patched solver, image, `next` switches, allocation and input card for both sites. Set `[skydive].block_timings` in `examples/o2-sdpx/run-left.toml` to the absolute path of [L11.txt](../sdpx_skydive/weights/L11.txt). The inputs named by the card are relative to its directory. Start in a Linux BootLab checkout and run inside a single-node allocation. Each output directory must be new.

```bash
export PYTHONPATH="$PWD/src"
measure=tools/sdpx_navigator/transport.py
card=examples/o2-sdpx/run-left.toml

# Select the site with transport = "files" in bootlab.toml
python3 "$measure" run "$card" /path/to/pair/files
# Select the site with transport = "memory" in bootlab.toml
python3 "$measure" run "$card" /path/to/pair/memory
python3 "$measure" compare /path/to/pair/files /path/to/pair/memory \
  --csv /path/to/pair/steps.csv > /path/to/pair/comparison.json
```

The timer spans the fresh `bootlab run` process including initialization, generation, checkpoints and final output. It excludes queueing, compilation, site registration and the subsequent decimal [endpoint audit](../sdpx_skydive/audit.py). The comparison requires successful audits, equal cards and hashes including the original weights, matching call-by-call input digests and solver records except for host and time, and identical `x,y,X,Y` solution files. Keep the entire measured directories. Do not substitute rounded progress log times.

## Two crossed runs per method

One EPYC 9755 node per run, 24 physical cores, local scratch, 24 MPI ranks and three eight-thread generators. Node assignments were reversed in the second pair. The starting dimensions were (0.519088, 1.51136) and the positive differences used 10⁻³⁰. Both methods moved toward smaller Δφ with Δs free.

| Wall time | Files | Memory |
|---|---:|---:|
| Pair A | 334.638 s | 171.199 s |
| Pair B | 336.079 s | 168.918 s |
| Mean | 335.358 s | 170.058 s |
| SDPX generation including export | 107.265 s (31.99%) | 14.470 s (8.51%) |
| Conversion, verification and handoff | 74.172 s (22.12%) | 2.171 s (1.28%) |
| Skydive calls | 148.829 s (44.38%) | 149.390 s (87.85%) |
| Explicit final center extraction | included in file generation | 0.026 s (0.02%) |
| Remaining driver and process time | 5.093 s (1.52%) | 4.002 s (2.35%) |

Compare the **first two input stages together** because native conversion now runs inside generation. The mean input cost fell from 181.437 s to 16.641 s (10.90×). The ratio of total means was 1.97×. This includes model setup reuse, scalar-only computation, the changed data layout, conversion and transport. A separate control kept the new workers, sealed buffers and checks, then changed only the handoff. One arm wrote the same verified members to local XFS scratch with `sendfile`, read them as ordinary SDPB directories and removed them. The other passed descriptors. With reversed run order on two nodes, the scratch arm averaged 172.598 s and the descriptor arm 173.426 s. Writing and unlinking the 17,430 files took 1.39 and 0.61 s on average. The direct handoff avoided 7,150,098,468 bytes of intermediate JSON writes, with no measurable net speed advantage in this small control. These are logical file sizes. No forced flush was used. The control is a separate experiment, not an additional production setting.

Each run ended `converged / allowed` after 83 solver calls. The two paired comparisons each matched 17,430 member digests, all numerical history fields and 169 solution files. The terminal coordinates start with (0.51695684425377168041, 1.47653617694569981508). The independent check found an absolute objective gap of about 6.58 × 10⁻¹⁷ and positive Cholesky pivots. These are numerical results at finite cutoff.

The 453 completed updates averaged 192.60 and 192.65 ms across ranks. A terminal test increments the cumulative counter to 454. The time to construct or reset the solver's SDP was 5.50 and 5.59 s per rank, of which 3.64 and 3.71 s were already in updates. The CSV's `inner_*` fields and `read_s` are nested in `solve_s`, with `nested_read_s` describing their overlap. The `setup_s`, `model_s`, `format_s` and `memfd_s` fields estimate one slowest worker per call. They overlap generation and assume the three panels run in parallel. Results on different nodes, models or filesystems can differ.
