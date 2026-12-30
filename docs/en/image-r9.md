# BootLab execution image r9

[中文](../zh/image-r9.md) · [Installation and site setup](../../README.md#quick-start) · [General Navigator](navigator.md) · [O(2) commands](../../tools/sdpx_navigator/README.md)

Use the [2026.12-r9 release](https://github.com/dantengs/bootlab/releases/tag/2026.12-r9) of the driver and its SIF together. The Linux x86-64 image contains the compiled programs and libraries. Installation requires Bash, standard Linux utilities and Apptainer. You can run the examples below without a system Python, Rust compiler or development libraries.

## Install in an empty directory

```bash
git clone --branch 2026.12-r9 --depth 1 https://github.com/dantengs/bootlab.git bootlab-r9
cd bootlab-r9
img=bootlab-exec-2026.12-r9.sif
base=https://github.com/dantengs/bootlab/releases/download/2026.12-r9
curl -fL --retry 4 --limit-rate 1M -C - -o "$img" "$base/$img"
./install.sh --image "$PWD/$img" --sha256 377364e214eb865d0f1ba69adbae8e967c73a00eaf29205982b94710e3b483b1
(cd sdpx && sha256sum --strict --quiet -c MANIFEST)
```

`install.sh` checks the SIF before execution, installs the bundled Python under `python/` and copies the SDPX tools to `sdpx/`. It retains existing settings. Use a new installation and fresh output directories. A site-specific `sif` overrides the installation image. Check it before reusing a site. To inspect versions in the image, run `apptainer exec "$img" cat /opt/bootlab/MANIFEST-r9`.

## Run on one compute node

Use Bash from the installation directory. Set `threads` to at most the number of allocated physical cores. A single driver process runs the search. The executable hashes below identify the launchers, which also verify the compiled binary and libraries on every invocation. The paths are absolute. Keep each program with its adjacent runtime.

Run the bundled SDPX launchers directly in a batch script. They use one process with worker threads and reject multi-rank MPI launches. The driver still manages MPI for both Skydive programs.

```bash
threads=16
nav="$PWD/sdpx/bin/sdpx-o2"
o2_digest=$(awk '$2=="bin/sdpx-o2" {print $1}' sdpx/MANIFEST)
solver="$PWD/sdpx/bin/bootlab-model"
digest=$(awk '$2=="bin/bootlab-model" {print $1}' sdpx/MANIFEST)
bin/bootlab navigator point --program "$nav" --sha256 "$o2_digest" \
    --threads "$threads" --output o2-point
bin/bootlab navigate point examples/o2-sdpx/navigate.toml \
    --program "$nav" --sha256 "$o2_digest" --threads "$threads" --output o2-general
```

For Ising, configure a [Slurm or local site](../../sites/README.md) with the scalar generator first. Substitute its name for `mysite`. Make sure the output directory is visible inside the container at the same path. The mixed Ising example uses three coordinates in order, Δσ, Δε and the angle θ in radians. The generator computes conformal blocks at 1024 bits and the adapter solves at 512 bits.

```bash
bin/bootlab navigate point examples/ising/navigate.toml --site mysite \
    --program "$solver" --sha256 "$digest" --threads "$threads" --output ising-point
bin/bootlab navigate point examples/ising-gff/navigate.toml --site mysite \
    --program "$solver" --sha256 "$digest" --threads "$threads" --output ising-gff
```

For an 832-bit solve, keep the generalized free field (GFF) example's coordinates and tolerances fixed. The card and program precision must match. Put the new card next to the original to preserve relative paths.

```bash
card=examples/ising-gff/navigate-832.toml
sed 's/^solver_precision = 512$/solver_precision = 832/' examples/ising-gff/navigate.toml > "$card"
hash832=$(awk '$2=="bin/bootlab-model-832" {print $1}' sdpx/MANIFEST)
bin/bootlab navigate point "$card" --site mysite --program "$PWD/sdpx/bin/bootlab-model-832" \
    --sha256 "$hash832" --threads "$threads" --output ising-gff-832
```

Check `run.json` for the original O(2) command and `result.json` for `navigate`. A negative Navigator value with a checked witness supports the allowed side at this truncation. A point solve gives no global boundary or optimality guarantee. The fixed-angle example uses a different normalization. See the [search and verification commands](navigator.md).

## Components and scope

| Entry | Role |
|---|---|
| `sdpx/bin/sdpx`, `sdpx-pmp2sdp`, `sdpx-bootstrap` in the same directory | SDPX.rs command line, polynomial matrix program conversion and post-processing |
| `sdpx/bin/sdpx-o2` | Mixed O(2) and vector-only benchmark, including sampled export |
| `sdpx/bin/bootlab-model`, `sdpx/bin/bootlab-model-832` | 512-bit and 832-bit adapters for BootLab scalar polynomial models |
| `sdpx/sky/sdpx_3.0sky` | Optional single-μ Skydive solver with SDPX-based kernels. Requires an x86-64-v2 CPU. |
| Original image programs | SDPB 3.0sky and 3.1.0, the original Skydive executable, spectrum, scalar and current generators and Python 3.12.15 |

For the original Skydive regression, use `bin/bootlab regress` on a configured Slurm site or `bin/bootlab regress --wait` on a local site. For ordinary single-μ runs, use [the explicit card](../../examples/ising/run-single-mu.toml). Adaptive dual-μ, β scan and sparse solver registrations still require their dedicated external binaries.

For the optional single-μ kernels, keep the installation under a shared site bind. For sampled O(2), first add [the generator table](../../tools/sdpx_navigator/README.md#use-the-mixed-model-with-skydive) to a separate base site with `program` set to the absolute value of `$nav`, `sha256` set to `$o2_digest` and `transport = "files"`. Use a new destination name. The driver launches this solver inside the image.

```bash
sky="$PWD/sdpx/sky/sdpx_3.0sky"
sky_digest=$(awk '$2=="sky/sdpx_3.0sky" {print $1}' sdpx/MANIFEST)
python/bin/python3 tools/sdpx_skydive/register.py create sites/mysite sites/accelerated \
    --mode next --binary "$sky" --sha256 "$sky_digest"
```

Select the new site in the run card's `[exec]` table with `site = "accelerated"`. See [kernel modes and constraints](../../tools/sdpx_skydive/README.md). Keep old runs with their original solver, image and settings.

## Sources and attribution

Thanks to Yongjun Xu for [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563) and [the paper](https://arxiv.org/abs/2612.33256). The builds use Rust 1.94.0, shared GMP 6.3.0, MPFR 4.2.1 and OpenBLAS 0.3.29. The optional Skydive executable uses [SDPB cb3fa24](https://github.com/davidsd/sdpb/tree/cb3fa24a31987954c18109f755c3259eded296af) with the public [BootLab patches](../../tools/sdpx_skydive/). See [citations](../../tools/sdpx_navigator/references.bib), the [SDPX notice](../../tools/sdpx_navigator/NOTICE-SDPX) and `/opt/bootlab/licenses/sdpx/` for licenses, provenance, Rust source material and relinking instructions. The r8 licenses are retained under `/opt/bootlab/licenses/`.
