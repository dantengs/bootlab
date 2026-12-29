# SDPX kernels for single-μ Skydive

[中文](README.zh-CN.md) · [O(2) validation and timing](VALIDATION.md) · [BootLab](../../README.md)

Use this directory to build an optional `dynamical_sdp_RV1B` executable for a separate
single-μ site. Here μ is the interior-point barrier parameter. Installing BootLab alone
does not build the solver or change the execution image. The dual-μ solver is separate.

## What changes

- [The reference patch](winning_beta.patch) restores the winning β candidate together with
  its solver directions, external displacement and derivative state. Both builds use it.
  It initializes `findMinimumQ` to false because a terminal solve may finish before taking
  an external step. Only interpret the flag on a step that actually moved the parameters.
- [The second patch](skydive.patch) connects the kernels to SDPB. [Exact dot products](exact_dot.hxx)
  accumulate aligned integer products before rounding. [AVX-512 IFMA](ifma_dot.hxx) processes
  batches with integer fused multiply-add instructions where supported.
- [Step selection](fast_step.hxx) uses binary64 estimates to prioritize blocks. The limiting
  eigenvalue uses high-precision refinement with numerical checks or the original eigensolver.
  [Schur products](schur_q.hxx), triangular solves, predictor and corrector directions,
  bilinear pairings and X solves have separate fast paths.
- `next` enables the tested combination, including caches and communication changes.
  `off` disables these optimizations in the same executable. See [register.py](register.py)
  and [experiments.py](experiments.py) for the exact switches and intermediate modes.

For a product with `k` rows and `n` columns, `next` limits the packed Schur product to
`k ≤ 2040` and `n ≤ 256`. At 512 bits, `wide` raises these limits to 8192 and 1024.
`window` additionally stores one normalization reciprocal per column in available MPI
shared memory. All ranks must agree that the workspace fits. Without space for reciprocals
the code keeps per-block division. Without space for the product it uses the SDPB path.
These two modes require explicit selection. Their relative speed depends on the problem
and the machine. The reference scope is a **single node**.

On Linux this build also supports the [opt-in O(2) memory reader](../sdpx_navigator/TRANSPORT.md). Ordinary files keep the default reader. With `BOOTLAB_STAGE_TIMING=1`, `input_mean_s` measures SDP construction and resets averaged across ranks, `nested_input_mean_s` is the portion already in updates and `panels_mean` counts panel loads per rank.

[Resident execution for sampled O(2)](../sdpx_navigator/RESIDENT.md) can reuse
one MPI job and each rank's interior-point state across calls. It is opt-in.

## Build and check

Use a Linux checkout with LF line endings, Git, Python 3.12+, a C++17 MPI compiler and
the dependencies of [SDPB at cb3fa24](https://github.com/davidsd/sdpb/tree/cb3fa24a31987954c18109f755c3259eded296af).
Use compatible MPI, Elemental, GMP, MPFR, FLINT and BLAS libraries at build time and runtime.
Set `PREFIX` to the absolute dependency prefix and `WORK_PARENT` to a writable directory
visible at the same path through a site bind. Start in the BootLab repository root.

```bash
tool="$PWD/tools/sdpx_skydive"
work=$(mktemp -d "$WORK_PARENT/skydive.XXXXXXXX")
src="$work/sdpb"
base=cb3fa24a31987954c18109f755c3259eded296af
git init -q "$src"
git -C "$src" fetch --depth=1 https://github.com/davidsd/sdpb.git "$base"
git -C "$src" checkout --detach FETCH_HEAD
SDPB_SOURCE="$src" python3 -m unittest discover -s "$tool" -p 'test_*.py'

python3 "$tool/install.py" "$src"
python3 "$tool/install.py" --check "$src"
binary="$work/solver_3.0sky"
JOBS=4 bash "$tool/build.sh" "$src" "$binary"
(
  cd "$work"
  bash "$tool/check.sh" build "$src"
  RANKS="1 4" bash "$tool/check.sh" run "$src"
)
```

The installer stages both patches in a temporary directory and checks Git blob IDs
before replacing source files. Use a fresh checkout. `--check` reads the 31 patched
files and 24 added headers. To build the β-corrected reference use `--beta-only` on
a second fresh checkout, then run `build.sh` with a new output ending in `_3.0sky`.
`--beta-applied` installs the remaining changes over that reference tree.
Additional arguments to `build.sh` go to `waf configure`. Export the compiler, include
and library paths for the MPI tests, and run them inside a suitable allocation.

The IFMA kernels check CPU capabilities. A global compiler flag such as
`-march=x86-64-v4` can still make the executable incompatible with older CPUs.
Use a portable toolchain when targeting heterogeneous nodes.

## Register a dedicated site

Start from a working base site with a top-level `dynamical_sdp` and no external solver
pin, generator override for this program or existing SDPX switches. Set `base_site`
to its directory. Use the SHA-256 printed by the reviewed build for `digest`.
Choose a fresh destination. The commands leave the base site alone.

```bash
site=sites/sdpx-next
python3 "$tool/register.py" create "$base_site" "$site" --binary "$binary" --sha256 "$digest" --mode next
python3 "$tool/register.py" verify "$site" --binary "$binary" --sha256 "$digest" --mode next
```

Select `site = "sdpx-next"` in the workspace's `bootlab.toml` and use
[a single-μ card](../../examples/ising/run-single-mu.toml) with `dual_mu = false`.
Use a separate run directory for each mode. Preflight checks the executable and the
declared switch values inside the image. A checkpoint binds both identities.
Changing the binary or switches during resume will fail. Ordinary sites without SDPX
switches retain their previous marker format. See [validation](VALIDATION.md) for the
fixed-point benchmark, stage counts and a separate numerical audit.

## Sources and licensing

**Special thanks to Yongjun Xu** for the paper
[SDPX.rs: A High-Precision Conic Solver in Rust for the Numerical Bootstrap](https://arxiv.org/pdf/2612.33256)
(arXiv:2612.33256) and for releasing [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563).

BootLab adapts the [exact accumulator](https://github.com/yongjunx23-del/SDPX.rs/blob/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/crates/arithmetic/src/exactdot.rs)
and [PSD step estimates](https://github.com/yongjunx23-del/SDPX.rs/blob/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/crates/solver/src/solver/cones/psdtrianglecone.rs)
from SDPX.rs at `7dc05f9` in C++ for Elemental, GMP and MPI. The modified implementations
identify the source in their headers. See [Apache-2.0](LICENSE-SDPX) and the
[upstream notice](NOTICE-SDPX). The SDPB code in the patches retains its
[MIT license](LICENSE-SDPB). The rest of BootLab uses the [repository license](../../LICENSE).
