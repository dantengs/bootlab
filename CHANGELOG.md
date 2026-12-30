# BootLab updates

[中文更新说明](CHANGELOG.zh-CN.md) · [Installation](README.md#quick-start)

## 2026.12-r9

- [Execution image r9](docs/en/image-r9.md) bundles SDPX, O(2), 512-bit and 832-bit scalar adapters and an optional single-μ Skydive binary. The installer extracts and verifies SDPX and remains compatible with r8.

- [`bootlab navigate`](docs/en/navigator.md) supports point evaluation, interior search, rays, constrained extrema, planar traces and fresh verification. It accepts scalar BootLab cards and the compiled O(2) model. A Python interface lets new models reuse the search.
- Added an SDPX adapter for generated polynomial matrix programs, Ising examples with Σ and GFF normalization and a four-dimensional example with known extrema. Existing `bootlab navigator` commands keep their output formats.

## 2026-12-29

### O(2) Σ-navigator experiment

- Special thanks to **Yongjun Xu** for [the SDPX.rs paper (arXiv:2612.33256)](https://arxiv.org/pdf/2612.33256) and the open-source solver.
- [`bootlab navigator left`](tools/sdpx_navigator/README.md#minimize-delta-phi-from-one-interior-point) minimizes Δφ with Δs free. It checks both normal and tangent directions in four independent cold solves and supports offline replay.
- [Boundary tracing](tools/sdpx_navigator/TRACE.md) follows the numerical zero contour in either direction and checks signs on both sides of every sample. Use `--wide` to continue outside the local window. Verified open arcs retain their stopping reason, including `DomainEdge`.
- Keep the mixed radial denominator continuous at zero residues. On nearly singular faces, recheck auxiliary sign candidates against the original mixed problem.
- Optional [memory transport](tools/sdpx_navigator/TRANSPORT.md) and [resident Skydive](tools/sdpx_navigator/RESIDENT.md) reuse the sampled input generators and solver processes within a run.
- [Direct SDPX commands](tools/sdpx_navigator/README.md) reproduce point solves, an interior search, slices in either direction and gradient checks. Archived suites can be checked offline.
- [Single-μ Skydive](examples/o2-sdpx/run-left.toml) accepts the same sampled model. Resume checks the host generator and basis layout. Converged endpoints retain the central SDP and solution.
- Initialize `findMinimumQ` in both single-μ builds so a terminal solve without an external move writes a valid Boolean. Rebuild and register a new site to update an existing installation.

### Optional single-μ Skydive kernels

- Build [the SDPX kernels](tools/sdpx_skydive/README.md) from a pinned public SDPB checkout.
  The tools include a reference build, MPI checks, per-stage timing and a decimal audit of sampled SDP solutions.
- A registered single-μ run now binds its SDPX switches and executable digest to the checkpoint.
  Use a fresh run directory to change modes. Sites without SDPX switches retain their original marker.
- The separate `wide` and `window` modes extend 512-bit Schur products and optionally share normalization
  reciprocals. The standard image and default solver selection are unchanged.

## 2026-12-20

### Choosing an Ising run

| Goal | Card | Required solver |
|---|---|---|
| Start with the standard image | [Single μ](examples/ising/run-single-mu.toml) | The site's ordinary `dynamical_sdp` |
| Use staged minimization | [Default scalar run](examples/ising/run.toml) | Site-configured `dual_mu_optimized_solver` |
| Check fixed targets for ten steps | [Fixed dual μ](examples/ising/run-dual-mu.toml) | Site-configured `dual_mu_solver` |
| Classify a list of points | [Feasibility](examples/ising/run-feasibility.toml) | Matching SDPB and converter for the selected version |

### Changes to new runs

- Eligible fixed-precision scalar navigator minimizations now start with one barrier parameter μ. Near the allowed region, the controller uses a lower μ to propose a direction and a higher μ to limit the step. It can hand off to a single-μ finish. The optimized profile reuses back substitutions and matrix products and screens eigenvalue blocks.
- The default duality gap tolerance on this staged path is `1e-15`. Explicit tolerances take precedence. Use `dual_mu = false` under `[skydive]` to keep the single-μ path and its defaults. Compare wall times only at matching tolerances and with the same endpoint checks.
- Additional profiles support batched solves and a reference calculation. Adaptive β refinement, smaller trial values and pruning require a compatible executable registered in `beta_scan_solvers`. For pinned dual-μ and sparse solvers, preflight also verifies the revision, digest and supported options. Install these external binaries separately. See [kernel requirements](docs/en/interfaces.md#dual-mu-minimization) and [optimization details](docs/zh/optimization.md).

### Searches and diagnostics

- A feasibility point table supports jump and sign decisions, records the evidence for each classification and resumes interrupted work. The example points are inputs for a new calculation.
- The driver separates solver requests, execution, replay, checkpoint handling and step selection. Replay checks the archived request and rejects repeated or misplaced managed options. A replay does not supply a new numerical result.
- The scalar generator has an optional sparse path for reusing unchanged inputs across nearby points. See [invalidation and fallback](docs/zh/sparse-perturbations.md).

### Upgrading and resuming

- A run-directory lock prevents two current drivers from writing the same trajectory. Stop older writers before upgrading. Keep the lock file in place. The operating system releases the lock when the process exits.
- Resume reads the saved card, checks physical inputs and solver identity, and validates the journal before repair. Preserve old results and checkpoints. If the driver cannot verify an old solver identity, start in a new directory.
- Scans check generator identity, solver exit status and termination evidence before reusing a point. A host wrapper with an unknown target loses cross-run reuse.
- Duplicate coordinate names and conflicting centering thresholds now fail early. Benchmark planning resolves defaults as a new run would.

The public examples cover three-dimensional Ising models. Site-specific configurations and external solver binaries are outside the source distribution.
