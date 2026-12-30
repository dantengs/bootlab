# bootlab interfaces (v1)

This document describes every layer of bootlab, the data that passes between them, and every configuration
file, so that others can extend it. It is the public form of the project's specification. Where it says
"must", the code stops with an error otherwise.

[中文版](../zh/interfaces.md)

Contents: [1 Layers](#1-layers-and-the-two-fixed-interfaces) ·
[2 One step's data](#2-one-steps-data) · [3 Physics layer](#3-physics-layer) · [4 run.toml](#runtoml) ·
[5 Translation layer](#5-translation-layer-modules) · [6 Generator input](#6-interface-1-the-generators-input) ·
[7 PMP](#7-interface-2-the-pmp) · [8 Execution](#8-execution-layer-one-dive) ·
[9 Resources](#9-resources-from-measurements) · [10 Skydive loop](#skydive-loop) ·
[11 Checkpoints and resume](#11-checkpoints-kept-generations-resume) · [12 Records](#12-records) ·
[13 Installation and sites](#13-installation-bootlabtoml-and-sites) · [14 Multi-node](#multi-node-solves) ·
[15 Probe and site generation](#15-probe-and-site-generation) · [16 Regression](#16-regression) ·
[17 Extending bootlab](#17-extending-bootlab) · [18 Local mode](#local-mode) ·
[21 Point tables](#21-bt-model2-point-tables-current-scope)

## Principles

- **Physics first.** Correct results matter most; engineering is kept to what is needed.
- **Check once, then trust.** Inputs are checked once, in `inputs.load`; later layers trust what they get and
  stop at the first error. No defensive checks inside, no automatic retries.
- **Correctness by comparison.** Every step agrees with a reference program to the digits two builds can agree
  to; the regression (section 16) is the guard.
- **Abnormal endings end the run** with the reason written down (no hanging, no retry, never "converged").
- **Resources from measured data**; physical cores only (`--hint=nomultithread`, `OMP_NUM_THREADS=1`).
- **Exact numbers.** Points, spectrum values and solver outputs are decimal strings at full precision; TOML
  floats are refused.

## 1. Layers and the two fixed interfaces

| Layer | Does | Language |
|---|---|---|
| physics | the model (`bt-model/2` JSON), the spectrum and the objective (TOML) | data |
| translation | reads and checks the inputs; evaluates the spectrum at each point; writes the generator's input; the Skydive loop (outer iterations); records | Python ≥ 3.11, standard library only |
| execution | the PMP generator writes the PMP; `pmp2sdp` writes the SDP; `dynamical_sdp` solves (inner iterations); bootlab reads the outputs | Haskell and C++ programs in one Apptainer image, started by Python through `srun` |

The two fixed interfaces, which v1 does not change:

1. **The generator's input** (`request.json`, section 6): the model file plus, for each point, its
   coordinates and its evaluated spectrum, in the form of the generator's parameter `model` section.
2. **The PMP** (section 7): SDPB 3's standard polynomial-matrix-program JSON parts, one list per point.

A new search algorithm, a new generator (for example for spinning operators) or EFM all attach at these two
points.

Every external program is started as an `srun` step inside the job's allocation (`execute.srun_argv`:
`srun --exact`, explicit `--ntasks`, `--cpus-per-task`, `--mem`, `--hint=nomultithread`,
`--cpu-bind=cores`, `--kill-on-bad-exit=1`; MPI programs through `rank_env.sh`; image programs through
`apptainer exec`).

## 2. One step's data

| # | Data | Producer | Where | Deleted |
|---|---|---|---|---|
| 1 | generator input `request.json` | `pmp.write_request` | `<scratch>/<run id>/step_<n>/request.json` | with the step |
| 2 | block tables (rational approximations of the blocks, one file per spin) | scalar_blocks, called inside the generator | `<scratch>/<run id>/blocks/p<bits>/` (one directory a precision), shared across the run's steps | after each generator call (Skydive, `skydive.Run.prune_blocks`): those neither of the last two calls made, unless Δ12 = Δ34 = 0 (the same at every point); driver.log gives the size kept and removed; the rest at the end of the run |
| 3 | PMP: JSON parts shared by the step's points, one list per point | the generator | `step_<n>/pmp/json/`, `step_<n>/pmp/<point>/pmp.nsv` | after the step; the end point's is copied to `endpoint/` |
| 4 | SDP (`block_info_*.json`, `block_data_*.bin`) | `pmp2sdp` | `step_<n>/sdp/<point>/` | after the step |
| 5 | solver output and checkpoint | `dynamical_sdp` | `step_<n>/out/`; the checkpoint in `<run>/checkpoint/` | out's small files go to `<run>/steps/<n>/`; the checkpoint is kept (section 11) |

Order: generator (1→2,3) → `k+1` `pmp2sdp` instances (4) → one `dynamical_sdp` (5) → one line in
`solves.jsonl`. `<scratch>` is node-local disk or the shared disk (section 13).

## 3. Physics layer

v1: d = 3, external scalars only.

### 3.1 The model: `bt-model/2` (JSON)

The crossing equations in the VBlock form of simpleboot's AutoEqu: for each channel and each equation a
j × j matrix of F/H (or S/T) terms. The generator reads it; its conventions are fixed (a change needs a new
format version).

```json
{
  "format": "bt-model/2",
  "name": "ising-oe",
  "dimension": 3,
  "externals": [{"name": "sig", "delta": "deltaSig"}, {"name": "eps", "delta": "deltaEps"}],
  "rows": ["odd", "all", "odd", "odd"],
  "channels": [
    {"name": "rep1+", "spins": "even", "basis": ["eps eps", "sig sig"], "matrices": [0, [[...]], ...]},
    ...
  ],
  "fixed": [
    {"name": "identity", "delta": "0", "spin": 0, "matrices": [...]},
    {"name": "external", "basis": ["sig sig eps", "eps eps eps"], "opeAngle": true, "matrices": [...]}
  ],
  "objectives": {
    "feasibility": {"constraints": ["external"], "objective": [], "normalization": [{"fixed": "identity"}]},
    "navigator":   {"constraints": ["external"], "objective": [{"fixed": "identity"}],
                    "sigma": {"shift": "1/5", "step": "3/10", "width": "6"}}
  }
}
```

| Key | Meaning |
|---|---|
| `externals` | the external scalars, each with the name of its dimension coordinate |
| `rows` | one entry per crossing equation: `odd` (odd derivatives only), `even`, or `all` (every derivative; for rows of mixed correlators rewritten with S/T) |
| `channels[]` | exchanged operators: `name` (e.g. `S+`, `T-`: representation and spin parity), `spins` (`even`, `odd`, `all`), `basis` (names of the OPE basis, length j), `matrices` (one j × j matrix per row; `0` = all zero; an entry is `0` or a list of terms) |
| term | `{"coeff": "<exact, sqrt allowed>", "F": [a,b,c,d]}`; also `H`, `S`, `T`. `coeff` defaults to 1 |
| `fixed[]` | the identity (`delta` 0, spin 0) and the external operators' own exchange (`external`; each term names `exchanged`) |
| OPE of `external` | none (a j × j positive-semidefinite constraint), `opeAngle: true` (j = 2; an extra coordinate θ, OPE vector (cos θ, sin θ)), or `opeVector` + `opeCoordinates` (components constants or coordinate names, exact rationals) |
| `objectives` | the objective variants `objective.toml` can choose: constraints, objective, normalization, and `sigma` for the Σ navigator |

Conventions (fixed):

1. `F[a,b,c,d]` is simpleboot's F^{ab,cd}_− (odd derivatives of A(z) − A(1−z)), `H` is F^{ab,cd}_+ (even
   derivatives of A(z) + A(1−z)), with A(z) = v^{(Δb+Δc)/2} g^{ab,cd}(u,v).
2. VBlock pairs `F[a,b,c,d]` with λ_{abO} λ_{cdO}; the upstream blocks with λ_{abO} λ_{dcO}. The generator
   multiplies every term by (−1)^ℓ of the exchanged spin. **Do not write this factor in the file.**
3. Odd-spin signs that the source equation carries explicitly are in the coefficients.
4. Rows of mixed correlators (where the prefactors u^q v^p differ between terms) must be written as one row
   with all derivatives: A(z) terms as `S`, A(1−z) terms as `T` (upstream's s- and t-channel blocks).
5. The navigator objective is the identity's contribution; the Σ normalization (simpleboot's
   `SigmaNavigatorNormalizer`) sums the trace of each channel's matrix over dimensions gap+shift, +step, …,
   gap+shift+width of every continuum; isolated operators are not counted. With coefficient +1, allowed points
   have N < 0.

The point's coordinates are, in this order: the externals' dimensions, then θ (`opeAngle`) or the
`opeCoordinates`, then any extra spectrum parameters (3.2).

The generator checks the file when it reads it (first step): names unique and defined, one j × j matrix per
row, F only in `odd` rows and H only in `even` rows, `exchanged` exactly in the external terms, dimension
expressions exact rationals.

### 3.2 The spectrum: `spectrum.toml`

```toml
format = "bootlab-spectrum/1"
default_above_unitarity = "0"     # every (channel, spin) not set below starts at unitarity + this

[[gap]]                           # exactly one of delta and above_unitarity
channel = "rep1+"
spins   = [0]                     # a list, one spin, "2-40", "2-40:2", or "all"
delta   = "3"

[[isolated]]                      # an operator outside the continua, OPE unknown (j x j PSD)
channel = "rep1+"
spin    = 2
delta   = "delta_tprime"          # may refer to point parameters
```

- Values are strings or integers: exact decimals, or `+ − × ÷` and parentheses of point parameters and
  decimals. They are evaluated with `fractions.Fraction` at each point and written as exact decimals; a value
  that is not a finite decimal is an error.
- A parameter that is not a model coordinate becomes an extra coordinate after the model's. The generator gets
  only the model coordinates and the evaluated spectrum.
- Spins: `"all"` = the channel's allowed spins in the run's spin list; a range takes the allowed spins in it
  (also beyond the spin list); a list must name allowed spins only; empty after expansion is an error.
- Errors (at load): unknown key, unknown channel, a spin the channel does not allow or negative, a (channel,
  spin) set twice, not exactly one of `delta`/`above_unitarity`. At a point: the same isolated operator twice.
- Warnings (at the start, in `driver.log`): negative above-unitarity values; a gap or isolated operator below
  unitarity (d = 3: 1/2 for spin 0, ℓ + 1 for ℓ ≥ 1); an isolated operator above its continuum; a spin not in
  the run's spin list.

### 3.3 The objective: `objective.toml`

```toml
format = "bootlab-objective/1"
kind   = "navigator"                                     # one of the model's objectives
# sigma = { shift = "1/5", step = "3/10", width = "6" }  # overrides the model's Sigma parameters
```

The model is copied into the run directory as `model.json` with `sigma` replaced key by key; the generator
reads that copy. Two navigator normalizations are in use: Σ (`navigator`, comparable with simpleboot) and
GFF (`navigator_gff` in `examples/ising-gff`: the GFF double-trace exchanges as normalization, as in
Hyperion's Ising navigator). Both give the same allowed/excluded decision and island boundary; N and the path
differ.

### 3.4 Points

A point maps coordinate names to decimal strings. Coordinates = model coordinates + extra spectrum parameters;
`run.toml [coords].names` must equal this list, and the gradient, Hessian and steps use its order.

<a id="runtoml"></a>
## 4. `run.toml`

```toml
format = "bootlab-run/1"
name   = "<run name>"                      # the run directory is <runs>/<name>-<yyyymmdd-hhmmss>

[inputs]                                   # relative to run.toml
model = "model.json"; spectrum = "spectrum.toml"; objective = "objective.toml"

[numerics]
lambda       = 11                          # odd, >= 3; nmax = (lambda + 1) / 2
block_preset = "simpleboot"                # "simpleboot" (by Lambda) or "hyperion" (by nmax; then give spins)
# spins = [0, 1, 2, ...]                   # the spin list (default: the preset's)
# block_precision = 1024                   # bits (default: the preset's)
# solver_precision = 785                   # pmp2sdp and solver (simpleboot: 785 for Lambda <= 19, else 1024)

[coords]
names = ["deltaSig", "deltaEps", "theta"]

[skydive]
start = [...]; box_min = [...]; box_max = [...]       # one string per coordinate
max_steps = 300
stop_on_negative = false
hessian_guess = []                         # diagonal of the initial Hessian; [] = the solver's own
find_boundary_direction = []               # [] = minimize N
find_boundary_when_allowed = true          # push along it only after N < 0
gap_upper_limit = "1e-12"                  # required
# gap_upper_limit_track = "1"              # c; "off" = a fixed limit
# gap_upper_limit_track_floor = "0.1"      # kappa
# gap_upper_limit_first_only = true        # only with track "off": true = 0 (no limit) after the first solve
# gap_threshold_tighten = true
# infinitesimal = "1e-20"                  # for scalar runs, 1e-40 <= h < 1e-25 requires the wide generator
# block_timings = "/abs/path/checkpoint/block_timings"   # a new run: another run's block costs, no timing run
# mixed_precision = false                  # true: section 10.1
# precision_return_after = 3               # 10.1: healthy calls at full before going back down (untested)
# precision_return_limit = 2               # 10.1: times a run may go back down (untested)
# precision_return_margin = 10             # 10.1: digits above 30 a return asks for (untested)
# large_steps = false                      # true: section 10.2
# keep_checkpoints = 2                     # kept generations left after each record (section 11)
# large_steps_sign_cooldown = 3            # left out: no more large steps after N changes sign (10.2)

[solver]                                   # SDPB options by flag name, over skydive.solver_defaults(nmax)
[dynamical]                                # dynamical_sdp's own options, over skydive.DYNAMICAL_DEFAULTS

# [exec]
# site = "mysite"                          # else bootlab.toml's site

# [resources]                              # left out: one node
# nodes = "auto"                           # or ["host1", "host2"] of one type
# max_nodes = 3; min_cores = 256; mem_gb = 300; prefer = ["typeA"]
# allow_multinode = true                   # overrides a site's allowed = false
```

The solver defaults are those the reference program passes at this nmax (SDPB's options by nmax, plus
dynamical_sdp's defaults); `tests/test_skydive.py` pins them. `--maxRuntime` is the job's remaining time minus
15 minutes. `load` refuses `gap_upper_limit` ≤ the solver's `dualityGapThreshold` (the first solve would end
`optimal` at once), `infinitesimal` below 1e-40 for scalar runs or 1e-25 for built-in models,
`gap_upper_limit_track` outside (0, 3], and unknown keys in
`[resources]`.

`[numerics] solver_precision` sets the run's full solver precision. `[solver] precision` also sets it, including
on existing cards. If both are present they must agree. Each call uses its selected bits for `pmp2sdp`, SDPB,
the solve record and the checkpoint layout. The scalar generator can use higher-precision block tables.

## 5. Translation layer: modules

| Module | Role | Main entry points |
|---|---|---|
| `inputs.py` | reads and checks model, spectrum, objective, run.toml; spectrum at a point | `load(run_toml) -> Problem`, `resolve_spectrum(problem, point)`, `spectrum_warnings` |
| `numbers.py` | exact decimals and the expression language | `Expr(text).value(env)`, `decimal_text(Fraction)`, `Num` (a decimal string written as a JSON number) |
| `pmp.py` | the generator's input and run; PMP lists and labels | `write_request`, `generate`, `pmp_lists`, `write_labels` |
| `skydive.py` | the Skydive loop, records, endings; solver defaults | `Run.loop`, `Run.step`, `gap_threshold`, `tracked_gap_limit`, `optimal_ending`, `solver_defaults`, `start_state`, `resume_state` |
| `execute.py` | sites and installation; `srun` steps; `pmp2sdp` waves with the memory watchdog; `dynamical_sdp`; reading its output; scratch choice; copies between nodes; checkpoint generations | `load_site`, `srun_argv`, `build_sdps`, `run_dynamical_sdp`, `read_dive`, `classify`, `choose_scratch`, `distribute`, `keep_generation`, `restore_generation` |
| `layout.py` | nodes for a run from the site and bench; the allocation check | `choose_nodes`, `resume_plan`, `check_allocation`, `permitted` |
| `bench.py` | the bench files; solver processes; `pmp2sdp` processes and instances | `load_bench`, `solver_procs`, `grid_ok`, `pmp2sdp_procs`, `pmp2sdp_at_once`, `sdp_build_row` |
| `cli.py` | `run`, `resume`, `submit`, `summary`, `regress`, `probe`, `site` | `main` |
| `probe.py` | the cluster probe | `plan`, `node`, `pair`, `merge` subcommands |
| `sitegen.py` | a site from the probe; site diff | `generate`, `choose_scratch`, `multinode` |
| `receive.py` | the receiving end of a copy between nodes | `serve` |
| `regress.py` | the regression check | `check(run_dir)`, `input_dir` |
| `rank_env.sh` | per-rank network device, then `exec` the rest | see 14 |

## 6. Interface 1: the generator's input

One call per step handles all `k+1` points: `<generator> pmp <request.json>` (in the image:
`/opt/bootlab/bin/generator`, which sets the generator's libraries and its scalar_blocks script).

```json
{
  "model": {"name": "data", "file": "<run>/model.json", "lambda": 11, "blockPreset": "simpleboot"},
  "objective": "navigator",
  "points": [
    {"name": "c", "coords": [0.519, 1.4, 0.956],
     "spectrum": {"twistGap": 0, "gaps": [{"channel": "rep1+", "spins": [0], "gap": 3}], "isolated": []}},
    {"name": "plus_0", "coords": [0.51900000000000000001, 1.4, 0.956], "spectrum": {"...": "..."}}
  ],
  "out": "<step dir>/pmp",
  "blocks": "<run's block directory>",
  "cores": 128
}
```

- `model` has the field names of the generator's parameter `model` section (`blockPrecision`, `spinList`
  when given in `[numerics]`).
- `coords` are in model-coordinate order, JSON numbers written with all their decimal digits; `spectrum` is the
  point's evaluated spectrum (same convention).
- Points: `c` (centre) and `plus_0` … `plus_{k-1}` (coordinate i plus ε). The neighbours are computed in exact
  decimal arithmetic.
- The generator reads each coordinate to 512-bit floating point, builds each point's bound, computes the block
  tables (identical tables once for all points), and writes the parts with the upstream numerical code
  (Hyperion's `makeSDPBInput` path). Its own scheduling: worker processes on the node (a CPU pool of `cores`),
  each point's plan computed once on a worker, normalization parts split into about max(512, cores) pieces
  and summed in upstream's order, so the parts are byte-for-byte those of the upstream code.
- The ordinary scalar generator keys block tables by about 31 decimal digits of Δ12. For 1e-40 ≤ `infinitesimal`
  < 1e-25, all points use the wide generator at `/opt/bootlab/bin/generator-wide` (override `generator_wide`
  in `site.toml`) and a separate `wide/` build directory. If the image lacks that program, generation fails without a fallback.

## 7. Interface 2: the PMP

```
<out>/json/*.json       standard SDPB 3 PMP JSON parts; shared parts written once for the step
<out>/<point>/pmp.nsv   the point's list of parts (NUL-separated absolute paths), given to pmp2sdp --input
<out>/workers/          the generator workers' logs
```

Part file names carry the constraint label (`continuum_<channel>_l<spin>_<u|d><gap>_mat_…`,
`isolated_…`) and a hash. Compare parts by label and content, not by file name. At convergence the centre's
parts are copied to `<run>/endpoint/pmp/parts/` with `pmp.nsv`, `precision` and `labels.json` (for EFM).

## 8. Execution layer: one dive

Before it, the step's PMPs from one generator call, under a watchdog: when the call's logs, its output
directory and its block directory all stay unchanged for longer than 5 times the run's first generator call
(at least 10 minutes; 1 hour before a call has been timed), the call is ended and the run ends as
`unfinished: generator stalled after N s without output …`, with the limit's basis and the last lines of
`generator.err` (a generator has been seen to hang silently in its parts stage); the checkpoint is intact and a resume
starts the step again, as after maxRuntime. driver.log gives the limit.

1. `k+1` `pmp2sdp` instances (`pmp2sdp --precision <p> --input <pmp.nsv> --output <sdp dir>`), in waves
   (section 9).
2. One `dynamical_sdp` on all physical cores of the node(s) (or the bench's choice), with `--sdpDir` the
   centre's SDP, `--newSdpDirs` the neighbours', `--checkpointDir <run>/checkpoint`, warm-started from the
   previous solve (cold at the first), plus the step's options (gap upper limit and threshold, the BFGS state:
   gradient, Δx, Hessian, total iterations, boundary direction).
3. Read `out.txt`, `skydiving_out.txt` and the vector files into a `Dive`:

```python
@dataclass
class Dive:
    verdict: str          # "stepped" | "optimal" | "aborted"
    reason: str           # the solver's terminateReason as written, or "failed: <program> exit <code>"
    primal: str; dual: str; gap: str
    navigator: str | None # N; None when optimal (the solver computes no N then)
    ext_step: list[str]   # the step Δx
    gradient: list[str]; hessian: list[list[str]]   # BFGS
    iterations: int       # cumulative, passed back at the next step
    alpha_p: str; alpha_d: str; beta: str; climbed: bool; find_minimum: bool
```

| Solver ending | verdict |
|---|---|
| `met criteria to update sdp input files` | `stepped` |
| `primal-dual optimal` (and the other normal endings) | `optimal` |
| `maxIterations`, `maxRuntime`, SIGTERM (exit 15) | `aborted`, `unfinished: <reason>` |
| `maxComplementarity`, primal/dual step too small | `aborted`, `stalled: <reason>` |
| a program exits non-zero or its output is missing | `aborted`, `failed: <program> exit <code>` |

An unknown `terminateReason` stops the run (`execute.classify`): add it there.

## 9. Resources from measurements

Each of the three stages (generator → `pmp2sdp` → solver) has the whole node in turn.

| Stage | Parallelism | How bootlab chooses |
|---|---|---|
| `dynamical_sdp` | MPI, once per step | from the bench rows of this node type on one node: the problem nearest in size (distance \|ln(N/Nᵢ)\| + \|ln(blocks/blocksᵢ)\|), its fastest process count, among counts with a non-degenerate grid; no rows: all physical cores. Fixed for the run (the warm-start chain needs it) |
| `pmp2sdp` | MPI, scales poorly | p = max(1, min(31, ⌊cores ÷ points⌋)) processes per instance. Unless a valid bench row gives peak P, convert the centre alone and sample the cgroup every 0.2 s (memory.current − file + shmem). Without cgroup data use the rise in MemTotal − MemAvailable. With M = allocated memory − driver_reserve and k = ⌊M ÷ (1.15 P)⌋, run at most min(k, ⌊cores ÷ p⌋, points left) instances at once. Split M evenly across that limit. Recheck resources on resume. Use one instance if no positive sample was obtained. The cgroup watchdog cancels the wave and fails the step if any instance exceeds 95% of its share. |
| block tables | scalar_blocks threads, inside the generator | k = min(tables, cores ÷ 4) tables at once, cores ÷ k threads each |

The generator watchdog checks progress at most 30 seconds apart and wakes when the process exits. The solver scheduler uses only positive finite timings. Bench measurements discard nonzero exits, iteration resets, decreasing times and intervals below clock resolution.

**Non-degenerate grid**: Elemental's default process grid takes rows = the first divisor of p from ⌊√p⌋ up;
p = 127 gives 127 × 1 (slow), 128 gives 16 × 8. Powers of two always qualify.

<a id="bench-files"></a>
**Bench files** `sites/<site>/bench/<node type>.json` (`format = "bootlab-bench/1"`): `node_type`,
`physical_cores`, `sockets`, and lists of rows with their source:

| List | Row fields (main) | Read by |
|---|---|---|
| `solver` | `problem`, `model`, `lambda`, `N`, `blocks`, `precision`, `program`, `nodes`, `procs_per_node`, `s_per_iter`, `max_memused_gb`, `transport` (several nodes; default `ib`), `source` | `bench.solver_procs`, `layout.choose_nodes` |
| `sdp_build` | `problem`, `model`, `lambda`, `N`, `blocks`, `precision`, `program`, `instances`, `procs`, `sdps`, `wall`, `per_sdp`, `peak_gb_per_instance`, `held_mb` (rows of `bootlab bench`), `cgroup_peak_mb`, `source` | `bench.sdp_build_row` (rows with `held_mb`): the Skydive loop's `pmp2sdp` memory (10) |
| `generator` | `problem`, `model`, `lambda`, `precision`, `points`, `cores`, `program`, `wall`, `node_gb`, `source` (rows of `bootlab bench`; older rows: a whole step) | for people |
| `blocks`, `copy`, `rdma`, `pmp_size`, `nfs` | measurements of each stage | for people |

A missing bench file means: all physical cores, one node, `pmp2sdp` measured at step 1. A step that finds an
`sdp_build` row of `bootlab bench` for its model, Λ, precision and `pmp2sdp` processes on its node type takes
k from that row's `held_mb` and does not measure the central SDP alone first.

**`bootlab bench <run.toml> [--node H] [--time] [--dry]`** (`benchrun.py`): one job of one whole node, via
`submit` (`bench run <run.toml>` in the job; in local mode in the background). At each precision a run calls
at first (the problem's; with `mixed_precision` also the ladder's choice at `gap_upper_limit`, 10.1) the generator
writes the PMP of the run's start point alone on all physical cores (a `generator` row: its wall time, `node_gb`
the rise of the node's MemTotal − MemAvailable) and one `pmp2sdp` with the processes a run gives an instance
(`pmp2sdp_procs` for the run's points) makes its SDP (an `sdp_build` row: wall time, the held memory as a step
measures it). Then `sdpb_3.0sky` runs `--maxIterations 12` at full precision on
all physical cores and on half of them (`grid_ok` counts only). Seconds per iteration = (t₁₂ − t₄) / 8 from the
iteration table (whole seconds). Each count gives one `solver` row (`model`, `lambda`, `N`, `blocks`,
`precision`, `program`, `nodes` = 1, `procs_per_node`, `s_per_iter`, `source` = the date and the machine's
sockets, CPU model, physical cores and memory), appended to `<site bench>/<node type>.json`.

<a id="skydive-loop"></a>
## 10. The Skydive loop

### Dual-mu minimization

New `run` and ordinary `submit` calls select the staged controller by default for fixed-precision
scalar Sigma and GFF navigator minimization. The single μ lead uses the card's gap cap. At a primal
upper bound of `1e-6` or less the next stage uses adaptive, stable centering, relative entry, a warm
low state with a shift limit of 10 and a low handoff factor of 1. A centered feasible interval entirely
below zero allows a fixed-coordinate finish subject to the usual optimality tests. The default
`dualityGapThreshold` for this profile is `"1e-15"` with threshold tightening off. Explicit tolerances
are preserved. Set `dual_mu = false` under `[skydive]` to retain the single μ default of `"1e-6"`.

Boundary directions, mixed precision, large steps, early stopping on a negative value, explicit
tightening, explicit fixed-target or climbing controls, `freezeOnNegative`, and tolerances at or above
`1e-12` keep their own settings. Explicit dual-μ cards keep their chosen mode. The driver saves resolved
defaults in the run directory. Resume, replay and regression read literal cards. Python clients can
request new-run selection with `inputs.load(path, fresh=True)`.

Set `dual_mu_optimized_solver` to the absolute path of the pinned executable in a shared directory
in `site.toml`'s `binds`. Keep `dynamical_sdp` for single μ and `dual_mu_solver` for older cards.
The [deployment checks](../../src/bootlab/dual_mu_deploy.py) pin the revision and binary digest.
New eligible staged runs use `[skydive] dual_mu_profile = "optimized"` with kernel `0e93033`.
This reuses one response per direction, shares products within a Newton iteration and screens
blocks before the high-precision spectrum calculation. Set `"batched"` to combine response
columns, `"reference"` to disable these optimizations on the same binary, or `"legacy"` to use
the earlier `ca0ff57` binary. Saved cards without a profile retain their previous solver.
Low-μ beta proposals use a separate `dual_mu_beta_solver` with no optimized profile.
Optional sparse perturbations use `sparse_solver` at revision `8fc440a` in either single μ
or staged dual μ. Check this binary with `bootlab check-dual-mu --site <site> --sparse`.
The external executables ship separately. With the site's environment loaded, run
`bootlab check-dual-mu --site <site> --optimized` on a compute node. Omit the switch to
check the original binary or use `--beta-proposals` for proposal runs. Submission checks the host file.
Run and resume also verify the visible file, solver version and flags inside the site image before
using run state. A different build requires separate validation and an updated pin.

For an ordinary single-μ run, set `dual_mu = false` and omit dual-only controls.
Saved cards without a dual setting retain single μ. A dedicated single-μ site may set
`dynamical_sdp_sha256` to the lowercase digest of its absolute `dynamical_sdp` under
a shared bind, with no generator override. Use explicit single μ on that site.
The lead and post-handoff steps of a dual-μ run keep its pinned binary, omitting
paired-only flags. Use distinct run directories when comparing kernels or profiles.

Run `bootlab run examples/ising/run-dual-mu.toml` on a configured site for a ten-step check.
Set `[skydive] dual_mu = true` for minimization with no boundary direction. The two raw trace targets
`dual_mu_high_gap` and `dual_mu_low_gap` default to `1e-10` and `1e-12`. The solver divides tr(XY) by the
total PSD row count to get μ. The entry limit stays at `1e-3` in this mode. The high target must be at
most this limit. Give the targets disjoint windows of radius `centeringRThreshold` and keep both this
radius and `[solver] dualityGapThreshold` below the low target. Large objectives can still lead to early
termination on the normalized gap. Use quoted decimals and `0 < stepLengthReduction < 1`.

Each call saves the high state, proposes an external move at low μ, restores the high state and
applies `dualStepSize × raw_dp`. Mixed precision starts from the low target and uses the smaller of
that target and the reported gap on later calls. Straight, near-full steps use
`large_steps_dual_mu_growth` (default 2) when large steps are enabled.
The cache lives in memory unless `dual_mu_cache_dir` points to a directory outside the checkpoint.
Relative paths start in the run directory. Multi-node calls require a path under that shared directory.
Every call creates its own private cache. Resume, retry and precision changes rebuild it.
The journal records `solver_mode`, the effective entry limit and the solved coordinates. At the step
limit, the point in `result.json` may be the proposed next point.

### Adaptive dual μ and single μ finish

For an explicit fixed-mode card, add `dual_mu_adaptive = true` under `[skydive]`.
The kernel must emit `finite-mu low_state` before restoring the high state. Both configured
trace targets serve as starting values and floors, with `100 × low ≤ high ≤ 1e-4`.
The controller changes only the next call.

* For the smaller of the two step lengths, multiply the high target by 4 below 0.01, by 2
  from 0.01 to below 0.1, and by 0.5 above 0.8. Otherwise keep it. Clamp to its floor and 1e-4.
* At the current point use the low primal objective P, dual objective D and trace T. For positive D,
  round `0.01 × D × T / max(T, P-D)` down to a power of ten. Clamp between the low floor and
  the new high target divided by 100. The relative width at the next point can differ.
* Switch to single μ at the actual next point if P is negative or if the low target has reached
  its floor and D is at most 100 times that floor. Otherwise a nonpositive D requests the low
  floor first. A high interval enclosing zero alone cannot trigger the switch.

The `dual_feedback` in `solves.jsonl` records low diagnostics and the next choice. Resume and
retry follow the accepted source step, including its displacement, gradient and Hessian.
The switch is permanent and keeps the same executable and checkpoint. Endpoint certification
still requires the objective interval, residuals and gap.

### Stable centering for adaptive dual μ

For a dual μ executable supporting `--stableDualCentering True`, enable all three options under
`[skydive]` in the minimization card.

```toml
[skydive]
dual_mu = true
dual_mu_adaptive = true
dual_mu_stable_centering = true
```

Staged search enables stable centering. Only the active adaptive dual stage receives the kernel flag.
Fixed dual μ, single μ finishing and EFM calls keep their original arguments. The same switching
rules apply. Without relative entry a new run keeps the low target at its configured floor.
A warm restart first honors both targets selected by the last
accepted call. An inherited wider low target may subsequently stay fixed or tighten.

Before increasing the high target, check progress against the low interval. The first-order estimate
`−g·Δp` uses the low gradient and the actual, already damped displacement. Hold the high target
if this estimate reaches 5% of D or the previous accepted lower bound minus P reaches 5% of that
previous lower bound (`hold_progress`). Also hold it if D exceeds the previous upper bound
(`hold_rebound`) or a zero crossing requires tightening the low target. The 5% rule is a search
heuristic. A dual call using these rules records `dual_mu_stable_centering` in the journal.

### Optional beta scan controls

The pinned kernel keeps the original grid by
default and restores the winning direction and step together. In dual-mu mode the low state still proposes
the direction, the high state sets the safe step and damping is applied once. Historical trajectories may change.

In the top level of `site.toml` list only executables supporting all four options. Use exact names or
paths as selected by the site or generator. This example enables scanning for the optimized binary.
Register other verified programs separately. The site generator preserves this list.

```toml
dual_mu_optimized_solver = "/shared/kernels/optimized/dynamical_sdp_dual_mu_3.0sky"
beta_scan_solvers = ["/shared/kernels/optimized/dynamical_sdp_dual_mu_3.0sky"]
```

Add the desired options to the existing `[dynamical]` section in the run card.

```toml
betaRefineSteps = 4
betaRefineThreshold = true
betaScanFloor = "0.01"
betaPrune = true
```

`betaRefineSteps` sets a nonnegative integer budget of extra probes, default 0. After a failed threshold
search the solver can bisect both sides of an interior winner, keeping the first candidate on ties.
`betaRefineThreshold` lets an early success spend that budget trying smaller betas with steps still
strictly above `stepMaxThreshold`, provided this threshold is at least `stepMinThreshold`. A positive
`betaScanFloor` permits halving below the grid and cannot exceed a nonnegative `betaScanMin`.
`betaPrune` can skip an eigenvalue test only for a common step equal to the minimum of both sides.

Single-point scans and positive `finiteDualityGapTarget` calls skip refinement. Dual-mu calls use beta 1.
Refinement can start after a hot switch to single mu. If these options remain in the card, list the new
executable too. Omit all four for older builds since even zero and false are passed to the solver.
Offline replay needs no executable declaration. Endpoint checks still use the active step's thresholds.

### Single-mu defaults and common steps

Semantics follow the reference program's Skydive loop (and simpleboot's driver), with the differences below.
Each step:

1. **Options.** Gap upper limit: step 1 (and a cold resume's first) `gap_upper_limit`; then with tracking
   (default c = 1) `min(gap_upper_limit, max(c·|N_prev|, κ·|N_ref|, 1000·floor))`, κ =
   `gap_upper_limit_track_floor` (0.1), floor = 1e-30, N_ref = N_1, the run's first N, until the run's first record
   with `findMinimumQ` false (b, the solver looking for the boundary). From b on there is no κ term:
   `min(gap_upper_limit, max(c·|N_prev|, 1000·floor))`; with `gap_upper_limit_track_floor` set by hand, κ·|N_b|.
   There is no κ protection while the run looks for the boundary: a cold start's N_1 is at its gap, far above the
   boundary's scale, and κ·|N_1| held the gap there with N undecided; a floor tied to
   any one N is overtaken as |N| goes on falling; a finished boundary run (κ 5e-11 by hand) had none in effect, and
   the slow approach from above that κ is for has been seen only while the solver minimizes N. A resume
   finds b in the records. With `"off"`, `first_only` passes 0 (no limit) from step 2, else the setting. Stopping
   threshold: with `gap_threshold_tighten` (default) `max(1e-30, min(setting, 1e-3·|N_prev|))`, else the
   setting. Phases (`gap_phase` in each record): `finding_minimum` before b; `travel` from b, the gap following |N|
   and the threshold tightened, so that no call ends optimal early (without tightening, a run started on its
   way ended optimal a few steps after b); `finish` from b with `gap_threshold_tighten = false`. The
   finish is decided by hand: resume with `gap_threshold_tighten = false`, and the next call whose gap is below
   the threshold ends optimal (there N goes to 0 and 1e-3·|N| would stay 1000 times below the gap). No
   automatic criterion yet: candidates tried on saved records fired too early. Travel is to be trusted at a small
   gap only: two points a run reached at a gap of 1e-15 with N < 0 were excluded once solved to a gap of 6e-29,
   while at 7e-23 a run moved 2e-7 a step. Each record has `gap_limit_reference` (`N_1`,
   `none from step b (boundary)` or `N_b (step b)`), `gap_threshold_tightened` and `gap_phase`, and `driver.log`
   says them. The boundary direction, once on, stays on.
2. Generate the PMP of x and its neighbours, then dive.
3. Write one line to `solves.jsonl`.
4. Decide, in this order:
   - `aborted` → end: `unfinished` (with the solver's reason, `unfinished: …` or `stalled: …`) or `failed`;
     stay at x;
   - `optimal` → if primal and dual objectives have the same sign: `converged`, `allowed` (N < 0) or
     `excluded` (N > 0), copy `endpoint/`; opposite signs with the boundary direction on: `converged:
     boundary` (N reported 0, `n_bound` = the gap); otherwise `stopped: N undecided at optimal` (checkpoint
     kept; tighten the threshold and resume);
   - `stop_on_negative` and N < 0 → `stopped: negative navigator`, at x + Δx;
   - x + Δx outside the box → `stopped: left box`, at x;
   - steps used up → `unfinished: max steps`;
   - else x ← x + Δx, pass iterations, gradient, Δx, Hessian on; turn the boundary direction on if given and
     N < 0.

Why the gap upper limit tracks N: one step's length grows roughly like √gap; a limit far below |N| forces tiny
steps, one near |N| lets the point move (an Ising Λ = 19 run from a standard start converged in 84 steps
with the present rule, against 192 with an earlier version of it). Note: an `allowed` end point is a point with N < 0, not N's unique minimum; along flat
directions the end points of two runs can differ by far more than N does.

### 10.1 Mixed precision (`mixed_precision = true`)

Off by default; `bin/bootlab regress` runs at full precision. The solver and `pmp2sdp` run at the lowest
precision P of {384, 512, 768, 1024} below the problem's `solver_precision` with
`0.30103·P − 95 − 0.6·log10(1/gap) ≥ 30` digits (the gap of the last record, `gap_upper_limit` at the start),
else at full precision; up to full and back down under the rules below. Basis (measured): 78 and 83 digits lost with `infinitesimal` 1e-40 at
Λ = 23 and 27, whole steps 2.3–2.6 times faster at 384–512 bits there; 68 digits lost with 1e-20 at Ising Λ = 11
(384 bits agreed with 785 bits and with the reference program to 47.5 digits); at gap 6.8e-21 the steps at 384
and 512 bits agreed with 785 bits to 40.9 and 80.2 digits (62 lost by the formula); on a larger problem (N ≈ 2300,
about 220 blocks, 1024 bits full) at gap 1.9e-14, 512 bits agreed with 1024 to 54.6 digits (91 lost). The loss is the largest measured, 91, with some room: 95. The rule gives 512 bits from a gap of 1 down to
1e-30 (41 digits there); 384 bits are never chosen.

What it saves is the solver's iterations, so the gain is their share of a whole step. At Λ = 23 and 27 with 1024
bits full they are most of a step (the 2.3–2.6 above). At Ising Λ ≤ 19 (785 bits full, 3 iterations a step) they
are about a fifth: at Λ = 19, steps 2–40, the iterations took 546 s at 785 bits and 344 s at 512, while the
generator (559 s), `pmp2sdp` (342 s), the solver's start (688 s) and loading and saving (420 s) did not change; the
gain is lost in the differences between two nodes. In bootlab, on a larger problem (N ≈ 2300, about 220 blocks,
1024 bits full), steps 2–6 at 512 bits were 1.27 times faster as whole steps: the iterations about 1.6 times, while the
generator and `pmp2sdp` took about 220 s a step at either precision. So a whole step in bootlab gains less than the
2.3–2.6 above, which were measured with the generation at the lower precision too.

- **Health check**: the call aborted; `findMinimumQ` is true after a stepped call where it was false (the path
  left the allowed region; from true to false, entering it, is the usual path of a run started outside);
  a call that neither climbed, started cold nor started a large step ahead (10.2) made more than max(4, 2 × the
  median of the last 5 such calls) iterations. N's sign is not checked.
- **States** (`precision.decide`; each record's `precision_state` is the state of the next call, its
  `precision_next` that call's precision, `precision_note` why when either changes; `summary.md` lists the changes
  under "Events", and the job's output has a line starting `>>` for each). Everything follows from the records, so a resume needs nothing else; a record from before
  these states counts as low when its `precision_next` is below full, else high.
  - **low**: a call that fails the health check goes to **confirm**, or to **locked** when it comes within 5 calls
    of going back down. When no rung below full keeps 30 digits at the gap: **locked**.
  - **confirm**: the same call again at full precision, at the same point with the same BFGS state, from the
    generation kept for the record before it (none: from scratch, as the call was); the call below full keeps its
    record and its logs go to `steps/<n>-<P>bits/`; an aborted call below full is confirmed the same way. If the call
    at full fails the check too, the behaviour is the path's, not the precision's: back to **low** at the ladder's
    choice, from the call at full's step and generation (an aborted call ends the run, as at any precision). If it
    passes: **high**.
  - **high**: full precision. **Locked** when the run has gone back down `precision_return_limit` times (2) or no
    rung below full keeps 30 + `precision_return_margin` (10) digits at the gap; **low** at the lowest rung that
    keeps them after `precision_return_after` (3) calls at full in a row that pass the check (the confirming call
    counts; climbing calls neither count nor break the run). The three defaults are starting values, not measured.
  - **locked**: full precision to the end.
- **End**: an `optimal` call below full precision starts the full-precision search from the candidate
  coordinates. Its logs go to `steps/<n>-<P>bits/`. The full-precision call can take another external step
  using the run's own gap settings. The endpoint spectrum uses the solve where the search actually converges.
- **Checkpoint**: the binary checkpoint stores each number in a size set by the precision and does not store
  the precision, and `dynamical_sdp` cannot read one of another precision (its text checkpoint would mean writing
  X and Y as text at every call below full precision). Before a call at another precision than its generation's
  (`layout.json` `precision`; none: the problem's) the driver rewrites that generation at the call's precision as
  the next generation (`precision.convert_checkpoint`): up, the limbs padded with zeros (the same numbers); down,
  each number cut to its most significant limbs, as GMP's own floats truncate (2^-576 relative at 512 bits, far
  below the digits a call keeps). Mixed precision turned on for a run whose checkpoint is at full precision starts
  at the ladder's choice. A resume continues with the latest applicable `precision_next`. A pending confirmation
  repeats its call from the same source checkpoint. Section 10.2 describes how jump rejection affects precision.
- The generator works at the call's precision too (its request's `blockPrecision`, `pmp.model_section`: its
  block tables and its arithmetic; at most `block_precision` when the problem sets one); at full precision the
  request is the one without mixed precision, so the PMP is the same file. The block tables of each precision are
  in a directory of their own, `blocks/p<bits>`: their file names have no precision, and the generator builds a
  table only when its file is missing (before this was fixed, a full-precision call at a point
  already solved at 512 bits read the 512-bit tables). `pmp2sdp`'s memory is measured again when the precision
  rises (or taken from a bench row, 9).

### 10.2 Large steps (`large_steps = true`)

Off by default. The next point is x + m·Δx instead of x + Δx, m chosen from the current call
and the previous accepted step (`jump.py`; rules taken unchanged from earlier research runs). An external step's length is set by the gap, not by how far
the boundary is; on a straight stretch of the path a point m steps ahead costs about 1.2 more iterations a step,
against a whole call's fixed cost.

- c = cos(Δx/α, the previous Δx/α), α = `alpha_d`. m = 1 while cooling down, when c ≤ 0.99 or the call climbed;
  2 when c ≤ 0.999; else ⌊0.5/α⌋ within [1, 8]; 1 when x + m·Δx leaves the box.
- After a call that started m > 1 steps ahead: `findMinimumQ` from false to true (the path left the allowed
  region) → no stop: back to the point before the jump and m halved, rounded down (⌊m/2⌋), taken again; if that
  leaves the region too, halved again, down to m = 1; a call at m = 1 that leaves it is a normal iteration (the
  path may leave the region and come back), which goes on. The rejected call keeps `jump_retry` with `m` for
  the retry, `step` for the source's step number, and `record` for the source's one-based record number in
  `solves.jsonl`. Each retry uses that record's Δx, gradient, Hessian and navigator, and restores
  `checkpoint/kept/<record>`. A step number may repeat after a precision confirmation. Older `jump_retry`
  entries without `record` use the last accepted step before the rejection.
  Going back spends at most ⌊log₂(M)⌋ additional calls (3 at M = 8). From true to false (entering it, the usual path of a run started outside; N
  changes sign with it) → m = 1 for the next 2 calls; otherwise N changed sign → no more large steps in this run
  (with `large_steps_sign_cooldown = k`: m = 1 for the next k calls only); more than
  3 + 1.5(m − 1) iterations, or c < 0.98 → m = 1 for the next 2 calls.
- The BFGS step passed on is m·Δx. An accepted record keeps the solver's Δx (`ext_step`) and `jump` = m.
  A pending retry survives an aborted solve or a driver error. A resume uses the source's BFGS and boundary
  state and retries the same multiplier. The checkpoint stays available until an accepted result is recorded,
  including when `keep_checkpoints = 1`.
- Jump rejection takes precedence over mixed precision confirmation. Rejected calls leave precision and
  direction decisions to the accepted steps. A call at m = 1 goes through the ordinary mixed precision rules.
  The call after a large step uses the jump's iteration budget.
- Measured (a larger problem, N ≈ 3000 and about 270 blocks; 13 h each from the same start): 1.84 times the
  progress without at 1024 bits.
  Every point is still one the solver converged at: a bad large step costs time, not the result.
- In bootlab, on the larger problem of 10.1 (N ≈ 2300; 512 bits, 5 steps): 3.45 times the progress an hour without large steps,
  4.3 times that of full precision without; m was 1, 3, 6, 4, 3, no cooldown. Few steps: a reference only.
- **Known limitation**: after N changes sign the run takes no more large steps, even when the change is brief. At
  512 bits (same problem and start) the gain was 1.32 times in 13 h: N changed sign briefly at record 27 and back
  at the next, and the large steps ended there, 4.5 h in. A cooldown instead waits for longer runs to try it.

## 11. Checkpoints, kept generations, resume

- `dynamical_sdp`'s `--checkpointDir` is `<run>/checkpoint/` (all nodes share it). SDPB writes generation
  g+1 rank by rank, then `checkpoint_new.json`, then renames it to `checkpoint.json` atomically, and keeps two
  generations; any kill leaves the generation `checkpoint.json` names complete, but it may be a mid-call one.
- So after each call, before writing its record k, bootlab makes `checkpoint/kept/<k>/`: hard links to that
  generation's rank files, copies of `checkpoint.json` and `block_timings`, and `layout.json` (`nodes`,
  `node_type`, `ppn`, `precision`, `generation`), built as `kept/<k>.new` and renamed. After the record is written the newest
  `[skydive] keep_checkpoints` kept directories with k ≤ the records are left (2 when left out, at least 1) and
  the older removed; the others are copies to go back to by hand, a resume loads the newest. So at most
  keep + 2 generations exist at any time (the solver's current and backup besides) and min(records, keep) + 1
  after each record. Mixed precision needs none but the newest: the full-precision solve after an optimal
  call and a rise in precision convert the generation kept for the last record into new files (10.1).
- **Resume** normally loads the largest `kept/<k>` with k ≤ the number of records. A confirmation uses the
  checkpoint before its provisional call. A pending jump retry requires the exact `kept/<record>` of its source.
  If the source record, its rank files or its MPI layout are unavailable, the retry stops and preserves the
  checkpoints and solve records for a later resume. Other resumes can cold-start when the checkpoint is missing
  or the layout changes. On a hot resume the driver removes newer and unfinished kept directories and relinks
  the selected rank files. Run directories must support hard links. The driver checks this at startup.

## 12. Records

Solver values and coordinates are kept as decimal strings, without rounding them in the driver.

**`solves.jsonl`**, one line per solve:

| Field | Meaning |
|---|---|
| `step`, `x` | step number and point (coordinate order of `[coords].names`) |
| `verdict`, `reason` | section 8 |
| `navigator`, `primal`, `dual`, `gap` | N and the objectives |
| `ext_step`, `gradient`, `hessian`, `iterations` | Damped external step and BFGS output files; cumulative iterations |
| `ext_step_plus` | If available, the final undamped BFGS boundary proposal printed as `ext-step_plus` in that stepped call's stdout. Kept at the precision printed by the solver. |
| `alpha_p`, `alpha_d`, `beta`, `climbed`, `find_minimum` | solver diagnostics |
| `gap_upper_limit`, `gap_threshold`, `boundary_on` | the step's options |
| `procs`, `node`, `nodes` | processes per node; node 0; all nodes (several nodes) |
| `pmp2sdp` | P, k, the measuring step, memory.peak, the node's memory rise |
| `seconds` | `pmp`, `sdp`, `dive`; with several nodes also `copy`; `checkpoint` |
| `precision` | bits of `pmp2sdp` and the solver in this call |
| `precision_state`, `precision_next`, `precision_note` | Mixed precision decision (10.1). The next call's state and bits and the reason for a change. |
| `call_iterations`, `first_call` | Iterations of the call and its cold-start flag when mixed precision or large steps are enabled. |
| `jump`, `jump_cooldown`, `jump_note`, `jump_retry` | Large step decision (10.2). `jump_retry = {m, step, record}` marks a rejected attempt and identifies its source by record number. |

`solves.jsonl` keeps every attempt and its available timing and iteration counts. An accepted stepped record
has `verdict = "stepped"`, lacks `jump_retry` and has a `precision_state` other than `confirm` (or no state).
Older rejected records can have both markers. The step table in `summary.md` follows the accepted trajectory
and includes the final optimal solve. Its events and total time cover all attempts. The raw records omit
times of day so runs with the same layout and block timings can be compared byte for byte.

**`result.json`**: `status`, `reason`, `x`, `coords`, `navigator` (null at `max steps` and at `optimal`;
"0" with `n_bound` on a boundary), `primal`, `dual`, `gap`, `steps`, `inputs` (sha256 of `model.json`,
`spectrum.toml`, `objective.toml` and of `[numerics]`), `versions` (image path and sha256, the generator,
`pmp2sdp` and `dynamical_sdp` in it), `scratch` (`dir`, `shared`, `transfer`), `start`, `end` (ISO 8601 with
the writing machine's UTC offset).

`position` holds `moves`, the last three moves between accepted solves. Each has `from_record` and `to_record`
(one-based numbers in `solves.jsonl`), `from_step` and `to_step`, the origin's `ext_step_plus` (or null), and
the exact decimal `displacement` (`x_to - x_from`, in `coords` order). It also names the last accepted record
and says whether it is at the reported point (`last_record`, `at_result`). A final optimal solve can be the
arrival point; it does not take an external step. An unsolved next point after max steps or `stop_on_negative`
is not counted. A move that would leave the box is not taken either.

**`summary.md`** (from `solves.jsonl` and `result.json`; `bootlab summary`), **`driver.log`** (lines stamped
`month-day hour:minute:second`: all of the job's output and the details indented 4 spaces, see "Output" below; decisions with their basis, every command line, the tail of each program's stderr), **`steps/<n>/`**
(the solver's small outputs; `.cmd`, `.out`, `.err` of every program), **`endpoint/`** (section 7).

`summary.md` lists the two position measures coordinate by coordinate. For older records without a raw
`ext_step_plus` it reads `steps/<n>/dynamical_sdp.out` only for an accepted origin. The last call in that directory
must be uniquely identifiable by its precision, cumulative iterations and full printed objectives and gap.
Without a matching final `ext-step_plus` it reports only the displacement; it never rewrites the records. Neither the gap
nor the finite-difference epsilon is a position error bound, and the two step measures are empirical scales only.

**Output** (`report.py`; text for people only, the records are not affected):

| Where | What |
|---|---|
| the job's output (Slurm's `.out`; `local-*.log` in local mode) | the start block: a first line `== run or resume <run name>, <year-month-day hour:minute:second zone>[, Slurm job <id>] ==`, then a line each for node, scratch, checkpoint (a resume), image, run.toml, problem, x, skydive, gap, details; the step table's header; a row a step; events (`>>`); warnings and failures (`!!`); the end block (end point, last solve, records, large steps, time) |
| `driver.log` | all of that, and the details indented 4 spaces: each step's x (12 digits), the gap upper limit and threshold, the generator's, block tables' and `pmp2sdp`'s routine lines (when they change), the site, the probe's basis, the networks, the image's full sha256; `run.toml` once at a run's start, and at a resume's only when it changed |

A step's row: `step`, `bits` (the call's precision), `verdict` (`step`, `retry`, `OPT`, `ABORT`), `N`, `gap`, `threshold` (the
call's gap threshold), `it` (the call's iterations), `m` (the large step), `max|dx|` (max_i |m dx_i| of the proposed move), the coordinates
the boundary direction moves (with no direction: all of at most three, else `max|dx|` alone), `gen`, `sdp`, `solve`
(seconds). N and the gap to 4 significant digits, coordinates to 12, long numbers in an event's text to 6; every digit
is in `solves.jsonl` and `result.json`. Events: a precision change (`precision a -> b bits (state): why`), a
confirming call (`again at full precision ...`), large steps cooling down or going back, `findMinimumQ` false the first
time, a failed step. A scan has a row a point: point, verdict, primal, dual, gap, x, the seconds of each part.

## 13. Installation, `bootlab.toml` and sites

**Install root** = the directory with `src/` and `sites/`. **`bootlab.toml`** (not in the repository):

| Key | Meaning |
|---|---|
| `site` | the site when `run.toml [exec]` names none |
| `image` | the image when the site has no `sif` |
| `runs` | the runs directory when the site has none (default `<root>/runs`; `$BOOTLAB_RUNS` overrides all) |
| `python` | the driver's Python when the site has none (default `<root>/python/bin/python3` when it exists) |

Relative paths are from the install root; `$VARIABLES` are expanded.

**A site** is `sites/<name>/site.toml` + `setup.sh` (sourced by every job; puts apptainer on `PATH`).
`sites/_template/site.toml` explains each key; summary:

| Key | Meaning |
|---|---|
| `sif`, `python`, `runs` | may be left out (then `bootlab.toml`) |
| `binds` | bound into the container (the runs must be under one; scratch and run dir are added) |
| `setup` | the setup script (`setup.sh`) |
| `generator`, `pmp2sdp`, `dynamical_sdp` | program names in the image |
| `scratch` | a path, or candidates in order (first that every node resolves to the same path and can write; `"shared"` = `<run>/work`, nothing copied between nodes) |
| `scratch_basis`, `shared_measured_at` | written by `site gen`: the measured basis; the directories the shared disk was measured in (the start warns when the runs are elsewhere) |
| `driver_reserve_mb` | memory kept back from the steps (default 4096) |
| `bench` | the bench directory (default `bench/` of the site) |
| `env_unset`, `[env]` | removed from / set in the driver's environment; every step inherits it |
| `[slurm]` | `partition`, `time`, `account`, `qos`, `extra` for `submit` (which adds `--exclusive --hint=nomultithread --mem=0`) |
| `[mpi]` | `transport` (a name: `ib`, `tcp-ipoib`, `tcp-1g`; bench rows of several nodes must match), `net_devices` (rules for `rank_env.sh`), `ib_exclude`, `plugin` (srun `--mpi`, default `pmix`) |
| `[node_types.<t>]` | `hosts` (fnmatch patterns or names), `physical_cores`, `mem_gb` |
| `[multinode]` | `allowed`, `basis`, `prefer`, `peers`, `max_nodes`, `min_efficiency`, `min_gain`, `transfer` (`srun` or `ssh`), `copy_network`, `copy_streams`; for ssh: `ipoib_prefix`, `ssh`, `remote_setup` |
| `[shared_network]` | `server`, `network`, `basis`: the runs file system's route as probed; a node that differs gets a warning |

The image's environment needs (in `[env]`): `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`OMPI_MCA_pml=ucx`, `OMPI_MCA_btl=^openib`, `UCX_POSIX_USE_PROC_LINK=n`, `PMIX_MCA_gds=hash` (every rank runs in
its own Apptainer instance), plus `UCX_TLS` (`rc,self,sm` for InfiniBand, `tcp,self,sm` for TCP).

**`rank_env.sh`**: `srun` starts every rank through it, outside the container; it sets `UCX_NET_DEVICES` from
`BOOTLAB_NET_DEVICES` (the site's `net_devices`), first matching rule wins: `ib:auto` (this node's IB port:
ACTIVE, LinkUp, InfiniBand, the highest rate; at equal rates the port whose IPoIB interface reaches the shared
file system's server; not `ib_exclude`), `<host glob>=<device>`, or `subnet:<IPv4 prefix>` (the interface
with an address on that network). A host no rule matches stops the rank.

<a id="multi-node-solves"></a>
## 14. Multi-node solves

- One solve uses nodes of one type only (SDPB needs equal processes per node). The generator and `pmp2sdp`
  run on node 0; the step's SDPs are copied to the same path on the others, then `dynamical_sdp` runs across
  all of them. The checkpoint is in the shared run directory.
- **Choosing nodes** (`submit`, `nodes = "auto"`): for each type in `prefer`, the minimum count from memory and
  cores, then one more node while the bench's solver rows for the same model and Λ show
  t(1)/(k·t(k)) ≥ `min_efficiency` and t(k−1)/t(k) ≥ `min_gain`; idle peers are named with `-w`, else the
  next type; else queue with `--constraint`. `--resume` keeps the checkpoint's layout.
- **Copies**, `transfer = "srun"` (default): a light `srun --overlap` step starts `receive.py` on each target;
  node 0 sends a tar stream over TCP (`copy_streams` streams). The receiver binds only this node's address on
  the copy network, accepts only node 0's address, wants a one-time random token (passed in the environment)
  first, refuses absolute names and `..` and unpacks with tarfile's `data` filter, gives up after 120 s
  without the right connection or 600 s without data. File counts and bytes are checked after each copy
  (sha256 of every file with `BOOTLAB_COPY_SHA256=1`). `transfer = "ssh"` pipes tar through ssh instead.
- **TCP only**: with a few hundred ranks a node, MPI's all-to-all TCP connections failed at start-up on the
  test cluster (connect() refused or "Cannot assign requested address", then UCX "Destination is
  unreachable"; 2 × 256 ranks failed 6 of 7 times, 2 × 128 1 of 2, one rank a node never). The cause is not
  verified. So a site without InfiniBand is one node by default.

## 15. Probe and site generation

`bootlab probe plan` (login node) → `probe node` jobs (one per type) and optionally `probe pair` jobs →
`probe merge` → `bootlab site gen`. `probe plan --partition P` reads only partition P (`sinfo -p`), sends the
jobs there and records `partition` in plan.json; `site gen` then keeps only the probed node types and writes
`[slurm] partition = P` (the hand file's `[slurm]` wins), its comment saying where it came from (`partition from the
probe plan`, `hand`). `probe plan --node H` probes H, busy or not.

| File | Content |
|---|---|
| `plan.json` | `format`, `time`, `host`, `user`, `sif`, `sif_sha256`, `shared`, `shared_where` (path, realpath, st_dev, fstype, source, mount point, mergerfs branch where visible), `apptainer_setup`, `slurm` (config), `srun_mpi`, `nodes` (sinfo), `types` (per type: `hosts`, `physical_cores`, `threads`, `mem_mb`, `features`, `partitions`, `probe_hosts`, `sbatch`) |
| `node-<host>-<job>.json` | `cpu`, `nics`, `ib` (ports at start and end, chosen), `shared` (mount, server, protocol, route, network, hard links, clock, `where`), `local` (candidates: writable, free, device, rotational), `throughput` (per candidate and shared: bootlab's file pattern and large files, 3 repeats), `apptainer`, `image` (UCX transports and devices), `cgroup`, `pythons`, `timezone`, `other_jobs_at_start` |
| `pair-<a>-<b>-<job>.json` | `light_srun`, `ib_ports`, `networks` (kind, prefix, both ends, speed), `perftest`, `startup` (per transport and repeat: exit, seconds, refused / cannot_assign / unreachable counts), `copies` (srun and ssh over each network), `shared` (concurrent writes, cold read) |
| `probe.json` | `plan`, `nodes` (host → records), `pairs`, `types` (with `probed`), `scratch_options` (host → option → seconds, parts, sigma, source) |

<a id="site-generation-rules"></a>
**`site gen` rules** (each value carries a comment naming its source):

- scratch: per probed node the options (write until close + read back of 2 GiB in bootlab's file pattern,
  plus the pair probe's copy or cold read for a type allowed on several nodes); the option present on every
  probed node with the least total wins; ties by name. Within 10 % or 2σ (σ from the repeats' median absolute
  deviation × 1.4826) of the best of the other kind, the basis says "close". A repeat over 3 × its median is
  recorded as a spike.
- MPI: InfiniBand rc with `ib:auto` when any probed node chose an IB port; else TCP on the first Ethernet
  subnet.
- multinode: allowed for a type whose pair probe passed every one of 3 rc start-ups and that has a writable
  local disk; else `allowed = false` with the basis; no pair probe: no `[multinode]`.
- copies: `srun`, over the IPoIB network the pair shares, else Ethernet.
- `[node_types]` from the plan (every type, probed or not); `[slurm]`, `bench`, `sif`, `python`, `runs`,
  `[ib] exclude`, `[multinode]` overrides from the hand file.
- `--mask ib,local-scratch` makes the decisions as if there were no IB or no local disk (the probe's facts
  unchanged): for testing the rules.

## 16. Regression

`bootlab regress [--site] [--node] [--time] [--dry]` writes `examples/ising` at Λ = 11 with three steps to
`<runs>/regress-input-<time>-<pid>/` (two in the same second do not collide) and submits one whole-node job running `regress run`; `regress check <run
dir>` compares any run directory. The reference is `tests/reference/ising-l11/bt-steps.json` (the reference
program's first three steps at full precision). Each number must agree to ≥ 130 significant digits
(computed with `decimal` at 500 digits; standard library only); discrete values must be equal. The run
directory gets `regress.json` (`passed`, `least`, per-step digits, problems).

Unit tests: `bin/bootlab selftest` (all of them, the same as `python/bin/python3 -m unittest discover -s tests`;
`install.sh` runs it and only warns on a failure, its own gate being an import of every module, `bin/bootlab`
starting and the quick `tests/test_install.py`, `tests/test_regress.py`; no cluster needed; the site tests use neutral
fixtures in `tests/fixtures/sites/`). `tests/test_physics.py` checks the physics layer against recorded
outputs of the reference program's parameter checks (6 models, 14 cases).

## 17. Extending bootlab

- For a new Navigator model, use a scalar model card or implement the [standalone model interface](navigator.md#adding-a-model-in-python). The search works in named coordinates.
- For a new algorithm, add a module next to `skydive.py` that produces points and
  reads results; it reuses `pmp.write_request`/`pmp.generate` (interface 1), `execute.build_sdps` and a new
  execution function for its solver (`sdpb`, `approx_objective`), writes its own record lines, and gets a
  `cli.py` subcommand. Keep the rules: check inputs in `inputs.load`, end on abnormal results, choose resources
  from bench data, and compare with a reference before use.
- **A new generator** (spinning operators): any program that reads a request like section 6 and writes the PMP
  of section 7 plugs in through the site's `generator`; one with its own models and PMP format goes under
  `[generators.<name>]` as in section 19.
- **A new site**: probe and generate (section 15), or copy `sites/_template`.
- **New measurements**: append rows to the bench files in the same form, with their source.
- Tests: add unit tests under `tests/`; numerical changes need a regression (section 16) or a comparison of the
  same strength.

<a id="local-mode"></a>
## 18. Local mode (one machine without Slurm)

bootlab runs on one Linux machine without Slurm (a workstation). The physics, the translation layer, the Skydive
loop, the checkpoint and kept generations, resume and the records are the same as on a cluster; only the
launcher, the resources and the memory watchdog differ. The README's
[local-mode section](../../README.md#a-workstation-without-slurm-local-mode) has the commands.

**Which launcher** (`execute.site_launcher`; `driver.log` records the choice and why):

1. the site's `launcher` (`"slurm"` or `"local"`), else bootlab.toml's;
2. else `slurm` when `SLURM_JOB_ID` is set (inside a job) or `sbatch` is on PATH;
3. else `local`.

**Starting programs** (`execute.local_argv`, `launch`):

- every program in the image: `apptainer exec <binds> <sif> …`; the host needs apptainer only;
- MPI programs through the image's own `mpirun` with a rankfile: rank i on cpu i of the list, physical cpu
  numbers, `--bind-to hwthread`; the list is the first hardware thread of each physical core
  (`execute.physical_cpus`), so a rank never shares a core and never uses a core's second thread;
- concurrent programs (the `pmp2sdp` instances of a wave) get disjoint slices of that list, as `srun --exact`
  steps do on a cluster;
- the launcher sets `OMPI_MCA_plm=isolated` for every program (no rank is ever started through srun) and
  removes the `SLURM_*`, `PMIX_*` and `PMI_*` variables; `UCX_TLS=self,sm` (shared memory only) comes from the
  local site's `[env]`, written by `site gen`;
- the generator is not MPI: it runs under the image's `taskset` on the whole list, with
  `SLURM_JOB_NODELIST` set to this host (the one Slurm variable it gets), and its node list comes from the
  image's `scontrol` stand-in;
- programs run in the driver's process group (`submit` starts the driver in a session of its own); a rank that
  fails ends its whole `mpirun` job.

**Resources**: the physical cores of the machine (its affinity), and the memory available when the run starts
(MemAvailable, at most the site's `mem_gb`), less `driver_reserve_mb`. No `--maxRuntime` is passed unless
`[solver]` gives one; a run ends by its own rules or by `bootlab stop`.

**The pmp2sdp watchdog without Slurm's cgroup** (`execute.build_sdps_local`; the rule of section 9 is
unchanged: measure one instance at step 1, then k = ⌊memory ÷ (1.15 P)⌋, a wave cancelled at 95 % of an
instance's share):

| `memory_guard` | What is read | `measure` in solves.jsonl |
|---|---|---|
| `rss` (default) | the sum over the instance's process tree of `smaps_rollup`'s Pss_Anon + Pss_Shmem (shared pages counted once; without smaps_rollup the sum of RssAnon, which leaves shared memory out) | `pss` (or `rss_anon`) |
| `systemd` (probe local sets it when it works) | the instance runs in a `systemd-run --user --scope` with `MemoryMax`/`MemoryHigh`; the scope's cgroup is read as on a cluster | `cgroup` |

A cancelled wave gets SIGTERM, then SIGKILL; the step fails.

**Commands** (the same names as on a cluster):

| Command | Local meaning |
|---|---|
| `bin/bootlab probe local --sif <image> --out probe [--shared <dir>] [--local <dir>] [--sdp <small SDP>]` | this machine, directly, a few minutes: CPU and physical cores, memory, disks in bootlab's file pattern, the runs directory, apptainer and the image, `mpirun` on every core and two halves at once (each rank's binding recorded; with `--sdp` also `sdpb` on it), whether a systemd user scope can bound memory; writes `probe/node-<host>-local.json` and `probe/probe.json` |
| `bin/bootlab site gen --probe probe/probe.json --hand <file> --out sites/<name>` | for a local probe: `launcher = "local"`, the machine as the one node type, no `[multinode]`, no IB, `[mpi] transport = "local"`, `UCX_TLS = "self,sm"`, the fastest scratch, `memory_guard`; the hand file may give `mem_gb` and `bench` |
| `bin/bootlab submit <run.toml>` / `submit --resume <run dir>` | starts the driver in the background (`setsid nohup`; with `--systemd` as a transient user unit); its log under `<runs>/`; `<run dir>/driver.pid` holds its process group |
| `bin/bootlab stop <run dir> [--wait <s>]` | while the solver runs, SIGTERM to its ranks only (not through `mpirun`, which would SIGKILL them a few seconds later): they write the checkpoint, the call ends `unfinished: SIGTERM signal received`, the driver records it and ends; otherwise SIGTERM to the driver's process group, and the resume does that step again from the last kept generation. `--wait` (default 600 s) waits for the driver's group to end. `submit --resume` refuses while the old driver's group still lives |
| `bin/bootlab regress --wait` | runs the regression here in the foreground and prints PASS or FAIL (local mode only; on a cluster the job runs it and `--wait` is refused) |

One local run at a time: the driver holds `<runs>/.local.lock`; a second `submit` says which run holds it.

**Iteration counts of aborted calls** (both launchers): the record of an aborted call (SIGTERM, maxRuntime,
maxIterations) carries the cumulative count including that call's own iterations, read from the solver's
iteration table, so a run stopped and resumed counts its iterations like one that was not stopped. If the
output has no iteration table the record says `iterations_unknown` with the reason; a resume goes on from the
last known count and says so, and `regress check` names such a call. On a cluster, `scancel` kills the driver
too: no aborted record is left, and the resume does the whole step again from the generation kept for the
previous record, counted as before. Aborted records written before this rule (no iteration count and no
`iterations_unknown`) are passed over by a resume, as before, without a warning.

With `memory_guard = "systemd"`, a sample that cannot read the scope's cgroup is skipped (it does not fall back
to Pss).

**What has not been tested**: `memory_guard = "systemd"` and `submit --systemd` (unit tests cover the commands
only), and a machine that really has no Slurm (the acceptance ran on a compute node with Slurm hidden). See the
README's known limitations.

<a id="current-bootstrap"></a>
## 19. Spinning operators: built-in models, the scan and Skydive (current bootstrap)

DSD's Haskell code for spinning external operators (stress-tensors-3d, on hyp-1.3.36) plugs in as a second PMP generator. Its physics (three-point structures, conservation,
Ward identities, crossing) stays in upstream's Haskell, unchanged; what can be swapped stays data.

**Built-in models.** A model card `bootlab-builtin/1` (JSON) replaces `bt-model/2` for these models: `generator`
(a name under the site's `[generators.<name>]`), `bound` (the Bound the generator registers),
`coordinates` (the bound's own external coordinates, empty when all coordinates come from spectrum or objective parameters), `channels` (the channels the spectrum may name and their spin
rule), `objectives` (the kinds allowed) and `lambda` (the dimension of the external OPE direction). Adding an
upstream bound is one line in the generator's registry (module `StressTensors3d.Bootlab.Pmp` of the generator's source) and a
card. (See `tests/fixtures/runs/builtin-demo/` for a fixture card.)

- Spectrum: `bootlab-spectrum/1` as in section 3.2 (for example parity sectors `P+`, `P-`);
  `delta` is upstream's `Fixed`, `above_unitarity` its `RelativeUnitarity`.
- Objective: `kind = "feasibility"` (`lambda` optional) or `"ope_bound"` (`lambda`, `direction = "upper" | "lower"`).
  `lambda` may refer to point parameters, e.g. `["1", "x"]`; the parameters referred to become coordinates.
- `run.toml`: `[numerics]` is exactly upstream's `SimpleBoundParams`: `lambda` (nmax = (Λ+1)/2), `order`,
  `num_poles`, `max_spin` (spins 0…max_spin), `block_precision`. `[scan] points` lists the points, each an exact
  value per coordinate (strings, no floats). `[solver]` overrides solver flags by name (a value replaces the
  flag's value, `true` adds a switch, `false` removes it). A built-in model has `[scan]` or `[skydive]`, one of
  them; a `bt-model/2` model with `[scan]` is an error.

**Interface 1′: the generator's input.** `stress-tensors-3d-exec pmp <request.json>`: the bound's name, the
numerics, every point's spectrum (spins resolved) and objective as exact JSON numbers, the output and block
directories, the cores. Each point's Bound is built by upstream's own constructor (by its registered constructor), so keys, precision and solver parameters are upstream's. All points go to upstream's
`buildBounds` at once, which stops at the PMP parts. Per point it writes `pmp.nsv`, `sdpb.args.json` (the solver
arguments upstream would pass) and `bound.json` (the key). The generator runs on the host with its own
environment (`[generators.<name>.env]`); bootlab sets its scheduler's memory to the step's `--mem` and declares no
node-local paths (upstream deletes every output on a node-local path, the final parts included).

**Interface 2: the PMP is SDPB 3.1.** The generator writes SDPB 3.1 JSON (`prefactor`, and `reducedPrefactor` when
the bound sets `num_poles`: 3.1's reduced sampling; rewriting it as 3.0 would be a different SDP). So there is no
conversion: the site's `[generators.<name>]` names its `pmp2sdp` and `sdpb` (3.1.0), which must be in the site's
image (bootlab-exec r6 and later carry both 3.0sky and 3.1.0). The scalar chain is unchanged (3.0sky).

**The scan.** Each attempt runs the generator, pmp2sdp and sdpb and gets a line in `solves.jsonl`. The block
directory is shared within the run. The solver takes the generator's `sdpb.args.json`, sets `maxRuntime` to the
job's time left less 15 minutes, and applies `[solver]` overrides. The generator uses `block_precision`. The
converter, solver and record use `[solver] precision`, defaulting to `block_precision`. A failure ends the run.
`resume` matches results by point number and exact coordinates and goes on from the first unfinished point,
retaining any completed later points. An OPE bound needs a primal-dual optimum. A feasibility scan can finish a
point with a primal or dual feasible solution. If the journal is interrupted, `resume` checks the previous solve's
`out.txt` against the plan and solve settings. The small files from each attempt are in `points/attempts/`.
The scan runs on one node with scratch chosen as for Skydive. Solver processes come from the bench as in section 9,
or use all physical cores when there is no measurement.

A new scan writes the same `solve_key` and solve precision to `points/<i>/solve.json` before SDPB and to the
journal afterwards. The key covers the model, spectrum, objective, numerics, coordinate names, solver options
and generator configuration, plus executable paths, sizes and modification times (not a fresh image hash per
point). The point number and exact coordinates are checked separately: adding a point does not invalidate its
neighbours. `summary` uses the current input copies and the last run's program stamp; it needs no site image.

Rows predating the key have no complete per-solve identity. On their first resume the driver checks what was
saved: input and program hashes in the old result, logged run cards, point receipts and actual program options.
It keeps compatible rows only under the setup where they were checked (`scan-setup.json`); it does not rewrite
them or assert which inputs generated them. If the inputs changed before that check and no snapshot captured
the difference, it cannot be detected. The previous end report, if present, stays in `result.legacy.json`.

**Skydive.** The loop of sections 10–12 (records, checkpoints, resume, endings unchanged; in code `builtin.Skydive`, a
`skydive.Run` with a few hooks overridden), with four changes.
- PMP: the centre and its neighbours are built in one `builtin.write_request` / `builtin.generate`; their SDPs
  by the generator's `pmp2sdp`. Skydive keeps parts and block tables in directories for each generation precision.
  The scheduler skips parts that already exist, so at the same precision a step builds only the parts that
  depend on the point. A resume on another node or in another job builds them all again.
- Solver: the site's `dynamical_sdp`, unless `[generators.<name>]` names one. 3.0sky reads the SDPs of pmp2sdp
  3.1.0.
- Solver options: the bound's own (the centre's `sdpb.args.json`), then `maxRuntime`, `[solver]` and the step's
  stopping threshold. The threshold's setting is the bound's, which only the generator gives, so the next step's PMPs are
  made first and its options read from them. Full precision is `[solver] precision` or, when omitted,
  `block_precision`. Every step checks that the generator reports the requested PMP precision and that its
  other options agree with the first step's. The driver passes the selected solve precision to SDPB.
- Objective: dynamical_sdp minimizes the SDP's objective N over the coordinates, so only `ope_bound` is taken.
  For an upper bound the dual is minus the bound, and the run goes to where the bound is largest. N's sign then
  says nothing about allowed or excluded: `find_boundary_direction` and `stop_on_negative` are errors, and an
  optimal ending is `converged: optimum`.

`large_steps` works as it is. The generator uses `block_precision` for the bound and its tables. For calls below
full precision it uses the smaller of those two precisions. The coordinates are the card's `coordinates` (sent as the request's
`coords`) and then the point parameters of the spectrum and objective; a bound without external dimensions has only point parameters (for example, moving a single parameter `x`; see `tests/fixtures/runs/builtin-demo/skydive.toml`). A bound with external dimensions later puts them in its card; the
interface stays the same.

**Verified** (against upstream's own run of a spinning bound in d = 3 at Λ = 11, nmax 6, order
60, 20 poles, spins 0–40, 768 bits, `ope_bound` upper with `lambda = ["1", "x"]`, one `P+` spin-2 gap at 3.5,
three scan points on one node). The 63 PMP parts are byte-identical to upstream's; pmp2sdp 3.1.0's SDP
is byte-identical in 124 of 126 files, the other two (`control.json`, `pmp_info.json`) differ only in paths; the
three duals agree to 172.9 digits or more and the primals to 186.6 or more (gap about 9e-31), N = 116 and 61
blocks in both (the same in every acceptance run, the last on bootlab-exec r6).

**Verified (Skydive, r7)**: 1-parameter spinning bound at Λ = 11, upper bound. dynamical_sdp 3.0sky reads pmp2sdp
3.1.0's SDPs and, solving to optimal, agrees with sdpb 3.1.0 to 31–32 digits (gaps about 3e-31 on both sides); the
Skydive's dN/dx agrees with sdpb 3.1.0's central difference over x ± 1e-10 to 19.5–19.6 digits, with the same sign;
from x = −0.11 the run ends `converged: optimum` after 60 steps (resumed once on the way); on both sides of the end,
± 1e-6 and ± 1e-10, B is smaller, the difference slope is about 0 and the difference curvature agrees with the
BFGS Hessian to 6 digits; a loop written out from upstream's source agrees with bootlab's first 5 steps to 134
digits or more; `large_steps` reaches the maximum from x = 0.5 in 30 steps (0.34 without); `mixed_precision`, 12
steps at 512 bits, agrees with full precision to 78–86 digits, above section 10.1's floor of 55–57.

**Known behaviour**: far from the maximum, where N is concave, BFGS does not update its Hessian, the external step
is 0.5–0.8% of a Newton step and the gap shrinks by about 1.5% a step: from x = 0.5 without large steps a test run got
only to 0.22 in 60 steps. `large_steps` gets round it, reaching the maximum in 30 steps, so turn it on for a start far away (the
default stays off). Near
the maximum α is about 0.78 and the gap shrinks to about 0.3 of itself each step, converging within tens of steps.

**Not verified**: the `feasibility` objective; isolated operators; gaps in `P-`; other Λ; other upstream bounds
(none registered: TTTT3d needs a half-integer spin list in `[numerics]`); local mode for the generator (it is
started with srun only); Skydive of a bound with external dimensions (none registered yet); Navigator for
built-in models; several nodes in a built-in model's Skydive.

**Solver processes** (measured at 12γ = 0 with a quarter, a half and all physical cores, one solve each; the site's
bench files): the scan takes the fastest. On the development cluster that was half the cores on its largest nodes
(256 physical cores) and all of them on the smaller ones (96 and 128). Only the Λ = 11 spinning benchmark problem is measured; the bench picks the measured problem nearest in N and blocks among
the rows of the solver's SDPB version (3.0sky, 3.1.0), all rows when that version has none.

## 20. The extremal functional spectrum (EFM)

The EFM locates operators using the functional and fits their OPE coefficients to the primal solution.
`src/bootlab/efm.py` works from the solve's PMP and solver output, by hand or when a Skydive ends.
The solver must report `found primal-dual optimal solution` in `out.txt`.

**What it needs**: the solve's PMP parts, `pmp.nsv`, `labels.json` (redone from the part names when missing), and
the solver's `out.txt`, `y.txt`, `x_*.txt`. Neither the block tables nor the SDP binaries: the sample points
(rescaled Laguerre), the scalings (the prefactor there) and the normalization's reshuffle are worked out from the
PMP as `pmp2sdp` makes them by default, and checked against the solution's primal equations Σx·s·P = −b′
(`primal check`). So the EFM never generates blocks or a PMP again.

**How**:
- Candidate zeros: every positive local minimum of det(α·P), from the image's `spectrum_3.0sky` with its own test
  switched off (threshold 1e300).
- A continuum minimum passes when d/d'' < z. The gap boundary x = 0 passes when the nonconstant determinant
  vanishes there or when d' > 0 and |d/d'| < z.
- Amplitudes: all of a block's zeros fitted at once to the scaled primal values (least squares over the Lagrange
  basis). Each fit keeps its full symmetric matrix and residual. A root enters the spectrum if it has a
  positive retained amplitude. A fixed dimension is fitted at x = 0, and each retained component's
  pairing with the dual slack must fit within the solver's objective gap |P − D|.
- A continuum with identically zero determinant is listed under `unlocalized`. Its x = 0 trial fit is
  recorded in `blocks[].fits` with `x: null` and `trial_x: "0.0"`.
- Conversion: Δ = x + the shift (labels). Divide each retained vector by √(4^x χ(x)) for a continuum block
  (its written base is divided by 4), or √χ(0) for a fixed block. `M` is the sum of their outer products;
  `eigenvalues` belongs to this `M`. `M_c1 = M / |c1(ℓ)|` is the sum for `lambda_c1` and is used for the
  Ward check. In 3d |c1(ℓ)| = ℓ!/(2ℓ−1)!!. `fixed[].roots[].matrix` likewise sums the outer products of
  its `components` in the fixed block's own normalization; it is not the unconstrained fit.
- To inspect that fit, use `blocks[].fits[z].roots[].fit_matrix` and `fit_eigenvalues` (scaled primal units,
  before cuts). `component_status`, `significance` and, for fixed blocks, `dual_pairings` follow the positive
  eigenvalues in descending order. `err_full` is the norm of the scaled primal residual using the full fit;
  `err_spectrum` uses only the entries published at that threshold. An unlocalized trial contributes nothing.
  In older files without `fit_matrix`, `blocks[].fits[z].roots[].matrix` was the full fit, not the retained weight.

**Thresholds and reliability**: z = 1e-12, 1e-10, 1e-8 by default, the first the main one. Each zero gets two labels from its own d/d'': its dimension is reliable below 1e-7; its OPE coefficients are reliable below 1e-12, doubtful in [1e-12, 1e-11), not usable from 1e-11. These limits come from a 3d mixed-correlator end point compared zero by zero with an independent solve of the same point in another normalization (bootlab gap 2.3e-31, the other 3.4e-31). A nominal duality gap does not carry over between normalizations: bootlab's true zeros there had d/d'' up to 1e-8, the other's at most 1e-13, hence the labels go by d/d'', not by the gap. Each zero has its
d/d'', the thresholds it appears at and its flags: `x=0` for a zero at the start of a continuum, `rank>1` for an
amplitude matrix of rank above 1. The output also counts every minimum's d/d'' per decade: an empty stretch
between true and spurious zeros says more than the gap alone. By the gap: ≤ 1e-30 with the thresholds agreeing,
final; thresholds disagreeing, or a gap between 1e-30 and 1e-21, provisional; above 1e-21, candidates only. A
spin-2 zero at Δ = d whose basis is all (a a) pairs gets the Ward check: M_aa/Δ_a² should be equal.

**By hand**:
```
bin/bootlab efm submit <run dir> [--node H] [--time T] [options]   # login node: a job of one node
bin/bootlab efm run <run dir> [options]                            # in a job, or here with --workers
```
- `--solution <out dir> --pmp <directory with pmp.nsv>`: which solve; default the run's `endpoint/` (a converged
  run's).
- `--z 1e-12,1e-10,1e-8`: the thresholds, the main one first; default `[efm] z`.
- `--out <dir>`: where it goes; default a new `<run dir>/efm/manual-<time>`. Nothing already in the run directory
  is changed, summary.md included.
- `--minima <minima.json>`: an earlier call's minima of the same solve; the spectrum program is then not run.
- `--workers N`: here, outside a job, with N processes; needs `--minima`, since the spectrum program, an MPI program
  of the image, is started in jobs only.

It writes `spectrum.json` with operator dimensions, matrices, λ in both normalizations, d/d'' and flags at
each threshold. The `blocks` entries also keep diagnostic fits with no spectrum entry. The other outputs
are `spectrum.md` (the table to read), `minima.json` and `log.txt`.

**When a Skydive ends** (`run.toml` `[efm]`):

| key | default | meaning |
|---|---|---|
| `low` | true | the EFM of the confirmed endpoint at the run's own gap, plus the low-precision candidate's EFM before its scratch is cleared |
| `high` | false | one more, stricter |
| `gap` | "1e-30" | the stricter duality gap |
| `precision` | full | its bits, at most the block tables' |
| `z`, `rank_factor` | as above | the thresholds; the significance factor of further eigen-components |

The rules for `high`:
- At full precision only when `gap` is strictly below the run's own stopping threshold (as tightened); otherwise it
  is skipped, with a line in driver.log, `efm/high-skipped.txt` and the summary.
  - The endpoint's full-precision call continues at the same point using its existing SDPs and checkpoint.
- At a different precision, a solve with its PMP and SDPs made for the requested bits.
- A successful stricter solve at full precision or higher is preferred in the endpoint table when its actual
  gap is at most the confirmed gap. The confirmed spectrum is the fallback. The run clears scratch after the
  solves and analyses.

Each automatic spectrum's `meta.solve` records the source Skydive record number, the ordered coordinate names and
original decimal strings, the center PMP list and its ordered parts, the solution files, the precision and
the measured gap. `result.json` carries the confirmed endpoint's spectrum references. The summary uses those
references even when older spectra or manual analyses have newer file timestamps. A legacy spectrum can be
linked when its saved paths, precision and gap identify the retained endpoint.

When repeating the finish, `endpoint.new/` receives the whole new copy before `endpoint/` changes. If the job
dies between the two renames, the old copy is in `endpoint.previous/`; the next copy restores it first.
Repeated EFM stages use fresh directories. The summary sees a stage's `spectrum.json` only after both tables are written.

## 21. bt-model/2 point tables: current scope

`[feasibility] points` accepts a nonempty table of points in `[coords] names` order, with exact decimal
strings for coordinates. `examples/ising/run-feasibility.toml` provides two example inputs, not precomputed
physical classifications. Start with `bin/bootlab run <run.toml>` and continue the table with
`bin/bootlab resume <run dir>`. The example runs `jump`. For a sign comparison, copy the card and set
`[inputs] objective = "objective.toml"` and `[point] decide = "sign"` together.
The built-in `[scan]` and Skydive keep their existing entry points.

New point tables use `pmp2sdp_3.1.0` and `sdpb_3.1.0` by default for both decision modes.
For a cross-check, copy the input card, set `sdpb_version = "3.0sky"` under `[feasibility]` and start a separate
`run`. This selects both 3.0sky programs. Only `"3.1.0"` and `"3.0sky"` are accepted. Missing programs fail the
run without a fallback. `feasibility-inputs.json` pins the pair, image and inputs, including the original pair
for older runs without a version field. Local `stop` targets the selected solver. Each version uses its own
SDP and checkpoints.

- Coordinate names must be unique. Loading evaluates the spectrum at every point. For Sigma in `sign`,
  `coeff` and `step` must be positive, and `shift` and `width` nonnegative. Use full supported option names
  and Boolean switches in `[solver]`. The driver manages input, output and checkpoint paths. Skydive's
  `bench`, `regress` and `efm` commands do not accept point tables.
- Terminal decisions require a unique termination reason, primal and dual objectives, gap, both errors and
  runtime in `out.txt`, with finite numbers. A jump requires the matching detection flag. Its residual need
  not meet the feasibility threshold. An optimal solution requires a gap strictly below `dualityGapThreshold`.
- Each new attempt and receipt stores `inputs_sha256` covering the `run_id`, inputs, image, programs and
  site settings. Job-specific temporary mounts are excluded. Replay reconstructs the coordinates, spectrum,
  objective and model settings and checks the exit code, output hash and restart chain back to a cold solve. Inconsistent
  completed results block replay. An interrupted point without trusted checkpoint evidence starts cold.
  Exit 15 qualifies for restart only with complete SIGTERM output. Journals and their tail backups must be
  private regular files with a single link.
- Only one node and one slot are currently supported, with cold starts between points: `[slots] count = 1` and
  `[point] warm_start = "cold"`. Multi-node or concurrent slots, nearest-point warm starts and `[files]` budgets
  are not implemented; their configurations are rejected. Completed points are recovered from the journal;
  a controlled interruption can continue the same point from its checkpoint when the checks below pass.
- `decide = "jump"` requires an empty `feasibility` objective normalized by the identity;
  `decide = "sign"` requires the identity objective with Sigma navigator normalization. Decisions are numerical
  results reported by the solver at the configured precision and thresholds, not independent rigorous proofs.
- Primal and dual jumps yield `allowed` and `excluded`, respectively. Sign decisions require complete primal and
  dual objectives, a consistent gap and residual evidence; matching signs decide the point, while a bound crossing
  or touching zero gives `undecided` and stops. A cold point reaching the iteration limit or stalling is `skipped`;
  timeout, abnormal exit or missing evidence stops the run without an allowed/excluded conclusion.
- `queue.jsonl` and `points.jsonl` retain the table and attempts, including the program pair, coordinates, precision, solver
  options, start provenance and raw output. Resume checks inputs and terminal results against their output.
  New receipts bind each solve to per-file SDP hashes and its layout. After a solver exits with raw SIGTERM or
  timeout evidence, they also save hashes of the current checkpoint generation and all rank files.
  Multi-rank restarts also require a matching hash for `block_timings`, which determines block assignment.
  The solver restarts from the interior-point state with a fresh iteration count. Same-point
  continuation checks the output, options, coordinates, every file of the original SDP, node type, rank count,
  precision, complete generation and hashes, then uses that original SDP. Missing or mismatched evidence,
  including old receipts without those fields, causes a cold
  retry. `start`, `source_attempt`, `source_generation` and `sdp_source_attempt` identify the checkpoint and SDP
  sources; `warm_from` remains distinct for cross-point warm starts.

Local Ising smoke test at Λ=5 with spins 0/1/2 and one rank, using `(0.5181, 1.4126, 0.956)` in
`deltaSig, deltaEps, theta` order. Both versions ran `jump` and `sign` cold and resumed through the CLI after
SIGTERM. All four combinations loaded the original SDP and checkpoint, preserved the source hashes and gave
`excluded`. Within each combination, termination reason, primal and dual objectives, gap and both residuals
matched the cold run as raw strings. The numerical trajectories differed between versions. This test covers
the execution and decision paths at one spin truncation. It does not establish a boundary at higher spins or
Λ=11.

The local Λ=11 check used 16 MPI ranks and requested 785 bits. In the same coordinate order, A was
`(0.518149, 1.412625, 0.96926)` and B was `(0.517075, 1.396575, 0.964)`. Both 3.1.0 and 3.0sky
gave `allowed` for A and `excluded` for B with both `jump` and `sign`. All four runs used local `stop`
during B and `resume` from its saved generation. The source hashes did not change. A was solved once,
and resuming a completed table left the journal unchanged. Decisions and termination reasons agreed with
earlier independent cold runs. The `sign` check set `dualityGapThreshold = "1e-20"`. A previous 3.1.0
solve at the default `1e-6` returned an interval crossing zero for A and remains `undecided`. These two
points cover regression only. A point-by-point comparison using Hyperion reference settings remains open.
See [`design-search-algorithms.md`](design-search-algorithms.md) for the design.
