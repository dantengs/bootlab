# O(2) validation at Λ = 11

For the direct constrained search from one interior point, see the [Λ = 11 and 19 measurements](README.md#measured-left-searches). The single-μ results below use Skydive.

[Commands and conventions](README.md) · [中文运行说明](README.zh-CN.md) · [Fixed-point benchmark](../sdpx_skydive/VALIDATION.md)

在同一混合模型上，`off` 和 `next` 都用 83 次求解到达同一允许侧终点。两组交叉计时中，完整搜索的平均耗时从 487.25 秒降至 330.62 秒。另用 SDPX 独立冷启动复算终点与两侧的符号。以下结果针对有限截断和指定搜索方向。

## Complete single-μ search

Use [run-left.toml](../../examples/o2-sdpx/run-left.toml), starting at (Δφ, Δs) = (0.519088, 1.51136). After finding a negative navigator the search targets smaller Δφ with Δs free. Use 512 bits, both positive displacements of 10⁻³⁰, a gap threshold of 10⁻¹⁶ and feasibility thresholds of 10⁻²⁴. The upper limit for the first move is 10⁻³. Subsequent limits track the navigator. The model has 34 blocks, 67 positive semidefinite matrix pairs and a 146-dimensional Q matrix.

Both modes use the same patched SDPB 3.0sky executable. They restore the winning β candidate **including its external direction** and initialize the terminal search flag. `off` disables the optional kernels. `next` enables the accelerated paths. On the first move the winning β was 0.5, the damping was about 0.524505 and the applied displacement was (+1.16854×10⁻⁵, −8.83486×10⁻⁵). An additional unpatched image run had the same initial panels, gradient, selected β and damping but applied (+1.72440×10⁻⁵, −2.48256×10⁻⁴). Dividing by the damping gives the **last** scanned direction (β = 1) to the precision of the scan log. The two patched modes applied the selected direction (β = 0.5). The image run is excluded from the paired kernel timings.

- All four runs returned `converged / allowed`. There were 82 external moves and one terminal solve. The cumulative counter of 454 includes the final optimality test. The stage timers counted 453 completed updates.
- At every call the mode pair agreed on the verdict, termination reason, cumulative iteration count, β, climb decision, boundary flag and gap threshold. The maximum absolute difference over both coordinates and all calls was below 1.74×10⁻⁹⁷.
- In order (Δφ, Δs) the endpoint was approximately **(0.51695684425377168, 1.47653617694569982)**. The dual and primal bounds were −4.52861183×10⁻¹⁶ and −3.87093210×10⁻¹⁶, giving a gap of 6.57679731×10⁻¹⁷. A terminal record can have `navigator = null`. Read the two objectives.
- [audit.py](../sdpx_skydive/audit.py) independently checked the saved central SDP, all positive pivots, objectives, equality and slack residuals, dual residuals and complementarity using 185 decimal digits. Run the audit on each `endpoint/sdp/c` and `endpoint/out`.
- An additional run paused after two calls. Changing the generator was rejected without appending a solve. Restoring it and using `bootlab resume` reproduced the decisions and converged in 83 calls. That run used automatic block timing and was excluded from timing comparisons.
- Replaying the terminal solve twice with the initialized flag preserved all 169 numerical solution files in each replay. The flag is meaningful on calls with an external update.

### Independent cold solves

Use `navigator point --strict` in three fresh directories. Copy the complete decimal strings in `result.json` → `x`, hold Δs fixed and add the following shifts to Δφ in high precision. Rounding the coordinates to the display above can change a near-zero result. SDPX solves directly with gap and feasibility tolerances of 10⁻²⁰ and 10⁻²⁸.

| Shift in Δφ | Direct navigator | Sign witness |
|---:|---:|---|
| −10⁻⁸ | +4.28178×10⁻⁸ | outside |
| 0 | −4.44903×10⁻¹⁶ | inside |
| +10⁻⁸ | −4.27265×10⁻⁸ | inside |

The central value lies between the two Skydive objectives. The independent derivative was about (−4.27721, 2.34×10⁻¹¹). The sign change supports a local boundary. These calculations use the same model generator and normalization. They do not prove global extremality, uniqueness or the physical error from truncation.

## Paired timings

Use 24 physical cores on one AMD EPYC 9755 node per run. Set `block_timings` in each `[skydive]` table to the same [L11 weights](../sdpx_skydive/weights/L11.txt). Enable `BOOTLAB_STAGE_TIMING=1` and time each `python3 -m bootlab.cli run` invocation from launch to return. Run the two modes on separate nodes, then exchange node assignments. The clock excludes queuing, compilation, registration and independent audits. Each invocation starts from fresh inputs and includes generation, conversion, MPI startup, solver calls and endpoint output.

| Pair | off (s) | next (s) | Ratio |
|---|---:|---:|---:|
| A | 485.70 | 324.94 | 1.495× |
| B, nodes exchanged | 488.80 | 336.29 | 1.454× |
| Arithmetic means | 487.25 | 330.62 | 1.474× |

| Mean elapsed time | off (s) | next (s) | Share of next |
|---|---:|---:|---:|
| Generate three sampled problems per call | 107.6 | 102.5 | 31.0% |
| Convert to split SDPB data | 74.7 | 74.7 | 22.6% |
| Solver invocations | 299.6 | 149.2 | 45.1% |
| Remaining wall time | 5.35 | 4.22 | 1.3% |

Sum `seconds.pmp`, `seconds.sdp` and `seconds.dive` in `solves.jsonl` for the first three rows. These timers are rounded per call. The remainder includes untracked work and rounding. The two runs per mode are a reproducibility check. Input generation varied even with unchanged code. Avoid attributing that variation to the solver.

For each call, [timing.py](../sdpx_skydive/timing.py) checks the `BOOTLAB_STAGE_TIMING` record in `steps/<n>/dynamical_sdp.err`. Sum `mean_s` over the trajectory before dividing by the sum of the update counts. These are rank-averaged internal timers, including waits within updates. They are nested in the solver wall time above.

| Timed updates | Count per run | off (ms/update) | next (ms/update) |
|---|---:|---:|---:|
| Through first external move | 150 | 272.29 | 62.49 |
| Remaining calls | 303 | 650.37 | 257.30 |
| Complete trajectory | 453 | 525.18 | 192.80 |

In `next`, predictor, corrector and β grid search accounted for 20.3%, 20.8% and 20.5% of measured update time. Step selection fell from 117.72 to 10.33 ms/update. The trajectory makes frequent grid searches. Its mean cost cannot be inferred from a fixed-point solve.

## Direct SDPX runs

[reproduce.py](reproduce.py) runs 18 experiments. The observed suite had 78 evaluations, 3 retries and 24 sign witnesses. All 11 individual point solutions passed the complementarity check. The eight stricter cold solves at the start and end of the interior search and at both ends of three brackets agreed in sign, with maximum |ΔN| below 6.82×10⁻¹⁸. Use `--verify` to check stored files, hashes, requested parameters and results offline.

- The default mixed point gave N ≈ −9.66083915×10⁻⁵. The vector-only point gave −4.25536159×10⁻⁵ under its own normalization. The vector-only check at (0.6, 1.2) also had a negative witness.
- `center` moved from (0.515, 1.508) to (0.52011599683, 1.52497892496) without a reference fallback. It found a negative value near −9.38674×10⁻⁵. The gradient was nonzero.
- The mixed `check` relative errors were 6.24×10⁻⁶⁵ with fixed primal and dual solutions and 8.44×10⁻¹¹ with four reoptimized solves at displacements ±10⁻⁸. Halving the Taylor displacements gave remainder ratios 3.997, 3.998, 4.002 and 4.001.
- The sign profile at Δs = 1.49, 1.50, 1.51, 1.515 and 1.519 was +, −, −, +, +.
- `panels` reproduced all 210 JSON files of the Λ = 11 fixed-point input byte for byte.

| Fixed Δφ = 0.519088 | Smaller Δs | Larger Δs | Signs in order |
|---|---:|---:|---|
| Mixed, lower crossing | 1.49174422185953 | 1.49174472185953 | +, − |
| Mixed, upper crossing | 1.5137320316287661 | 1.5137325316287662 | −, + |
| Vector-only, upper crossing | 1.5187949508853944 | 1.5187954508853945 | −, + |

Each interval brackets one observed sign change. Use the full `history[].point` strings to replay the binary64 search coordinates. Verification checks the native sign reports and numerical conditions. It does not independently reconstruct every polynomial positivity proof.

## Controls and limitations

The [small box](../../examples/o2-sdpx/run-single-mu.toml) stopped after 31 calls by leaving the box. Widening it for unconstrained minimization with the original upper limit led to stagnation near (0.540919, 1.640582) in both modes. A strict independent solve there had a negative witness, but the reoptimized gradient check failed with relative error 0.00542 against a limit of 0.0001. Keep this diagnostic separate from the converged left search. Neither a box exit nor a small displacement certifies a minimum.

The wide-box control with `gap_upper_limit = "1e-8"` was still moving after the card's 300 calls and returned `unfinished`. At the last **solved** point (0.52174256679, 1.52552921413) the direct reoptimized check gave relative error 2.09×10⁻¹² and a nonzero gradient. The proposed next point in `result.json` differs from that last row in `solves.jsonl`.
