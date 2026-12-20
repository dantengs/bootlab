# 分阶段的双 μ 搜索

参见[优化与数据复用手册](optimization.md)，其中列出各阶段的状态归属、失效条件、试验版本和回归方法。

用于固定精度的 Navigator 最小化。μ 表示中心路径参数，配置中的两档数值约束原始迹 tr(XY)，归一化对偶间隙另行计算。
以下写法可显式复现新卡的默认控制参数。[适用范围和内核部署](interfaces.md#dual-mu)。

```toml
[skydive]
dual_mu = true
dual_mu_adaptive = true
dual_mu_stable_centering = true
dual_mu_profile = "optimized"
dual_mu_high_gap = "1e-10"
dual_mu_low_gap = "1e-12"
dual_mu_start_upper = "1e-6"
dual_mu_low_handoff = true
dual_mu_warm_low = true
dual_mu_seed_max_shift = "10"
dual_mu_handoff_factor = "1"
dual_mu_relative_entry = true
gap_threshold_tighten = false
stop_on_negative = false

[solver]
dualityGapThreshold = "1e-15"
```

## 单 μ 与双 μ 的兼容范围

单 μ 和双 μ 共用 CPU 求解请求、输出读取和 β 获选方向规则。新建适用的搜索自动进入分阶段模式。要始终运行普通单 μ，在已有的 `[skydive]` 表中设 `dual_mu = false`，省略双 μ 专用控制。默认使用站点的 `dynamical_sdp`。稀疏扰动与 `freezeOnNegative` 等扩展需要对应的外置程序。

专用单 μ 站点可在顶层用 `dynamical_sdp_sha256` 锁定共享目录中的单 μ 可执行文件。程序须在 `binds` 内，生成器不得覆盖入口。站点加载和启动时校验摘要，实际运行前还校验镜像内文件，版本记录保留摘要。该站点新卡应显式关闭双 μ。若要使用配对搜索请换到双 μ 站点。此接口不自动安装或启用 外部程序。

旧运行按保存卡的字面配置读取，未声明双 μ 的旧卡仍为单 μ。双 μ 的单档起步和接管沿用本次已核验的程序，省略配对参数。未入账回执要匹配原调用，不能改档后继续记账。稀疏开关和摘要还要匹配已接受的历史。换程序或切换组合档进行比较时，使用独立运行目录。能读取一次旧检查点不代表所有跨版本续算都能保持相同轨迹。

专用单 μ 站点的摘要在首次求解前保存在 `.single-solver.sha256`。续算核对此文件，早期单 μ 任务可用 `result.json` 内的 `versions.dynamical_sdp_sha256` 核对。不要从没有原摘要的旧检查点开始使用新的外置程序续算。

## v1 的档位

新建适用的分阶段搜索自动选择 `optimized`。如需切换，只修改上例的 `dual_mu_profile`。已有运行的续算和回放沿用原配置，省略档位的已保存卡按旧内核读取。显式指定旧程序的卡不会自动改用新程序。分阶段搜索关闭混合精度、跳步和边界搜索。驱动在接受一步后保存下一步的选择，失败或未完成的一步不能推进阶段。

| 档位 | 配对步的计算 | 站点配置 |
|---|---|---|
| `optimized` | 每个正向扰动统一一次标量回代，复用同轮矩阵积，筛查不可能限制步长的块 | dual_mu_optimized_solver |
| `batched` | 在默认档基础上合并同一中心的多列回代 | dual_mu_optimized_solver |
| `reference` | 同一版本按原算法逐次回代、重算乘积、求完整谱 | dual_mu_optimized_solver |
| `legacy` | 保留旧版 ca0ff57 的执行及续算路径 | dual_mu_solver |

档位写入有效卡及求解身份。比较不同档位时请新建运行，避免混入已接受的历史轨迹。新程序的单 μ 起步、单 μ 接管后的后续调用和谱提取均不传入配对档位。驱动仅在配对调用上添加 `--dualMuProfile`，不要在 solver 或 dynamical 表手工指定。新站点应先按[部署说明](interfaces.md#dual-mu)预检。缺少固定内核时明确报错，不能静默换程序。

### 分阶段控制

* `dual_mu_start_upper` 设置单 μ 前段结束的原始目标上界。达到阈值后，从下一步进入双 μ。高档初值取当前 gap，截断到配置的高档下限和 1e-4 之间。该决定只影响搜索。
* `dual_mu_low_handoff` 在最低档中心已可行且对偶目标不高于低档迹乘接管系数时，直接在当前低档做单 μ 的 β 扫描。跳步前丢弃高档快照，此次不爬升。此后使用单 μ。若已居中可行且目标区间整体为负，则固定当前外参继续求解内部 SDP 直至正常终止，不能据此直接签发证书。前段和尾段同样支持固定外参。单 μ 对照组显式设置 `[dynamical] freezeOnNegative = true` 时，也调用经过版本核验的 `dual_mu_solver`，仍执行单 μ 算法。
* `dual_mu_warm_low` 只把上次低档的 x、X、y、Y 留作下一点的初猜。分片和同一代高档检查点共同保留和清理。接续时校验输入、位置、代号、精度、布局、秩文件和摘要。缺片或不匹配时从当前高档下降。重新计算当前 SDP 的残差和分解。若校正步长不足 0.05 或六次仍未成功，恢复本次高档中心并重新下降。日志中的 `seed=accepted` 和 `seed=fallback` 分别记录采用和放弃初猜。

回放只读取已保存的决策和日志，绝不打开旧的临时目录。读取旧记录时保留原控制规则。重新启动时应保持原卡片和内核不变。完整的耗时比较从相同物理初值冷启动，计入建模、求解、存储、切换和普通 SDPB 在各自终点的独立冷启复核。不同允许点不能当作同一极值。

## 低档多 β 提议（实验选项）

在上面的 `[skydive]` 配置中删去 `dual_mu_profile` 行，再加入整数 `dual_mu_beta_mode = 1` 以启用低档多 β 提议。要求显式开启
`dual_mu`、`dual_mu_adaptive` 和 `dual_mu_stable_centering`。站点顶层 `dual_mu_beta_solver` 指向单独固定的外置程序。
部署时在计算节点执行 `bootlab check-dual-mu --site <站点> --beta-proposals`，宿主和镜像内程序必须匹配。
省略该模式或填 0 保留原程序和原命令。不要在 `[solver]` 或 `[dynamical]` 中传入 `dualBetaMode`。

模式 1 和 2 在单 μ 起步和收尾时也使用新程序，仅高低 μ 配对调用传入 `--dualBetaMode`。
低档对 β = 1、0.5、0.25 分别求方向 q。高档沿每个保留的 q 求安全步长 α，保持高档 β = 1。
统一在低档 β = 1 的梯度 g 和近似 Hessian H 下比较预测下降量
`−α gᵀq − α² qᵀHq/2`，只有超过已有得分和零且留有舍入余量时才替换基准。
模式 1 可用 α ∈ [0,1] 的预测下降量上界跳过无法获胜的高档响应。模式 2 完整计算三次响应供对照。
低档提前接管或固定坐标收尾时不进行多方向比较。日志 `dual-beta winner` 给出低档获选 β，
`solves.jsonl` 的 `beta` 仍记录高档 β。预测下降量只用于选方向，实际下降量须在后继点以同一低档尺度重算。

## 可选的低档初猜筛选和接管时机

在上面的 `[skydive]` 中可分别设置以下选项。它们只控制外参搜索，不更改目标间隙、残差限值和认证规则。

* `dual_mu_seed_max_shift = "10"` 需要 `dual_mu_warm_low`。用当前低档梯度与本次已阻尼外参位移的内积绝对值，除以当前低档中心实际的 tr(XY)。比值超过上限时不保留这份低档初猜，下一次仍从高档检查点开始。大于零的上限由使用者选择，省略时不筛选。记录中的 `dual_feedback.keep_seed` 表示保留决定，不表示随后成功加载或采纳。这是一阶估计，不能替代新点的可行性检查。
* `dual_mu_handoff_factor = "1"` 需要 `dual_mu_low_handoff`。允许范围为大于 0 且不超过 100，省略时沿用 100。在低档达到最低迹目标时，将低档对偶目标与该系数乘最低迹目标比较，等于阈值也接管。取 1 时，离零超过一份最低目标迹的正区间继续通过高档限制步长。负区间仍直接固定坐标。
* `dual_mu_relative_entry = true` 需要 `dual_mu_start_upper`，分阶段默认启用。只在单 μ 前段进入双 μ 时选一次初始低档。若当前对偶目标 d 为正，以新高档 H 和 d 中较小值的 1% 为上限，向下取整到十的整数次幂，再应用 `dual_mu_low_gap` 下限。若 d 非正则直接用下限。这个估计取自已接受步的起点，不能代替落点的测量。后续沿用稳定居中的收紧规则。启用低档接管时，较松的低档只有在整个可行目标区间为负时才可固定坐标，正值区间必须先收紧到下限才能转入普通扫描。

以进入双 μ 前的 d 约为 7.04e-7、H 约为 2.41e-7、低档下限 1e-12 为例。打开相对初值选项会从 1e-9 开始，关闭时从 1e-12 开始。两者都在新的 SDP 上重新计算原始与对偶残差，最终求解器的间隙阈值和独立复核精度保持不变。

## 相对初值的程序兼容性

同时启用 `dual_mu_relative_entry` 和 `dual_mu_low_handoff` 时，使用支持零接管阈值下固定负区间的内核。部分旧内核能运行原低档，却会在较松低档的第一次调用拒绝参数。仅凭文件名或前段单 μ 成功无法识别此差异。

部署前用真实短算例检查一次较松低档。保持稳定居中、`maxClimbingSteps = 0` 和 `freezeOnNegative = true`，让驱动省略正的 `dualHandoffThreshold`。正区间应记录 `finite-mu low_state` 和 `dual-cache restore_seconds`，继续由高档限制步长。已居中可行且上界为负时应记录 `finite-mu handoff=fixed before_hop=1`。等低档收紧到下限后，驱动才允许正阈值接管。
