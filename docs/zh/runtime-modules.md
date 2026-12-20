# Skydive 驱动与执行模块

继续用原来的卡、站点配置、命令和镜像运行。历史的
`solves.jsonl`、`solve.json`、`result.json` 和检查点无需迁移。模块均位于 `src/bootlab/`。

## 一次调用经过哪些模块

```text
cli → skydive.Run.loop
         ├─ skydive_policy      绑定后端能力，确定首次求解位宽
         ├─ skydive_state       组装本次精度、gap、边界方向与 BFGS 状态
         ├─ Run.step → skydive_step.run_step
         │    ├─ Run.make_pmps → PMP 生成器
         │    ├─ Run.build_sdps → execute.build_sdps → pmp2sdp
         │    └─ Run.solve → SolverBackend.solve → 检查生效参数和矩阵形状
         ├─ Policy.decide       汇总大步与精度建议，处理冲突
         ├─ skydive_journal     写入记录与收据，恢复中断的调用
         ├─ trajectory          由已提交的记录决定下一动作和状态来源
         ├─ Run.loop            执行动作，检查终止条件
         └─ skydive_endpoint    保存终点，执行启用的 EFM 分析
```

图中是运行时调用次序。内置模型通过 `Run` 覆盖生成器和求解选项。
已完成但尚未记账的调用可以从收据恢复，跳过生成与求解。回放使用归档输出，不写物理终点或二进制检查点。

## 修改时从哪里入手

| 关注点 | 实现与边界 |
|---|---|
| 默认参数 | `solver_defaults.py` 同时供输入校验和求解使用。校验卡片无需导入主驱动。 |
| 求解协议 | `solver_contract.py` 定义请求、结果、能力与生效设置校验。`backend_registry.py` 绑定 CPU 或回放后端。 |
| [双 μ](interfaces.md#dual-mu) | `solver_modes.py` 解析站点能力、目标值和策略参数。`dual_mu_backend.py` 为单次求解创建私有缓存，核对高低 μ 记录与实际外参步。 |
| SDPB 文本格式 | `solver_io.py` 组装参数、读取矩阵和日志、校验形状，保留原始数字字符串。它不启动进程。 |
| 站点、进程和节点 | `runtime_site.py` 解析站点与资源，`runtime_process.py` 负责进程和内存监测，`runtime_hosts.py` 负责跨节点命令与临时目录，`runtime_transfer.py` 负责 tar 和 TCP 传输。 |
| 作业执行 | `execute.py` 选择启动路径、调度并发转换、分发与回收文件。底层四个模块不反向导入它。 |
| 策略 | `jump.py` 和 `precision.py` 分别计算跳步和位宽，相互独立。`skydive_policy.py` 仲裁两项建议。 |
| 轨迹 | `trajectory.py` 解释历史，选择动作、来源记录、步长倍数及检查点。`skydive_state.py` 计算阈值、终止判定、坐标和 BFGS 更新。 |
| 运行状态 | `skydive_runtime.py` 中的 `BuildState` 按作业保存计时、表缓存和转换内存估计。`Attempt` 按次保存生效参数和检查点代号。 |
| 重启 | `skydive_journal.py` 校验历史、收据和来源，`checkpoint_store.py` 管理实际分片、保留代、恢复与位宽转换。 |

## 两项策略如何协作

有历史位宽时优先沿用它。混合精度首次估算读取后端的 `initial_sizing_gap`，后续判断读取
`SolveResult.effective.sizing_gap`。旧单 μ 收据从 `Dive.gap` 恢复这个值。显式的零和缺失值均不能
作为降低位宽的依据。在全精度且允许返回低精度时，缺失值保持等待，零会锁定全精度。

大步参数来自 `Capabilities.jump_profile`。若跳步被拒，或在重试中中止，本次不会提交新的精度决定。
接受点的下一次位宽改变时，仲裁器通知大步策略。单 μ 默认的额外冷却为零。两项策略都通过
`trajectory` 获取已接受的轨迹。位宽确认和被拒的试探点都不会覆盖已接受的梯度及 Hessian。

| 最新记录 | 下一动作 | 恢复检查点 |
|---|---|---|
| 接受一步 | 按选定倍数推进，更新 BFGS | 当前记录或之前保留的最近一代 |
| 拒绝大步 | 从起跳点缩短步长重试 | 起跳来源记录的精确代 |
| 同点全精度确认 | 保持坐标与 BFGS，保留已用迭代次数 | 暂定求解前的一代，重试中优先取起跳来源的精确代 |
| 低精度最优 | 在同一点全精度重算 | 以本次最优记录为上限，重试中要求这一记录的精确代 |
| 全精度最优 | 核验终点，按配置执行 EFM | 保留最优代直到终点发布完成 |
| 中止 | 按原类别结束作业 | 若仍待重试，保留起跳来源的精确代 |

例如第 2 条记录决定前进 8 倍，第 3 条被拒后改为 4 倍。若第 4 条已在低精度得到最优，
全精度复算的 BFGS 仍来自第 2 条，二进制检查点取第 4 条。日志中的记录序号从 1 起算，
同点复算时步号可重复。

## 保持兼容

- 继续从 `bootlab.skydive` 导入 `Run`、`resume_state` 等入口，从 `bootlab.execute` 导入
  `Site`、`Node` 和 `Dive`。同一类型使用同一对象，反射时看到的是新定义模块。
- 需要替换生成器或求解后端时，优先覆盖 `Run` 的相应方法或传入 `backend`。
  仓库内试验使用的 `execute.srun_argv` 和 `execute.run_dynamical_sdp` 等覆盖点保留。
  重新赋值给旧模块的导出名称不会自动修改定义模块。自有试验若直接修改内部实现，请在实际读取位置覆盖，
  例如 `skydive_state.GAP_RHO` 或 `runtime_hosts.on_hosts`。
- 原有的 `Run.sdp_mem`、`Run.block_calls`、`Run.solve_generations` 等属性仍可读写。新代码使用
  `Run.build` 和 `Run.attempt`。恢复时只从历史取可复用的测量结果，新作业独立建立其余缓存。
- 自定义后端的模式或已启用策略的输入若无法用现有单 μ 格式还原，驱动会在日志中说明并跳过
  这一轮的 `solve.json`。若在提交记录前中断，恢复时需要重算该次调用。原有 CPU 路径可继续复用收据。

## 本地回归

在仓库根目录或解包后的目录，使用 Python 3.12 及带有 mpmath 的环境。

```bash
PYTHONPATH=src:tests python3 -B -m unittest -b test_execution_modules test_skydive_modules
PYTHONPATH=src:tests python3 -B -m unittest -b test_policy_rules test_skydive_policy test_skydive
PYTHONPATH=src:tests python3 -B -m unittest discover -b -s tests
```

模块测试用旧求解收据检查导入依赖，用非对称坐标和合成 Hessian 检查轴序、重启和跳步来源。
验证实际 MPI、镜像或生成器时仍需在相应运行环境中独立执行。
