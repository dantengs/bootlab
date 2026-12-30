# bootlab

[r9 安装与运行](docs/zh/image-r9.md)给出了预编译 SDPX、O(2) 和通用 Navigator 的命令，无需编译 Rust。

**bootlab** 是适用于 Slurm 集群和 Linux 工作站的数值共形自举框架。
[独立 Navigator](docs/zh/navigator.md) 支持任意维命名坐标。可以运行[三个自由坐标的 Ising 算例](examples/ising/navigate.toml)，也可以[用 Python 接入其他模型](examples/navigator/ellipsoid.py)。

三维 Ising 示例包含 [Skydive](https://arxiv.org/abs/2307.13046) 搜索和可行性点表。
对 O(2) 混合模型，[`bootlab navigator left`](tools/sdpx_navigator/README.zh-CN.md#从一个内点最小化-δφ) 直接调用 SDPX，从一个内点出发，在 Δs 自由时最小化 Δφ，并用四次独立求解复核终点。另可按需使用[单点和切片求解](tools/sdpx_navigator/README.zh-CN.md)、[边界追踪](tools/sdpx_navigator/README.zh-CN.md#追踪边界并复核)或单 μ Skydive。

[English](README.md) · [更新记录](CHANGELOG.zh-CN.md) · [快速开始](#快速开始)

**首次运行**可用 [单 μ 示例](examples/ising/run-single-mu.toml)。它显式选择普通求解器。
自适应双 μ、低 μ 多 β 提议与稀疏扰动需要另行安装并登记相应内核。

单 μ 还可选用 [Skydive 的 SDPX 加速内核](tools/sdpx_skydive/README.zh-CN.md)，包含精确点积、带复核的步长选择和单节点 MPI 优化。r9 已提供这个可选程序，原站点默认仍使用原求解器。

**运行前请检查双 μ 内核。** 新建的标量 Navigator 最小化默认分阶段搜索，先用单 μ，再进入自适应双 μ。
在已加载 Apptainer 的环境运行 `bootlab check-dual-mu --site <站点> --optimized`。新建适用卡默认使用统一回代、矩阵积复用和逐块筛查。[档位说明](docs/zh/hybrid-mu.md)包括批量求解、原算法对照和旧版续算。缺少指定内核时会提前报错。
在 `[skydive]` 中写 `dual_mu = false` 可沿用原单 μ 程序和默认阈值。续算读取原卡。
参见[部署与适用范围](docs/zh/interfaces.md#dual-mu)和[分阶段参数](docs/zh/hybrid-mu.md)。

可显式启用[稀疏扰动后端](docs/zh/sparse-perturbations.md)。它需要独立内核，普通卡默认关闭。

## 工作方式

bootlab 分三层，层与层之间有两个固定接口：

```
model.json（bt-model/2）─┐   转换层（Python）                        执行层（同一个 Apptainer 镜像里的程序）
spectrum.toml ───────────┼─► 读入 ─► Skydive 循环 ─► 生成器输入 ═══► PMP 生成器 ═══► PMP ─► pmp2sdp ─► dynamical_sdp
objective.toml ──────────┘              ▲             （接口一）       （Haskell）   （接口二）                  │
run.toml ───────────────────────────────┘◄──────────── 每次求解一条记录：stepped / optimal / aborted ◄────────────┘
```

1. **物理层**（数据）：模型的交叉方程（`model.json`）、谱假设（`spectrum.toml`）、目标函数（`objective.toml`）。三者可以各自单独替换。
2. **转换层**（Python，只用标准库）：读入并校验一次；在每个点上精确地算出谱、写生成器输入；执行 Skydive 循环并记录。
3. **执行层**（bootlab 镜像里的程序）：PMP 生成器（Haskell，基于 Hyperion 和 scalars-3d）写出多项式矩阵规划，
   `pmp2sdp` 在节点本地盘上把它转成 SDP，`dynamical_sdp` 从上一步的检查点热启动求解，并给出下一步。

Skydive 每一步算当前点 `x` 及其 `k` 个邻点 `x + ε eᵢ`，求解一次，然后走到 `x + Δx`，或者结束运行并写下结局
（`converged`、`stopped`、`unfinished`、`failed`）。迭代或时间上限、停滞、崩溃这类异常情况都直接结束运行并记下原因，
不自动重试。续算由人手动发起，从最后留下的求解器检查点接着算。

## 主要特性

- **输入就是数据**：交叉方程写成 JSON 模型（沿用 simpleboot 的 VBlock 约定），谱和目标函数写成 TOML。谱里的值可以是点参数的
  精确表达式（如 `"deltaSig + 2"`），用有理数精确求值；所有数值都以全精度十进制字符串保存，不经二进制浮点数。
- **与参考程序对照过**：回归算例（Ising，Λ = 11）每一步的每个数与基于 Hyperion 的参考程序一致至少 130 位有效数字；
  `bin/bootlab regress` 在你的集群上重做这项对照。
- **资源配置由实测决定**：每次求解的进程数、同时跑几个 `pmp2sdp`、一个求解用几台节点，都按实测数据（`sites/<站点>/bench/`）
  或运行第一步的实测来定；只用物理核，不用超线程。
- **可移植**：集群探测（`bootlab probe`）测出节点型号、InfiniBand 端口、本地盘与共享盘、网络，`bootlab site gen`
  据此写出站点配置。主机上只要 Slurm 和 Apptainer，驱动用的 Python 3.12 从镜像里拷出。
- **可续算**。BootLab 按保留策略管理检查点代次，续算前核对输入、日志和所选检查点。
- **记录直白**：每次求解一行 JSON（`solves.jsonl`），结局在 `result.json`，每条命令和每个程序错误输出的末尾在 `driver.log`。

与 simpleboot、Hyperion 的比较见 [docs/zh/comparison.md](docs/zh/comparison.md)。

## 环境要求

- Linux x86-64 集群，**Slurm ≥ 21.08**（要用 `srun --exact`、`--overlap`），`srun` 的 MPI 插件能与镜像里的 Open MPI 4.1
  配合（默认 pmix）。
- 登录节点和计算节点上有 **Apptainer ≥ 1.1**。
- **bootlab 执行层镜像**（`bootlab-exec`，r5 或更新的版本；当前是 r9，见[获取镜像](#获取镜像)）。
- 一个作业的各节点都能看到的共享文件系统，放运行目录；必须支持硬链接。
- 建议有节点本地 scratch 盘（探测会实测它是否比共享盘快）。
- 可选：Slurm 配好的 cgroup v2（`pmp2sdp` 的内存看门狗要用；没有就关掉看门狗，并在 `driver.log` 里写明）。
- 一个求解跨多台节点需要 InfiniBand；只有以太网 TCP 时默认只用一台（见[接口文档](docs/zh/interfaces.md#multi-node-solves)）。

或者一台没有 Slurm 的 Linux 工作站，装有 Apptainer 和镜像（见[单机模式](#没有-slurm-的工作站单机模式)）。

主机上不需要 Python。

## 获取镜像

从 [GitHub Releases](https://github.com/dantengs/bootlab/releases/tag/2026.12-r9) 下载 r9。镜像内的许可文件位于 `/opt/bootlab/licenses/`。

```bash
img=bootlab-exec-2026.12-r9.sif
base=https://github.com/dantengs/bootlab/releases/download/2026.12-r9
curl -fL --retry 4 --limit-rate 1M -C - -o "$img" "$base/$img"
echo "377364e214eb865d0f1ba69adbae8e967c73a00eaf29205982b94710e3b483b1  $img" | sha256sum -c -
```

复现历史计算仍可匿名获取 r8。

```bash
apptainer pull bootlab-exec-2026.11-r8.sif oras://ghcr.io/dantengs/bootlab-exec:2026.11-r8
sha256sum bootlab-exec-2026.11-r8.sif       # cfd59e85b0aefbf1c5f4585f5bf54600158edb723ba6d679694f36a77f1ac5ac
```

## 快速开始

```bash
git clone --depth 1 --branch 2026.12-r9 https://github.com/dantengs/bootlab.git && cd bootlab
module load apptainer                     # 或者用你的集群自己的办法让 apptainer 进 PATH
./install.sh --image /path/to/bootlab-exec-2026.12-r9.sif --sha256 377364e214eb865d0f1ba69adbae8e967c73a00eaf29205982b94710e3b483b1

# 探测拿不到的（你的 Slurm 分区、时限）；可以是空文件：这时用集群的默认分区和 48 小时时限
touch mysite.hand.toml

# 探测集群（每种节点型号一个小作业：8 核、16 GB、15 分钟），合并，生成站点
bin/bootlab probe plan --sif /path/to/bootlab-exec-2026.12-r9.sif --out probe --submit
bin/bootlab probe merge probe              # 等探测作业都结束后
bin/bootlab site gen --probe probe/probe.json --hand mysite.hand.toml --out sites/mysite
echo 'site = "mysite"' >> bootlab.toml

bin/bootlab regress                        # Ising Λ=11 三步，与参考值对照：PASS / FAIL
bin/bootlab submit examples/ising/run-single-mu.toml # 正式运行
```

[用户教程](docs/zh/tutorial.md)逐步讲解，并给出每一步的期望输出。

### 没有 Slurm 的工作站（单机模式）

bootlab 也能在一台没有 Slurm 的 Linux 机器上跑：
- 镜像里的程序用 `apptainer exec` 启动，MPI 程序经镜像自带的 `mpirun` 启动；
- 每个物理核一个 rank，绝不用一个核的第二个硬件线程；
- 内存按开跑时本机可用的内存算。

前提：
- Apptainer 能免 root 运行：要么开了用户命名空间（现在多数发行版默认开），要么是 setuid 安装；
- `apptainer` 在 PATH 上即可。工作站上通常没有 module 系统，也不需要别的设置；集群上的 `module load apptainer` 与单机模式无关；
- 宿主机不需要 Slurm：生成器取节点表时，用的是镜像自带的 `scontrol` 替身，它回答本机名；
- bootlab 镜像放在本地路径上；
- 只有一台机器，不支持跨机器求解；
- 与集群上一样，主机上不需要 Python。

```bash
./install.sh --image /path/to/bootlab-exec-2026.12-r9.sif --sha256 377364e214eb865d0f1ba69adbae8e967c73a00eaf29205982b94710e3b483b1
bin/bootlab probe local --sif /path/to/bootlab-exec-2026.12-r9.sif --out probe   # 在本机跑几分钟：核、内存、磁盘、全核 mpirun
touch ws.hand.toml
bin/bootlab site gen --probe probe/probe.json --hand ws.hand.toml --out sites/ws
echo 'site = "ws"' >> bootlab.toml

bin/bootlab regress --wait                 # 在前台跑完：PASS / FAIL
bin/bootlab submit examples/ising/run-single-mu.toml # 后台运行（setsid nohup），日志在 runs/ 下
bin/bootlab stop runs/<运行目录>            # 求解器先写好检查点；之后续算：
bin/bootlab submit --resume runs/<运行目录>
```

bootlab 怎样选择：
- 没有 Slurm（没有 `SLURM_JOB_ID`，PATH 上也没有 `sbatch`）时就按单机跑；站点或 bootlab.toml 里写 `launcher = "local"` 或 `"slurm"` 可以直接指定。`driver.log` 记下用的是哪种、依据是什么。
- 同一台机器同一时刻只跑一个单机运行（运行目录下有一把锁）。
- `pmp2sdp` 的内存看门狗读每个实例的进程（`smaps_rollup` 的 Pss_Anon + Pss_Shmem）。`memory_guard = "systemd"` 时改用带内存上限的 systemd 用户 scope；探测时它可用，站点就默认用它。

`submit --systemd` 把驱动作为临时的 systemd 用户单元启动。后台运行与退出登录：
- 有的系统在退出登录时会结束这个会话的所有进程（logind.conf 里 `KillUserProcesses=yes`），nohup 起的也一样；
- 用户单元要在退出登录后继续跑，需要 `loginctl enable-linger`。

## 文档

| | English | 中文 |
|---|---|---|
| 用户教程：安装、探测、站点、运行、续算、读结果、回归 | [docs/en/tutorial.md](docs/en/tutorial.md) | [docs/zh/tutorial.md](docs/zh/tutorial.md) |
| 开发者接口：每一层、每种文件格式、每个配置项 | [docs/en/interfaces.md](docs/en/interfaces.md) | [docs/zh/interfaces.md](docs/zh/interfaces.md) |
| Skydive 驱动、执行模块和兼容入口 | — | [docs/zh/runtime-modules.md](docs/zh/runtime-modules.md) |
| 双 μ、β 扫描、逐块筛查的原理、复用边界和性能验收 | — | [docs/zh/optimization.md](docs/zh/optimization.md) |
| 与 simpleboot、Hyperion 的比较 | [docs/en/comparison.md](docs/en/comparison.md) | [docs/zh/comparison.md](docs/zh/comparison.md) |
| 用 AI 助手写新模型 | [docs/en/writing-models-with-ai.md](docs/en/writing-models-with-ai.md) | [docs/zh/writing-models-with-ai.md](docs/zh/writing-models-with-ai.md) |
| 搜索算法设计与扩展方向 | [docs/en/design-search-algorithms.md](docs/en/design-search-algorithms.md) | [docs/zh/design-search-algorithms.md](docs/zh/design-search-algorithms.md) |

## 路线图

现有点表支持给定坐标的可行性判定。后续工作可扩展到自动二分、Delaunay 区域搜索和更多外部算符。
[搜索算法设计](docs/zh/design-search-algorithms.md)记录了这些方向的设计取舍。

## 已知限制

- 公开运行卡覆盖三维 Ising 标量模型。其他模型需独立验证生成器、求解器和归一化约定。

- 把 simpleboot 的 AutoEqu/VBlock 文件转成 `bt-model/2` 的转换器在作者的工具链里，不在这次发布里；模型要手写或者借助 AI
  助手来写（[指南](docs/zh/writing-models-with-ai.md)）。
- 只在一个集群上开发和测试过（四种节点型号、InfiniBand、经 IPoIB 的 NFS）。探测和生成站点就是为别的集群准备的，但还没在别的
  集群上跑过。
- 单机模式是在一台计算节点上把 Slurm 藏起来验收的，没有在真正没有 Slurm 的机器上跑过。它有两个选项只有单测：`memory_guard = "systemd"`
  （经 systemd 用户 scope 做 pmp2sdp 的内存看门狗）和 `submit --systemd`（把驱动作为 systemd 用户 unit 启动）。

## 致谢

**特别感谢 Yongjun Xu** 撰写论文
[SDPX.rs: A High-Precision Conic Solver in Rust for the Numerical Bootstrap](https://arxiv.org/pdf/2612.33256)
（arXiv:2612.33256）并开源 [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563)。
BootLab 将论文第 4.6 节图 8 的三维 Ising Σ-Navigator 示例适配到 O(2) 混合关联函数模型。
[Skydive 内核](tools/sdpx_skydive/README.zh-CN.md#来源与许可)也改编了上游的精确点积和半正定锥步长估计算法。

BootLab 驱动借鉴了下列项目的设计，执行层镜像按各自的 MIT 许可证运行它们的程序。[可选的 Skydive 构建工具](tools/sdpx_skydive/README.zh-CN.md)包含 SDPB 补丁和改编自 SDPX.rs 的代码。

- **simpleboot**，作者 Ning Su（[gitlab.com/bootstrapcollaboration/simpleboot](https://gitlab.com/bootstrapcollaboration/simpleboot)），
  做自举计算的 Mathematica 框架。bootlab 沿用了 simpleboot 的 Skydive 驱动语义与选项含义、交叉方程的 VBlock 约定（即 `bt-model/2`
  格式）、Σ navigator 归一化，以及 block 截断的预设。
- **Hyperion**，作者 David Simmons-Duffin（[github.com/davidsd/hyperion](https://github.com/davidsd/hyperion)），在 HPC 集群上做并发
  计算的 Haskell 框架；以及建在它上面的自举库：**scalars-3d**（[gitlab.com/davidsd/scalars-3d](https://gitlab.com/davidsd/scalars-3d)）、
  [hyperion-bootstrap](https://gitlab.com/davidsd/hyperion-bootstrap)、[bootstrap-bounds](https://gitlab.com/davidsd/bootstrap-bounds)、
  [sdpb-haskell](https://gitlab.com/davidsd/sdpb-haskell)。镜像里的 PMP 生成器就是 scalars-3d 的代码，只加了一个小入口，用来一次写出
  一批点的 PMP；数值部分是上游原样的代码。
- **SDPB**，作者 David Simmons-Duffin、Walter Landry、Vasiliy Dommes（[github.com/davidsd/sdpb](https://github.com/davidsd/sdpb)）；
  `pmp2sdp` 和 `dynamical_sdp` 由它的 `skydiving-master` 分支编译。
- **scalar_blocks**，作者 Walter Landry、David Simmons-Duffin、Petr Kravchuk
  （[gitlab.com/bootstrapcollaboration/scalar_blocks](https://gitlab.com/bootstrapcollaboration/scalar_blocks)），在生成器内部计算共形 block。

## 参考文献

发表时请按实际使用的方法和程序引用。[O(2) 的 BibTeX 文件](tools/sdpx_navigator/references.bib)分别收录了 Yongjun Xu 的论文和 SDPX.rs 软件条目。

- Yongjun Xu, *SDPX.rs: A High-Precision Conic Solver in Rust for the Numerical Bootstrap* (2026)，
  [arXiv:2612.33256](https://arxiv.org/abs/2612.33256)。另见 [SDPX.rs 1.0.0 的软件引用](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563#citation-and-attribution)。
- F. Kos, D. Poland, D. Simmons-Duffin and A. Vichi, *Bootstrapping the O(N) Archipelago*,
  JHEP 11 (2015) 106, [arXiv:1504.07997](https://arxiv.org/abs/1504.07997).
- S. M. Chester et al., *Carving out OPE space and precise O(2) model critical exponents*,
  JHEP 06 (2020) 142, [arXiv:1912.03324](https://arxiv.org/abs/1912.03324).
- D. Simmons-Duffin, *A Semidefinite Program Solver for the Conformal Bootstrap*, JHEP 06 (2015) 174,
  [arXiv:1502.02033](https://arxiv.org/abs/1502.02033).
- W. Landry and D. Simmons-Duffin, *Scaling the semidefinite program solver SDPB*,
  [arXiv:1909.09745](https://arxiv.org/abs/1909.09745).
- M. Reehorst, S. Rychkov, D. Simmons-Duffin, B. Sirois, N. Su and B. van Rees, *Navigator Function for the
  Conformal Bootstrap*, SciPost Phys. 11 (2021) 072, [arXiv:2104.09518](https://arxiv.org/abs/2104.09518).
- A. Liu, D. Simmons-Duffin, N. Su and B. C. van Rees, *Skydiving to Bootstrap Islands*, JHEP 11 (2025) 003,
  [arXiv:2307.13046](https://arxiv.org/abs/2307.13046).

## 贡献者

- [dantengs](https://github.com/dantengs)：设计、物理、集群测试
- [Claude Code](https://claude.com/claude-code)（Anthropic）：与 dantengs 合作完成实现和文档
- [Gemini](https://gemini.google.com/)（Google）：驱动审计、多算法与混合精度扩展及优化工程
- [Codex](https://openai.com/codex/)（OpenAI）：生产修复、求解器优化研究及验证

## 许可证

MIT，见 [LICENSE](LICENSE)。Copyright (c) 2026 dantengs。

[O(2) Navigator](tools/sdpx_navigator/README.zh-CN.md) 保留了 SDPX.rs 的[许可证](tools/sdpx_navigator/LICENSE-SDPX)和[上游声明](tools/sdpx_navigator/NOTICE-SDPX)。

可选的 [Skydive 内核](tools/sdpx_skydive/README.zh-CN.md) 改编了 [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs) 的部分代码，保留 [Apache-2.0 许可](tools/sdpx_skydive/LICENSE-SDPX)和[原始声明](tools/sdpx_skydive/NOTICE-SDPX)。SDPB 补丁中的上游代码保留 [MIT 声明](tools/sdpx_skydive/LICENSE-SDPB)。

执行层镜像里的程序（SDPB、scalar_blocks、Hyperion 及建在它上面的库）保留各自的 MIT 许可证和版权声明。
