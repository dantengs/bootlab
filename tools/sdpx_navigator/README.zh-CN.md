# 三维 O(2) 的 Σ-Navigator 实验

其他模型、任意维命名坐标和标量 PMP 接口见[独立 Navigator](../../docs/zh/navigator.md)。本页介绍编译型 O(2) 程序。

[English](README.md) · [数值复核](VALIDATION.md) · [单 μ Skydive](../sdpx_skydive/README.zh-CN.md)

**特别感谢 Yongjun Xu** 撰写论文
[SDPX.rs: A High-Precision Conic Solver in Rust for the Numerical Bootstrap](https://arxiv.org/pdf/2612.33256)
（arXiv:2612.33256）并开源 [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563)。
论文第 4.6 节和附录 B 介绍了三维 Ising 的采样矩阵更新、热启动、切向预测与法向校正。这里的 O(2) 方程、参数和实测结果来自 BootLab 的适配。

[BibTeX 文件](references.bib)分别收录了论文和[上游推荐的软件引用](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563#citation-and-attribution)。
Σ-Navigator 方法见 [Reehorst 等](https://arxiv.org/abs/2104.09518)。补丁以[上游 Ising 算例](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/benchmarks/pmp_ising3d/ising3d_navigator_rs)为基础。
求解器与算术库采用 [Apache-2.0](LICENSE-SDPX)，格式转换库 [`sdpx-pmp` 采用 MIT](https://github.com/yongjunx23-del/SDPX.rs/blob/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/crates/pmp/LICENSE)。

两条路径共用同一个有限模型，求解过程不同。

- `bootlab navigator` 直接调用 [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563) 的实验程序。每次参数求值都求解半正定规划（SDP）。搜索可以用上一个解热启动。每个 `point` 命令自行冷启动。
- `bootlab run` 使用 [Skydive](https://arxiv.org/abs/2307.13046) 的单障碍参数 μ 路径。SDPX 仅生成当前位置和两个正向微扰点的采样数据。BootLab 转为 SDPB 输入，交给 `dynamical_sdp`。内点状态和外参更新沿用 BootLab 的搜索、检查点和续算机制。

## 通过内存向 Skydive 传输数据

默认按原文件流程运行。对 Λ = 11、512 位、单节点 Linux 上的混合模型，可以在新站点的 `[generators.sdpx-o2]` 中设置 `transport = "memory"`。先用本分支的脚本构建生成器和带内存读取功能的 Skydive，再登记站点。两者需在同一 Linux 用户和本地套接字命名空间中。续算时保持原来的生成器、求解器和传输方式。

三个常驻生成进程各建一次 Σ 锚点。每次直接从 SDPX 的采样列生成中心与两个正向扰动的 SDPB 数据，保留十进制精度和坐标顺序。生成器把数据封存在 Linux 匿名内存文件中，BootLab 验证摘要，再将只读描述符交给求解器。中间矩阵无需写到临时目录，仍保留三个零字节路径标记、清单、日志及检查点。收敛后从最后一次求解的中心输入提取 `endpoint/sdp/c` 供独立复核。

[计时方法和复现命令](TRANSPORT.md)包括文件与内存两组完整的 `bootlab run`，使用相同分块权重和求解器。两轮交叉测量中，输入阶段从 181.44 秒降到 16.64 秒，端到端从 335.36 秒降到 170.06 秒。输入加速包括复用锚点、简化模型构造、格式转换和内存交接。固定新生成器、只改变末端交接方式的两组对照中，本地临时文件和内存分别用时 172.60 和 173.43 秒。内存交接每轮免写约 7.15 GB 的中间文件，单独看这一步没有观察到净提速。

## 让 Skydive 在一次 Run 内常驻

单节点内存传输还可以复用 MPI 进程和每个进程上的内点变量。先按下文构建 SDPX，并按[单 μ 内核说明](../sdpx_skydive/README.zh-CN.md)重新构建求解器。在新站点的 `[generators.sdpx-o2]` 中保留 `program` 和 `sha256`，设置以下选项，再登记求解器。

```toml
transport = "memory"
execution = "resident"
checkpoint_stride = 1
```

在 `run-left.toml` 的 `[skydive]` 中把 `block_timings` 设为 [L11.txt](../sdpx_skydive/weights/L11.txt) 的绝对路径。选择该站点后，照常执行 `bootlab run examples/o2-sdpx/run-left.toml`。每个 Run 启动一组 MPI 进程。运行结束即退出，没有后台服务。独立的 `bootlab navigator` 命令沿用 SDPX 原生路径。

默认的 `execution = "process"` 仍逐次启动。选择 `resident` 后默认每步保留检查点。设为 `checkpoint_stride = 8` 时，首步、每个 8 的倍数步和正常停止处都保存完整快照，其他步在内存中延续。中途退出后用 `bootlab resume` 从已提交位置继续，最多重算 7 个已完成的中间步。终点始终保留所请求的解矩阵。详见[计时、恢复和限制](RESIDENT.md)。

## 使用镜像中的独立程序

按 [r9 说明](../../docs/zh/image-r9.md)安装后，在仓库根目录运行以下命令，再跳过源码构建一节。

```bash
export PYTHONPATH="$PWD/src"
export PATH="$PWD/python/bin:$PATH"
nav="$PWD/sdpx/bin/sdpx-o2"
digest=$(awk '$2=="bin/sdpx-o2" {print $1}' sdpx/MANIFEST)
```

## 构建独立程序

以下命令从 BootLab 仓库根目录执行。需要 Python 3.12 以上、Git、Rust/Cargo、C 编译工具链、GMP、MPFR 和 Linux 的 OpenBLAS 开发文件。非标准 OpenBLAS 路径可通过 `OPENBLAS_LIB_DIR` 指定。为编译和运行准备兼容的系统库。

```bash
export PYTHONPATH="$PWD/src"
up="$HOME/src/SDPX.rs"
nav="$HOME/bin/sdpx-o2"
pin=7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563
mkdir -p "$(dirname "$up")" "$(dirname "$nav")"
git clone https://github.com/yongjunx23-del/SDPX.rs.git "$up"
git -C "$up" checkout --detach "$pin"
(cd "$up" && cargo fetch --locked)
bash tools/sdpx_navigator/build.sh "$up" "$nav"
digest=$(sha256sum "$nav" | cut -d' ' -f1)
```

已有包含该提交的检出和依赖缓存时，可从构建脚本开始。脚本在临时目录提取指定提交，核对声明，应用 [O(2) 补丁](o2.patch) 和[标量生成补丁](stream.patch)，加入 [Linux 内存传输模块](skydive.rs)，离线按锁文件编译。它会拒绝覆盖已有输出。将构建打印的 SHA-256 连同程序保存，运行时用登记的哈希核实文件。标准镜像和 SDPX 的求解器库保持原样。

## 从单点到切片

在分配好核数的计算节点运行，一个进程配合内部线程池。例中的 24 应与分配相符。每条命令使用新的输出目录。

```bash
cmd=(python3 -m bootlab.cli navigator)
opts=(--program "$nav" --sha256 "$digest" --threads 24)
"${cmd[@]}" point   "${opts[@]}" --output mixed
"${cmd[@]}" point   "${opts[@]}" --vector-only --output vector
"${cmd[@]}" check   "${opts[@]}" --output gradient
"${cmd[@]}" center  "${opts[@]}" --output center
"${cmd[@]}" slice   "${opts[@]}" --output upper
"${cmd[@]}" slice   "${opts[@]}" --singlet 1.50 --outside 1.49 --output lower
"${cmd[@]}" slice   "${opts[@]}" --vector-only --output vector-upper
"${cmd[@]}" panels  "${opts[@]}" --output panels
```

- `point` 的默认坐标为 `--phi 0.519088 --singlet 1.51136`。两者依次是矢量场 φ 和单态标量 s 的标度维数 Δφ、Δs。程序要求 1/2 < Δφ < Δs < 3。当 Δs − Δφ 为 1/2、1、3/2 或 2 时，混合关联函数的径向递推保留零留数项，使分母和采样规则与邻点一致。
- `center` 从 (0.515, 1.508) 开始，用 BFGS 拟牛顿法找内点。`used_reference` 标出是否回退到参考点。`Interior` 仅表示终点有负号见证，梯度可以非零。
- [`left`](#从一个内点最小化-δφ) 从单个内点出发，在 Δs 自由时最小化 Δφ。
- `slice` 固定 Δφ，从 `--singlet` 指定的内侧点向 `--outside` 指定的外侧点（默认 1.72）做带括区保护的牛顿迭代。最终两个点单独做符号检查。区间只表示观测到的变号，不保证零点唯一或描出了闭合区域。
- `check` 用固定解差分和四次重新求解检查梯度。`taylor` 对参考点沿两轴逐次减半步长检查一阶展开余项，`profile` 重放五个固定坐标。检查失败时退出码非零，原始报告保留。
- `panels` 生成 `point/{c,plus_0,plus_1}`，可直接交给 [单点计时代码](../sdpx_skydive/bench.py)，指定 `--weights tools/sdpx_skydive/weights/L11.txt`。微扰为 10⁻³⁰，按上面的坐标顺序。该命令只生成数据。

每个目录中的 `run.json` 记录参数、程序哈希、耗时和核验结果。`result.json` 保留 SDPX 的完整求值、重试、残差与见证。单点模式还保存 `input.sdpxb`、元数据和 `solution.json`。使用 `--strict` 加严单点容差。`point` 和 `left` 使用十进制输入。边界追踪、内点搜索、切片和固定点重放使用双精度外层。独立复算使用 `history[i].point` 的原始字符串，避免按屏幕显示的小数重新取点。

复现最初的 18 组实验和 8 个独立冷启动对照，或只在归档上重验。第二条命令不执行求解器。

```bash
python3 tools/sdpx_navigator/reproduce.py "${opts[@]}" --output suite
python3 tools/sdpx_navigator/reproduce.py --verify --output suite
```

## 从一个内点最小化 Δφ

`left` 在 N(Δφ, Δs) ≤ 0 下最小化 Δφ，Δs 可自由变化。一条命令完成搜索和四次冷启动复核。每次只运行一个多线程 SDPX 进程，无需 MPI、Skydive 或边界追踪。输出目录须为新目录。

以已安装的 `experiment` 站点为例，在该站点 `site.toml` 的 `[generators.sdpx-o2]` 中填写 `program` 和 `sha256`。在分配了 32 核的节点上运行

```bash
bin/bootlab navigator left --site experiment --lambda 19 --threads 32 \
  --phi 0.519088 --singlet 1.51136 --output minimum19
```

查看 `minimum19/run.json`。成功时 `verified=true`，`summary.status="LeftBoundaryEstimate"`，`summary.point` 按 [Δφ, Δs] 给出终点。下面演示从源码目录运行 Λ = 11 并显式指定程序。第二条命令可选，用于离线复核。

```bash
python3 -m bootlab.cli navigator left --program "$nav" --sha256 "$digest" \
  --phi 0.519088 --singlet 1.51136 --lambda 11 --threads 24 --output left11
python3 tools/sdpx_navigator/check_left.py left11
```

两个坐标可以一起省略，默认值与上例相同。第一步必须冷启动并通过 N < 0 的见证检查，失败即停止。搜索无需已有轮廓、Skydive 终点或预先指定的外点。将 `--lambda` 改为 19 并换一个目录可运行更高截断的模型。

[带约束的 BFGS 拟牛顿法](../../src/bootlab/sdpx_left.py)采用 [Reehorst 等第 6.1 节算法 2](https://arxiv.org/pdf/2104.09518#page=38)，方向取 (−1, 0)。算法用相邻梯度估计 N 的逆海森矩阵，在局部二次模型中消去 Δs 的位移，选择 Δφ 较小的根。无实根时先走向模型的极小值。试探步最长为两个缩放坐标单位。当试探点的 N 高于上一个 |N| 的两倍时，用带保护的三次插值缩短步长。

初始梯度非零时，逆海森矩阵的长轴沿起点等值线的切向，法向的长度尺度取原短轴尺度的四分之一。初始梯度为零时沿用原坐标轴与尺度。这个设置只用于初始化 BFGS，两个坐标都可以移动。

Python 外层使用 80 位十进制运算，一个常驻 [SDPX.rs](https://arxiv.org/pdf/2612.33256) 进程直接递推并用 512 位精度求解，间隙容差为 10⁻²⁴，可行性容差为 10⁻³¹。第二条命令离线核对文件哈希，逐步重放所有试探和回退，检查四份独立解，整个过程无需启动求解器。

记 g = ∇N。停止时要求 gφ < 0、|gₛ| ≤ 10⁻¹⁰、|gₛ/gφ| ≤ 10⁻⁸。原始和对偶目标均须满足 |N| ≤ 10⁻¹⁶、|N/gφ| ≤ 10⁻¹³。另做四次冷启动复核。

| 从估计终点出发 | 验收条件 |
| --- | --- |
| 固定 Δs，Δφ 减少 10⁻⁸ | 外侧，正号见证 |
| 固定 Δs，Δφ 增加 10⁻⁸ | 内侧，负号见证 |
| 固定 Δφ，Δs 分别减少和增加 10⁻⁵ | 均在外侧，单态方向导数先负后正 |

`run.json` 的 `summary.point` 是数值边界估计 `LeftBoundaryEstimate`，N 可能略大于零。需要通过见证的内点时，请取 `summary.probes.inside.point`。符号和曲率检查支持该截断下的局部极小值，仍可能存在别的分支或极小值。`summary.path` 是接受步在 `result.json` 历史中的序号，从 0 起算。求值数、迭代数和 `search_seconds` 只计搜索本身，四次复核分别保存报告，整次命令的 `wall_seconds` 包含这些检查。

### 自主左端搜索实测

每次从 (0.519088, 1.51136) 起步，在共享的 AMD EPYC 9755 节点上运行。每个截断运行两次，表中时间取两次实测的范围。同一截断的试探坐标、接受与回退决定、求解历史和四个复核点的记录在去掉计时后逐项一致。求值数包含初点与回退前的试探。最后一列包含四次冷启动复核和命令开销。

| Λ | 核数 | Δφ 估计 | 自由 Δs 终值 | 接受步 / 求值 | 搜索内迭代 | 搜索（秒） | 总计（秒） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 24 | 0.516956844254 | 1.476536176946 | 14 / 22 | 1,251 | 137.89–155.45 | 224.16–251.10 |
| 19 | 32 | 0.518315580505 | 1.499399878040 | 15 / 19 | 1,597 | 797.01–916.50 | 1,433.73–1,656.62 |

终点的 (N, ∂N/∂Δs) 在 Λ = 11 时为 (−3.11 × 10⁻²⁸, −2.11 × 10⁻¹⁵)，在 Λ = 19 时为 (+1.69 × 10⁻²⁴, −3.75 × 10⁻¹⁴)。Λ = 11 的 Δφ 和 Δs 与独立 [Skydive 终点](VALIDATION.md#complete-single-μ-search)分别相差 1.04 × 10⁻¹⁶ 和 1.71 × 10⁻¹⁵。

另在两个终点分别冷启动，将间隙和可行性容差收紧到 10⁻²⁷ 和 10⁻³⁴。每个截断再求解四个扰动点，用中心差分核对梯度。Λ = 11 和 19 的差分步长依次为 10⁻⁸ 和 10⁻⁹，相对误差为 5.11 × 10⁻⁷ 和 6.23 × 10⁻⁸。两组单态方向试探得到的 Δφ 关于 Δs 的局部曲率估计均为正。这些检查衡量固定截断下的数值一致性。

## 追踪边界并复核

需要沿零线采样时，可以另外使用 `trace`。以下示例用 `check_left.py --seed` 把已核验的左端传给追踪器。两个命令使用相同的程序、谱和截断。追踪器独立复算起步点，结束后请检查 `status` 和 `closed`。Λ = 19 的左端和切片实测只验证各自的目标，尚未验证闭合。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src"
common=(--program "$nav" --sha256 "$digest" --threads 32 --lambda 19)
python3 -m bootlab.cli navigator left "${common[@]}" --phi 0.519088 --singlet 1.51136 --output left19
seed=$(python3 tools/sdpx_navigator/check_left.py left19 --seed)
read -r phi singlet <<< "$seed"
python3 -m bootlab.cli navigator trace "${common[@]}" --phi "$phi" --singlet "$singlet" \
  --direction -1 --prediction relaxed --wide --output from-left19
python3 tools/sdpx_navigator/check_trace.py from-left19
```

也可以单独追踪轮廓。

沿用上文的程序路径和摘要，也可用 `--site 站点名` 替代 `--program` 和 `--sha256`。以下命令在计算节点运行，每个输出目录应当是新目录。

```bash
"${cmd[@]}" trace "${opts[@]}" --prediction relaxed --output trace
python3 tools/sdpx_navigator/check_trace.py trace
# 越过默认窗口后继续追踪，两个方向各自从同一内点搜索起步
for direction in -1 1; do
  "${cmd[@]}" trace "${opts[@]}" --prediction relaxed --wide --direction "$direction" --output "wide_${direction}"
  python3 tools/sdpx_navigator/check_trace.py "wide_${direction}"
done
# 用独立冷启动重算首点、最左采样点和末点的两侧，重复序号只算一次
python3 tools/sdpx_navigator/check_trace.py trace --cold cold-pairs "${opts[@]}"
# 已有上述输出时可离线复核
python3 tools/sdpx_navigator/check_trace.py trace --cold cold-pairs
```

默认从 Σ 锚点做 BFGS 拟牛顿搜索，再沿射线找第一个零点。搜索至多更新 14 次。若搜索结束时 N 仍非负，程序直接求解参考点并在历史中标注 `reference`，仅在求解成功且 N 为负时继续。指定 `--phi` 和 `--singlet` 可从已知边界附近接续。`--direction -1` 反向追踪，`--arc-steps 3` 请求起点和随后三个点。搜索坐标为双精度浮点数，独立的 `point` 模式支持完整十进制输入。

默认的局部窗口到 Δφ = 0.535 为止。加 `--wide` 后在 1/2 < Δφ < Δs < 3 内继续。在 Δφ > 0.535 且弧线平滑时，程序可以增大步长，预测位移各自不超过 0.012 和 0.04。校正后仍要检查位移、方向和法向变化，失败时减半重试。到边界的余量 min(Δφ − 1/2, Δs − Δφ, 3 − Δs) 正在减小且不超过 5 × 10⁻⁴ 时，以 `DomainEdge` 结束。最后一对符号见证仍须在定义域内。

在 `--wide` 下，第一个零点经过十次评估仍未达标时，若两项归一化误差的较大值每次至少下降 5%，程序会继续校正。两项分别是 |N| 除以目标容差（Λ = 11 取 10⁻⁸，Λ = 19、27 取 10⁻¹⁰），以及缩放后的法向校正量除以 0.005。两项均须不超过 1 才能接受。后续切线预测仍在十次评估未达标时缩短步长重试。

预测有三种设置。默认 `full` 使用 512 位和目标容差。`relaxed` 保留 512 位并放宽预测容差，`mixed` 把预测降到 256 位。可选 `--cheb-nodes 24` 在有效范围内允许预测插值。每个记录点和法向两侧的符号检查均使用 512 位直接求解。若某一侧没有得到见证，程序会在同一对坐标复算，保留原记录。每对复算的第一点重新缩放并冷启动。失败的求解不能作证。相同坐标上另一次成功的求解可以补足见证。任何一次已通过认证的符号若与预期方向相反，整段拒收。

`arc.json` 给出按顺序排列的点、梯度和两侧证据，`result.json` 保留原始评估，`run.json` 记录程序版本、参数和复核结果。`WindowExit` 表示越过 Δφ 窗口，`StepLimit` 仅在达到显式指定的步数时可作为一段轨迹通过。这两种情况及 `DomainEdge` 均为开放弧段，保留原程序退出码 2 和 `closed=false`。只有首尾接近、闭合线段沿两端切线向前（或首尾重合）、法向一致、绕中心一周且折线无自交的轨迹才可通过 `Closed` 检查。`verified=true` 仅确认这批数值记录满足要求。详见[接续示例、验收条件和实测数据](TRACE.md)。

接近奇异面时，混合问题的初次符号检查可能失败。内侧可以用 10⁻³² 的迹惩罚选取候选解，随后用原始等式、谱余量和原目标上界验算。外侧可以将 φ 四点函数的泛函消去辅助坐标缩放，补零后按混合问题重新缩放，再验证 Σ 正规化、正下界以及全部混合多项式块的正性。Λ = 11 时该泛函只在前 63 个分量上有支撑，验算覆盖全部 147 个分量和 34 个块。原始混合问题的首次检查保存在 `initial`。报告中的 N 和梯度始终取自原始混合求解。

切片端点有时非常接近零点。如果 φ 辅助候选没有通过验算，程序可在相同坐标加严辅助求解的绝对和相对间隙容差至 10⁻²⁰、可行性容差至 10⁻²⁸，已有更严要求则保留。新候选必须通过同一套混合问题检查。`candidate_initial` 保留第一次辅助尝试，`candidate_tolerances` 记录加严后的容差，`candidate_iterations` 汇总候选的迭代次数，时间计入 `cert_s`。

## 独立切片复核

切片的两个端点都求解成功，但仍有符号未通过复核时，若已有见证无冲突，程序会在原坐标上分别冷启动，重新计算缩放，将间隙和可行性容差分别加严到 10⁻²⁰ 和 10⁻²⁸。两端的新见证都必须通过，前后 N 的绝对差都必须小于 10⁻¹⁵。首次检查和复算分别记为 `CERT` 与 `CERT_REPLAY`，都保留在 `result.json`。

在 Δφ = 0.519088 固定时，从 Δs = 1.51136 分别向下、向上找变号点。两组谱假设相同，增大 Λ 时径向截断和自旋上限也随之增加。[复算命令](TRACE.md#independent-slice-checks)使用 `navigator slice`，独立于追踪折线。

| Λ | 下侧的 Δs（排除、允许） | 上侧的 Δs（允许、排除） |
|---|---|---|
| 11 | 1.491744222、1.491744722 | 1.513732031、1.513732531 |
| 19 | 1.505241190、1.505241690 | 1.511862599、1.511863166 |

表中端点四舍五入。复算使用 `run.json` 中的完整数字串。该截面两处变号位置的间距在 Λ = 19 时约为 Λ = 11 的 30.1%。单条截面不足以判断零点唯一性或边界是否闭合。

Λ = 19 还在两侧尖端和中间区域做了[五条独立切片](TRACE.md#five-sections-at-lambda-19)。每条切片都从同一个内点沿 Δs 向下和向上分别求解。Δφ = 0.51940 的下侧区间需要对两端进行加严复算。新见证都通过了检查，N 相对首次求解的变化均小于 2.48 × 10⁻²³。表中区间的两个端点均有符号见证。折线在相邻采样点之间的插值不具备这个保证。

## Λ = 11 的扩展扫描结果

在混合模型上用 `--wide --prediction relaxed` 向两个方向追踪。共同的首个校正点约为 (0.519837973, 1.524978930)。

| 方向 | 边界点数 | 两侧见证数 | 末点 Δφ | 末点 Δs | 停止时距扫描域边缘的余量 |
|---:|---:|---:|---:|---:|---|
| −1 | 65 | 130 | 0.919572075 | 2.999725171 | 3 − Δs ≈ 0.000275 |
| +1 | 105 | 210 | 0.992955567 | 0.993280440 | Δs − Δφ ≈ 0.000325 |

两条轨迹都以 `DomainEdge` 结束。去掉重复的首点，共有 169 个不同的校正点。按顺序连接后折线无自交，远端保持开放。这组计算没有得到闭合岛，也不能排除其他分支。

安装后的 `bootlab navigator trace` 逐字节复现了两份 `arc.json`，所有求值记录去掉计时字段也相同。另用 `--prediction full` 追踪两个方向，点数和停止条件都一致。按序号比较两种预测得到的采样点，Δφ 的最大绝对差小于 9.73 × 10⁻⁹，Δs 的最大绝对差小于 3.26 × 10⁻⁸。这只衡量两组采样的差异。[计时表](TRACE.md#wide-traces-at-lambda-11)区分了原生求解时间和安装版命令的完整耗时。

## 在 Λ = 19 独立追踪两个方向

沿用上文的 `nav` 和 `digest`。正向从 Σ 锚点出发，反向从边界附近另取一个初值再校正。两条轨迹都没有指定步数。请在计算节点上按实际分配的物理核数设置 `--threads`。

```bash
run19=(python3 -m bootlab.cli navigator trace --program "$nav" --sha256 "$digest" --wide --prediction relaxed --lambda 19)
"${run19[@]}" --threads 48 --direction 1 --output forward19
"${run19[@]}" --threads 32 --direction -1 --phi 0.51897 --singlet 1.51136 --output reverse19
```

## 用同一个模型运行 Skydive

在独立站点的 `site.toml` 里登记主机程序。若使用加速内核，先将本节的表加到新的基础站点副本，再按[登记步骤](../sdpx_skydive/README.zh-CN.md)生成 `off`、`next` 各自的站点，避免修改已经登记的站点收据。

```toml
[generators.sdpx-o2]
program = "/absolute/path/to/sdpx-o2"
sha256 = "REPLACE_WITH_BUILD_SHA256"
```

在 `bootlab.toml` 选择该站点。在已经分配的节点上运行下列命令。第一条使用上面的主机登记。第二条在允许区内沿减小 Δφ 的方向寻找边界，允许 Δs 一同变化。若比较两种模式，在两份运行卡的 `[skydive]` 下给 `block_timings` 填入同一份 [34 块权重](../sdpx_skydive/weights/L11.txt)的绝对路径，分别使用全新的运行目录。

```bash
site_name=$(python3 -c 'from bootlab.execute import site_name; print(site_name({}))')
python3 -m bootlab.cli navigator point --site "$site_name" --threads 24 --output site-point
python3 -m bootlab.cli run examples/o2-sdpx/run-left.toml
# 在需要续算时运行
python3 -m bootlab.cli resume "$run_dir"
# 收敛后复算原始、对偶条件和互补量
python3 tools/sdpx_skydive/audit.py "$run_dir/endpoint/sdp/c" "$run_dir/endpoint/out"
```

[原小框算例](../../examples/o2-sdpx/run-single-mu.toml)保留首步基准的范围。它沿自由最小化方向走到出框停止，适合检查轨迹，不用它作最优点。`run-left.toml` 是端到端的收敛算例。终点保存采样 SDP，没有极值泛函法（EFM）提谱所需的多项式输入。这个接口只支持固定混合模型、Λ = 11、512 位和两轴微扰。其他模型、双 μ 和普通生成器的接口保持原样。

## 模型和证据范围

依据 [Kos 等的 O(N) 交叉方程](https://arxiv.org/abs/1504.07997)取 N = 2。参考坐标取自 [Chester 等](https://arxiv.org/abs/1912.03324)，这里的外场只含 φ、s。S、T 分别是单态和无迹对称张量，取偶自旋。反对称张量 A 取奇自旋，矢量 V 取所有自旋。非零自旋 ℓ 的最低维数是 ℓ + 1。S、V 各保留一个孤立标量 s、φ，其余标量从 3 开始，T 标量从 1/2 开始。共享的算符乘积展开系数满足 λφφs = λφsφ，保留自由的 λsss/λφφs 比值和半正定松弛。`--vector-only` 只用 φ 四点函数并保留交换的 s。

Λ 限制导数总阶 m + 2n。Λ = 11 的径向截断为 14，自旋上限为 12。Σ 正规化的权重在锚点 (0.515, 1.508) 固定，采样偏移为 0.05、0.4、1.5、4、10、22。默认关闭插值与低精度巡航，追踪时可单独启用预测加速。直接调用 SDPX 的 Navigator 也支持 Λ = 19、27。本文还验证了 Λ = 19 的混合问题，径向截断为 20，自旋上限为 24。Λ = 27 未做端到端验证。

Σ-Navigator 记作 N。负的原始可行上界支持允许，正的对偶可行下界支持排除。两种关联函数组合的 Σ 正规化不同。核验检查数值解与见证报告，并对单点重算互补量。未独立重建全部正性证书，未估计有限截断的物理误差。参见 [SDPX 许可](LICENSE-SDPX)和[上游声明](NOTICE-SDPX)。
