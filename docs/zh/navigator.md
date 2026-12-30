# 独立 Navigator

[English](../en/navigator.md) · [模型、谱和目标](interfaces.md#3-物理层) · [O(2) 专用命令](../../tools/sdpx_navigator/README.zh-CN.md)

`bootlab navigate` 在给定谱和截断下搜索标量函数 $N(p)$ 的负值区及其边界。$p$ 是带名称的物理坐标向量。约定 $N<0$ 为允许侧，$N>0$ 为排除侧。每次评价都求解该点的半正定规划（SDP）。`bootlab run` 和 `bootlab navigator` 保留各自的算法、卡片和结果格式。

- 如果已有 `bt-model/2` 的标量模型和 Σ 或广义自由场（GFF）归一化，复制 [Ising 卡](../../examples/ising/navigate.toml)即可开始配置。
- 对其他模型，实现 [Python 模型接口](#用-python-接入其他模型)即可复用同一套算法。可先在仓库根目录运行这个[四维椭球](../../examples/navigator/ellipsoid.py)，它用已知的极值检验数值梯度和高维搜索，无需求解器。

```bash
PYTHONPATH="$PWD/src" python3 examples/navigator/ellipsoid.py
```

## 构建和运行

按[快速开始](../../README.zh-CN.md#快速开始)安装 BootLab 并配置可运行标量生成器的站点。以下 Bash 命令在 Linux 的 BootLab 根目录运行。主机需要 Python 3.12+、Git、Rust/Cargo、构建 GMP 和 MPFR 的 C 工具链及 OpenBLAS 开发文件。自定义 OpenBLAS 路径时设置 `OPENBLAS_LIB_DIR` 并确保计算节点能加载对应动态库。

```bash
pin=7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563
up="$HOME/src/SDPX.rs"
solver="$HOME/bin/bootlab-model-512"
mkdir -p "$(dirname "$up")" "$(dirname "$solver")"
git clone https://github.com/yongjunx23-del/SDPX.rs.git "$up"
git -C "$up" checkout --detach "$pin"
(cd "$up" && cargo fetch --locked)
bash tools/sdpx_navigator/build-model.sh "$up" "$solver" 512
digest=$(sha256sum "$solver" | cut -d' ' -f1)
```

已有该 Git 对象及锁文件中的依赖时，可直接构建。脚本在临时目录离线构建，拒绝覆盖已有文件。保留可信构建给出的 SHA-256，后续运行沿用该值。构建位数须与 `solver_precision` 相同。脚本接受 128 到 2048 范围内的 64 的倍数，以下示例使用 512 位。共形块精度由 `block_precision` 单独指定。

分配一个节点，使用一个驱动进程。将 `example` 换成已配置的站点名，`--threads` 设为不超过分配物理核数的值。标量生成器使用站点识别出的核数。保证站点镜像能访问输出路径，每条命令使用新的输出目录。下面的命令可各自运行，`verify` 需要先有一次成功的计算。

标量生成器将并发写入的 `timing` 和 `workers` 日志放在临时目录。建议将 `TMPDIR` 指向节点本地可写空间，确保 Apptainer 允许子目录绑定，临时路径和输出路径均不含逗号和冒号。每批生成结束后，驱动将日志保存在该批次的 `generate.tar.gz`，包括生成器报错时已有的日志。物理输入、矩阵和求解记录仍保存在输出目录。

```bash
site=example
common=(--site "$site" --program "$solver" --sha256 "$digest" --threads 16)
card=examples/ising/navigate.toml
bin/bootlab navigate point "$card" "${common[@]}" --output point
bin/bootlab navigate interior "$card" "${common[@]}" --output inside \
    --start deltaSig=0.519 deltaEps=1.4 theta=0.956
bin/bootlab navigate slice "$card" "${common[@]}" --output ray \
    --direction deltaSig=-1 deltaEps=2 theta=-4 --step 0.1
bin/bootlab navigate extremum "$card" "${common[@]}" --output left --axis deltaSig
bin/bootlab navigate extremum "$card" "${common[@]}" --output support --maximize \
    --direction deltaSig=-1 deltaEps=0.05 theta=-0.012
bin/bootlab navigate trace "$card" "${common[@]}" --output arc \
    --plane deltaSig deltaEps --direction deltaSig=-1 --segments 2 --step 0.08
bin/bootlab navigate verify "$card" "${common[@]}" --source ray --output ray-check
```

| 命令 | 求解目标 |
|---|---|
| `point` | 在给定坐标求 $N$、物理梯度及符号。若首次求解和冷启动复核的符号不一致，或任一次无法判定符号，标记 `unresolved`。 |
| `interior` | 从允许侧或排除侧起步，用带回溯的拟牛顿法（BFGS）找到一个可复核的负值点。 |
| `slice` | 从负值点沿 $p=p_0+t d$，$t>0$ 搜索一次横穿边界的交点，使用括区间和受保护的牛顿步。 |
| `extremum` | 必要时先找内点，再在 $N=0$ 上局部最小化 $a\cdot p$。加 `--maximize` 求最大值。所有自由坐标都参加优化。 |
| `trace` | 从指定平面内的射线交点开始，沿切向预测并沿法向校正。其余坐标在搜索、差分和复核中都固定为初值。 |
| `verify` | 按原任务和候选点重新冷启动求解，检查设置、历史文件摘要和数值条件。无需重走优化路径。 |

`--start` 可覆盖部分初值。`--axis x` 相当于 `--direction x=1`。在射线和追踪中，方向表示物理位移，在极值中表示线性目标的系数。缺省分量为零。因此 `extremum --axis deltaSig` 允许 `deltaEps` 和 `theta` 一同变化，`slice --axis deltaSig` 将它们固定。搜索器内部用 $u_i=(p_i-p_{0i})/s_i$ 缩放，射线分量是 $d_i/s_i$，线性目标系数是 $a_i s_i$。`--step` 控制缩放空间的初始射线步长和追踪的最大预测步长。

`--plane X Y` 指定有向平面，`--reverse` 反转追踪方向。`--segments n` 默认得到起始点和后续 n 个点。加 `--close` 时，n 是上限，需要沿原方向回到起始截面并校正至同一根，否则失败。多分支曲面可能有多个射线交点和局部极值。小段追踪只说明所检查的弧段，不能推出全岛闭合、首个交点或全局最值。

## 配置其他模型

1. 在 `[inputs]` 指向原有模型、谱和目标。沿用 BootLab 的精确表达式和归一化规则。`[numerics]` 给出截断、共形块预设、可选显式自旋列表和两种精度。`[coords].names` 按模型顺序列出自由坐标，再列谱中新增参数。可在 `[coords.fixed]` 固定部分模型坐标。
2. 给每个自由坐标设置 `[navigator.axes]` 的 `start`、开区间 `lower` 和 `upper`、典型变化尺度 `scale` 及物理差分步长 `step`。小数均写成带引号的字符串。留出双侧差分和探针空间。生成器表达式的额外物理限制应体现在定义域内。
3. 在 `[navigator.sdpx]` 中选择 `gradient = "envelope"` 或 `"difference"`。前者在中心解 $(x,z)$ 固定时，对 $c_0+q^T x+z^T(Ax-b)$ 作双侧差分。$c_0$ 是归一化消元后的常数项，$q,A,b$ 来自各扰动点重新采样的 SDP。归一化主元、锥布局及约束顺序须稳定。后者在每个扰动点重新求解，适合无法保证布局稳定时使用。
4. 指定 `gap`、`feasibility` 和 `max_iter`。检查原始尺度的原始与对偶目标差、互补性、两侧相对和绝对残差。SDPX 内部绝对目标差默认用 `gap`，可显式设置更严的 `inner_gap`。相对目标差阈值为零，内部可行性阈值按数据尺度收紧。若已返回 `Solved` 但原方程复核未通过，只允许以更严阈值从头再解一次，记录两次尝试。
5. 先用 `point` 在已知点核对符号、归一化、差分和独立求解器的结果。改变截断、谱或归一化后重新验证。`[navigator.tolerances]` 控制搜索与复核，不能代替求解精度。

[四坐标版本](../../examples/ising-gap/navigate.toml)把[谱文件](../../examples/ising-gap/spectrum.toml)中的偶标量谱隙改为变量 `gapEven`。用这张卡运行 `point`，可以在相同的 `gapEven=3` 中心求第四个方向的偏导数。改变谱隙时，用它生成的 Σ 采样点也会改变。对此卡做极值搜索会放开这个谱隙，固定谱隙的界请用原卡计算。

[三维 Ising 示例](../../examples/ising/navigate.toml)使用原有的两个标量 gap 3 和 Σ 归一化，$\Lambda=11$。`theta` 为弧度，$(\lambda_{\sigma\sigma\epsilon},\lambda_{\epsilon\epsilon\epsilon})$ 的方向是 $(\cos\theta,\sin\theta)$。另一个[固定角度示例](../../examples/ising-gff/navigate.toml)用 GFF 归一化、$\Lambda=5$ 和完整求解差分，两者的函数值不能直接比较。

```bash
bin/bootlab navigate point examples/ising-gff/navigate.toml "${common[@]}" --output gff
```

编译型 [O(2) 示例](../../examples/o2-sdpx/navigate.toml)沿用[旧版构建](../../tools/sdpx_navigator/README.zh-CN.md)的 `sdpx-o2`。将 `nav` 和 `o2_digest` 设为该程序的绝对路径和可信摘要。它有自己的模型校验、固定精度与相对残差要求，搜索时复用状态，复核时逐点启新进程并沿用原有符号见证。

```bash
bin/bootlab navigate extremum examples/o2-sdpx/navigate.toml \
    --program "$nav" --sha256 "$o2_digest" --threads 16 --axis Delta_phi --output o2-left
```

## 用 Python 接入其他模型

实现 [`bootlab.navigator.Model`](../../src/bootlab/navigator.py)，调用 `run(model, Task(...), Tolerances(...))`。接口只依赖标准库。模型负责方程、归一化、可行域、求解精度和验收。

- `axes` 是有序的 `dict[str, Axis]`，`contains(point)` 给出开区间以外还要满足的条件。用十进制字符串、整数或 `Decimal` 输入。
- `evaluate(points, *, gradient, cold, witness)` 按顺序给每个点返回一个 `Sample`，含原坐标、十进制值、非负误差估计、`"Solved"`、非空复核记录及可选梯度。模型必须检查自身约束、残差和求解终态。异常应抛出，禁止用大正数代替失败。
- `has_gradient=True` 时按 `gradient` 中的名称返回物理偏导数，空元组只请求函数值。设为 `False` 即由搜索器做中心差分。`cold=True` 要求各点从头求解，`witness=True` 还需执行该模型的符号检查。通过 `record=` 可保存逐次证据。把 `result["candidates"]` 传给新调用的 `candidates=` 可单独复核。

## 验收和记录

首次复核和 `verify` 都从保存的物理坐标构造差分点与探针。每个候选点都重新求中心值和 $h_i,h_i/2$ 两套双侧差分。对 d 个活动坐标，仅此项就要 $1+4d$ 次独立求解。中心值偏差须在 `repeat` 内。两级差分与搜索梯度在缩放坐标上按 `gradient_abs + gradient_rel * abs(g_fine)` 检查，同时检查求解误差传播。边界要求 $|N|+\mathrm{noise}$ 同时小于等于 `value` 和 `position` 乘以缩放梯度范数，并用 `probe` 距离核对两侧符号。射线的交点还要检查沿射线的位置误差，其中计入候选点偏离射线的影响。

极值另查目标方向和相对切向梯度 `angle`。在 `probe` 和一半距离上分别求切平面曲率，包含混合方向。计入求解误差传播后，两套曲率矩阵及其 Richardson 外推都须正定。切向检查额外需要 $2d(d-1)$ 次求解。$d>1$ 时结果保存探测值和三组分解主元。

追踪时用每段两端的切向量估计弧中点，再冷启动求解两次，检查该处法向两侧是否异号。如果失败，减小 `--step` 后复算这段弧。该检查有助于发现相邻边界之间的误跳，有限采样不能证明整段连通。

外层十进制有效位数 `digits` 默认 80。搜索评价上限 `max_evaluations` 默认 120，长弧须按需要提高。复核额外计数。

`request.json` 记录卡片和程序摘要、归一化、精度、坐标及任务。`history.jsonl` 按批记录求解证据和累计耗时。标量模型卡中的常量记录在 `request.model.fixed`，`frozen` 列出追踪时临时固定的自由坐标。编号目录保存实际输入、生成器和求解器日志，请预留磁盘空间。成功时 `result.json` 包含 `candidates`、`verified`、固定坐标、是否闭合及总时间。失败时查看 `failure.json` 和最后一个编号目录。`numerically_verified` 表示通过了该有限问题的数值检查。误差估计、有限差分曲率和抽样符号均有适用范围，不能作为严格数学证明。

特别感谢 **Yongjun Xu** 的[论文](https://arxiv.org/pdf/2612.33256)和开源 [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563)。Navigator 及边界极值的局部二次模型参考 [Reehorst 等人](https://arxiv.org/abs/2104.09518)。参见 [BibTeX](../../tools/sdpx_navigator/references.bib)、[许可证与归属说明](../../tools/sdpx_navigator/README.md)。
