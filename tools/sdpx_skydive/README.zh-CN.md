# 单 μ Skydive 的 SDPX 加速内核

[English](README.md) · [O(2) 基准与验算](VALIDATION.md) · [BootLab](../../README.zh-CN.md)

这里的 μ 是内点法的障碍参数。本目录为单 μ Skydive 单独构建 `dynamical_sdp_RV1B`。
安装 BootLab 时不会编译这个程序，也不会替换标准镜像中的求解器。双 μ 程序使用原有入口。

## 选择模式

- [基准补丁](winning_beta.patch)确保 β 扫描结束时，同时取回获选候选的内部方向、外参位移和导数状态。对照版和加速版都包含这项修正。
  求解器可能在移动外参之前已经达到最优，因此构造时将 `findMinimumQ` 初始化为 false。只在实际移动外参的步上解释这个标志。
- [加速补丁](skydive.patch)把新内核接入 SDPB。[精确点积](exact_dot.hxx)按指数对齐，用整数累加后再舍入。在硬件和数据适合时，[AVX-512 IFMA](ifma_dot.hxx) 用向量整数乘加批量计算点积。
- [步长选择](fast_step.hxx)用双精度估计决定处理顺序。限制步长的特征值由带数值复核的高精度细化或原高精度求谱器给出。其他优化涉及 Schur 补构造与分解、预测和校正方向回代、双线性配对及 X 系统求解。
- 同一可执行文件中，`off` 关闭加速，`next` 使用已测试的组合，含缓存和通信优化。中间各档的开关见 [register.py](register.py) 和 [experiments.py](experiments.py)。

[Schur 矩阵 Q 的构造](schur_q.hxx)将各块合计的行数记为 `k`，列数记为 `n`。
`next` 的打包路径要求 `k ≤ 2040` 且 `n ≤ 256`。在 512 位精度下，`wide` 将上限分别提高至 8192 和 1024。
`window` 进一步使用 MPI 共享内存，每列只求一次归一化倒数。所有进程共同判定工作区容量。
只能放下矩阵时仍逐块求倒数，连矩阵也放不下时回到 SDPB 路径。`wide` 和 `window` 需要显式选择。
建议先用实际问题测量两者的收益。验证范围为单节点。

单节点 Linux 构建还支持 [O(2) 采样输入的内存传输](../sdpx_navigator/TRANSPORT.md)。文件输入默认保持原样。设置 `BOOTLAB_STAGE_TIMING=1` 后，`input_mean_s` 为构建和重置 SDP 的进程平均耗时，`nested_input_mean_s` 为已计入更新的部分，`panels_mean` 为每个进程平均装载次数。

在同一 Run 中可以[复用 MPI 进程和各进程的内点变量](../sdpx_navigator/README.zh-CN.md#让-skydive-在一次-run-内常驻)。仅为采样 O(2) 示例提供这个选项，需显式启用。

## 构建并测试

在 Linux 上使用 LF 换行的源码、Git、Python 3.12 及以上版本、支持 C++17 的 MPI 编译器和
[固定版本的 SDPB](https://github.com/davidsd/sdpb/tree/cb3fa24a31987954c18109f755c3259eded296af) 所需依赖。
构建与运行环境中的 MPI、Elemental、GMP、MPFR、FLINT、BLAS 需兼容。
把 `PREFIX` 导出为依赖安装目录的绝对路径，把 `WORK_PARENT` 设为站点绑定目录下可写、容器内外路径一致的目录。从 BootLab 仓库根目录执行。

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

安装器在临时目录试打补丁，核对 Git 文件摘要后才替换源码。请使用全新的检出目录。
`--check` 只读核对 31 个修改文件和 24 个新增头文件。需要单独的基准程序时，在第二个全新检出目录执行
`install.py --beta-only`，再用 `build.sh` 写入另一个以 `_3.0sky` 结尾的文件。
已有基准补丁的源码可以用 `--beta-applied` 继续安装。`build.sh` 的额外参数会传给 `waf configure`。
运行 MPI 测试前需加载编译器和依赖库，确保已分配足够的计算资源。

IFMA 内核运行时会探测 CPU 能力。全局设置 `-march=x86-64-v4` 仍可能让程序无法在旧 CPU 上运行。
异构集群可使用兼容目标节点的通用编译选项。

## 登记新站点

把 `base_site` 设为已有站点目录，要求顶层配置中有 `dynamical_sdp`、未登记外部程序摘要、没有覆盖这个求解器的生成器，也没有预设 SDPX 开关。
把 `digest` 设为经核对的构建输出 SHA-256。下面的命令创建独立站点，保留原站点。

```bash
site=sites/sdpx-next
python3 "$tool/register.py" create "$base_site" "$site" --binary "$binary" --sha256 "$digest" --mode next
python3 "$tool/register.py" verify "$site" --binary "$binary" --sha256 "$digest" --mode next
```

在工作区 `bootlab.toml` 选择 `site = "sdpx-next"`，运行卡使用
[单 μ 示例](../../examples/ising/run-single-mu.toml)中的 `dual_mu = false`。
启动时在容器内核查程序和开关。续算会同时核对程序摘要与开关摘要，变更任一项都需另开运行目录。
没有 SDPX 开关的普通站点沿用原标记格式。[基准说明](VALIDATION.md)列出了固定点输入、计时口径和独立验算命令。

## 来源与许可

**特别感谢 Yongjun Xu** 撰写论文
[SDPX.rs: A High-Precision Conic Solver in Rust for the Numerical Bootstrap](https://arxiv.org/pdf/2612.33256)
（arXiv:2612.33256）并开源 [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563)。

[精确点积](https://github.com/yongjunx23-del/SDPX.rs/blob/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/crates/arithmetic/src/exactdot.rs)
和[半正定锥步长估计](https://github.com/yongjunx23-del/SDPX.rs/blob/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563/crates/solver/src/solver/cones/psdtrianglecone.rs)
改编自 SDPX.rs 的 `7dc05f9`，面向 Elemental、GMP 和 MPI 用 C++ 实现。相关头文件标明了改编范围。
保留 [Apache-2.0 许可](LICENSE-SDPX)和[上游声明](NOTICE-SDPX)。SDPB 补丁中的上游代码保留
[MIT 许可](LICENSE-SDPB)。BootLab 其余部分见[仓库许可](../../LICENSE)。
