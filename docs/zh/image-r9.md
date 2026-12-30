# BootLab 执行镜像 r9

[English](../en/image-r9.md) · [安装和配置站点](../../README.zh-CN.md#快速开始) · [通用 Navigator](navigator.md) · [O(2) 专用入口](../../tools/sdpx_navigator/README.zh-CN.md)

请配套使用 [2026.12-r9 发布页](https://github.com/dantengs/bootlab/releases/tag/2026.12-r9)的驱动源码和 SIF 镜像。Linux x86-64 主机需要 Bash、标准 Linux 工具和 Apptainer。镜像自带 Python、编译好的 SDPX 程序和运行库，下面的示例无需安装 Rust 或编译依赖。

## 在新目录安装

```bash
git clone --branch 2026.12-r9 --depth 1 https://github.com/dantengs/bootlab.git bootlab-r9
cd bootlab-r9
img=bootlab-exec-2026.12-r9.sif
base=https://github.com/dantengs/bootlab/releases/download/2026.12-r9
curl -fL --retry 4 --limit-rate 1M -C - -o "$img" "$base/$img"
./install.sh --image "$PWD/$img" --sha256 377364e214eb865d0f1ba69adbae8e967c73a00eaf29205982b94710e3b483b1
(cd sdpx && sha256sum --strict --quiet -c MANIFEST)
```

安装脚本先核对镜像 SHA-256，再把 Python 和 SDPX 运行环境分别复制到 `python/` 和 `sdpx/`。已有配置会保留。复用站点时，先检查站点配置的 `sif`，它优先于安装时选定的镜像。运行 `apptainer exec "$img" cat /opt/bootlab/MANIFEST-r9` 可查看版本和文件摘要。

## 在一个计算节点上运行

在安装目录用 Bash 运行。每条命令由一个驱动进程启动，`threads` 不得超过已分配的物理核数，每次选择新的输出目录。下列命令读取的是启动脚本的校验值。脚本每次还会核对实际程序和运行库，所以移动时要保留整个目录结构并更新绝对路径。

镜像自带的 SDPX 启动脚本仅用于单进程多线程。在批处理脚本中直接调用即可。已启动多个进程的 MPI 环境会被拒绝。原版 Skydive 与优化版 Skydive 仍由驱动管理 MPI。

```bash
threads=16
nav="$PWD/sdpx/bin/sdpx-o2"
o2_digest=$(awk '$2=="bin/sdpx-o2" {print $1}' sdpx/MANIFEST)
solver="$PWD/sdpx/bin/bootlab-model"
digest=$(awk '$2=="bin/bootlab-model" {print $1}' sdpx/MANIFEST)
bin/bootlab navigator point --program "$nav" --sha256 "$o2_digest" \
    --threads "$threads" --output o2-point
bin/bootlab navigate point examples/o2-sdpx/navigate.toml \
    --program "$nav" --sha256 "$o2_digest" --threads "$threads" --output o2-general
```

Ising 需要先[配置站点](../../sites/README.md)，将 `mysite` 换成实际站点名。输出目录应能在容器内通过同一绝对路径访问。混合 Ising 示例的三个坐标依次是 Δσ、Δε 和以弧度计的 θ。共形块计算采用 1024 位精度，SDPX 求解采用 512 位精度。

```bash
bin/bootlab navigate point examples/ising/navigate.toml --site mysite \
    --program "$solver" --sha256 "$digest" --threads "$threads" --output ising-point
bin/bootlab navigate point examples/ising-gff/navigate.toml --site mysite \
    --program "$solver" --sha256 "$digest" --threads "$threads" --output ising-gff
```

如需 832 位求解器，下例保持广义自由场（GFF）算例的物理坐标和容差不变。卡片与程序的精度必须一致。把新卡片放在原卡旁边，保留相对路径。

```bash
card=examples/ising-gff/navigate-832.toml
sed 's/^solver_precision = 512$/solver_precision = 832/' examples/ising-gff/navigate.toml > "$card"
hash832=$(awk '$2=="bin/bootlab-model-832" {print $1}' sdpx/MANIFEST)
bin/bootlab navigate point "$card" --site mysite --program "$PWD/sdpx/bin/bootlab-model-832" \
    --sha256 "$hash832" --threads "$threads" --output ising-gff-832
```

专用 O(2) 命令的核验结果在 `run.json` 中，通用 `navigate` 的结果在 `result.json` 中。通过数值复核的负值支持该点位于当前截断下的允许侧。单点结果不能确定全局边界或最优性。固定角度的第二个 Ising 示例采用不同的归一化。见[搜索与复核命令](navigator.md)。

## 程序和适用范围

| 入口 | 功能 |
|---|---|
| `sdpx/bin/` 下的 `sdpx`、`sdpx-pmp2sdp`、`sdpx-bootstrap` | SDPX.rs 命令行求解、多项式矩阵规划转换和后处理 |
| `sdpx/bin/sdpx-o2` | O(2) 混合关联函数、纯矢量测试和采样数据导出 |
| `sdpx/bin/bootlab-model`, `sdpx/bin/bootlab-model-832` | 512 位和 832 位的 BootLab 标量多项式模型适配器 |
| `sdpx/sky/sdpx_3.0sky` | 由驱动在镜像内启动的可选单 μ Skydive 优化程序，需要支持 x86-64-v2 的 CPU |
| r8 原有程序 | SDPB 3.0sky 和 3.1.0、原 Skydive、spectrum、标量和 current 生成器以及 Python 3.12.15 |

已配置的 Slurm 站点用 `bin/bootlab regress` 做原版 Skydive 回归，本机站点用 `bin/bootlab regress --wait`。常规单 μ 计算用[显式指定单 μ 的卡](../../examples/ising/run-single-mu.toml)。自适应双 μ、β 扫描和稀疏求解器仍需单独安装登记。

可选优化程序的安装目录要位于站点共享挂载路径下。对采样 O(2)，先在独立的基础站点中填写[生成器配置](../../tools/sdpx_navigator/README.zh-CN.md)，用 `$nav` 的绝对路径作为 `program`，用 `$o2_digest` 作为 `sha256`，设置 `transport = "files"`。以下命令用新目录登记优化程序。

```bash
sky="$PWD/sdpx/sky/sdpx_3.0sky"
sky_digest=$(awk '$2=="sky/sdpx_3.0sky" {print $1}' sdpx/MANIFEST)
python/bin/python3 tools/sdpx_skydive/register.py create sites/mysite sites/accelerated \
    --mode next --binary "$sky" --sha256 "$sky_digest"
```

在运行卡的 `[exec]` 表里指定 `site = "accelerated"`。参见[优化选项与限制](../../tools/sdpx_skydive/README.zh-CN.md)。历史作业续算请保留原求解器、镜像和配置。

## 版本与致谢

感谢 Yongjun Xu 发布 [SDPX.rs](https://github.com/yongjunx23-del/SDPX.rs/tree/7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563) 和[论文](https://arxiv.org/abs/2612.33256)。使用 Rust 1.94.0、动态链接的 GMP 6.3.0、MPFR 4.2.1 和 OpenBLAS 0.3.29。可选 Skydive 程序使用 [SDPB cb3fa24](https://github.com/davidsd/sdpb/tree/cb3fa24a31987954c18109f755c3259eded296af) 与 [BootLab 公开补丁](../../tools/sdpx_skydive/)。参见[引用信息](../../tools/sdpx_navigator/references.bib)、[SDPX 署名](../../tools/sdpx_navigator/NOTICE-SDPX)和镜像内的 `/opt/bootlab/licenses/sdpx/`，其中附有依赖许可、源码出处、Rust 源码材料和重新链接说明。r8 的许可文件保留在 `/opt/bootlab/licenses/`。
