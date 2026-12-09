# soft-stereo-vo

模块化立体视觉里程计，目标对齐 SOFT → Soft2 论文路线（Cvišić et al.），在 [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) 上评测。

> **不是**作者官方代码，**不宣称** KITTI 榜单精度。  
> 本机修补后的社区 [SOFT-VO](https://github.com/jingyushi/SOFT-VO) 基线约 **78% / 0.56 deg/m**（00–10）。详见 [`docs/baseline-pointer.md`](docs/baseline-pointer.md)。

## 目标

1. 可复用的 C++ **SOFT** 模块（特征、环形匹配、R/t 解耦）。
2. 向 **Soft2** 推进（点到极线度量、在线外参、MHPC、极线 BA），并用缺口文档对照 TRO 论文。
3. KITTI 灰度双目 **00–10**，先默认标定；可选 [kittical](https://bitbucket.org/unizg-fer-lamor/kittical)。

第三方实验放在本机 `/home/wyp/soft-kitti/`。**本仓库是产品**——可借鉴思路，不 vendor 未完成的 SOFT-VO。

## 流水线 vs 论文（SOFT ECMR / Soft2 TRO）

对照 Project 缺口清单 [`docs/soft2-gaps.md`](docs/soft2-gaps.md)（完整表在 Project store）。下表标明当前实现是 **论文对齐**、**近似**，还是 **桩/未做**。

| 阶段 | 论文出处 | 本仓库状态 | 说明 |
| --- | --- | --- | --- |
| Blob/角点检测 + 固定描述子 | SOFT (ECMR) | **近似** | `soft::features::Detect` + Soft 路径 `PropagateFixedDescriptorTracks`（左目固定初值描述子，限外观漂移；`SOFT_FIXED_DESC=0` 可关） |
| 环形立体+时序匹配 + NCC | SOFT | **近似** | `CircularMatch`；分桶搜索 + NCC |
| Essential R + 立体尺度 / PnP t | SOFT | **对齐（近似实现）** | 默认 `--motion soft`：Essential R + t-2/t-3 Slerp（`SOFT_PAR_SKIP3`）+ GN t-only；`SOFT_PAR_BL_PCT=99` 压尺度偏差；`SOFT_ECMR_PARITY=0` 恢复旧路径 |
| 点到极线对称度量 + 全内点迭代 E | Soft2 (TRO) | **近似** | `RefineEssentialEpipolarLM` |
| 纯 2D–2D R + t 方向 | Soft2 | **对齐** | Soft2 路径保留 essential R |
| 联合尺度 + 在线右目外参 | Soft2 | **部分** | `RefineScaleAndRightExtrinsic`；尺度仍用 3D 种子 |
| 极线时序 BA | Soft2 | **部分 / stub-ish** | `RefineEpipolarTemporalBA`：默认 3 位姿 / 2 边窗，非全文 N 帧 BA |
| MHPC 地面匹配 | Soft2 | **部分 (lite)** | `FilterGroundMatchesMhpc`（下半图 warped NCC）；非论文多假设平面 |
| 无 3D 种子的度量尺度 | Soft2 | **未做** | — |
| 完整多帧 BA（N>3，全 skip 边） | Soft2 | **未做** | — |
| 论文 MHPC + 地面平面估计 | Soft2 | **未做** | — |
| kittical 标定 | Soft2 榜单配套 | **部分** | Soft Soft：`SOFT_PAR_BL_PCT=99`（默认）压尺度偏差；`SOFT_KITTICAL=1` 为 odometry 灰图 drop-in（无 raw 重整流，默认关，会回退） |

**结论：** Soft 路径 ≈ 可跑的 ECMR 风格模块；Soft2 路径是 **Soft2-ish**（关键几何已接上），**远未到** TRO 榜单实现。勿把本仓结果写成 board Soft2。

## KITTI 评测结果（00–10）

脚本：`python/eval_kitti_relative.py`（100–800 m）。默认 KITTI 标定，无 kittical。机器：`nice -n 15`，`OMP_NUM_THREADS=4`。

| 来源 | t_err % | R_err deg/m | 备注 |
| --- | ---: | ---: | --- |
| **Soft ECMR 组合 parity**（半径200 / NCC≈25×25 / 分桶+age / 两遍 / subpixel / GN t-only + 回退与门限 + t-2/t-3 Slerp + NMS 8 + BL_PCT 99；`SOFT_ECMR_PARITY=1`，Soft 默认） | **1.36** | **0.0053** | Round 4；姿态：`runs/r4_bl99/{00..10}.txt`（Round 3 为 1.47 / 0.0055） |
| Soft ECMR Essential-R + fixed left descriptor（`SOFT_ECMR_PARITY=0`，原 main） | 7.45 | 0.025 | 姿态：`runs/soft_fdesc_batch/{00..10}/poses.txt`（相对 Essential-R-only **7.89 / 0.026**） |
| Soft ECMR Essential-R（无固定描述子跟踪） | 7.89 | 0.026 | 姿态：`runs/soft_rt/{00..10}/poses.txt` |
| Soft2-ish modular（`--motion soft2`，BA=3，MHPC=1） | 10.73 | 0.035 | 姿态：`runs/soft2/{00..10}/poses.txt` |
| Soft modular prior（PnP 覆盖 R） | 65.86 | 0.295 | 姿态：`runs/soft/{00..10}/poses.txt` |
| 社区 SOFT-VO（修补） | 78.46 | 0.557 | 流水线基线 |
| 榜单 Soft2（TRO + kittical） | ≈0.53 | ≈0.0009 | 作者流水线 |
| 榜单 SOFT（ECMR 线） | ≈0.88 | ≈0.0022 | 作者流水线 |

**Soft 默认路径（Round 4）：00–10 AVG 1.36% / 0.0053 deg/m**（Round 3 为 1.47% / 0.0055；main 曾为 7.45% / 0.025；榜单 SOFT ≈0.88% / 0.0022）。逐序列 t%：00 1.25，01 3.45，02 1.37，03 0.73，04 0.98，05 0.71，06 0.93，07 1.34，08 1.49，09 1.47，10 1.20。Round 4 增量：t-3 旋转 hint（`SOFT_PAR_SKIP3`）、Soft Soft 基线尺度 99%（`SOFT_PAR_BL_PCT`，压 03/04/05/06/09 的 +0.5–1.7% 尺度偏差）。作者 kittical drop-in（`SOFT_KITTICAL=1`）在 odometry 灰图上回退到 3.21%，默认关。Soft2 路径未改动（位姿逐字节一致）。复现：`scripts/eval_parity.sh runs/<out>`。

Soft Essential-R 相对 prior Soft：AVG **65.86% → 7.89%**（seq04 **4.03% → 2.34%**）。完整表见 Project store `soft-essential-r-results.md`。

## 轨迹图（估计 vs GT）

**Soft Soft Round 4（默认）** 代表序列 **00 / 01 / 04 / 07**（红线估计，黑线 GT）。Soft2-ish / Soft modular 对照仍用 **00 / 04 / 05 / 07**。

### Soft Soft Round 4（默认，1.36% AVG）

![Soft Soft Round 4 grid](docs/figures/soft_soft_r4_traj_grid_00_01_04_07.png)

| seq 00 | seq 01 |
| --- | --- |
| ![soft soft r4 00](docs/figures/soft_soft_r4_traj_00.png) | ![soft soft r4 01](docs/figures/soft_soft_r4_traj_01.png) |
| **seq 04** | **seq 07** |
| ![soft soft r4 04](docs/figures/soft_soft_r4_traj_04.png) | ![soft soft r4 07](docs/figures/soft_soft_r4_traj_07.png) |

### Soft2-ish

![Soft2 grid](docs/figures/soft2_traj_grid_00_04_05_07.png)

| seq 00 | seq 04 |
| --- | --- |
| ![soft2 00](docs/figures/soft2_traj_00.png) | ![soft2 04](docs/figures/soft2_traj_04.png) |
| **seq 05** | **seq 07** |
| ![soft2 05](docs/figures/soft2_traj_05.png) | ![soft2 07](docs/figures/soft2_traj_07.png) |

### Soft modular（对照）

| seq 00 | seq 04 |
| --- | --- |
| ![soft 00](docs/figures/soft_traj_00.png) | ![soft 04](docs/figures/soft_traj_04.png) |
| **seq 05** | **seq 07** |
| ![soft 05](docs/figures/soft_traj_05.png) | ![soft 07](docs/figures/soft_traj_07.png) |

## Layout

```text
include/soft/   public headers (common, features, matching, motion, calib, io)
src/            module implementations
apps/           soft_kitti driver (SOFT / Soft2-ish VO loop)
python/         KITTI-style relative eval
configs/        runtime YAML
docs/           architecture, gaps pointer, figures/
```

## Data (this machine)

```text
/data/kitti/odometry/
  sequences/00..10/{image_0,image_1,calib.txt,times.txt}
  poses/00.txt .. 10.txt
```

Do not duplicate the full gray pack under the repo.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
OMP_NUM_THREADS=4 nice -n 15 ./build/apps/soft_kitti \
  /data/kitti/odometry/sequences/04 runs/soft/04/poses.txt
# Soft2-ish (epipolar LM + joint extrinsics + optional BA/MHPC):
SOFT_MOTION=soft2 SOFT2_BA_WINDOW=3 SOFT2_MHPC=1 OMP_NUM_THREADS=4 nice -n 15 \
  ./build/apps/soft_kitti /data/kitti/odometry/sequences/04 runs/soft2/04/poses.txt --motion soft2
# Batch 00–10 (Soft path):
OMP_NUM_THREADS=4 nice -n 15 ./scripts/run_soft_sequences.sh
python3 python/eval_kitti_relative.py --gt /data/kitti/odometry/poses --est runs/soft
# Env: SOFT_MAX_FRAMES, SOFT_QUIET, SOFT_MOTION, SOFT_PAR_SKIP3, SOFT_PAR_BL_PCT, SOFT_KITTICAL,
#      SOFT2_BA_WINDOW, SOFT2_MHPC, FORCE=1
```

Dependencies: CMake ≥ 3.16, C++17, OpenCV 4, Eigen 3.

## Resource caps

Low priority on shared machines: `nice -n 15`, `OMP_NUM_THREADS=4`, OpenCV threads ≤ 4.

## License

MIT (see `LICENSE`). Paper algorithms remain the respective authors’ IP; this is an independent reimplementation scaffold.
