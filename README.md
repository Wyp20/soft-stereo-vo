# soft-stereo-vo

Modular stereo visual odometry aimed at the SOFT → Soft2 line (Cvišić et al.), evaluated on [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) sequences **00–10**.

> **Not** the authors’ official code and **not** a KITTI leaderboard claim.  
> Independent C++ reimplementation scaffold (MIT).

## Goals

1. Reusable C++ **SOFT** modules (features, circular matching, R/t decoupling).
2. Progress toward **Soft2** (epipolar metric, online extrinsics, MHPC, epipolar BA), tracked in [`docs/soft2-gaps.md`](docs/soft2-gaps.md).
3. KITTI grayscale stereo **00–10** with sequence `calib.txt` by default; optional [kittical](https://bitbucket.org/unizg-fer-lamor/kittical) via `SOFT_KITTICAL=1` (odometry-gray drop-in; raw re-rectify still open).

## Pipeline vs papers (summary)

| Stage | Paper | Status here |
| --- | --- | --- |
| Blob/corner + ENMS-style NMS + fixed left descriptor | Soft ECMR | Soft Soft aligned (5×5 Soft kernels + Neubeck-style NMS; fixed left desc) |
| Circular match + NCC + bucket/age + two-pass | Soft ECMR | Soft Soft aligned (parity stack default on) |
| Essential R (5-pt RANSAC, no all-inlier refine) + 3-pt t GN | Soft ECMR | Soft Soft aligned (`SOFT_PAR_T3`/`TWEIGHT`; + Slerp + BL_PCT) |
| Epipolar LM, joint scale/right extrinsics, short BA, lite MHPC | Soft2 TRO | Soft2-ish (`--motion soft2`); not full TRO |

**Soft Soft** is a runnable ECMR-style stack. **Soft2** remains Soft2-ish — core geometry is wired; it is far from the board Soft2 pipeline. Do not quote this repo as leaderboard Soft2.

## KITTI results (00–10)

Relative eval: `python/eval_kitti_relative.py` (100–800 m). Default KITTI calib. Suggested load: `nice -n 15`, `OMP_NUM_THREADS=4`.

| Source | t_err % | R_err deg/m | Notes |
| --- | ---: | ---: | --- |
| **Soft Soft (this PR / Round 7)** | **1.31** | **0.0053** | speed-aware FEW rematch; Round 5 was 1.32% |
| Soft2-ish (`--motion soft2`, BA=3, MHPC=1) | 10.73 | 0.035 | Not board Soft2 |
| Board SOFT (ECMR) | ≈0.88 | ≈0.0022 | Authors’ pipeline |
| Board Soft2 (TRO + kittical) | ≈0.53 | ≈0.0009 | Authors’ pipeline |

**Soft Soft default (Round 7):** AVG **1.3145% / 0.0053** (Round 5 **1.3215% / 0.0053**). Per-seq t%: 00 1.26, 01 **3.31**, 02 1.49, 03 0.74, 04 0.87, 05 0.65, 06 0.86, 07 1.23, 08 1.47, 09 1.40, 10 1.18. Round 7: Soft Soft **speed-aware few-feature rematch** (`SOFT_PAR_FEW=1`, arm when sparse + Soft Soft step ≥1.6 m; sticky for later slow sparse — helps highway seq01 without touching urban seqs). Soft2 path unchanged (bit-identical). Reproduce: `scripts/eval_parity.sh runs/<out>`.

## Trajectories (Soft Soft Round 4 poses vs GT)

Sequences **00 / 01 / 04 / 07** (estimate vs KITTI GT).

![Soft Soft Round 4 grid](docs/figures/soft_soft_r4_traj_grid_00_01_04_07.png)

| seq 00 | seq 01 |
| --- | --- |
| ![soft soft r4 00](docs/figures/soft_soft_r4_traj_00.png) | ![soft soft r4 01](docs/figures/soft_soft_r4_traj_01.png) |
| **seq 04** | **seq 07** |
| ![soft soft r4 04](docs/figures/soft_soft_r4_traj_04.png) | ![soft soft r4 07](docs/figures/soft_soft_r4_traj_07.png) |

Soft2-ish examples (separate stack): [`docs/figures/soft2_traj_grid_00_04_05_07.png`](docs/figures/soft2_traj_grid_00_04_05_07.png).

## Layout

```text
include/soft/   public headers (common, features, matching, motion, calib, io)
src/            module implementations
apps/           soft_kitti driver (Soft Soft / Soft2-ish)
python/         KITTI-style relative eval
docs/           architecture, gaps, figures/
third_party/kittical/   optional author calib YAML (SOFT_KITTICAL=1)
```

## Data

Expect KITTI odometry grayscale under a local root (example layout):

```text
$KITTI_ROOT/sequences/00..10/{image_0,image_1,calib.txt,times.txt}
$KITTI_ROOT/poses/00.txt .. 10.txt
```

Default in scripts: `KITTI_ROOT=/data/kitti/odometry`. Override with env as needed. Do not vendor the full dataset in the repo.

## Build & run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4

# Soft Soft (default)
OMP_NUM_THREADS=4 nice -n 15 ./build/apps/soft_kitti \
  "$KITTI_ROOT/sequences/04" runs/soft/04.txt

# Soft2-ish
SOFT_MOTION=soft2 SOFT2_BA_WINDOW=3 SOFT2_MHPC=1 OMP_NUM_THREADS=4 nice -n 15 \
  ./build/apps/soft_kitti "$KITTI_ROOT/sequences/04" runs/soft2/04.txt --motion soft2

# Soft Soft batch 00–10 + eval
OMP_NUM_THREADS=4 nice -n 15 ./scripts/eval_parity.sh runs/soft_parity
```

Useful env: `SOFT_MAX_FRAMES`, `SOFT_QUIET`, `SOFT_MOTION`, `SOFT_PAR_SKIP3`, `SOFT_PAR_BL_PCT`, `SOFT_PAR_T3`, `SOFT_PAR_TWEIGHT`, `SOFT_PAR_FEW`, `SOFT_PAR_FEW_SPEED_CM`, `SOFT_KITTICAL`, `SOFT2_BA_WINDOW`, `SOFT2_MHPC`, `KITTI_ROOT`, `FORCE=1`.

Dependencies: CMake ≥ 3.16, C++17, OpenCV 4, Eigen 3.

## License

MIT (see `LICENSE`). Paper algorithms remain the respective authors’ IP; this is an independent reimplementation scaffold.
