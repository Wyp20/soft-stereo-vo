# soft-stereo-vo

Modular **stereo visual odometry** aiming at the SOFT → Soft2 lineage (Cvišić et al.) on [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php).

> **Not** the authors’ official code. **Not** a claim of KITTI leaderboard accuracy.  
> A patched community [SOFT-VO](https://github.com/jingyushi/SOFT-VO) run on this machine scored ~**78% / 0.56 deg/m** on sequences 00–10 — a *pipeline* baseline only. See the Project store doc [`soft-baseline-results.md`](https://github.com/Wyp20/soft-stereo-vo/blob/main/docs/baseline-pointer.md).

## Goals

1. Clean, reusable C++ modules for **SOFT** (features, circular matching, R/t decoupling).
2. Extend toward **Soft2** (point-to-epipolar-line metric, online extrinsics, MHPC, epipolar BA) with an explicit gaps doc vs the TRO paper.
3. KITTI gray stereo **00–10**, default calib first; optional [kittical](https://bitbucket.org/unizg-fer-lamor/kittical) later.

Third-party experiments stay under `/home/wyp/soft-kitti/` on the author machine. **This repo is the product** — ideas may be reused; unfinished SOFT-VO is not vendored here.

## Layout

```text
include/soft/   public headers (common, features, matching, motion, calib, io)
src/            module implementations
apps/           soft_kitti driver (SOFT VO loop)
python/         KITTI-style relative eval
configs/        runtime YAML
docs/           architecture notes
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
# Env: SOFT_MAX_FRAMES, SOFT_QUIET, SOFT_MOTION, SOFT2_BA_WINDOW, SOFT2_MHPC, FORCE=1
```



Dependencies: CMake ≥ 3.16, C++17, OpenCV 4, Eigen 3.

## Resource caps

Low priority on shared machines: `nice -n 15`, `OMP_NUM_THREADS=4`, OpenCV threads ≤ 4.

## License

MIT (see `LICENSE`). Paper algorithms remain the respective authors’ IP; this is an independent reimplementation scaffold.
