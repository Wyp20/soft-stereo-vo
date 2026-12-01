#!/usr/bin/env python3
"""KITTI-odometry-style relative translation/rotation error (100–800 m lengths).

Usage:
  python3 python/eval_kitti_relative.py \\
    --gt /data/kitti/odometry/poses \\
    --est runs/soft \\
    --seqs 00,01,02,03,04,05,06,07,08,09,10

Looks for ``est/<seq>.txt`` or ``est/<seq>/poses.txt``.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800]


def load_poses(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text().strip().splitlines():
        vals = [float(x) for x in line.split()]
        if len(vals) != 12:
            raise ValueError(f"bad pose line in {path}")
        T = np.eye(4)
        T[:3, :] = np.array(vals).reshape(3, 4)
        rows.append(T)
    return np.stack(rows, axis=0)


def distances(poses: np.ndarray) -> np.ndarray:
    d = [0.0]
    for i in range(1, len(poses)):
        dp = poses[i][:3, 3] - poses[i - 1][:3, 3]
        d.append(d[-1] + float(np.linalg.norm(dp)))
    return np.asarray(d)


def rotation_error(pose_error: np.ndarray) -> float:
    d = 0.5 * (pose_error[0, 0] + pose_error[1, 1] + pose_error[2, 2] - 1.0)
    return abs(math.acos(max(min(d, 1.0), -1.0)))


def eval_seq(gt: np.ndarray, est: np.ndarray) -> tuple[float, float, int]:
    n = min(len(gt), len(est))
    gt, est = gt[:n], est[:n]
    dist = distances(gt)
    terr, rerr, count = [], [], 0
    for length in LENGTHS:
        for first in range(n):
            last = first
            while last < n - 1 and dist[last] <= dist[first] + length:
                last += 1
            if last >= n - 1 or dist[last] - dist[first] < 0.9 * length:
                continue
            pose_delta_gt = np.linalg.inv(gt[first]) @ gt[last]
            pose_delta_est = np.linalg.inv(est[first]) @ est[last]
            pose_error = np.linalg.inv(pose_delta_est) @ pose_delta_gt
            terr.append(float(np.linalg.norm(pose_error[:3, 3])) / length)
            rerr.append(rotation_error(pose_error) / length)
            count += 1
    if not terr:
        return float("nan"), float("nan"), 0
    return float(np.mean(terr) * 100.0), float(np.mean(rerr) * 180.0 / math.pi), count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--est", type=Path, required=True)
    ap.add_argument("--seqs", default="00,01,02,03,04,05,06,07,08,09,10")
    args = ap.parse_args()
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    print(f"{'seq':>4}  {'t_err_%':>10}  {'r_err_deg/m':>12}  {'segments':>8}")
    ts, rs, n_ok = [], [], 0
    for s in seqs:
        gt_p = args.gt / f"{s}.txt"
        est_p = args.est / f"{s}.txt"
        if not est_p.exists():
            est_p = args.est / s / "poses.txt"
        if not gt_p.exists() or not est_p.exists():
            print(f"{s:>4}  {'MISSING':>10}")
            continue
        t, r, c = eval_seq(load_poses(gt_p), load_poses(est_p))
        print(f"{s:>4}  {t:10.4f}  {r:12.6f}  {c:8d}")
        if c:
            ts.append(t)
            rs.append(r)
            n_ok += 1
    if n_ok:
        print(f"{'AVG':>4}  {np.mean(ts):10.4f}  {np.mean(rs):12.6f}  {n_ok:8d}")


if __name__ == "__main__":
    main()
