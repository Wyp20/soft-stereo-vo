# Soft2 gaps vs TRO 2022

Canonical checklist: Project store `docs/soft2-gaps.md`.

**Landed (approx):** epipolar LM on E inliers; joint (s, R_right); multi-frame temporal epipolar BA (`SOFT2_BA_WINDOW`, N≥3; default 3 uses proven 2-edge LM; N>3 uses `RefineEpipolarTemporalBAWindow` with adjacent + full-window skips); lite ground MHPC filter (`SOFT2_MHPC=1`).

**Still open:** paper-faithful BA tracks / MHPC + plane, 3D-free scale seed, kittical. Soft PnP path remains default (`SOFT_MOTION=soft`).
