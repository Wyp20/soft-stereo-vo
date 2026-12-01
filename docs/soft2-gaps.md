# Soft2 gaps vs TRO 2022

Canonical checklist: Project store `docs/soft2-gaps.md`.

**Landed (approx):** epipolar LM on E inliers; joint (s, R_right); short-window temporal epipolar BA (`SOFT2_BA_WINDOW`); lite ground MHPC filter (`SOFT2_MHPC=1`).

**Still open:** full paper BA/MHPC, 3D-free scale seed, kittical (raw re-rectify).

**Soft motion note:** default `SOFT_MOTION=soft` keeps Essential R and uses stereo PnP for translation only (ECMR-style; no PnP R overwrite). Accepted Soft 00–10 ≈ **7.89% / 0.026** vs Soft prior ≈65.86%.
