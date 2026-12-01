# Soft2 gaps vs TRO 2022

Canonical checklist lives in the Project store: `docs/soft2-gaps.md` (SOFT/SOFT2 Project).

**This pass:** Soft2 path runs symmetric **point-to-epipolar LM** on essential inliers (`RefineEssentialEpipolarLM`) and a **joint (s, R_right)** LM (`RefineScaleAndRightExtrinsic`). Soft PnP path unchanged (`SOFT_MOTION=soft`).

Still open: epipolar temporal BA, MHPC, kittical, dropping the triangulation scale seed. Do **not** claim Soft2 board parity.
