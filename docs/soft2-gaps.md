# Soft2 gaps vs TRO 2022

Canonical checklist: Project store `docs/soft2-gaps.md`.

**Landed (approx):** epipolar LM on E inliers; joint (s, R_right); short-window temporal epipolar BA (`SOFT2_BA_WINDOW`); lite ground MHPC filter (`SOFT2_MHPC=1`).

**Still open:** full paper BA/MHPC, 3D-free scale seed, kittical (raw re-rectify).

**Soft ECMR parity (default for `--motion soft`, `SOFT_ECMR_PARITY=0` to disable):** radius 200 + NCC half-window 12; 50×50 class-interleaved buckets with age preference; two-pass (1/bucket → Essential R + t → `CircularMatchConstrained` around the prediction → 2/bucket → re-estimate); subpixel refine of tracked points against the fixed descriptor; t-only Gauss–Newton on left+right reprojection with Essential R frozen (iterative PnP is the fallback when too few features). KITTI 00–10: **1.3145% / 0.0053** (Round 7: Soft Soft speed-aware FEW rematch; Round 5 was 1.32% / 0.0053). Sub-knobs: `SOFT_PAR_{BUCKET,TWOPASS,SUBPIX,SUBPIX_R,GN,SKIP3,BL_PCT,T3,TWEIGHT,FEW}`, `SOFT_PAR_{RADIUS,NCC,CRADIUS,B2,FEW_SPEED_CM}`; `SOFT_KITTICAL=1` opt-in (regresses without raw re-rectify). Soft2 path unchanged (bit-identical poses).

**Soft motion note (legacy, `SOFT_ECMR_PARITY=0`):** default `SOFT_MOTION=soft` keeps Essential R and uses stereo PnP for translation only (ECMR-style; no PnP R overwrite). Soft also propagates **fixed left initial descriptors** after circular match (`SOFT_FIXED_DESC`, default on for Soft; Soft2 path untouched). Soft 00–10 with fixed-desc ≈ **7.45% / 0.025** (accepted / main) vs Essential-R-only ≈ **7.89% / 0.026** vs Soft prior ≈65.86%.
