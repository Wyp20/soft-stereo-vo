# Architecture — soft-stereo-vo

## Module map

| Module | Responsibility | Soft2 later |
| --- | --- | --- |
| `soft::features` | Blob/corner detect, fixed descriptors | MHPC warp hooks |
| `soft::matching` | Circular stereo+temporal match, NCC | Multi-hypothesis road match |
| `soft::motion` | SOFT R (2D–2D) + t (stereo scale) | Point-to-epipolar-line, online extrinsics, eBA |
| `soft::calib` | KITTI / kittical loaders | — |
| `soft::io` | Sequence listing, KITTI pose I/O | — |
| `apps/soft_kitti` | Glue driver | Soft2 driver variant |
| `python/eval_*` | Relative t%/R | — |

## Boundaries

- **No** vendoring of unfinished community SOFT-VO trees.
- Soft2 features land behind clear APIs; gaps vs TRO 2022 documented before any “Soft2” claim.
- Data stays outside the repo (`/data/kitti/odometry` on the author workstation).

## Build graph

`soft_kitti` → features, matching, motion, calib, io → OpenCV + Eigen.

## Status (2026-12-01)

SOFT modules implemented and wired in `soft_kitti`:

- `features::Detect` — blob/corner 5×5 filters, NMS, 24-sample Sobel patterns
- `matching::CircularMatch` — bin search L0→R0→R1→L1 + NCC
- `motion::EstimateDeltaSoft` — essential + stereo PnP (default `SOFT_MOTION=soft`)
- `motion::EstimateDeltaSoft` — essential + stereo PnP (`SOFT_MOTION=soft`)
- `motion::EstimateDeltaSoft2` — epipolar LM + joint (s, R_right)
- Driver Soft2 extras: temporal epipolar BA (`SOFT2_BA_WINDOW`), lite MHPC (`SOFT2_MHPC`)

KITTI Soft 00–10 ≈65.9% / 0.295. Soft2-ish 00–10 ≈10.7% / 0.035 (BA+MHPC). Gaps: `docs/soft2-gaps.md`. Figures: `docs/figures/`.
