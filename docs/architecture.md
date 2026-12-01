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
