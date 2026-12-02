#!/usr/bin/env bash
# Run Soft on KITTI 00-10 in parallel (nice 15, 4 threads each) and print the eval table.
# Usage: [ENV=...] scripts/eval_parity.sh <out_dir> [seqs...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${SOFT_BIN:-$ROOT/build-parity/apps/soft_kitti}"
DATA="${KITTI_ROOT:-/data/kitti/odometry}"
OUT="$1"; shift
SEQS=("$@"); [[ ${#SEQS[@]} -eq 0 ]] && SEQS=(00 01 02 03 04 05 06 07 08 09 10)
mkdir -p "$OUT"
export OMP_NUM_THREADS=4 OPENCV_NUM_THREADS=4 SOFT_QUIET=1
for s in "${SEQS[@]}"; do
  nice -n 15 "$BIN" "$DATA/sequences/$s" "$OUT/$s.txt" --motion soft > "$OUT/$s.log" 2>&1 &
done
wait
python3 "$ROOT/python/eval_kitti_relative.py" --gt "$DATA/poses" --est "$OUT" --seqs "$(IFS=,; echo "${SEQS[*]}")"
