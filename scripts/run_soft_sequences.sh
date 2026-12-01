#!/usr/bin/env bash
# Run modular soft_kitti on KITTI sequences 00–10 (or args), low priority.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${KITTI_ROOT:-/data/kitti/odometry}"
BIN="${ROOT}/build/apps/soft_kitti"
OUT_ROOT="${ROOT}/runs/soft"
if [[ $# -eq 0 ]]; then
  SEQS=(00 01 02 03 04 05 06 07 08 09 10)
else
  SEQS=("$@")
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENCV_NUM_THREADS="${OPENCV_NUM_THREADS:-4}"
export SOFT_QUIET="${SOFT_QUIET:-1}"
# SOFT_MOTION=soft|soft2 (default soft). Optional: MOTION_ARGS=(--motion soft2)
MOTION_ARGS=()
if [[ -n "${SOFT_MOTION:-}" ]]; then
  MOTION_ARGS=(--motion "$SOFT_MOTION")
fi

if [[ ! -x "$BIN" ]]; then
  echo "Build binary first: $BIN" >&2
  exit 1
fi

mkdir -p "$OUT_ROOT"
SUMMARY="$OUT_ROOT/summary.log"
echo "modular soft_kitti start $(date -Is)" | tee -a "$SUMMARY"

for s in "${SEQS[@]}"; do
  SEQ_DIR="$DATA/sequences/$s"
  OUT="$OUT_ROOT/$s"
  mkdir -p "$OUT"
  if [[ ! -d "$SEQ_DIR/image_0" ]]; then
    echo "SKIP $s: no image_0" | tee -a "$SUMMARY"
    continue
  fi
  if [[ -f "$OUT/poses.txt" ]] && [[ "${FORCE:-0}" != "1" ]]; then
    n=$(wc -l < "$OUT/poses.txt")
    echo "SKIP $s: poses.txt exists ($n lines); FORCE=1 to redo" | tee -a "$SUMMARY"
    continue
  fi
  echo "=== seq $s start $(date -Is) ===" | tee -a "$SUMMARY"
  set +e
  nice -n 15 "$BIN" "$SEQ_DIR" "$OUT/poses.txt" "${MOTION_ARGS[@]}" >"$OUT/run.log" 2>&1
  rc=$?
  set -e
  lines=$(wc -l < "$OUT/poses.txt" 2>/dev/null || echo 0)
  echo "seq $s exit=$rc poses_lines=$lines" | tee -a "$SUMMARY"
  if [[ -f "$OUT/poses.txt" ]]; then
    cp "$OUT/poses.txt" "$OUT_ROOT/${s}.txt"
  fi
done

echo "modular soft_kitti end $(date -Is)" | tee -a "$SUMMARY"
