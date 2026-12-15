#!/usr/bin/env bash
# m2d-1.0.0-rc1: one complete offline CPU run from raw inputs into $M2D_SCRATCH.
#   M2D_SCRATCH  scratch root (outside the repository); every intermediate and this run's outputs ($M2D_SCRATCH/out)
#   NPROC        worker processes (default 48)
# Stages and cache keys: pipeline.py / m2d/build.py.  An intermediate whose stamp does not match the current code,
# configuration, raw inputs and upstream outputs is refused and rebuilt; a clean run starts from an empty directory.
set -euo pipefail
cd "$(dirname "$0")"
: "${M2D_SCRATCH:?set M2D_SCRATCH to an empty scratch directory}"
export M2D_OUT="$M2D_SCRATCH/out" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
NPROC=${NPROC:-48}
PY="python3.11 -B"
mkdir -p "$M2D_SCRATCH" "$M2D_OUT"
[ -e "$M2D_SCRATCH/protected_start.json" ] || $PY repro/protect.py snapshot "$M2D_SCRATCH/protected_start.json"
$PY -m pytest -q -p no:cacheprovider tests/ | tee "$M2D_SCRATCH/tests.txt"
$PY pipeline.py all --nproc "$NPROC"
$PY repro/protect.py compare "$M2D_SCRATCH/protected_start.json" "$M2D_SCRATCH/protected_integrity.json"
