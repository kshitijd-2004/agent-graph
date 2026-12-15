#!/usr/bin/env bash
# K4: the frozen instrument's own stages on the mirror with the control rows appended (CPU only).
# Login node, niced, at most 4 worker processes (standing rule: no GPU-billed slice for CPU work; small, scoped runs).
# Resumable: the instrument's build system reuses a stage only when its stamp matches (rerun the same command).
#   MIRROR=<dst root from m2ctx/mirror.py>  SCRATCH=<empty dir>  bash slurm/k4_mirror.sh
set -euo pipefail
: "${MIRROR:?}" "${SCRATCH:?}"
NPROC=${NPROC:-4}
[ "$NPROC" -le 4 ] || { echo "NPROC must be <= 4 on the login node"; exit 2; }
PKG="$MIRROR/analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201"
[ -f "$MIRROR/K4_MIRROR.json" ] || { echo "not a K4 mirror: $MIRROR"; exit 2; }
python3.11 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))['usable'] else 1)" "$MIRROR/K4_MIRROR.json" \
  || { echo "mirror has unreviewed references to the source root (K4_MIRROR.json)"; exit 2; }
mkdir -p "$SCRATCH"
export M2D_REPO="$MIRROR" M2D_SCRATCH="$SCRATCH" M2D_OUT="$SCRATCH/out" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 \
       OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$PKG"
echo "=== $(date -Is) K4 mirror run: $MIRROR -> $SCRATCH (nproc $NPROC)"
nice -n 19 ionice -c 3 python3.11 -B pipeline.py inputs fable units frame banks controls evaluate --nproc "$NPROC"
echo "=== $(date -Is) done"
