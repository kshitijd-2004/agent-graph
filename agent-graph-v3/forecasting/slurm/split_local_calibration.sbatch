#!/bin/bash -l
#SBATCH --job-name=agentprop-split-local-m2
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96g
#SBATCH --time=04:00:00
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/scratch/logs/split_local_m2_%j.log
# SENSITIVITY labels: M2 recalibrated on benign units of one split (not the authoritative labels).
#   MANIFEST  a cluster-disjoint split manifest from forecasting/scripts/make_splits.py (required)
#   MODE      within_split (default) | train_units
#   PKG / SCRATCH as for export_benign_pseudotargets.sbatch;  OUT  output directory
set -euo pipefail
: "${MANIFEST:?set MANIFEST=<split manifest json>}"
# PKG / SCRATCH have no default: they must be the m2d run of the profile being trained (the pre-TRC-v2 run
# is not the provisional or final corpus); TARGET_TEMPLATES = the profile's export target_templates.jsonl.gz
# (audit 2026-12-13, splits F2).  REPO_ARG="--repo <mirror>" when the package lives in a mirror.
: "${PKG:?set PKG=<m2d package of the profile>}" "${SCRATCH:?set SCRATCH=<its m2d run scratch>}"
: "${TARGET_TEMPLATES:?set TARGET_TEMPLATES=<the profile export target_templates.jsonl.gz>}"
REPO=${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}
PY=${FC_PY:-/work/nvme/biha/kdhande_forecasting/venv/bin/python}
MODE=${MODE:-within_split}
OUT=${OUT:-/work/nvme/biha/kdhande_forecasting/labels/split_local_${MODE}_$(basename "$MANIFEST" .json)}
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$OUT" /work/nvme/biha/kdhande_forecasting/scratch/logs
cd "$REPO"
date
"$PY" -B -m forecasting.labels.split_local_calibration --pkg "$PKG" --scratch "$SCRATCH" ${REPO_ARG:-} \
  --split-manifest "$MANIFEST" --mode "$MODE" --out-dir "$OUT" --target-templates "$TARGET_TEMPLATES"
date
