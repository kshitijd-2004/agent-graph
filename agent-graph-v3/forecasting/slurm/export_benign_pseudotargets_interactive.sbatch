#!/bin/bash
#SBATCH --job-name=agentprop-benign-export-int
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96g
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
# Benign pseudo-target export in a 2-hour ghx4-interactive allocation (one queued job per user).
# Identical to export_benign_pseudotargets.sbatch except partition / walltime: completed shards are
# persisted atomically in $OUT/parts and skipped on restart, so an interrupted export (SIGUSR1 300 s
# before the walltime, or --time-budget) exits 99, is requeued by common.sh (or simply resubmitted)
# and continues.  Same PKG / SCRATCH / OUT / EXPORT_ARGS variables.
#   sbatch forecasting/slurm/export_benign_pseudotargets_interactive.sbatch
#   EXPORT_ARGS="--max-shards 1" FC_REQUEUE=0 sbatch forecasting/slurm/export_benign_pseudotargets_interactive.sbatch   # timing run
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
PKG=${PKG:-$FC_REPO/analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201}
SCRATCH=${SCRATCH:-/work/nvme/biha/kdhande_m2d_rc1/freeze3/run1}
OUT=${OUT:-$FC_WORK/labels/rc1}
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-?} restart ${SLURM_RESTART_COUNT:-0} node $(hostname) start $(date -Is)"
echo "PKG=$PKG SCRATCH=$SCRATCH OUT=$OUT"
fc_run_guarded "$FC_PY" -B -m forecasting.labels.export_benign_pseudotargets \
    --pkg "$PKG" --scratch "$SCRATCH" --out-dir "$OUT" --time-budget "${TIME_BUDGET:-6300}" ${EXPORT_ARGS:-}
rc=$?
echo "end $(date -Is) rc=$rc"
fc_finish "$rc"
