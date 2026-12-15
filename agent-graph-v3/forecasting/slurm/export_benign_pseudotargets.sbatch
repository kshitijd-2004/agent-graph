#!/bin/bash
#SBATCH --job-name=agentprop-benign-export
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96g
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
# READ-ONLY, resumable export of per-row benign pseudo-target calls of a frozen m2d run (CPU only;
# the GPU is requested only because every gh* partition requires one).  Never writes into the m2d
# package or the run scratch; self-checks against the run's published calls ledger and
# evaluation.json.  Expected runtime: minutes (ESTIMATE: the frozen evaluate stage did the same
# loads + decide + witnesses for 22.7k rows in 30 s); 1 h walltime is margin.  Memory unmeasured
# (estimate: a few GB; 96g kept as margin).  Re-running the same command resumes (completed shards
# in $OUT/parts are skipped); exit 99 = interrupted and resumable (requeued by common.sh).
#   PKG      m2d package of the run (default: the repository's frozen rc1 package)
#   SCRATCH  the run's scratch (stages/, out/)   (default: the frozen rc1 run, freeze3/run1)
#   OUT      output directory (benign_pseudotargets.jsonl.gz + manifest + target_templates + parts/)
#   EXPORT_ARGS  extra flags, e.g. "--max-shards 1" (timing run) or "--restart"
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
PKG=${PKG:-$FC_REPO/analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201}
SCRATCH=${SCRATCH:-/work/nvme/biha/kdhande_m2d_rc1/freeze3/run1}
OUT=${OUT:-$FC_WORK/labels/rc1}
# the frozen run's numerical environment (m2d reproduce.sh): hash seed 0, single-threaded BLAS
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-?} restart ${SLURM_RESTART_COUNT:-0} node $(hostname) start $(date -Is)"
echo "PKG=$PKG SCRATCH=$SCRATCH OUT=$OUT"
fc_run_guarded "$FC_PY" -B -m forecasting.labels.export_benign_pseudotargets \
    --pkg "$PKG" --scratch "$SCRATCH" --out-dir "$OUT" --time-budget "${TIME_BUDGET:-2700}" ${EXPORT_ARGS:-}
rc=$?
echo "end $(date -Is) rc=$rc"
fc_finish "$rc"
