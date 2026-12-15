#!/bin/bash
#SBATCH --job-name=fc-pool
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=110G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%A_%a.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# A POOL of independent CPU tasks (classical HPO trials, classical refits, evaluation reports) on ONE
# 1-GPU ghx4 allocation.  DeltaAI rejects jobs without a GPU and bills MAX_TRES: 1 GPU = 72 CPUs =
# 110 GB = 1 SU/h, so the 72 cores and 110 GB come with the GPU at no extra charge (docs/COMPUTE.md
# sec. 5).  POOL_K tasks x POOL_THREADS threads should be <= 72 and POOL_K x the measured peak RSS
# <= ~99 GB (pilot projection.json -> packing).  Submit as an array to shard the lines over several
# allocations (line i -> task i mod array size).  Resumable: a line is skipped once
# POOL_DONE_DIR/<i> exists; USR1 -> running lines are signalled (classical trials are not
# interruptible: they exit 99 and are re-run), exit 99, requeue (or resubmit the same command).
#   POOL_FILE    one shell command per line (launch.sh writes them; $FC_PY expands in the job)
#   POOL_K       concurrent lines (default 18 = 72 / 4)
#   POOL_THREADS OMP / MKL / OpenBLAS threads per line (default 4 = classical n_jobs)
#   POOL_FILE=$FC_WORK/runs/x/_pools/classical_hpo.txt POOL_K=10 sbatch --array=0-1 forecasting/slurm/pool.sbatch
: "${POOL_FILE:?set POOL_FILE}"
POOL_K="${POOL_K:-18}"
POOL_THREADS="${POOL_THREADS:-4}"
export OMP_NUM_THREADS="$POOL_THREADS" MKL_NUM_THREADS="$POOL_THREADS" OPENBLAS_NUM_THREADS="$POOL_THREADS"
if [ $((POOL_K * POOL_THREADS)) -gt "${SLURM_CPUS_PER_TASK:-72}" ]; then
    echo "[pool] warning: POOL_K x POOL_THREADS = $((POOL_K * POOL_THREADS)) > ${SLURM_CPUS_PER_TASK:-72} CPUs" >&2
fi
fc_preflight
fc_run_pool "$POOL_K" "$POOL_FILE" "${POOL_DONE_DIR:-$POOL_FILE.done}" "${SLURM_ARRAY_TASK_ID:-0}" \
    "${SLURM_ARRAY_TASK_COUNT:-1}"
fc_finish $?
