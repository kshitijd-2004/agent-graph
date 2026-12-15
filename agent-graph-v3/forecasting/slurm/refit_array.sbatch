#!/bin/bash
#SBATCH --job-name=fc-refit
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%A_%a.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# Selection + ablations + training seeds of ONE neural method, one array task per spec, each on its
# own GPU (1 SU/h each; same GPU-h as a sequential job, a fraction of its wall time -- a sequential
# PropHunter chain of 1 + 9 + 4 runs could exceed the 2-day limit at the high estimate).
# Task i runs refit_one.sh with the i-th word of REFITS (launch.sh: fc_refit_specs).  Resumable.
#   CONFIG=forecasting/configs/prophunter.yaml RUN_DIR=$FC_WORK/runs/m2_event_id/prophunter \
#   TRAIN_ARGS="--profile final --split-manifest <m.json> --content-config <c.yaml>" \
#   REFITS="select ablation:no_memory seed:1" sbatch --array=0-2 --dependency=afterok:<hpo> forecasting/slurm/refit_array.sbatch
: "${CONFIG:?set CONFIG}"
: "${RUN_DIR:?set RUN_DIR}"
: "${REFITS:?set REFITS}"
read -r -a specs <<< "$REFITS"
spec="${specs[${SLURM_ARRAY_TASK_ID:?array job only}]:-}"
[ -n "$spec" ] || { echo "array task $SLURM_ARRAY_TASK_ID beyond REFITS ($REFITS)" >&2; exit 2; }
fc_preflight
fc_run_guarded bash "$FC_REPO/forecasting/slurm/refit_one.sh" "$spec" "$CONFIG" "$RUN_DIR" ${TRAIN_ARGS:-}
fc_finish $?
