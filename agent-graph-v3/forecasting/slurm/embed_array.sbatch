#!/bin/bash
#SBATCH --job-name=fc-embed
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --array=0-7
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%A_%a.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# Stage 2: one array task per content shard (num_shards in the config must equal the array size).
# Resumable: hashes already in the store are skipped; SIGUSR1 -> commit current chunk, exit 99, requeue.
#   EMBED_CONFIG=<yaml> sbatch --dependency=afterok:<collect_jobid> forecasting/slurm/embed_array.sbatch
EMBED_CONFIG="${EMBED_CONFIG:-forecasting/configs/embed/qwen3_embedding_0.6b.yaml}"
fc_preflight
fc_run_guarded "$FC_PY" -m forecasting.scripts.embed_events --config "$EMBED_CONFIG" \
    --stage embed --shard-index "${SLURM_ARRAY_TASK_ID:?array job only}" --stop-before-end "$FC_STOP_BEFORE_END" ${EMBED_ARGS:-}
fc_finish $?
