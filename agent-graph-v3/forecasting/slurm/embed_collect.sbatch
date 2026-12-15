#!/bin/bash
#SBATCH --job-name=fc-embed-collect
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# Stage 1 of the embedding pipeline: read every trace once, write unique (sha256, text) shards.
# I/O bound (estimate 10-25 min for 26,965 traces, docs/COMPUTE.md); GPU idle but required by the partition.
#   EMBED_CONFIG=forecasting/configs/embed/qwen3_embedding_0.6b.yaml sbatch forecasting/slurm/embed_collect.sbatch
EMBED_CONFIG="${EMBED_CONFIG:-forecasting/configs/embed/qwen3_embedding_0.6b.yaml}"
fc_preflight
fc_run_guarded "$FC_PY" -m forecasting.scripts.embed_events --config "$EMBED_CONFIG" --stage collect
fc_finish $?
