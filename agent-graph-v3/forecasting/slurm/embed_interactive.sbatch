#!/bin/bash
#SBATCH --job-name=fc-embed-int
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# Whole embedding pipeline in ONE ghx4-interactive allocation (<= 2 h, one queued job per user):
# collect (skipped if complete) -> embed all shards sequentially -> verify.  Re-submit (or let the
# requeue run) until verify succeeds; every run resumes.
#   EMBED_CONFIG=<yaml> sbatch forecasting/slurm/embed_interactive.sbatch
EMBED_CONFIG="${EMBED_CONFIG:-forecasting/configs/embed/qwen3_embedding_0.6b.yaml}"
fc_preflight
fc_run_guarded "$FC_PY" -m forecasting.scripts.embed_events --config "$EMBED_CONFIG" --stage all \
    --stop-before-end "$FC_STOP_BEFORE_END" ${EMBED_ARGS:-}
fc_finish $?
