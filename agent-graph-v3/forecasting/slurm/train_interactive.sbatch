#!/bin/bash
#SBATCH --job-name=fc-train_interactive
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# Train ONE method configuration on one GPU; always resumes from RUN_DIR/ckpt_last.pt if present.
#   CONFIG=forecasting/configs/<method>.yaml RUN_DIR=/work/nvme/biha/kdhande_forecasting/runs/<name> \
#          sbatch forecasting/slurm/train_interactive.sbatch
# TRAIN_ARGS: extra CLI flags passed through (e.g. "--seed 1").
: "${CONFIG:?set CONFIG=<method config yaml> (CONFIG=... sbatch ...)}"
RUN_DIR="${RUN_DIR:-$FC_WORK/runs/$(basename "${CONFIG%.*}")}"
mkdir -p "$RUN_DIR"
fc_preflight
fc_run_guarded "$FC_PY" -m forecasting.scripts.train --config "$CONFIG" --run-dir "$RUN_DIR" --resume ${TRAIN_ARGS:-}
fc_finish $?
