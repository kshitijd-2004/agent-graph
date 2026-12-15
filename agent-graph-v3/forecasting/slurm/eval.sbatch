#!/bin/bash
#SBATCH --job-name=fc-eval
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# Evaluation of saved predictions (CPU work: thresholds, cluster bootstrap).  Short -> interactive
# partition by default; for long bootstraps override: sbatch -p ghx4 -t 06:00:00 ...
#   EVAL_ARGS="--split-manifest M.json --val-pred val.npz --test-pred test.npz --out report.json" \
#          sbatch forecasting/slurm/eval.sbatch
# Many reports: evaluate_setting (launch.sh) packs them into one pool.sbatch allocation (1 SU/h).
: "${EVAL_ARGS:?set EVAL_ARGS (see python -m forecasting.scripts.evaluate --help)}"
fc_preflight
fc_run_guarded "$FC_PY" -m forecasting.scripts.evaluate $EVAL_ARGS
fc_finish $?
