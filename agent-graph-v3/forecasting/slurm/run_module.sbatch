#!/bin/bash
#SBATCH --job-name=fc-run
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# Run any forecasting module (dataset build, splits, embedding verify, ...) on a compute node.
#   MODULE=forecasting.scripts.build_dataset ARGS="--profile final" sbatch forecasting/slurm/run_module.sbatch
#   MODULE=forecasting.scripts.embed_events ARGS="--config <yaml> --stage verify" sbatch -t 01:00:00 forecasting/slurm/run_module.sbatch
# CPU-only modules: prefer cpu_stages.sbatch / pool.sbatch (72 CPUs, 110 GB for the same 1 SU/h).
: "${MODULE:?set MODULE}"
fc_preflight
fc_run_guarded "$FC_PY" -m "$MODULE" ${ARGS:-}
fc_finish $?
