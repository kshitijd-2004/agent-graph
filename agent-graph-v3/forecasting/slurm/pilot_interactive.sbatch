#!/bin/bash
#SBATCH --job-name=fc-pilot
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=110G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# GPU timing pilot (docs/PILOT.md) in ONE 2-hour allocation: preflight -> stratified sample -> pilot
# cache -> split manifests -> pilot embeddings + long-text benchmark -> default neural epochs ->
# classical fits -> one evaluation -> widest neural epoch -> checkpoint / time-guard path -> batch-size
# sweep -> projection.json / projection.md.  Every stage is skipped once done; an interrupted run
# exits 99 and the same command resumes (requeue, or slurm/resubmit_until_done.sh).
# 72 CPUs / 110 GB cost the same as 16 CPUs (MAX_TRES: 2 SU/h on ghx4-interactive, 1 SU/h on ghx4).
# Threads: OMP/MKL = PILOT_THREADS (default 16, as the production neural jobs: hpo_array /
# refit_array -c 16); classical fits use their configured n_jobs (4), as in pool.sbatch.
# ghx4-interactive allows ONE queued-or-running job per user: submit only when that slot is free.
# Alternative without the interactive slot (2 SU instead of 4; ghx4 queue waits are days):
#   PILOT_DIR=... PILOT_ARGS=... HF_HUB_OFFLINE=1 sbatch -p ghx4 forecasting/slurm/pilot_interactive.sbatch
#   HF_HUB_OFFLINE=1 sbatch forecasting/slurm/pilot_interactive.sbatch
#   PILOT_DIR   output directory (default $FC_WORK/pilot/default; one directory per corpus / profile)
#   PILOT_ARGS  extra flags, e.g. "--profile final" or "--per-cell 60 --methods prophunter,rgcn"
PILOT_DIR="${PILOT_DIR:-$FC_WORK/pilot/default}"
export OMP_NUM_THREADS="${PILOT_THREADS:-16}" MKL_NUM_THREADS="${PILOT_THREADS:-16}"
mkdir -p "$PILOT_DIR"
fc_preflight
fc_run_guarded "$FC_PY" -m forecasting.scripts.pilot --out "$PILOT_DIR" \
    --stop-before-end "$FC_STOP_BEFORE_END" ${PILOT_ARGS:-}
fc_finish $?
