#!/bin/bash
#SBATCH --job-name=fc-hpo-int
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
# HPO trials run SEQUENTIALLY inside one ghx4-interactive allocation (only one queued job per user).
# A trial is skipped once HPO_DIR/trial_<k>/DONE exists (written here after exit code 0); an
# interrupted trial resumes from its checkpoint after the requeue.  Default TRIALS = every trial of
# the config (hpo.n_trials: 8 neural, 20 classical).  Interactive costs 2 SU/h (ghx4: 1 SU/h).
#   CONFIG=<yaml> HPO_DIR=<dir> TRIALS="0 1 2 3" sbatch forecasting/slurm/hpo_interactive.sbatch
#   long ghx4 "bundle": CONFIG=... HPO_DIR=... sbatch -p ghx4 -t 24:00:00 forecasting/slurm/hpo_interactive.sbatch
: "${CONFIG:?set CONFIG}"
HPO_DIR="${HPO_DIR:-$FC_WORK/hpo/$(basename "${CONFIG%.*}")}"
if [ -z "${TRIALS:-}" ]; then
    N_TRIALS="$(fc_n_trials "$CONFIG")" || { echo "cannot read hpo.n_trials of $CONFIG" >&2; exit 2; }
    TRIALS="$(seq -s ' ' 0 $((N_TRIALS - 1)))"
fi
fc_preflight
rc=0
for K in $TRIALS; do
    RUN_DIR="$HPO_DIR/trial_$(printf '%03d' "$K")"
    [ -f "$RUN_DIR/DONE" ] && { echo "trial $K done, skipping"; continue; }
    mkdir -p "$RUN_DIR"
    fc_run_guarded "$FC_PY" -m forecasting.scripts.train --config "$CONFIG" --run-dir "$HPO_DIR" --resume \
        ${HPO_TRIAL_FLAG:---trial-index} "$K" ${TRAIN_ARGS:-}
    rc=$?
    if [ "$rc" -eq 0 ]; then date -Is > "$RUN_DIR/DONE"; else break; fi
    [ -n "$FC_GOT_SIGNAL" ] && break
done
# a time-guard signal between two trials leaves rc=0 with trials still open: report resumable (99),
# otherwise neither the requeue nor resubmit_until_done.sh would run the remaining trials
if [ "$rc" -eq 0 ]; then
    for K in $TRIALS; do
        [ -f "$HPO_DIR/trial_$(printf '%03d' "$K")/DONE" ] || { rc=99; echo "trial $K still open -> exit 99"; break; }
    done
fi
fc_finish "$rc"
