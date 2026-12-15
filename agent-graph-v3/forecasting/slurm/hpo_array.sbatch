#!/bin/bash
#SBATCH --job-name=fc-hpo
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
# HPO trials as a job array (training/hpo.py protocol: seeded random search; trial 0 = the literature
# default).  The number of trials is READ FROM THE METHOD CONFIG (hpo.n_trials: 8 for every neural
# method, 20 for the classical ones; lib.sh fc_n_trials uses scripts/train.py's own loader), so the
# array must be --array=0-<n_trials - 1>; launch.sh computes it.  Trial k trains configuration k of
# sample_configs(space, n_trials, seed) into HPO_DIR/trials/<k>; every trial resumes independently.
#
# TRIALS_PER_TASK = P (default 1) packs P trials onto the task's single GPU, run in parallel (trials
# k = P*task .. P*task+P-1, k < n_trials).  Whether neural trials should share a GPU is decided after
# the pilot (measured GPU memory and utilization); classical CPU trials use pool.sbatch instead.
#   one trial per task (neural):
#     CONFIG=forecasting/configs/rgcn.yaml HPO_DIR=<dir> TRAIN_ARGS="..." sbatch --array=0-7%4 forecasting/slurm/hpo_array.sbatch
#   2 trials per GPU:
#     CONFIG=... HPO_DIR=... TRIALS_PER_TASK=2 sbatch --array=0-3 forecasting/slurm/hpo_array.sbatch
# HPO_TRIAL_FLAG: the train CLI flag selecting a trial (default --trial-index; see README).
: "${CONFIG:?set CONFIG}"
: "${SLURM_ARRAY_TASK_ID:?array job only (sbatch --array=0-<n_trials-1>)}"
HPO_DIR="${HPO_DIR:-$FC_WORK/hpo/$(basename "${CONFIG%.*}")}"
P="${TRIALS_PER_TASK:-1}"
N_TRIALS="${N_TRIALS:-$(fc_n_trials "$CONFIG")}" || { echo "cannot read hpo.n_trials of $CONFIG" >&2; exit 2; }
[ "$SLURM_ARRAY_TASK_ID" -ge $(( (N_TRIALS + P - 1) / P )) ] && { echo "task $SLURM_ARRAY_TASK_ID beyond $N_TRIALS trials"; exit 0; }
fc_preflight
cmds=(); dirs=()
for ((j = 0; j < P; j++)); do
    K=$((SLURM_ARRAY_TASK_ID * P + j))
    [ "$K" -ge "$N_TRIALS" ] && break
    RUN_DIR="$HPO_DIR/trial_$(printf '%03d' "$K")"
    mkdir -p "$RUN_DIR"
    if [ -f "$RUN_DIR/DONE" ]; then echo "trial $K done, skipping"; continue; fi
    cmds+=("$FC_PY -m forecasting.scripts.train --config $CONFIG --run-dir $HPO_DIR --resume ${HPO_TRIAL_FLAG:---trial-index} $K ${TRAIN_ARGS:-}")
    dirs+=("$RUN_DIR")
done
[ "${#cmds[@]}" -eq 0 ] && { echo "nothing to do"; exit 0; }
if [ "${#cmds[@]}" -eq 1 ]; then
    fc_run_guarded bash -c "exec ${cmds[0]}"                  # output stays in the Slurm log
else
    logged=()
    for i in "${!cmds[@]}"; do logged+=("${cmds[$i]} >> ${dirs[$i]}/stdout.log 2>&1"); done
    fc_run_guarded_many "${logged[@]}"                        # exec keeps pid = python (signals reach it)
fi
rc=$?
for i in "${!dirs[@]}"; do
    [ "${FC_RCS[$i]:-1}" -eq 0 ] && date -Is > "${dirs[$i]}/DONE"
done
fc_finish "$rc"
