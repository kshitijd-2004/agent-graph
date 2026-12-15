#!/bin/bash
#SBATCH --job-name=fc-cpu-stages
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=110G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
# The CPU-only preparation stages in ONE 1-GPU ghx4 allocation (DeltaAI accepts no GPU-less job; a
# 1-GPU job with <= 72 CPUs / 110 GB bills 1 SU/h, docs/COMPUTE.md sec. 5), in dependency order:
#   export  benign pseudo-target export (export_benign_pseudotargets.sbatch; D2 needs it, and the cache
#           reads target_templates.jsonl.gz next to it for D6 template_matched benign labels)
#   audit   confound audit: strata table, audit, split feasibility (confound_audit.sbatch)
#   cache   dataset cache of the whole corpus (scripts/build_dataset.py) -- AFTER the export
#   splits  split manifests (scripts/make_splits.py, with the audit's strata table when present)
# and, only if EMBED_CONFIG is set, the embedding pipeline (embed_interactive.sbatch: collect + embed +
# verify) IN PARALLEL on the otherwise idle GPU of the same allocation (no extra SU).
# The sub-steps run the existing scripts / modules unchanged (FC_REQUEUE=0 for the children); a step
# is skipped once $MARK/<step>.DONE exists, so a requeued or resubmitted job continues where it
# stopped.  Wall-time ESTIMATE 1.7-5.3 h (COMPUTE.md); 12 h is margin.
#   PROFILE      data.yaml profile (default final)
#   CPU_STAGES   steps to run (default "export audit cache splits")
#   EMBED_CONFIG embed config to co-schedule on the GPU (default: none)
#   MARK         marker directory (default $FC_WORK/cpu_stages/$PROFILE)
#   CACHE_ARGS / SPLITS_ARGS  extra flags for build_dataset / make_splits
#   PROFILE=final sbatch forecasting/slurm/cpu_stages.sbatch
#   PROFILE=final EMBED_CONFIG=forecasting/configs/embed/qwen3_embedding_0.6b.yaml HF_HUB_OFFLINE=1 sbatch forecasting/slurm/cpu_stages.sbatch
PROFILE="${PROFILE:-final}"
export PROFILE
MARK="${MARK:-$FC_WORK/cpu_stages/$PROFILE}"
CPU_STAGES="${CPU_STAGES:-export audit cache splits}"
AUDIT_OUT="${AUDIT_OUT:-$FC_WORK/scratch/confounds/$PROFILE}"
mkdir -p "$MARK"

if [ "${FC_CPU_CHAIN:-0}" = "1" ]; then
    # ---- the sequential CPU chain (child of the job shell below; forwards signals per step)
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
    _chain_trap() { trap 'FC_GOT_SIGNAL=USR1' USR1; trap 'FC_GOT_SIGNAL=TERM' TERM; }   # between steps
    _chain_trap
    for step in $CPU_STAGES; do
        [ -n "$FC_GOT_SIGNAL" ] && exit 99
        [ -f "$MARK/$step.DONE" ] && { echo "[cpu-stages] $step done, skipping"; continue; }
        echo "[cpu-stages] $(date -Is) step $step"
        case "$step" in
            export) fc_run_guarded env FC_REQUEUE=0 TIME_BUDGET="${EXPORT_TIME_BUDGET:-36000}" \
                        bash "$FC_REPO/forecasting/slurm/export_benign_pseudotargets.sbatch" ;;
            audit)  fc_run_guarded env FC_REQUEUE=0 OUT="$AUDIT_OUT" \
                        bash "$FC_REPO/forecasting/slurm/confound_audit.sbatch" ;;
            cache)  fc_run_guarded "$FC_PY" -m forecasting.scripts.build_dataset --profile "$PROFILE" ${CACHE_ARGS:-} ;;
            splits) st=(); [ -f "$AUDIT_OUT/strata.jsonl" ] && st=(--strata-table "$AUDIT_OUT/strata.jsonl")
                    fc_run_guarded "$FC_PY" -m forecasting.scripts.make_splits --profile "$PROFILE" "${st[@]}" ${SPLITS_ARGS:-} ;;
            *) echo "[cpu-stages] unknown step $step" >&2; exit 2 ;;
        esac
        rc=$?
        _chain_trap
        [ "$rc" -ne 0 ] && { echo "[cpu-stages] $step exit $rc" >&2; exit "$rc"; }
        date -Is > "$MARK/$step.DONE"
        [ -n "$FC_GOT_SIGNAL" ] && exit 99
    done
    exit 0
fi

fc_preflight
cmds=("env FC_CPU_CHAIN=1 bash $FC_REPO/forecasting/slurm/cpu_stages.sbatch")
if [ -n "${EMBED_CONFIG:-}" ] && [ ! -f "$MARK/embed.DONE" ]; then
    cmds+=("env FC_REQUEUE=0 EMBED_CONFIG=$EMBED_CONFIG bash $FC_REPO/forecasting/slurm/embed_interactive.sbatch")
fi
fc_run_guarded_many "${cmds[@]}"
rc=$?
[ -n "${EMBED_CONFIG:-}" ] && [ "${FC_RCS[1]:-1}" -eq 0 ] && date -Is > "$MARK/embed.DONE"
fc_finish "$rc"
