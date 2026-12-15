#!/bin/bash
#SBATCH --job-name=fc-confound-audit
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
# Full-corpus confound audit (docs/CONFOUNDS.md).  CPU only, single process; the GPU is requested
# only because every gh* partition requires one.  Read-only on the corpus and the label ledgers.
#   1. strata table      every execution's campaign / campaign_month / harness / wiring (light scan)
#   2. audit (--all)     (a) strata rates, (b) prefix-opportunity structure, (c) position-only
#                        reference, (d) stratum-prior reference, (e) campaign / wiring probe
#   3. split feasibility within_campaign / heldout_campaign counts with the new strata table
#                        (make_splits --feasibility-only; no manifest is written)
# Runtime ESTIMATE (unmeasured): the 300-trace login-node sample took 6-12 s, i.e. ~20-40 ms per
# trace -> ~15-30 min per trace pass plus the probe fits; 4 h is margin.  Memory ESTIMATE: observed
# executions of the whole corpus in memory, ~10-30 GB.  Not resumable (no checkpoint): a time-guard
# interruption is NOT requeued by default (FC_REQUEUE=0); resubmit with more walltime instead.
#
#   PROFILE        data.yaml profile (default trcv2_provisional; use `final` once the corpus is frozen)
#   OUT            output directory (default $FC_WORK/scratch/confounds/$PROFILE)
#   CACHE          optional dataset cache built AFTER the EvalMeta.wiring change (skips trace reads in step 2)
#   MANIFEST       optional split manifest for (d) / (e) (default: in-distribution split of seed 0)
#   AUDIT_ARGS     extra flags for step 2, e.g. "--probe-stride 10"
#
#   PROFILE=trcv2_provisional sbatch forecasting/slurm/confound_audit.sbatch
set -uo pipefail
export FC_REQUEUE="${FC_REQUEUE:-0}"
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
PROFILE=${PROFILE:-trcv2_provisional}
OUT=${OUT:-$FC_WORK/scratch/confounds/$PROFILE}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # single-process, deterministic BLAS
mkdir -p "$OUT"
fc_preflight
echo "PROFILE=$PROFILE OUT=$OUT CACHE=${CACHE:-} MANIFEST=${MANIFEST:-}"

fc_run_guarded "$FC_PY" -m forecasting.scripts.confound_audit --profile "$PROFILE" --all \
    --out-dir "$OUT" --strata-only --write-strata "$OUT/strata.jsonl"
rc=$?; [ "$rc" -ne 0 ] && fc_finish "$rc"

EXTRA=()
[ -n "${CACHE:-}" ] && EXTRA+=(--cache "$CACHE")
[ -n "${MANIFEST:-}" ] && EXTRA+=(--split-manifest "$MANIFEST")
fc_run_guarded "$FC_PY" -m forecasting.scripts.confound_audit --profile "$PROFILE" --all \
    --out-dir "$OUT" "${EXTRA[@]}" ${AUDIT_ARGS:-}
rc=$?; [ "$rc" -ne 0 ] && fc_finish "$rc"

fc_run_guarded "$FC_PY" -m forecasting.scripts.make_splits --profile "$PROFILE" \
    --strata-table "$OUT/strata.jsonl" --out-dir "$OUT/splits_feasibility" --feasibility-only \
    --set "splits.settings=[{setting: within_campaign, held_out: '*'}, {setting: heldout_campaign, held_out: '*', variant: strict}, {setting: heldout_campaign, held_out: '*', variant: coverage}]"
rc=$?
echo "outputs: $OUT/strata.jsonl $OUT/strata_summary.json $OUT/confound_audit.json $OUT/summary.txt $OUT/splits_feasibility/_feasibility_summary.json"
fc_finish "$rc"
