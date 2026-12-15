#!/bin/bash
# ONE selection / refit of `scripts/train.py --select` in its own run directory, so that the
# selection, every ablation and every training seed of a method can run in parallel (separate GPUs
# for neural methods, one pool for the classical ones) instead of sequentially in one long job.
#
#   bash forecasting/slurm/refit_one.sh SPEC CONFIG RUN_DIR [TRAIN_ARGS...]
#   SPEC  select          -> train.py --select on RUN_DIR (writes RUN_DIR/selected/)
#         ablation:<name> -> RUN_DIR/refits/ablation_<name>/ablations/<name>/{val,test}_pred.npz
#         seed:<s>        -> RUN_DIR/refits/seed_<s>/seeds/seed<s>/{val,test}_pred.npz
#         ablseed:<a>:<s> -> RUN_DIR/refits/ablation_<a>_seed<s>/ablations/<a>/{val,test}_pred.npz (claim-bearing)
# A refit directory links RUN_DIR/trials and RUN_DIR/trials_plan.json (read only), so train.py selects
# the same trial; it re-writes its own copy of selected/ (inference only) and never writes into
# RUN_DIR, so parallel refits cannot race on RUN_DIR/selected/*.npz.  Always --resume.
# Run by refit_array.sbatch (neural) and by pool lines (classical); exec keeps the pid = python.
set -uo pipefail
[ "$#" -ge 3 ] || { echo "usage: $0 SPEC CONFIG RUN_DIR [TRAIN_ARGS...]" >&2; exit 2; }
spec="$1" cfg="$2" R="$3"
shift 3
PY="${FC_PY:-/work/nvme/biha/kdhande_forecasting/venv/bin/python}"
case "$spec" in
    select) exec "$PY" -m forecasting.scripts.train --config "$cfg" --run-dir "$R" --select --resume "$@" ;;
    ablation:?*) d="$R/refits/ablation_${spec#ablation:}"; flag=(--ablations "${spec#ablation:}") ;;
    seed:?*) d="$R/refits/seed_${spec#seed:}"; flag=(--refit-seeds "${spec#seed:}") ;;
    ablseed:?*:?*) a="${spec#ablseed:}"; sd="${a##*:}"; a="${a%:*}"
                   d="$R/refits/ablation_${a}_seed${sd}"; flag=(--ablations "$a" --ablation-seed "$sd") ;;
    *) echo "refit_one.sh: unknown spec '$spec' (select | ablation:<name> | ablseed:<name>:<s> | seed:<s>)" >&2; exit 2 ;;
esac
[ -f "$R/trials_plan.json" ] || { echo "refit_one.sh: $R/trials_plan.json missing (HPO not run)" >&2; exit 2; }
mkdir -p "$d"
ln -sfn "$R/trials" "$d/trials"
ln -sfn "$R/trials_plan.json" "$d/trials_plan.json"
exec "$PY" -m forecasting.scripts.train --config "$cfg" --run-dir "$d" --select --resume "${flag[@]}" "$@"
