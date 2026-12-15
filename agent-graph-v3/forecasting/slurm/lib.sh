# Side-effect-free helpers shared by launch.sh (login node) and the job scripts (via common.sh).
# Sourced; defines variables and functions only (no cd, no exports, no submission).
#
#   fc_method_info CONFIG              "<n_trials> <ablation,ablation,...|->" exactly as
#                                      scripts/train.py reads the config (load_method_config +
#                                      trial_configs): array sizes cannot drift from the configs
#   fc_n_trials CONFIG                 n_trials only (8 neural, 20 classical, 1 without a space)
#   fc_refit_specs METHOD CONFIG MODE ESSENTIAL_ABLATIONS
#                                      "select [ablation:<a> ...] [seed:<s> ...]" for refit_one.sh;
#                                      MODE full | seeds | select | defaults | refit3; ESSENTIAL_ABLATIONS all | a,b | ''
#   fc_refit_pred_dir RUN_DIR SPEC     directory holding {val,test}_pred.npz of one spec
#
# Python runs single-threaded with -B (no __pycache__ on the /u inode quota); about 0.5 s per call.

FC_SEEDED_METHODS="prophunter gru dygformer rgcn telemetry_xgb telemetry_xgb_notime xgboost xgboost_content independent_cascade_content independent_cascade_content_position position_control position_control_trel"
FC_REFIT_SEEDS="1 2 3 4"            # + the selected trial (seed 0) = 5 training seeds (training/hpo.py FINAL_TRAINING_SEEDS)
# claim-bearing ablations get 2 more seeds (3 in all; approved 2026-12-14 sec. 7); METHOD -> comma list
declare -gA FC_CLAIM_ABL=([prophunter]=no_dependency_information,no_memory,no_content,no_telemetry)
FC_CLAIM_ABL_SEEDS="1 2"

_fc_lib_py() {
    local repo="${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}"
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" \
        "${FC_PY:-/work/nvme/biha/kdhande_forecasting/venv/bin/python}" -B "$@"
}

fc_method_info() {
    [ -f "$1" ] || { echo "fc_method_info: no config $1" >&2; return 2; }
    _fc_lib_py -c '
import sys
from forecasting.scripts.train import load_method_config, trial_configs
_, flat, abl = load_method_config(sys.argv[1])
print(len(trial_configs(flat, None, False)), ",".join(abl) or "-")' "$1"
}

fc_n_trials() {
    local info
    info=$(fc_method_info "$1") || return 2
    echo "${info%% *}"
}

fc_refit_specs() {
    local m="$1" cfg="$2" mode="$3" want="${4:-}" info names a s out="select"
    if [ "$mode" = full ] && [ -n "$want" ]; then
        if [ "$want" = all ]; then
            info=$(fc_method_info "$cfg") || return 2
            names="${info#* }"
            [ "$names" = - ] && names=
        else
            names="$want"
        fi
        for a in ${names//,/ }; do out+=" ablation:$a"; done
        local claim="${FC_CLAIM_ABL[$m]:-}"
        for a in ${claim//,/ }; do
            for s in $FC_CLAIM_ABL_SEEDS; do out+=" ablseed:$a:$s"; done
        done
    fi
    if [ "$mode" = defaults ] || [ "$mode" = refit3 ]; then
        # held-out settings (defaults: trial 0 only) and refit sensitivities (--from-selected): 3 training seeds
        if [[ " $FC_SEEDED_METHODS " == *" $m "* ]]; then out+=" seed:1 seed:2"; fi
    elif [ "$mode" != select ] && [[ " $FC_SEEDED_METHODS " == *" $m "* ]]; then
        for s in $FC_REFIT_SEEDS; do out+=" seed:$s"; done
    fi
    echo "$out"
}

fc_refit_pred_dir() {
    case "$2" in
        select) echo "$1/selected" ;;
        ablation:*) echo "$1/refits/ablation_${2#ablation:}/ablations/${2#ablation:}" ;;
        seed:*) echo "$1/refits/seed_${2#seed:}/seeds/seed${2#seed:}" ;;
        ablseed:*) local a="${2#ablseed:}"; echo "$1/refits/ablation_${a%:*}_seed${a##*:}/ablations/${a%:*}" ;;
        *) echo "fc_refit_pred_dir: unknown spec $2" >&2; return 2 ;;
    esac
}
