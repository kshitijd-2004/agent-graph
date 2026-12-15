#!/bin/bash
# Launch functions for the final forecasting experiments (docs/EXPERIMENTS.md; docs/COMPUTE.md sec. 6).
# Usage (login node, after the corpus freeze, cpu_stages.sbatch (export -> audit -> cache -> splits),
# the embeddings and the pilot):
#   cd /u/kdhande/agent-graph/agent-graph-v3
#   source forecasting/slurm/launch.sh final            # argument = data profile (default: final)
#   launch_setting   m2_event_id $SPLITS/in_distribution__seed0.json "" full
#   AFTER=$FC_LAST_JOBS evaluate_setting m2_event_id $SPLITS/in_distribution__seed0.json "" full
#
# launch_setting NAME SPLIT_MANIFEST "EXTRA_TRAIN_ARGS" MODE        (MODE: full | seeds | select)
#   neural (prophunter rgcn dygformer): an HPO array of n_trials 1-GPU tasks -- n_trials is READ FROM
#     THE METHOD CONFIG (hpo.n_trials = 8: trial 0 = the literature default + 7 seeded draws) -- then
#     a refit array (afterok): the selection, the essential ablations (MODE full) and the 4 training
#     seeds (MODE full | seeds), one GPU per task (refit_array.sbatch, refit_one.sh).
#   classical (structural telemetry_xgb xgboost xgboost_content independent_cascade
#     independent_cascade_content position_control; CPU only): ONE pool of every HPO trial (20 per
#     learned config, 1 for the position control), CLASSICAL_POOL_K fits x 4 threads per 1-GPU
#     allocation (<= 72 cores, <= 110 GB, 1 SU/h), sharded over CLASSICAL_POOL_TASKS allocations;
#     then ONE pool of every selection / ablation / seed refit (afterok).
#   Sets FC_LAST_JOBS = the colon-separated ids of the setting's final jobs.
# evaluate_setting NAME SPLIT_MANIFEST "EXTRA_EVAL_ARGS" MODE
#   one evaluate.py report per prediction set (the selected trial, every refit seed and ablation of
#   every method: 72 reports for the primary setting in MODE full) in ONE pool allocation
#   (EVAL_POOL_K reports at a time, 1 thread each).  AFTER=<ids> adds --dependency=afterok:<ids>:
#   submit it right after launch_setting, because ghx4 queue waits are days.
# Packing knobs -- set them from the pilot's projection.json (docs/PILOT.md sec. 6):
#   CLASSICAL_POOL_K (default 10: 10 x 4 threads = 40 cores, ~11 GB per fit), CLASSICAL_POOL_TASKS
#   (default 2), EVAL_POOL_K (default 12), NEURAL_CONCURRENCY (array %, default 4).
# Variables reach jobs through the submitting environment (sbatch's default --export=ALL), never through
# --export=VAR=... (values contain commas).  Defining these functions submits nothing.
# NOTE: FC is set unconditionally -- the Cray programming environment exports FC=ftn (the Fortran
# compiler), which must not be mistaken for the forecasting work directory.
FC=${FC_WORK_DIR:-/work/nvme/biha/kdhande_forecasting}
P=${1:-final}
CONTENT=${CONTENT:-forecasting/configs/content/qwen3_cached.yaml}   # the SAME file for every content-aware method
SPLITS=${SPLITS:-$FC/splits/$P}
FC_SLURM_DIR=${FC_SLURM_DIR:-forecasting/slurm}
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
# APPROVED 2026-12-14 (docs/PREREGISTRATION.md sec. 6): PropHunter + four PRIMARY baselines (structural, XGBoost =
# xgboost_content, GRU, DyGFormer) + DIAGNOSTICS (telemetry +/- time, Independent Cascade +/- content +/- position,
# content-free XGBoost, enhanced position control +/- elapsed time).  R-GCN is OPTIONAL: add it with
# FC_NEURAL_METHODS="prophunter gru dygformer rgcn".
FC_NEURAL_METHODS="${FC_NEURAL_METHODS:-prophunter gru dygformer}"
FC_CLASSICAL_METHODS="${FC_CLASSICAL_METHODS:-structural xgboost_content xgboost telemetry_xgb telemetry_xgb_notime independent_cascade independent_cascade_content independent_cascade_position independent_cascade_content_position position_control position_control_trel}"
# ablations at the selected configuration, seed 0 (claim-bearing ones also seeds 1-2: lib.sh FC_CLAIM_ABL).
# Claim-bearing: no_dependency_information, no_memory, no_content, no_telemetry.  EXPLORATORY (one seed, labelled):
# PropHunter no_dependency_edges / no_temporal_information / no_relation_types, GRU and DyGFormer no_content,
# XGBoost feature groups (CPU).
declare -gA FC_ESSENTIAL_ABL=([prophunter]=no_dependency_information,no_memory,no_content,no_telemetry,no_dependency_edges,no_temporal_information,no_relation_types
                              [gru]=no_content [dygformer]=no_content [rgcn]=no_content [xgboost_content]=all)

_fc_content() {   # METHOD -> the content flag of content-aware methods
    case "$1" in prophunter|rgcn|dygformer|gru|*_content|*_content_position) echo "--content-config $CONTENT" ;; *) echo "" ;; esac
}

launch_setting() {   # NAME SPLIT_MANIFEST "EXTRA_TRAIN_ARGS" MODE
    # run directory per (profile, setting name, split manifest): trials are reused on resume, so another
    # manifest must never share a run directory (train.py also refuses it: data_binding.json)
    local R="$FC/runs/$P/$1/$(basename "$2" .json)" A="--profile $P --split-manifest $2 ${3:-}" MODE="${4:-full}"
    local M cfg c n k j jr specs s hpo ref
    local -a last=()
    case "$MODE" in full|seeds|select|defaults|refit3) ;;
        *) echo "launch_setting: MODE must be full|seeds|select|defaults|refit3" >&2; return 2 ;; esac
    # defaults: held-out settings -- every learned method at its trial-0 default, 3 seeds (approved D14)
    # refit3:   refit sensitivities -- pass --from-selected <primary run dir with {method}> in EXTRA_TRAIN_ARGS
    [ "$MODE" = defaults ] && A="$A --n-trials 1"
    mkdir -p "$R/_pools"
    for M in $FC_NEURAL_METHODS; do
        cfg=forecasting/configs/$M.yaml; c=$(_fc_content "$M")
        n=$(fc_n_trials "$cfg") || return 2
        { [ "$MODE" = defaults ] || [ "$MODE" = refit3 ]; } && n=1
        specs=$(fc_refit_specs "$M" "$cfg" "$MODE" "${FC_ESSENTIAL_ABL[$M]:-}") || return 2
        k=$(wc -w <<< "$specs")
        j=$(CONFIG=$cfg HPO_DIR=$R/$M TRAIN_ARGS="$A $c" \
            sbatch --parsable --array=0-$((n - 1))%${NEURAL_CONCURRENCY:-4} "$FC_SLURM_DIR/hpo_array.sbatch") || return 2
        jr=$(CONFIG=$cfg RUN_DIR=$R/$M TRAIN_ARGS="$A $c" REFITS="$specs" \
             sbatch --parsable --dependency=afterok:$j --array=0-$((k - 1)) "$FC_SLURM_DIR/refit_array.sbatch") || return 2
        echo "[launch] $1 $M: $n trials (job $j), $k selection/refit tasks (job $jr): $specs"
        last+=("$jr")
    done
    hpo="$R/_pools/classical_hpo.txt"; ref="$R/_pools/classical_refits.txt"
    : > "$hpo"; : > "$ref"
    for M in $FC_CLASSICAL_METHODS; do
        cfg=forecasting/configs/$M.yaml; c=$(_fc_content "$M")
        n=$(fc_n_trials "$cfg") || return 2
        { [ "$MODE" = defaults ] || [ "$MODE" = refit3 ]; } && n=1
        mkdir -p "$R/$M/logs"
        for ((k = 0; k < n; k++)); do
            echo "\$FC_PY -m forecasting.scripts.train --config $cfg --run-dir $R/$M --resume --trial-index $k $A $c >> $R/$M/logs/trial_$(printf '%03d' "$k").log 2>&1" >> "$hpo"
        done
        specs=$(fc_refit_specs "$M" "$cfg" "$MODE" "${FC_ESSENTIAL_ABL[$M]:-}") || return 2
        for s in $specs; do
            echo "bash $FC_SLURM_DIR/refit_one.sh $s $cfg $R/$M $A $c >> $R/$M/logs/refit_${s/:/_}.log 2>&1" >> "$ref"
        done
    done
    j=$(POOL_FILE=$hpo POOL_K=${CLASSICAL_POOL_K:-10} POOL_THREADS=4 \
        sbatch --parsable --job-name=fc-classical-hpo --array=0-$((${CLASSICAL_POOL_TASKS:-2} - 1)) \
        "$FC_SLURM_DIR/pool.sbatch") || return 2
    jr=$(POOL_FILE=$ref POOL_K=${CLASSICAL_POOL_K:-10} POOL_THREADS=4 \
         sbatch --parsable --job-name=fc-classical-refit --dependency=afterok:$j --array=0-0 \
         "$FC_SLURM_DIR/pool.sbatch") || return 2
    echo "[launch] $1 classical: $(grep -c . "$hpo") HPO fits (job $j), $(grep -c . "$ref") selections/refits (job $jr)"
    last+=("$jr")
    FC_LAST_JOBS=$(IFS=:; echo "${last[*]}")
    echo "[launch] $1: final jobs $FC_LAST_JOBS"
}

evaluate_setting() {  # NAME SPLIT_MANIFEST "EXTRA_EVAL_ARGS" MODE   (CPU; one report per prediction set)
    local R="$FC/runs/$P/$1/$(basename "$2" .json)" S="$2" X="${3:-}" MODE="${4:-full}" M cfg specs s d out rt cmp ref j f dep=
    f="$R/_pools/evaluate.txt"
    mkdir -p "$R/_pools"; : > "$f"
    for M in $FC_NEURAL_METHODS $FC_CLASSICAL_METHODS; do
        cfg=forecasting/configs/$M.yaml
        specs=$(fc_refit_specs "$M" "$cfg" "$MODE" "${FC_ESSENTIAL_ABL[$M]:-}") || return 2
        ref=; [[ "$M" != position_control* ]] && ref="--reference-val-pred $R/position_control/selected/val_pred.npz \
--reference-test-pred $R/position_control/selected/test_pred.npz --reference-name position_control"
        for s in $specs; do
            d=$(fc_refit_pred_dir "$R/$M" "$s")
            rt=; cmp=
            if [ "$s" = select ]; then
                out=$R/$M/report.json; rt="--runtime $d/runtime.json"
                [ "$M" != prophunter ] && cmp="--compare-val-pred $R/prophunter/selected/val_pred.npz \
--compare-test-pred $R/prophunter/selected/test_pred.npz"
            else
                out=$d/report.json
            fi
            echo "\$FC_PY -m forecasting.scripts.evaluate --profile $P --split-manifest $S $X --val-pred $d/val_pred.npz --test-pred $d/test_pred.npz $rt $ref $cmp --out $out >> ${out%.json}.log 2>&1" >> "$f"
        done
    done
    [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
    j=$(POOL_FILE=$f POOL_K=${EVAL_POOL_K:-12} POOL_THREADS=${EVAL_THREADS:-1} \
        sbatch --parsable --job-name=fc-evaluate $dep --array=0-0 -t "${EVAL_WALLTIME:-12:00:00}" \
        "$FC_SLURM_DIR/pool.sbatch") || return 2
    echo "[evaluate] $1: $(grep -c . "$f") reports in job $j"
}
