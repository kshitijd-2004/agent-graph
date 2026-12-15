#!/usr/bin/env bash
# Post-freeze CPU chain on the LOGIN NODE (author rule 2026-12-14: no GPU-billed job for CPU-only work; one throttled
# chain, nice 19 + ionice best-effort 7; per-user cgroup 16 CPUs / 16 GiB shared with the interactive sessions).
# Stage wrapper copied from analysis/corpus_final_20261214/run_final_login.sh (tested there): cgroup anon-memory
# sampler, start gate, safety valve that terminates the running stage's process group, stamps for resume.
#
# Order:
#   M2 read-only exports of the frozen run, then the forecasting rebuild, then the M2 known-answer run, then the
#   locked packet draws.  Every M2 step is read-only on the frozen run and mirror (analysis package
#   m2_automated_validation_20261214).
#   v_sources  v_decisions  v_sensitivity                               M2 exports
#   fc_export  fc_strata  fc_cache  fc_splits  fc_evidence  fc_observable_lep  fc_audit_observation   rebuild + checks
#   v_controls  v_mirror  v_k4_run  v_k4_score  v_known_packets  v_k4_results                         K4 (M2 known answers)
#   v_draw_v3  v_draw_pilot                                             locked reader samples
#   fc_embed_collect  fc_embed_status                                   embedding texts (the GPU embed job is separate)
# usage:  nohup setsid bash forecasting/slurm/final_login_chain.sh > $FC/final_chain/chain.log 2>&1 &
#         ONLY="fc_cache fc_splits" bash ...     (run a subset; stamped stages are skipped)
set -euo pipefail
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
       MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 FORECASTING_ALLOW_LOGIN_NODE=1
W=${W:-4}; START_GATE_GB=${START_GATE_GB:-6}; KILL_GB=${KILL_GB:-11}
R=/u/kdhande/agent-graph/agent-graph-v3
FC=/work/nvme/biha/kdhande_forecasting
V=$R/analysis/behavioral_divergence_final/m2_automated_validation_20261214
VO=/work/nvme/biha/kdhande_m2_validation_20261214/final
CF=$R/analysis/corpus_final_20261214
B=/work/nvme/biha/kdhande_final_recompute_20261214
M=$B/mirror_new/agent-graph-v3
P=$M/analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201
RUN1=$B/m2d_run1
FREEZE=$CF/out/m2d_freeze_check.json
INDEX=/work/nvme/biha/kdhande_corpus_final_20261214/trace_index.jsonl
K4M=$VO/k4_mirror/agent-graph-v3
K4P=$K4M/analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201
SPL=$FC/scratch/splits/final/in_distribution__seed0.json
CH=$FC/final_chain
CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice
NI="nice -n 19 ionice -c 2 -n 7"
# PYTHONNOUSERSITE only for the venv: the frozen m2d runs used python3.11 with the user site (numpy lives there)
FPY="$NI env PYTHONNOUSERSITE=1 $FC/venv/bin/python -B"
MPY="$NI python3.11 -B"
FROZEN="env M2D_REPO=$M M2D_SCRATCH=$RUN1 M2D_OUT=$RUN1/out"
mkdir -p "$CH/stamps" "$CH/logs" "$VO/salts"

# ---- preconditions: the corpus session's chain finished and the instrument is frozen (run1 = run2)
grep -q "ALL STAGES DONE" "$CF/logs/login_run.log" || { echo "corpus chain not finished (no ALL STAGES DONE)"; exit 2; }
python3.11 -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d.get('identical') is True else 1)" "$FREEZE" \
  || { echo "freeze check not identical: $FREEZE"; exit 2; }

anon_gb() { awk '$1=="anon"{printf "%.2f", $2/2^30}' "$CG/memory.stat"; }
( while true; do printf '%s\t%s\n' "$(date +%T)" "$(anon_gb)" >> "$CH/logs/mem.tsv"; sleep 5; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
stage() {  # stage <name> <command...>
  local n=$1; shift
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $n "* ]]; then return; fi
  if [ -e "$CH/stamps/$n.done" ]; then echo "[$(date +%T)] skip $n (stamped)"; return; fi
  while awk -v a="$(anon_gb)" -v g="$START_GATE_GB" 'BEGIN{exit !(a>g)}'; do
    echo "[$(date +%T)] gate: cgroup anon $(anon_gb) GB > $START_GATE_GB GB, waiting"; sleep 60; done
  echo "[$(date +%T)] start $n (anon $(anon_gb) GB)"
  setsid -w bash -c '"$@"' _ "$@" > "$CH/logs/$n.log" 2>&1 &
  local pid=$! peak=0 killed=0
  while kill -0 $pid 2>/dev/null; do
    a=$(anon_gb); peak=$(awk -v a="$a" -v p="$peak" 'BEGIN{print (a>p)?a:p}')
    if awk -v a="$a" -v k="$KILL_GB" 'BEGIN{exit !(a>k)}'; then
      echo "[$(date +%T)] SAFETY VALVE: anon $a GB > $KILL_GB GB -> terminating $n"; kill -TERM -- -$pid 2>/dev/null || true
      killed=1; sleep 10; kill -KILL -- -$pid 2>/dev/null || true; fi
    sleep 5
  done
  wait $pid; rc=$?
  printf '%s\t%s\t%s\t%s\n' "$n" "$peak" "$rc" "$(date +%T)" >> "$CH/logs/stage_peaks.tsv"
  if [ $rc -ne 0 ] || [ $killed -eq 1 ]; then echo "[$(date +%T)] FAILED $n rc=$rc killed=$killed (log $CH/logs/$n.log)"; tail -15 "$CH/logs/$n.log"; exit 1; fi
  date -Is > "$CH/stamps/$n.done"; echo "[$(date +%T)] done  $n (peak anon $peak GB)"
}
salt() { [ -s "$VO/salts/$1.txt" ] || python3.11 -c "import secrets;print(secrets.token_hex(16))" > "$VO/salts/$1.txt"; cat "$VO/salts/$1.txt"; }
set +e
echo "host $(hostname)  cgroup cpu.max $(cat $CG/cpu.max)  mem.max $(( $(cat $CG/memory.max)/2**30 ))G  W=$W  $(date -Is)"
cd "$R"

# ---- M2: read-only exports of the frozen run (seconds each)
stage v_sources     $FROZEN $MPY "$V/m2ctx/sources.py" --pkg "$P" --out "$VO/sources.json"
stage v_decisions   $FROZEN $MPY "$V/m2ctx/score_controls.py" export --pkg "$P" --out "$VO/decisions_frozen.jsonl.gz"
stage v_sensitivity $FROZEN $MPY "$V/m2ctx/sensitivity.py" --pkg "$P" --frozen-out "$RUN1/out" --out "$VO/sensitivity"

# ---- forecasting rebuild (profile final) and checks
stage fc_export     $FPY -m forecasting.labels.export_benign_pseudotargets --pkg "$P" --scratch "$RUN1" --repo "$M" \
                        --out-dir "$FC/labels/final" --time-budget 36000
stage fc_strata     $FPY -m forecasting.scripts.confound_audit --profile final --all --out-dir "$FC/scratch/confounds/final" \
                        --strata-only --write-strata "$FC/scratch/confounds/final/strata.jsonl"
stage fc_cache      $FPY -m forecasting.scripts.build_dataset --profile final
stage fc_splits     $FPY -m forecasting.scripts.make_splits --profile final --strata-table "$FC/scratch/confounds/final/strata.jsonl"
stage fc_evidence   $FPY -m forecasting.scripts.evidence_overlap --profile final --out "$FC/scratch/evidence/final"
stage fc_observable_lep $FPY -m forecasting.scripts.observable_lep --profile final --split-manifest "$SPL" \
                        --out "$FC/scratch/observable_lep/final" --n-jobs "$W"
stage fc_audit_observation $FPY -m forecasting.scripts.audit_observation --index "$INDEX" \
                        --out "$FC/scratch/audit/final_observation.json"

# ---- M2 on the known answers (K4)
stage v_test_fixtures python3.11 -c "import json,sys;m=json.load(open(sys.argv[1]));open(sys.argv[2],'w').write(''.join(f+'\n' for f,s in sorted(m['fixture_split'].items()) if s=='test'))" \
                        "$SPL" "$VO/forecasting_test_fixtures.txt"
stage v_controls    env -C "$V" $MPY -m mav.controls --sources "$VO/sources.json" --index "$INDEX" --out "$VO/controls" \
                        --salt "$(salt controls)" --exclude-fixtures "$VO/forecasting_test_fixtures.txt"
stage v_mirror      $MPY "$V/m2ctx/mirror.py" --src-root "$M" --dst-root "$K4M" --control-rows "$VO/controls/control_index_rows.jsonl"
stage v_k4_run      env MIRROR="$K4M" SCRATCH="$VO/k4_run" NPROC="$W" bash "$V/slurm/k4_mirror.sh"
stage v_k4_score    env M2D_REPO="$K4M" M2D_SCRATCH="$VO/k4_run" M2D_OUT="$VO/k4_run/out" $MPY "$V/m2ctx/score_controls.py" score \
                        --pkg "$K4P" --manifest "$VO/controls/controls_manifest.json" --frozen-decisions "$VO/decisions_frozen.jsonl.gz" \
                        --frozen-out "$RUN1/out" --out "$VO/k4.json"
stage v_known_packets env M2D_REPO="$K4M" M2D_SCRATCH="$VO/k4_run" M2D_OUT="$VO/k4_run/out" $MPY "$V/m2ctx/packets.py" known \
                        --pkg "$K4P" --manifest "$VO/controls/controls_manifest.json" --k4 "$VO/k4.json" --salt "$(salt packets)" \
                        --out "$VO/known"
stage v_k4_results  bash -c "cd '$V' && $MPY -m mav.score known --key '$VO/known/key_known.json' --k4 '$VO/k4.json' --subset all \
                        --out '$VO/k4_results_all.json' && $MPY -m mav.score known --key '$VO/known/key_known.json' --k4 '$VO/k4.json' \
                        --subset k1_qual --out '$VO/k4_results_k1_qual.json'"

# ---- locked reader samples (evaluation half v3; development-half pilot)
stage v_draw_v3     $FROZEN $MPY "$V/m2ctx/packets.py" draw --pkg "$P" --frozen-out "$RUN1/out" --freeze-check "$FREEZE" \
                        --tag v3 --half 1 --out "$VO/v3"
stage v_draw_pilot  $FROZEN $MPY "$V/m2ctx/packets.py" draw --pkg "$P" --frozen-out "$RUN1/out" --freeze-check "$FREEZE" \
                        --tag pilot --half 0 --out "$VO/pilot"

# ---- embedding texts of the final corpus (CPU / I-O); the embed stage itself is a GPU job
stage fc_embed_collect $FPY -m forecasting.scripts.embed_events --config forecasting/configs/embed/qwen3_embedding_0.6b_final.yaml --stage collect
stage fc_embed_status  $FPY -m forecasting.scripts.embed_events --config forecasting/configs/embed/qwen3_embedding_0.6b_final.yaml --stage status
echo "[$(date +%T)] CHAIN DONE"
