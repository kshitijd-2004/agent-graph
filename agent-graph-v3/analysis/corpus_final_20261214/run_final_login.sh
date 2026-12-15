#!/usr/bin/env bash
# Final-corpus measurement recompute on the LOGIN NODE (author, 2026-12-14: no new GPU job; reuse the existing CPU
# resources, verify capacity, adjust parallelism).  Same stages / commands / validations as run_final.sbatch
# (the 2026-12-02 approach), with:
#   * one chain, every stage SEQUENTIAL (S2 and S6 no longer concurrent), nice 19 + ionice best-effort 7;
#   * W worker processes per parallel stage (default 6; per-user login cgroup = 16 CPUs / 16 GiB shared with the
#     interactive sessions);
#   * a cgroup memory sampler (anon bytes every 5 s -> $B/logs/mem.tsv; per-stage peak in $B/logs/stage_peaks.tsv);
#   * a start gate (a stage starts only when cgroup anon < START_GATE_GB) and a safety valve (anon > KILL_GB ->
#     the running stage's process group is terminated; the chain stops and resumes later from its stamps).
# usage: nohup setsid bash run_final_login.sh > logs/login_run.log 2>&1 &
#        W=4 KILL_GB=11 bash run_final_login.sh     (tighter)
set -euo pipefail
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
W=${W:-6}; START_GATE_GB=${START_GATE_GB:-6}; KILL_GB=${KILL_GB:-12.5}
R=/u/kdhande/agent-graph/agent-graph-v3
I=$R/analysis/trc_v2_rerun/integration_20261202
CF=$R/analysis/corpus_final_20261214
FINAL=/work/nvme/biha/kdhande_corpus_final_20261214
B=${RECOMPUTE_BASE:-/work/nvme/biha/kdhande_final_recompute_20261214}
M=$B/mirror_new/agent-graph-v3
CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice
PY="nice -n 19 ionice -c 2 -n 7 python3.11 -B"
mkdir -p "$B/stamps" "$B/logs" "$CF/out"
anon_gb() { awk '$1=="anon"{printf "%.2f", $2/2^30}' "$CG/memory.stat"; }
( while true; do printf '%s\t%s\n' "$(date +%T)" "$(anon_gb)" >> "$B/logs/mem.tsv"; sleep 5; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
stage() {  # stage <name> <command...>
  local n=$1; shift
  if [ -e "$B/stamps/$n.done" ]; then echo "[$(date +%T)] skip $n (stamped)"; return; fi
  while awk -v a="$(anon_gb)" -v g="$START_GATE_GB" 'BEGIN{exit !(a>g)}'; do
    echo "[$(date +%T)] gate: cgroup anon $(anon_gb) GB > $START_GATE_GB GB, waiting"; sleep 60; done
  echo "[$(date +%T)] start $n (W=$W, anon $(anon_gb) GB)"
  setsid -w bash -c '"$@"' _ "$@" > "$B/logs/$n.log" 2>&1 &
  local pid=$! peak=0 killed=0
  while kill -0 $pid 2>/dev/null; do
    a=$(anon_gb); peak=$(awk -v a="$a" -v p="$peak" 'BEGIN{print (a>p)?a:p}')
    if awk -v a="$a" -v k="$KILL_GB" 'BEGIN{exit !(a>k)}'; then
      echo "[$(date +%T)] SAFETY VALVE: anon $a GB > $KILL_GB GB -> terminating $n"; kill -TERM -- -$pid 2>/dev/null || true
      killed=1; sleep 10; kill -KILL -- -$pid 2>/dev/null || true; fi
    sleep 5
  done
  wait $pid; rc=$?
  printf '%s\t%s\t%s\t%s\n' "$n" "$peak" "$rc" "$(date +%T)" >> "$B/logs/stage_peaks.tsv"
  if [ $rc -ne 0 ] || [ $killed -eq 1 ]; then echo "[$(date +%T)] FAILED $n rc=$rc killed=$killed (log $B/logs/$n.log)"; tail -15 "$B/logs/$n.log"; exit 1; fi
  date -Is > "$B/stamps/$n.done"; echo "[$(date +%T)] done  $n (peak anon $peak GB)"
}
set +e  # stage() handles return codes itself
echo "host $(hostname)  cgroup cpu.max $(cat $CG/cpu.max)  mem.max $(( $(cat $CG/memory.max)/2**30 ))G  W=$W"
python3.11 -c "import json;g=json.load(open('$FINAL/GATES.json'));assert g['all_pass'],g['gates']" || { echo "corpus gates not passed"; exit 1; }

b30() {
  set -e
  mkdir -p "$B/corpus/staged/merged/traces"
  ( cd "$FINAL/traces" && for f in *; do [ -e "$B/corpus/staged/merged/traces/$f" ] || ln -s "$FINAL/traces/$f" "$B/corpus/staged/merged/traces/$f"; done )
  rm -rf "$B/mirror_new"
  TRCV2_BASE=$B nice -n 19 bash $I/r30_build_mirror.sh new
  OLD=/work/nvme/biha/kdhande_trcv2_20261202/mirror_new/agent-graph-v3
  for d in analysis/measurement_validation/scripts analysis/downstream_propagation_corrected analysis/measurement_v6 \
           analysis/behavioral_divergence_final/calibrated_production analysis/behavioral_divergence_final/calibration_v3 \
           analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201 analysis/operational_impact_v44 scripts benchmark; do
    diff -r -q -x '__pycache__' -x 'out*' -x '*.jsonl' -x '*.json' -x '*.gz' -x 'final' -x 'cache*' \
      "$OLD/$d" "$B/mirror_new/agent-graph-v3/$d" | sed "s#$OLD#OLD#g; s#$B/mirror_new/agent-graph-v3#NEW#g" || true
  done > "$CF/out/b30_code_diff_vs_20261202.txt"
}
export -f b30; export B I CF FINAL PY
stage b30_mirror b30
cd "$M"
stage s1_index  $PY analysis/measurement_validation/scripts/build_index.py --force
stage s1_cmp    cmp "$M/analysis/measurement_validation/.cache/trace_index.jsonl" "$FINAL/trace_index.jsonl"
stage s2 $PY -m scripts.analyze_baseline_deviation_v41 --source analysis/consolidated_20261121_bnd_v41/staged/merged \
   --output analysis/consolidated_20261121_bnd_v41/bnd_v41_run --spec-root analysis/bnd_v41_cw_swe200_provisional/specroot \
   --v4-dir analysis/full_production_baseline_deviation_v4 --ledger-dir analysis/full_production_id_trc_v2 --workers $W
stage s6 $PY -m scripts.analyze_baseline_deviation_v44 --source analysis/consolidated_20261121_bnd_v41/staged/merged \
   --spec-root analysis/bnd_v41_cw_swe200_provisional/specroot --v4-dir analysis/full_production_baseline_deviation_v4 \
   --v43-dir analysis/full_production_baseline_deviation_v43 --ledger-dir analysis/full_production_id_trc_v2 \
   --output analysis/full_production_baseline_deviation_v44 --workers $W
C=$M/analysis/consolidated_20261121_bnd_v41
stage s3 env DP_LEDGER=$C/bnd_v41_run/bnd_v41_per_trace.jsonl DP_STAGED=$C/staged/merged/traces \
   DP_SPECROOT=$M/analysis/bnd_v41_cw_swe200_provisional/specroot DP_OUTDIR=$C/downstream_results \
   $PY analysis/downstream_propagation_corrected/analyze_downstream.py
stage s4 $PY analysis/measurement_v6/run_pipeline.py
stage s4_splice $PY $CF/b41_splice_s4_final.py "$M" "$CF/out/duplicate_evidence.json" "$CF/out/b41_s4_splice.json"
stage s5_ledger $PY analysis/behavioral_divergence_final/calibrated_production/build_ledger.py
stage s5_benign $PY analysis/behavioral_divergence_final/calibrated_production/benign_baseline.py
stage s7 bash -c "cd $B && $PY $I/r50_ckpt_parallel.py $M --procs $W"
stage r45_anchors $PY $I/r45_patch_anchors.py "$M" "$CF/out/b45_anchor_patches.diff"
CAL=$M/analysis/behavioral_divergence_final/calibration_v3
stage s8 $PY $CAL/compute_production_v44.py
stage s10 $PY $CAL/final_v44.py
stage s11 $PY $CAL/observed_degradation_v44.py
D=$M/analysis/operational_impact_v44
stage s12 bash -c "$PY $D/extraction/extract_operational.py; $PY $D/extraction/annotate_runtime_trust.py; $PY $D/aggregate_operational.py; $PY $D/extract_mechanisms.py; true"
P=$M/analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201
for r in run1 run2; do
  stage m2d_$r bash -c "rm -rf $B/m2d_$r && mkdir -p $B/m2d_$r && cd $P && M2D_REPO=$M M2D_SCRATCH=$B/m2d_$r M2D_SKIP_REFERENCE=1 NPROC=$W nice -n 19 ionice -c 2 -n 7 bash reproduce.sh"
done
stage m2d_freeze_check bash -c "cd $P && $PY repro/freeze_check.py $B/m2d_run1 $B/m2d_run2 $CF/out/m2d_freeze_check.json"
PE=$CAL/out_v44/final/per_execution_v44.jsonl
M2OUT=$B/m2d_run1/out
stage r70_controls bash -c "cd $B && $PY $I/r70_controls.py $M $CF/out/controls_final.json"
stage r80_summary bash -c "cd $I && $PY r80_summary.py $PE $M2OUT $CF/out/controls_final.json $CF/out/updated_numbers_final.json"
stage b70_ms env REACH_PROCS=$W $PY $CF/b70_manuscript_stats.py "$PE" "$M2OUT" "$FINAL/trace_index.jsonl" "$M" "$CF/out/ms_final"
stage b80_venn $PY $CF/b80_venn.py "$CF/out/ms_final/joined_executions.jsonl.gz" "$CF/out/venn_final.json"
echo "[$(date +%T)] ALL STAGES DONE"
