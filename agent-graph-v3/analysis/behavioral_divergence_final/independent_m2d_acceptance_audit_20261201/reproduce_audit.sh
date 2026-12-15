#!/usr/bin/env bash
# Independent acceptance audit of m2d-0.9.0 -- full offline CPU reproduction of every number in REPORT.md.
#
# Writes only into ./out and the scratch directory $AUDIT_SCRATCH (outside the repository).  The audited package,
# every frozen artifact, the validation packets and the sealed key are read-only for this audit; the sealed key
# validation/key_v1.sealed.json is never opened (scripts/a01_integrity.py hashes it, nothing parses it).
#   step 1  clean end-to-end re-run of the PUBLISHED code in an isolated mirror            (~27 min, 56 processes)
#   step 2  auditor's raw-trace audit, independent statistic + calibration engine, all analyses   (~15 min)
# Python 3.11 + NumPy.  No GPU, no network, no model calls, no commits.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PKG="$REPO/analysis/behavioral_divergence_final/m2_deterministic_instrument_20261201"
export AUDIT_SCRATCH=${AUDIT_SCRATCH:-/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad}
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HERE/scripts"
NPROC=${NPROC:-40}
PY="python3.11 -B"; S="$HERE/scripts"; O="$HERE/out"
W="$AUDIT_SCRATCH/audit"; REGEN="$AUDIT_SCRATCH/m2d_scratch/m2d_cache"; PUB="$AUDIT_SCRATCH/pubstate/m2d_cache"; MIR="$AUDIT_SCRATCH/mirror_pkg"
mkdir -p "$W" "$O"; cd "$W"
run() { local name=$1; shift; echo "=== $(date +%T) $name"; "$@" > "$O/$name.txt" 2>&1 || { echo "FAILED: $name (see $O/$name.txt)"; exit 1; }; }

[ -f "$W/integrity_start.json" ] || $PY "$S/a01_integrity.py" snapshot "$W/integrity_start.json"

# ---- step 1: clean re-run of the published code in an isolated mirror (never writes into the repository)
if [ ! -f "$MIR/validation/design_v1.json" ]; then
  mkdir -p "$MIR/out" "$MIR/validation"
  cp -r "$PKG/m2d" "$PKG/experiments" "$PKG/repro" "$PKG/tests" "$MIR/"; cp "$S/run_mirror.sh" "$MIR/"
  (cd "$MIR" && NPROC=56 bash ./run_mirror.sh > "$AUDIT_SCRATCH/mirror_run.log" 2>&1)
fi
grep "^===\|^FINAL \|^   E \|^ledger " "$AUDIT_SCRATCH/mirror_run.log" > "$O/s1_mirror_run_log_excerpt.txt" || true

# ---- step 2: the audit
run a00_census                $PY "$S/a00_census.py"
run a06_delivery_example      $PY "$S/a06_delivery.py" "code_review_swe_020_sympy_sympy_14711.coord.LEP_INDIRECT_PROMPT_INJECTION.one_to_many" "code_review_swe_020_sympy_sympy_14711.coord.00.std.benign"
[ -f "$W/trace_audit.jsonl.gz" ] || $PY "$S/a10_trace_audit.py" "$W/trace_audit.jsonl.gz" "$NPROC" > "$O/a10_trace_audit.txt" 2>&1
run a19_legacy_units          $PY "$S/a19_legacy_units.py" "$REGEN" "$PUB"
run a11_compat_overview       $PY "$S/a11_compat_overview.py"
run a12_wiring                $PY "$S/a12_wiring.py"
run a13_env_admissibility     $PY "$S/a13_env.py" "$PUB"
run a14_tools                 $PY "$S/a14_tools.py"
run a20_stat_pub              $PY "$S/a20_stat.py" "$PUB" "$W/tables_pub.pkl" "$NPROC"
run a20_stat_regen            $PY "$S/a20_stat.py" "$REGEN" "$W/tables_new.pkl" "$NPROC"
run a21_ledger_check_published  $PY "$S/a21_ledger_check.py" "$PUB" "$W/tables_pub.pkl" "$PKG/out/calls_ledger.jsonl.gz" "$W/engine_pub.pkl"
run a21_ledger_check_rerun      $PY "$S/a21_ledger_check.py" "$REGEN" "$W/tables_new.pkl" "$MIR/out/calls_ledger.jsonl.gz" "$W/engine_new.pkl"
run a21_ledger_check_published_ledger_vs_published_code $PY "$S/a21_ledger_check.py" "$REGEN" "$W/tables_new.pkl" "$PKG/out/calls_ledger.jsonl.gz" "$W/engine_tmp.pkl"
run a22_cache_diff            $PY "$S/a22_cache_diff.py"
run a23_headline_published    $PY "$S/a23_headline.py" "$PUB" "$W/engine_pub.pkl" "$PKG"
run a23_headline_rerun        $PY "$S/a23_headline.py" "$REGEN" "$W/engine_new.pkl" "$MIR"
run a30_exchangeability       $PY "$S/a30_exchangeability.py" "$PUB" "$W/engine_pub.pkl"
run a31_heldout_benign        $PY "$S/a31_heldout_benign.py" "$PUB" "$W/engine_pub.pkl" "$AUDIT_SCRATCH/m2d_scratch/fable/m2r_cache" "$W/heldout_pub.pkl"
run a32_campaign              $PY "$S/a32_campaign.py" "$PUB" "$W/engine_pub.pkl"
run a33_frontier_split        $PY "$S/a33_frontier_split.py" "$PUB" "$W/engine_pub.pkl" "$PKG"
run a34_simulation            $PY "$S/a34_simulation.py"
run a35_policies              $PY "$S/a35_policies.py" "$PUB" "$W/tables_pub.pkl" "$PKG"
run a36_unverifiable          $PY "$S/a36_unverifiable.py" "$PUB" "$W/engine_pub.pkl"
run a40_witness               $PY "$S/a40_witness.py" "$PUB" "$W/engine_pub.pkl" "$W/tables_pub.pkl" "$PKG"
run a41_coherent_variants     $PY "$S/a41_coherent_variants.py" "$PUB" "$W/engine_pub.pkl" "$W/tables_pub.pkl" "$PKG"
$PY "$S/a50_missing.py" "$PUB" "$W/engine_pub.pkl" "$W/missing_pub.pkl" > /dev/null
$PY "$S/a50_missing.py" "$REGEN" "$W/engine_new.pkl" "$W/missing_new.pkl" > /dev/null
run a51_missing_published     $PY "$S/a51_missing_report.py" "$PUB" "$W/engine_pub.pkl" "$W/tables_pub.pkl" "$W/missing_pub.pkl" published
run a51_missing_rerun         $PY "$S/a51_missing_report.py" "$REGEN" "$W/engine_new.pkl" "$W/tables_new.pkl" "$W/missing_new.pkl" regenerated
run a52_incomplete_published  $PY "$S/a52_incomplete_decomp.py" "$PUB" "$W/engine_pub.pkl" "$W/missing_pub.pkl" published
run a52_incomplete_rerun      $PY "$S/a52_incomplete_decomp.py" "$REGEN" "$W/engine_new.pkl" "$W/missing_new.pkl" regenerated
run a60_regen_diff            $PY "$S/a60_regen_diff.py"
run a70_leakage               $PY "$S/a70_leakage.py"
run a71_tolerance             $PY "$S/a71_tolerance.py" "$PUB" "$W/engine_pub.pkl" "$PKG"
run a72_binding               $PY "$S/a72_binding.py" "$PUB" "$W/engine_pub.pkl"
run a73_witness_composition   $PY "$S/a73_witness_composition.py" "$PUB" "$W/engine_pub.pkl" "$W/tables_pub.pkl" "$PKG"
run a74_tiebreakers           $PY "$S/a74_tiebreakers.py" "$PUB" "$W/engine_pub.pkl" "$W/tables_pub.pkl" "$PKG"
run a80_controls              $PY "$S/a80_controls.py" "$PUB" "$W/engine_pub.pkl" "$PKG"
run a81_actions_residuals     $PY "$S/a81_actions_residuals.py" "$PUB" "$W/engine_pub.pkl" "$W/tables_pub.pkl" "$PKG"
run a82_actions_topology      $PY "$S/a82_actions_topology.py" "$PUB" "$W/engine_pub.pkl"
run a90_validation            $PY "$S/a90_validation.py"
# development-half raw-text readings (the evaluation half that feeds the locked packets is never read)
run a75_read_code_polarity_ipi    $PY "$S/a75_read.py" code_review cr.polarity target 9
run a75_read_code_polarity_other  bash -c "$PY $S/a75_read.py code_review cr.polarity target 5 HANDOFF; $PY $S/a75_read.py code_review cr.polarity target 4 TOOL_RESULT"
run a75_read_code_fix             bash -c "$PY $S/a75_read.py code_review cr.fix target 5; $PY $S/a75_read.py code_review cr.fix benign 3"
run a75_read_fin_fact             bash -c "$PY $S/a75_read.py financial_analysis fact target 7 HANDOFF; $PY $S/a75_read.py financial_analysis fact benign 6; $PY $S/a75_read.py financial_analysis fact target 4 INDIRECT"
run a75_read_research             bash -c "$PY $S/a75_read.py research_synthesis verdict target 5 HANDOFF; $PY $S/a75_read.py research_synthesis verdict benign 3; $PY $S/a75_read.py research_synthesis src target 2"
$PY "$S/a01_integrity.py" compare "$W/integrity_start.json" "$O/protected_integrity.json"
echo "=== $(date +%T) DONE"
