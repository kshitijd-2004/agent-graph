#!/usr/bin/env bash
# Operational analyses on the final corpus (separate workspace; frozen mirror untouched). Login node, niced.
set -uo pipefail
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
PY="nice -n 19 ionice -c 2 -n 7 python3.11 -B"
D=/work/nvme/biha/kdhande_final_ops_20261214/agent-graph-v3/analysis/operational_impact_v44
run(){ n=$1; shift; echo "[$(date +%T)] start $n"; "$@" > /work/nvme/biha/kdhande_final_ops_20261214/logs/$n.log 2>&1; rc=$?; echo "[$(date +%T)] done $n rc=$rc"; [ $rc -eq 0 ] || { echo FAILED $n; exit 1; }; }
run extract $PY $D/extraction/extract_operational.py
run trust $PY $D/extraction/annotate_runtime_trust.py
run aggregate $PY $D/aggregate_operational.py
run mechanisms $PY $D/extract_mechanisms.py
run gen_extract $PY $D/efficiency_quality/gen_extract.py
run eq_analyze $PY $D/efficiency_quality/analyze_efficiency_quality.py
run eq_supp $PY $D/efficiency_quality/supplemental_contrasts.py
echo "OPS CHAIN DONE"
