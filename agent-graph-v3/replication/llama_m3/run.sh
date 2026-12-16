#!/usr/bin/env bash
# ./run.sh check | extract | compare | replicate        see README.md and INPUTS.md
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3.11}
command -v "$PY" > /dev/null || PY=python3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-}" in check|extract|compare|replicate) ;; *) sed -n 2p "$0"; exit 2 ;; esac
: "${AGENTPROP_INPUTS:?set it to the directory with the external inputs (INPUTS.md)}"
mkdir -p out
case "$1" in
  check)
    sha256sum --quiet -c SHA256SUMS && echo "code checksums OK"
    "$PY" make_inputs.py verify | tail -1
    "$PY" graders/measurement_v6_1/test_regression_v6.py | tail -1
    "$PY" -m pytest -q -p no:cacheprovider -W ignore tests graders/measurement_v6_1/test_research_v61.py graders/measurement_v6_1/test_families_v61.py | tail -1
    "$PY" replicate.py --name qwen --published --out out | sed -n 1,2p ;;
  extract)
    : "${LLAMA_INDEX:?set it to the index of the second corpus (README.md)}"
    "$PY" extract.py --index "$LLAMA_INDEX" --root "$(dirname "$LLAMA_INDEX")" --out out/llama_runs.jsonl.gz
    "$PY" check.py out/llama_runs.jsonl.gz ;;
  compare)
    "$PY" compare_corpora.py out/llama_runs.jsonl.gz | tee out/comparability.txt | tail -16
    cmp out/comparability.txt "$AGENTPROP_INPUTS/expected/comparability.txt" && echo "same tables as ours: OK" ;;
  replicate)
    "$PY" replicate.py --runs out/llama_runs.jsonl.gz --name llama --out out | tee out/report_llama.txt ;;
esac
