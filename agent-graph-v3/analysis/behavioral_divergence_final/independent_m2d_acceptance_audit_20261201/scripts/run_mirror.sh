#!/usr/bin/env bash
# Independent re-run of the published m2d pipeline in an isolated mirror (audit).  Same steps as reproduce.sh;
# every output goes to this mirror's out/ and validation/ and to the auditor's own scratch.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
export M2D_REPO=/u/kdhande/agent-graph/agent-graph-v3
export M2D_SCRATCH=/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/f654ec77-cd04-471b-82f8-7d686dfa6fa2/scratchpad/m2d_scratch
NPROC=${NPROC:-56}
PY="python3.11 -B"
mkdir -p "$M2D_SCRATCH"/{fable/m2r_cache,fable/orig_out,fable/inv_cache,fable/fable_out,m2d_cache,logs}
step() { echo "=== $(date +%T) $*"; "$@"; }
step $PY -m pytest -q -p no:cacheprovider tests/
for s in build_units score; do step $PY repro/run_fable.py m2r $s "$NPROC"; done
step $PY repro/run_fable.py m2r analyze
step $PY repro/run_fable.py m2r gates
step $PY repro/run_fable.py fable build_banks
step $PY repro/run_fable.py fable build_xunits "$NPROC"
step $PY repro/run_fable.py fable s3_adoption_trace "$NPROC"
for s in s3_adoption s2_contradiction s5_calibration s6_reference_stability; do step $PY repro/run_fable.py fable $s; done
step $PY repro/run_fable.py fable s4_code_review "$NPROC"
step $PY repro/run_fable.py fable s9_repairs
step $PY experiments/e1_build_units.py "$NPROC"
step $PY experiments/e2_build_banks.py "$NPROC"
step $PY experiments/e0_reproduce.py
step $PY experiments/e3_controls.py "$NPROC"
step $PY experiments/e4_search.py
step $PY experiments/e9_compatibility.py "$NPROC"
step $PY experiments/e5_evaluate.py
step $PY experiments/e6_diagnostics.py
step $PY experiments/e7_residuals.py
step $PY experiments/e8_validation.py     # fresh salt, mirror-only packets + key (the real sealed key is never read)
echo "=== $(date +%T) DONE"
