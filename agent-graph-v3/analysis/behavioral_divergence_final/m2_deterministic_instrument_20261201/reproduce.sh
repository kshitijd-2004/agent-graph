#!/usr/bin/env bash
# m2d (deterministic M2 instrument, development version) -- full offline CPU reproduction.
#
# Writes only into ./out, ./validation and the scratch cache $M2D_SCRATCH (outside the repository,
# which is at its file-count quota).  The repaired pipeline (m2_evidence_repair_20261201) and the
# independent sensitivity investigation are re-run from their own unmodified source with every
# output redirected to $M2D_SCRATCH/fable (repro/run_fable.py); no bytecode is written anywhere.
# Python 3.11 + NumPy.  About 35 minutes with 40 processes.
# The package can also run from a mirror outside the repository (export M2D_REPO=<repository root>).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
export M2D_SCRATCH=${M2D_SCRATCH:-/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/455c94b0-8cf1-45db-b365-fb78fb5ad29f/scratchpad}
NPROC=${NPROC:-40}
PY="python3.11 -B"
mkdir -p "$M2D_SCRATCH"/{fable/m2r_cache,fable/orig_out,fable/inv_cache,fable/fable_out,m2d_cache,logs}

$PY repro/protect.py snapshot "$M2D_SCRATCH/protected_start.json"        # integrity baseline

$PY -m pytest -q -p no:cacheprovider tests/

# 1. regenerate the repaired pipeline and the sensitivity investigation (their own code, outputs in scratch)
for s in build_units score; do $PY repro/run_fable.py m2r $s "$NPROC"; done
$PY repro/run_fable.py m2r analyze
$PY repro/run_fable.py m2r gates
$PY repro/run_fable.py fable build_banks
$PY repro/run_fable.py fable build_xunits "$NPROC"
$PY repro/run_fable.py fable s3_adoption_trace "$NPROC"
for s in s3_adoption s2_contradiction s5_calibration s6_reference_stability; do $PY repro/run_fable.py fable $s; done
$PY repro/run_fable.py fable s4_code_review "$NPROC"
$PY repro/run_fable.py fable s9_repairs

# 2. m2d
$PY experiments/e1_build_units.py "$NPROC"     # prefix-bounded typed units, every physical execution
$PY experiments/e2_build_banks.py "$NPROC"     # relation banks: repro (m2r + xunits), repro_artfix, m2d
$PY experiments/e0_reproduce.py                # byte identity + independent engine reproduction of R0-R7
$PY experiments/e3_controls.py "$NPROC"        # positive controls (evaluation only)
$PY experiments/e4_search.py                   # configuration search on the development half only
$PY experiments/e9_compatibility.py "$NPROC"   # campaign compatibility audit + admissibility (needed by e5-e8)
$PY experiments/e5_evaluate.py                 # final candidate, baselines, frontier, ablations, ledgers
$PY experiments/e6_diagnostics.py              # witnesses, completeness, stability, outcome, novelty, actions
$PY experiments/e7_residuals.py                # remaining-sensitivity decomposition
$PY experiments/e8_validation.py               # locked validation packets + sealed key (new salt each run)

$PY repro/protect.py compare "$M2D_SCRATCH/protected_start.json" out/protected_integrity.json
