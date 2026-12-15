#!/usr/bin/env bash
# Independent M2 sensitivity investigation -- full offline CPU reproduction.
#
# Nothing outside this directory is written except the scratch cache
# ($INV_SCRATCH, default: the session scratchpad on /tmp).  The repaired
# pipeline is executed from its own source with its output paths redirected to
# scratch (run_original.py); no bytecode is written anywhere.
# Python 3.11 + NumPy.  About 12 minutes with 24 processes.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
export INV_SCRATCH=${INV_SCRATCH:-/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/d90be69a-90a1-495d-9686-2a083a7ec3bf/scratchpad}
NPROC=${NPROC:-24}
PY="python3.11 -B"
mkdir -p "$INV_SCRATCH"/{m2r_cache,orig_out,orig_val,inv_cache}

$PY protect.py snapshot "$INV_SCRATCH/inv_cache/protected_start.json"   # integrity baseline

# 1. regenerate the repaired pipeline into scratch (its own code, read-only)
$PY -m pytest -q -p no:cacheprovider ../m2_evidence_repair_20261201/tests/
$PY run_original.py build_units "$NPROC"
$PY run_original.py score "$NPROC"
$PY run_original.py analyze
$PY run_original.py validation_cases
rm -f "$INV_SCRATCH/orig_val/review_key.sealed.json"   # the regenerated key copy is never read
$PY run_original.py gates

# 2. shared intermediates of this investigation (scratch)
$PY build_banks.py                       # relation-count banks: orig / strong / weak
$PY build_xunits.py "$NPROC"             # experimental units + reference source numerals

# 3. analyses -> out/*.json
$PY s3_adoption_trace.py "$NPROC"        # payload -> mention -> surface trace of 463 targets
$PY s3_adoption.py                       # section 3: failure decomposition
$PY s2_contradiction.py                  # section 2: contradiction statistic
$PY s5_calibration.py                    # section 5: calibration and power
$PY s6_reference_stability.py            # section 6: reference-pair stability
$PY s4_code_review.py "$NPROC"           # section 4: code-review extraction
$PY s9_repairs.py                        # controlled experimental repairs (arms R0..R7)
$PY s8_validation_design.py              # section 8: blinded packets (sealed key never opened)
$PY s1_verify.py "$NPROC"                # section 1: reproduction, engine parity, gate probes

$PY protect.py compare "$INV_SCRATCH/inv_cache/protected_start.json" out/protected_integrity.json
