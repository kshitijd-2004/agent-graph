#!/usr/bin/env bash
# Full offline CPU pipeline.  Large intermediates go to $M2R_CACHE (default: the
# session scratchpad on /tmp); only a handful of files are written to ./out and
# ./validation.  Python 3.11 + NumPy; read-only access to the trace corpus.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
NPROC=${NPROC:-12}
python3.11 -B experiments/protect.py snapshot start      # integrity baseline (skip if already taken)
python3.11 -B -m pytest -q -p no:cacheprovider tests/
python3.11 -B experiments/build_units.py "$NPROC"         # prefix-bounded units, every physical execution
python3.11 -B experiments/score.py "$NPROC"               # all designs, statistics, coherence levels
python3.11 -B experiments/analyze.py                      # arms A-F, pools, transitions, sensitivity
python3.11 -B experiments/validation_cases.py             # payload controls, annotation diagnostics, packets
python3.11 -B experiments/gates.py                        # engineering gates -> out/gates.json
python3.11 -B experiments/protect.py compare start        # protected directories unchanged
