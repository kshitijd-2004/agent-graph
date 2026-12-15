#!/usr/bin/env bash
# Clean reproducible freeze of m2d-1.0.0-rc1.
#   1. run the whole pipeline from raw inputs in a fresh empty scratch directory   (run1)
#   2. repeat it in a second fresh empty scratch directory                         (run2)
#   3. compare every scientific output byte for byte, and every stage stamp (keys and output hashes)
#   4. only if everything is identical: publish run1's outputs into ./out and write ./out/FREEZE.json
# Nothing is published when the runs disagree.
set -euo pipefail
cd "$(dirname "$0")"
BASE=${FREEZE_BASE:?set FREEZE_BASE to a scratch directory outside the repository}
NPROC=${NPROC:-48}
# A run directory must start empty.  RESUME=1 continues an interrupted run in its OWN directory: only stages
# that run built and stamped are reused (keys re-verified against the current code); this is recorded.
for r in run1 run2; do
  if [ -e "$BASE/$r" ] && [ "${RESUME:-0}" != 1 ]; then echo "refusing: $BASE/$r exists (runs must start empty)"; exit 2; fi
done
for r in run1 run2; do
  echo "=== $(date +%T) $r"
  [ -e "$BASE/$r/out/output_manifest.json" ] && { echo "   $r complete"; continue; }
  [ -e "$BASE/$r" ] && echo "resumed $(date +%FT%T)" >> "$BASE/$r.resumed"
  # the 0.9.0 reproduction (comparison table only, never part of the instrument) runs once, in run1
  SKIP=0; [ "$r" = run2 ] && SKIP=1
  M2D_SKIP_REFERENCE=$SKIP M2D_SCRATCH="$BASE/$r" NPROC=$NPROC bash reproduce.sh >> "$BASE/$r.log" 2>&1
done
python3.11 -B repro/freeze_check.py "$BASE/run1" "$BASE/run2" "$BASE/freeze_check.json"
python3.11 -B repro/freeze_check.py --publish "$BASE/run1" "$BASE/freeze_check.json" ./out
echo "=== $(date +%T) frozen"
