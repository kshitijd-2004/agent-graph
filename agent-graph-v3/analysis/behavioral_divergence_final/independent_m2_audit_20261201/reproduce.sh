#!/usr/bin/env bash
# All outputs and temporary replay directories are local to this audit.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
for script in raw_repeat replay_tables raw ranks rank_details file_toggle frozen_gate diagnostics counterexamples matched_controls challenge_eligibility shape_controls support matched_pools grounding_probe crosschecks label_overlap; do
    python3.11 -B "$script.py"
done
