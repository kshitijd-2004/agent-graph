#!/bin/bash
#SBATCH --job-name=fc-packtest
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=110G
#SBATCH --time=00:30:00   # override with sbatch -t for shorter follow-ups
#SBATCH --chdir=/u/kdhande/agent-graph/agent-graph-v3
#SBATCH --output=/work/nvme/biha/kdhande_forecasting/logs/%x-%j.out
# GPU packing test + exact OOM-fallback check + checkpoint/resume check (approved 2026-12-14, sec. 10; <= 1 SU:
# 30 min at 2 SU/h).  PROVISIONAL; pilot-sample cache; no selection, no test prediction (scripts/packing_test.py).
#   PACK_OUT=... PACK_CACHE=... PACK_SPLITS=... PACK_CONTENT=... HF_HUB_OFFLINE=1 sbatch forecasting/slurm/packing_test_interactive.sbatch
set -uo pipefail
source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
fc_preflight
"$FC_PY" -B -m forecasting.scripts.packing_test --out "$PACK_OUT" --profile "${PACK_PROFILE:-trcv2_provisional}" \
    --cache-dir "$PACK_CACHE" --split-manifest "$PACK_SPLITS" --content-config "$PACK_CONTENT" \
    --epochs "${PACK_EPOCHS:-6}" --threads "${PACK_THREADS:-16}" --budget-seconds "${PACK_BUDGET:-1380}" \
    --phases "${PACK_PHASES:-solo,pack4,mixed,oom,resume}"
rc=$?
echo "[packing_test] exit $rc"
exit $rc
