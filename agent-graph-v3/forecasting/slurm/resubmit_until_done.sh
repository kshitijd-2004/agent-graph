#!/bin/bash
# Resubmit a resumable job until it finishes -- the fallback when in-job `scontrol requeue` is not
# allowed (or not wanted).  Run it on the LOGIN node inside tmux/screen; it only waits (sbatch --wait
# polls the controller) and starts nothing itself.  One job at a time (ghx4-interactive allows one).
#
#   bash forecasting/slurm/resubmit_until_done.sh [-n MAX_SUBMISSIONS] [-s SLEEP_S] -- <sbatch args> <script.sbatch>
#   e.g. bash forecasting/slurm/resubmit_until_done.sh -n 6 -- \
#          forecasting/slurm/pilot_interactive.sbatch      # with HF_HUB_OFFLINE=1 in the environment
#
# Every submission gets FC_REQUEUE=0 (exported environment; sbatch's default --export is ALL, and an
# explicit --export must keep ALL), so jobs never requeue themselves.  Exit 99 (checkpointed,
# resumable), state TIMEOUT / PREEMPTED / NODE_FAIL -> resubmit the same command (it resumes);
# exit 0 -> done; anything else -> stop with that code.  SBATCH / SACCT override the commands (tests).
set -uo pipefail
MAX=10
SLEEP=30
while getopts "n:s:" o; do
    case "$o" in n) MAX="$OPTARG" ;; s) SLEEP="$OPTARG" ;; *) echo "usage: $0 [-n N] [-s S] -- sbatch-args" >&2; exit 2 ;; esac
done
shift $((OPTIND - 1))
[ "${1:-}" = "--" ] && shift
[ "$#" -ge 1 ] || { echo "usage: $0 [-n N] [-s S] -- <sbatch args> <script>" >&2; exit 2; }
SBATCH="${SBATCH:-sbatch}"
SACCT="${SACCT:-sacct}"
export FC_REQUEUE=0
for ((k = 1; k <= MAX; k++)); do
    out=$("$SBATCH" --parsable --wait "$@")
    rc=$?
    jid=$(printf '%s\n' "$out" | grep -Eo '^[0-9]+' | head -1)
    state=$("$SACCT" -X -n -P -j "${jid:-0}" -o State 2>/dev/null | head -1 | awk '{print $1}')
    echo "[resubmit] $(date -Is) submission $k/$MAX job ${jid:-?} exit $rc state ${state:-?}"
    case "$rc:$state" in
        0:*) echo "[resubmit] done"; exit 0 ;;
        99:*|*:TIMEOUT|*:PREEMPTED|*:NODE_FAIL) sleep "$SLEEP" ;;
        *) echo "[resubmit] not resumable (exit $rc, state ${state:-?}); stopping" >&2; exit "$rc" ;;
    esac
done
echo "[resubmit] $MAX submissions used; not finished" >&2
exit 99
