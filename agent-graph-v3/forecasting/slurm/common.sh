# Shared environment + time guard for every forecasting Slurm job.  Sourced, not executed.
#
#   source "${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}/forecasting/slurm/common.sh"
#
# Provides
#   FC_REPO FC_WORK FC_PY FC_LOGS                 paths (override via sbatch --export)
#   fc_preflight                                  print job info, run env/check_env.py --require-gpu
#   fc_run_guarded CMD...                         run CMD in the background, forward USR1/TERM to
#                                                 it (Slurm time guard), return CMD's exit code
#   fc_finish RC                                  requeue the job when CMD was interrupted and is
#                                                 resumable (RC == 99, or a time-guard signal
#                                                 arrived and RC != 0); otherwise exit RC
#   fc_run_pool K FILE DONE_DIR [TASK NTASKS]     run FILE's lines (one shell command each) at most K at
#                                                 a time on this allocation; resumable (DONE markers),
#                                                 shardable over an array (line i -> task i mod NTASKS)
#   fc_seconds_left                               seconds until SLURM_JOB_END_TIME (empty outside Slurm)
#   + lib.sh: fc_method_info / fc_n_trials / fc_refit_specs / fc_refit_pred_dir (configs -> run counts)
#   FC_STOP_BEFORE_END (default 420)              margin passed to the Python stages that can stop
#                                                 BEFORE starting work that would not finish
#                                                 (embed_events / pilot --stop-before-end)
#
# Time-guard protocol (every sbatch file sets  #SBATCH --signal=B:USR1@300 --requeue):
#   Slurm sends SIGUSR1 to the batch shell 300 s before the walltime.  The trap forwards it to
#   the Python process, which checkpoints at the next safe point and exits:
#     forecasting.scripts.train        -> trainer.request_stop() -> ckpt_last.pt; exit 99 expected
#     forecasting.scripts.embed_events -> finishes the current chunk; exit 99
#   fc_finish then runs `scontrol requeue $SLURM_JOB_ID`; the requeued job re-runs the same
#   command, which always carries --resume (training) or skips stored hashes (embedding).
#   FC_MAX_RESTARTS (default 20) bounds the number of requeues.
#
# Requeue on DeltaAI (read-only inspection 2026-12-02, never exercised by a submitted job):
#   JobRequeue=0 (jobs are NOT requeueable unless submitted with --requeue: every script sets it),
#   PreemptMode=REQUEUE, MaxBatchRequeue=5 (automatic requeues after launch failures),
#   ghx4-interactive QoS qos_ghx4int: MaxJobsPU=1, MaxSubmitPU=1 (a self-requeued job stays the
#   same job, so it does not exceed the limit).  Nothing found forbids `scontrol requeue` of one's
#   own batch job, but it is unverified.  Fallback that needs no requeue permission:
#   slurm/resubmit_until_done.sh (FC_REQUEUE=0; resubmits while the job exits 99 or times out).

export FC_REPO="${FC_REPO:-/u/kdhande/agent-graph/agent-graph-v3}"
export FC_WORK="${FC_WORK:-/work/nvme/biha/kdhande_forecasting}"
export FC_PY="${FC_PY:-$FC_WORK/venv/bin/python}"
export FC_LOGS="${FC_LOGS:-$FC_WORK/logs}"

export PYTHONDONTWRITEBYTECODE=1            # the repo lives on /u (inode quota)
# APPROVED N8 (2026-12-14): the torch / triton / numpy / PyG stack is a frozen copy loaded by the venv
# ($FC_WORK/pinned_site/<date>, via venv/.../zz_forecasting_pinned_site.pth); never read ~/.local in a job
export PYTHONNOUSERSITE=1
# CUDA caching allocator: expandable segments limit fragmentation (approved N7; the pilot's widest PropHunter
# point reserved 95.2 GB for 56.5 GB allocated).  No effect on numerics.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$FC_WORK/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"   # set 1 once the pinned snapshot is cached
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$FC_WORK/pip_cache}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONPATH="$FC_REPO${PYTHONPATH:+:$PYTHONPATH}"
export FC_STOP_BEFORE_END="${FC_STOP_BEFORE_END:-420}"   # > the 300 s USR1 lead + 60 s Slurm jitter
# torch >= 2.13 (user site-packages) routes some ops (bmm outer product, scatter_add, topk, norm) to Triton
# kernels compiled at first use; Triton's helper build needs Python.h, which the gh compute nodes lack, so
# every neural model failed in the 2026-12-13 pilot (job 3775157).  1 = the standard ATen CUDA kernels.
export TORCH_DISABLE_NATIVE_JIT="${TORCH_DISABLE_NATIVE_JIT:-1}"

cd "$FC_REPO" || { echo "cannot cd to $FC_REPO" >&2; exit 2; }
mkdir -p "$FC_LOGS"
source "$FC_REPO/forecasting/slurm/lib.sh"

FC_GOT_SIGNAL=""
FC_CHILDREN=()

fc_preflight() {
    echo "================================================================"
    echo "job ${SLURM_JOB_NAME:-?} id ${SLURM_JOB_ID:-?} array ${SLURM_ARRAY_JOB_ID:-}-${SLURM_ARRAY_TASK_ID:-}"
    echo "partition ${SLURM_JOB_PARTITION:-?} node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"
    echo "repo $FC_REPO @ $(git -C "$FC_REPO" rev-parse --short HEAD 2>/dev/null) (forecasting/ changes vs HEAD: $(git -C "$FC_REPO" status --porcelain -- forecasting 2>/dev/null | wc -l))"
    echo "python $FC_PY  start $(date -Is)"
    echo "================================================================"
    if [ ! -x "$FC_PY" ]; then echo "interpreter $FC_PY missing" >&2; exit 2; fi
    "$FC_PY" "$FC_REPO/forecasting/env/check_env.py" --require-gpu || {
        rc=$?; echo "check_env failed (rc=$rc): no usable GPU / missing packages" >&2; exit "$rc"; }
}

_fc_forward() {
    FC_GOT_SIGNAL="$1"
    echo "[time-guard] $(date -Is) received SIG$1, forwarding to pid(s) ${FC_CHILDREN[*]:-}"
    local p
    for p in "${FC_CHILDREN[@]}"; do kill "-$1" "$p" 2>/dev/null; done
}

# Wait for every pid in FC_CHILDREN (a trapped signal interrupts `wait` with status >128, so
# keep waiting while the child is alive); per-child codes go to FC_RCS (same order).  Combined
# code: 99 if any child returned 99 (interrupted, resumable), else the first non-zero, else 0.
_fc_wait_all() {
    local p rc out=0
    FC_RCS=()
    for p in "${FC_CHILDREN[@]}"; do
        while kill -0 "$p" 2>/dev/null; do wait "$p"; done
        wait "$p"; rc=$?
        FC_RCS+=("$rc")
        echo "[run] pid $p exit code $rc at $(date -Is)"
        if [ "$rc" -eq 99 ]; then out=99
        elif [ "$rc" -ne 0 ] && [ "$out" -eq 0 ]; then out=$rc; fi
    done
    return "$out"
}

fc_run_guarded() {
    echo "[run] $*"
    trap '_fc_forward USR1' USR1
    trap '_fc_forward TERM' TERM
    "$@" &
    FC_CHILDREN=($!)
    _fc_wait_all
    local rc=$?
    trap - USR1 TERM
    return "$rc"
}

# Several commands (each ONE string, run with `exec` so the pid is the Python process) in
# parallel on the same allocation, e.g. HPO trials packed onto one GPU (models use <= ~10 GB).
fc_run_guarded_many() {
    trap '_fc_forward USR1' USR1
    trap '_fc_forward TERM' TERM
    FC_CHILDREN=()
    local c
    for c in "$@"; do
        echo "[run] $c"
        bash -c "exec $c" &
        FC_CHILDREN+=($!)
    done
    _fc_wait_all
    local rc=$?
    trap - USR1 TERM
    return "$rc"
}

# Pool of independent CPU tasks on ONE 1-GPU allocation (classical fits, evaluation reports): DeltaAI
# bills a 1-GPU job with <= 72 CPUs and <= 110 GB like the GPU alone (MAX_TRES), so K tasks x their
# threads should fill the 72 cores within the memory (docs/COMPUTE.md sec. 5).  Each line runs as
# `bash -c "exec <line>"` (pid = the command, so forwarded signals reach it); blank lines and '#'
# comments are skipped; line i belongs to array task (i mod NTASKS) and is skipped once
# DONE_DIR/<md5 of the line> exists (written after exit 0; keyed by content, so a regenerated pool file
# with other lines never inherits a stale marker).  USR1/TERM: forwarded to every running line, no new line starts.
# Returns 99 if a line returned 99 or lines remain unstarted after a signal (resumable: re-run), else
# the first other non-zero code, else 0.
fc_run_pool() {
    local K="$1" file="$2" done_dir="$3" task="${4:-0}" ntasks="${5:-1}"
    local -a lines=() keys=() pids=() ids=() np=() ni=()
    local i=0 n line rc j out=0
    mkdir -p "$done_dir"
    mapfile -t lines < "$file"
    n=${#lines[@]}
    for line in "${lines[@]}"; do keys+=("$(printf '%s' "$line" | md5sum | cut -c1-20)"); done
    trap '_fc_forward USR1' USR1
    trap '_fc_forward TERM' TERM
    FC_CHILDREN=()
    echo "[pool] $(date -Is) $file: $n lines, task $task of $ntasks, at most $K at a time"
    while :; do
        while [ -z "$FC_GOT_SIGNAL" ] && [ "${#pids[@]}" -lt "$K" ] && [ "$i" -lt "$n" ]; do
            line="${lines[$i]}"
            if [ $((i % ntasks)) -ne "$task" ] || [ -z "${line//[[:space:]]/}" ] || [ "${line:0:1}" = "#" ] \
                    || [ -f "$done_dir/${keys[$i]}" ]; then
                i=$((i + 1)); continue
            fi
            echo "[pool] $(date -Is) start line $i: $line"
            bash -c "exec $line" &
            pids+=("$!"); ids+=("$i"); i=$((i + 1))
            FC_CHILDREN=("${pids[@]}")
        done
        [ "${#pids[@]}" -eq 0 ] && break
        np=(); ni=()
        for j in "${!pids[@]}"; do
            if kill -0 "${pids[$j]}" 2>/dev/null; then np+=("${pids[$j]}"); ni+=("${ids[$j]}"); continue; fi
            wait "${pids[$j]}"; rc=$?
            echo "[pool] $(date -Is) line ${ids[$j]} exit $rc"
            if [ "$rc" -eq 0 ]; then printf '%s %s\n' "$(date -Is)" "${lines[${ids[$j]}]}" > "$done_dir/${keys[${ids[$j]}]}"
            elif [ "$rc" -eq 99 ]; then out=99
            elif [ "$out" -eq 0 ]; then out=$rc; fi
        done
        pids=("${np[@]}"); ids=("${ni[@]}"); FC_CHILDREN=("${pids[@]}")
        if [ "${#pids[@]}" -gt 0 ]; then sleep 1; fi
    done
    trap - USR1 TERM
    if [ "$out" -eq 0 ]; then
        for ((j = 0; j < n; j++)); do
            line="${lines[$j]}"
            if [ $((j % ntasks)) -ne "$task" ] || [ -z "${line//[[:space:]]/}" ] || [ "${line:0:1}" = "#" ]; then continue; fi
            [ -f "$done_dir/${keys[$j]}" ] || { out=99; echo "[pool] line $j not finished -> exit 99 (resumable)"; break; }
        done
    fi
    return "$out"
}

fc_seconds_left() {
    [ -n "${SLURM_JOB_END_TIME:-}" ] && echo $(( SLURM_JOB_END_TIME - $(date +%s) ))
}

fc_finish() {
    local rc="$1"
    local resumable=0
    if [ "$rc" -eq 99 ]; then resumable=1; fi
    if [ -n "$FC_GOT_SIGNAL" ] && [ "$rc" -ne 0 ]; then resumable=1; fi
    if [ "$resumable" -eq 1 ] && [ "${FC_REQUEUE:-1}" = "1" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
        if [ "${SLURM_RESTART_COUNT:-0}" -lt "${FC_MAX_RESTARTS:-20}" ]; then
            echo "[time-guard] interrupted and resumable -> scontrol requeue $SLURM_JOB_ID"
            scontrol requeue "$SLURM_JOB_ID" && exit 0
            echo "[time-guard] requeue failed; resubmit the same command (it resumes)" >&2
        else
            echo "[time-guard] FC_MAX_RESTARTS reached; not requeueing" >&2
        fi
    fi
    exit "$rc"
}
