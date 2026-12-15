#!/bin/bash
#SBATCH --account=biha-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=mav-read
# One reader model, one packet set, one pass: serve locally (vLLM, loopback only) and read in two presentation orders.
# Required: DECODING (decoding/<model>.json)  SET (known|pilot|v3)  PASS (1|2)  PACKETS_A  OUT  ORDER_SALT_FILE
# Optional: PACKETS_B (pass 2)  PROTOCOL (required for SET=v3)  CONCURRENCY (default 4)
#           ORDERS (default 0,1 for pass 1; 0 for pass 2; development readings may use 0)
# Serving stack reused unchanged from v45 (.gpu-venv: vLLM 0.34, cached revisions in models.json).
set -euo pipefail
: "${DECODING:?}" "${SET:?}" "${PASS:?}" "${PACKETS_A:?}" "${OUT:?}" "${ORDER_SALT_FILE:?}"
MAV=/u/kdhande/agent-graph/agent-graph-v3/analysis/behavioral_divergence_final/m2_automated_validation_20261214
V45=/u/kdhande/agent-graph/agent-graph-v3/analysis/behavioral_divergence_final/v45_development/contextual_v1
PY="$V45/.gpu-venv/bin/python"
export HF_HOME="${HF_HOME:-/projects/biha/agentprop_evaluator_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TORCH_DISABLE_NATIVE_JIT=1
export CPATH="/opt/cray/pe/python/3.11.7/include/python3.11${CPATH:+:$CPATH}"
cd "$MAV"
mkdir -p "$OUT"
MODEL=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['model'])" "$DECODING")
serve_arg() { "$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));print({**d['serve'],'revision':d['revision']}[sys.argv[2]])" "$DECODING" "$1"; }
case "$MODEL" in google/gemma-4-31B-it) PORT_START=26000 ;; openai/gpt-oss-120b) PORT_START=27000 ;; *) echo "unsupported $MODEL"; exit 1 ;; esac
PORT=""
for c in $(seq "$PORT_START" "$((PORT_START + 99))"); do
  exec 9>"/tmp/mav-${UID}-${c}.lock"
  if flock -n 9 && "$PY" -c "import socket,sys;s=socket.socket();s.bind(('127.0.0.1',int(sys.argv[1])));s.close()" "$c"; then PORT=$c; break; fi
  exec 9>&-
done
[ -n "$PORT" ] || { echo "no free port"; exit 1; }
URL="http://127.0.0.1:${PORT}"
echo "model=$MODEL set=$SET pass=$PASS host=$(hostname) port=$PORT job=${SLURM_JOB_ID:-none}"

# token inventory -> server context (prompt maximum + output reserve)
"$PY" -B -m mav.tokens --decoding "$DECODING" --packets-a "$PACKETS_A" ${PACKETS_B:+--packets-b "$PACKETS_B"} \
  --out "$OUT/tokens_pass${PASS}.json"
CONTEXT=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['context'])" "$OUT/tokens_pass${PASS}.json")

server_pid=""; monitor_pid=""
cleanup() { [ -n "$monitor_pid" ] && kill "$monitor_pid" 2>/dev/null || true; [ -n "$server_pid" ] && kill -TERM -- "-$server_pid" 2>/dev/null || true; }
trap cleanup EXIT; trap 'exit 143' TERM; trap 'exit 130' INT
setsid "$PY" -m vllm.entrypoints.cli.main serve "$MODEL" --revision "$(serve_arg revision)" \
  --tokenizer-revision "$(serve_arg tokenizer_revision)" --dtype "$(serve_arg dtype)" \
  --reasoning-parser "$(serve_arg reasoning_parser)" --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 1 \
  --max-model-len "$CONTEXT" --max-num-seqs "$(serve_arg max_num_seqs)" \
  --gpu-memory-utilization "$(serve_arg gpu_memory_utilization)" > "$OUT/server_pass${PASS}_${SLURM_JOB_ID:-x}.log" 2>&1 &
server_pid=$!
ready=0
for i in $(seq 1 240); do
  kill -0 "$server_pid" 2>/dev/null || { echo "server exited"; tail -60 "$OUT/server_pass${PASS}_${SLURM_JOB_ID:-x}.log"; exit 1; }
  if curl -sf --connect-timeout 2 --max-time 5 "$URL/health" >/dev/null; then
    # the listener must belong to OUR server's process group
    if ss -H -ltnp "sport = :$PORT" | grep -o 'pid=[0-9]*' | cut -d= -f2 | while read -r p; do [ "$(ps -o pgid= -p "$p" | tr -d ' ')" = "$server_pid" ] && echo ok; done | grep -q ok; then
      ready=1; break
    fi
  fi
  sleep 5
done
[ "$ready" = 1 ] || { echo "server not ready"; exit 1; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 > "$OUT/gpu_pass${PASS}_${SLURM_JOB_ID:-x}.csv" &
monitor_pid=$!
"$PY" -B -m mav.reader read --set "$SET" --pass "$PASS" --packets-a "$PACKETS_A" ${PACKETS_B:+--packets-b "$PACKETS_B"} \
  --decoding "$DECODING" --url "$URL" --out "$OUT" --order-salt "$(cat "$ORDER_SALT_FILE")" \
  ${PROTOCOL:+--protocol "$PROTOCOL"} --concurrency "${CONCURRENCY:-4}" \
  --orders "${ORDERS:-$([ "$PASS" = 2 ] && echo 0 || echo 0,1)}"
echo "done $(date -Is)"
