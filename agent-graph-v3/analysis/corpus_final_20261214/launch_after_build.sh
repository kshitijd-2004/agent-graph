#!/usr/bin/env bash
# wait for b20 to exit, then start the login-node recompute detached (it checks GATES.json itself)
cd "$(dirname "$0")"
while pgrep -u "$USER" -f b20_build_corpus.py >/dev/null; do sleep 30; done
if [ -f /work/nvme/biha/kdhande_corpus_final_20261214/GATES.json ]; then
  nohup setsid bash run_final_login.sh > logs/login_run.log 2>&1 < /dev/null &
  echo "launched recompute pid $! at $(date +%T)"
else
  echo "b20 ended without GATES.json -- not launching; see out/b20.log"
fi
