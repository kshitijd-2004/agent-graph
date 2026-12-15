#!/usr/bin/env bash
cd "$(dirname "$0")"
while kill -0 3776151 2>/dev/null; do sleep 20; done
if python3.11 -c "import json,sys;g=json.load(open('/work/nvme/biha/kdhande_corpus_final_20261214/GATES.json'));sys.exit(0 if g['all_pass'] else 1)"; then
  nohup setsid bash run_final_login.sh > logs/login_run.log 2>&1 < /dev/null &
  echo "launched recompute pid $! at $(date +%T)"
else
  echo "gates did not pass -- not launching; see out/b25.log"
fi
