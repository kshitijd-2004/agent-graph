"""Build the per-execution dataset cache (observed executions + raw frozen label rows + clusters).

    python -m forecasting.scripts.build_dataset [--config forecasting/configs/data.yaml] [--profile P]
        [--set key=value ...] [--out-dir DIR]
        [--trace-ids FILE_OR_COMMA_LIST | --sample-from-ledger K | --limit N] [--ledger-limit R]

Selection
  (none)                 every index row (FULL CORPUS: Slurm only)
  --trace-ids            explicit logical trace ids
  --sample-from-ledger K the first K calls-ledger rows (streamed) plus their benign references
  --limit N              N trace ids in a fixed pseudo-random order (sha256 of the id)

Login-node guard: outside a Slurm job at most 20 traces may be selected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.data import config as C  # noqa: E402
from forecasting.data.builder import build_cache  # noqa: E402
from forecasting.data.index import load_index, resolve  # noqa: E402
from forecasting.labels.ledgers import iter_jsonl  # noqa: E402

LOGIN_MAX_TRACES = 20


def sample_from_ledger(cfg, k: int, resolved) -> list:
    out = []
    for r in iter_jsonl(C.get(cfg, 'labels.m2.calls_ledger'), limit=k):
        if r['trace_id'] in resolved:
            out.append(r['trace_id'])
        for ref in r.get('references') or []:
            t = str(ref).split('#')[0]
            if t in resolved:
                out.append(t)
    return list(dict.fromkeys(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description='build the forecasting dataset cache')
    ap.add_argument('--config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--set', action='append', default=[], dest='overrides')
    ap.add_argument('--out-dir', default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--trace-ids', default=None)
    g.add_argument('--sample-from-ledger', type=int, default=None)
    g.add_argument('--limit', type=int, default=None)
    ap.add_argument('--ledger-limit', type=int, default=None, help='stream at most this many rows of each ledger')
    a = ap.parse_args(argv)
    cfg = C.load_config(a.config, a.profile, a.overrides)
    rows = load_index(C.get(cfg, 'corpus.index'))
    resolved, _ = resolve(rows, C.get(cfg, 'corpus.duplicate_trace_ids', 'last_wins'))
    ids = None
    if a.trace_ids:
        p = Path(a.trace_ids)
        ids = [x.strip() for x in (p.read_text().split() if p.exists() else a.trace_ids.split(',')) if x.strip()]
    elif a.sample_from_ledger:
        ids = sample_from_ledger(cfg, a.sample_from_ledger, resolved)
    elif a.limit:
        ids = sorted(resolved, key=lambda t: hashlib.sha256(t.encode()).hexdigest())[:a.limit]
    n = len(resolved) if ids is None else len(ids)
    # FORECASTING_ALLOW_LOGIN_NODE=1: the author's rule for CPU-only work (no GPU-billed job; one throttled,
    # niced, single-process chain on the login node), as for labels/export_benign_pseudotargets.py
    if not os.environ.get('SLURM_JOB_ID') and not os.environ.get('FORECASTING_ALLOW_LOGIN_NODE') and n > LOGIN_MAX_TRACES:
        sys.exit(f'refusing to read {n} traces outside a Slurm job (login-node limit {LOGIN_MAX_TRACES})')
    man = build_cache(cfg, a.out_dir, trace_ids=ids, ledger_limit=a.ledger_limit)
    print(json.dumps({k: man[k] for k in ('counts', 'n_shards', 'benign_export_available', 'build_seconds')}, indent=1))


if __name__ == '__main__':
    main()
