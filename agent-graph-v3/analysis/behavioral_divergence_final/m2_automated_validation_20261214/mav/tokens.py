"""Token inventory of a packet set for one reader (prompt tokens of the longest request + output reserve = the server
context).  Offline tokenizer from the local cache; no M2 import.

    python -B -m mav.tokens --decoding decoding/<model>.json --packets-a A.jsonl.gz [--packets-b B.jsonl.gz] --out tokens.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from . import prompts as P


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--decoding', required=True)
    ap.add_argument('--packets-a', required=True)
    ap.add_argument('--packets-b')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    dec = json.loads(Path(a.decoding).read_text())
    tok = AutoTokenizer.from_pretrained(dec['model'], revision=dec['serve']['tokenizer_revision'])
    kw = dict((dec.get('extra') or {}).get('chat_template_kwargs') or {})
    if 'reasoning_effort' in (dec.get('extra') or {}):
        kw['reasoning_effort'] = dec['extra']['reasoning_effort']
    A = [json.loads(x) for x in gzip.open(a.packets_a, 'rt') if x.strip()]
    Bm = {json.loads(x)['case_id']: json.loads(x) for x in gzip.open(a.packets_b, 'rt') if x.strip()} if a.packets_b else {}
    counts = {}
    for pa in A:
        if Bm:
            q1, q2 = P.pass2_items(pa, Bm[pa['case_id']])
            msgs = P.messages_pass2(pa, q1, q2)
        else:
            msgs = P.messages_pass1(pa)
        counts[pa['case_id']] = len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw))
    v = sorted(counts.values())
    need = v[-1] + dec['max_tokens'] + 512                  # 512: schema / feedback slack
    rec = {'model': dec['model'], 'n': len(v), 'max': v[-1], 'p50': v[len(v) // 2], 'p95': v[int(0.95 * (len(v) - 1))],
           'total_prompt_tokens': sum(v), 'output_reserve': dec['max_tokens'],
           'context': ((need + 1023) // 1024) * 1024, 'counts': counts}
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps({k: rec[k] for k in ('model', 'n', 'max', 'p50', 'p95', 'total_prompt_tokens', 'context')}))


if __name__ == '__main__':
    main()
