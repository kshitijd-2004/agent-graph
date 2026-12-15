"""Blinded reader harness: one local reader model (vLLM, OpenAI-compatible, loopback only), two presentation orders.
No M2 import; the reader sees packets only (never a key, a manifest, a ledger or another reader's output).

    python -B -m mav.reader read --set known|pilot|v3 --pass 1 --packets-a A.jsonl.gz [--packets-b B.jsonl.gz] \
        --decoding decoding/<model>.json --url http://127.0.0.1:27000 --out <dir> [--protocol PROTOCOL.json]
    python -B -m mav.reader freeze --out <dir>          # hash every output; pass 2 / scoring require this record

Rules enforced here:
* the locked v3 set is read only under a protocol record whose prompt, decoding, gate and analysis hashes equal the
  current files (mav/protocol.py), and only for a reader family that passed qualification;
* pass 2 of a set is read only after that set's pass-1 outputs of the same reader are frozen;
* a packet failing the blinding check is never sent (recorded as blocked);
* every request, response, attempt, usage and latency is cached and logged; reruns reuse the cache.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from . import blinding as BL
from . import prompts as P

HERE = Path(__file__).resolve().parent


def sha(x) -> str:
    if isinstance(x, (bytes, bytearray)):
        return hashlib.sha256(x).hexdigest()
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def read_jsonl_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(x) for x in f if x.strip()]


def strip_keys(schema, keys):
    if isinstance(schema, dict):
        return {k: strip_keys(v, keys) for k, v in schema.items() if k not in keys}
    if isinstance(schema, list):
        return [strip_keys(v, keys) for v in schema]
    return schema


def build_request(messages, schema, dec):
    req = {'model': dec['model'], 'messages': messages, 'temperature': dec['temperature'], 'seed': dec['seed'],
           'max_tokens': dec['max_tokens'],
           'response_format': {'type': 'json_schema', 'json_schema': {'name': 'reading', 'strict': True,
                                                                     'schema': strip_keys(schema, dec.get('strip_schema_keys', []))}}}
    req.update(dec.get('extra') or {})
    return req


def to_canonical(ans: dict, roles: dict, pass_no: int, items=None) -> dict:
    """Map label-bearing answers to roles (subject / ref1 / ref2), using the order-0 role map composed with the
    order's relabelling (``roles``: presented label -> role)."""
    if pass_no == 1:
        return {'q3': sorted([dict(x, reference=roles[x['reference']]) for x in ans['q3']],
                             key=lambda x: (x['checkpoint'], x['reference'])),
                'q4': ans['q4'], 'q5': ans['q5'], 'q6': ans['q6']}
    q2meta = {x['id']: x for x in items[1]}
    q1meta = {x['id']: x for x in items[0]}
    return {'q1': sorted([{'checkpoint': q1meta[x['id']]['checkpoint'], 'dimension': q1meta[x['id']]['dimension'],
                           'slot': q1meta[x['id']]['slot'], 'answer': x['answer']} for x in ans['q1']],
                         key=lambda x: (x['checkpoint'], x['dimension'], x['slot'])),
            'q2': sorted([{'checkpoint': q2meta[x['id']]['checkpoint'], 'dimension': q2meta[x['id']]['dimension'],
                           'slot': q2meta[x['id']]['slot'], 'reference': roles[q2meta[x['id']]['reference']],
                           'answer': x['answer']} for x in ans['q2']],
                         key=lambda x: (x['checkpoint'], x['dimension'], x['slot'], x['reference']))}


async def read_set(args):
    import httpx
    if urlparse(args.url).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise SystemExit('only loopback inference is permitted')
    dec = json.loads(Path(args.decoding).read_text())
    dec_hash = sha(dec)
    out = Path(args.out)
    (out / 'cache').mkdir(parents=True, exist_ok=True)
    if args.set == 'v3':
        from . import protocol as PR
        PR.require(args.protocol, model=dec['model'], set_name='v3')
    if args.pass_no == 2:
        fz = out / f'FREEZE_pass1.json'
        if not fz.exists():
            raise SystemExit('pass 2 requires the frozen pass-1 outputs of this reader for this set (FREEZE_pass1.json)')
        if not args.packets_b:
            raise SystemExit('pass 2 needs --packets-b')
    A = read_jsonl_gz(args.packets_a)
    Bmap = {p['case_id']: p for p in read_jsonl_gz(args.packets_b)} if args.pass_no == 2 else {}
    orders = [int(x) for x in args.orders.split(',')]
    blocked, jobs = [], []
    for pa in A:
        pb = Bmap.get(pa['case_id'])
        chk = BL.check(pa, 'A')
        if pb is not None:
            c2 = BL.check(pb, 'B')
            chk = {'ok': chk['ok'] and c2['ok'], 'structure': chk['structure'] + c2['structure'],
                   'identity': chk['identity'] + c2['identity']}
        if not chk['ok']:
            blocked.append({'case_id': pa['case_id'], **chk})
            continue
        base_roles = BL.canonical_roles(pa)
        for o in orders:
            mp = BL.relabel_map(pa['case_id'], args.order_salt, o)
            qa, qb = BL.apply_order(pa, pb, mp)
            roles = {mp[k]: v for k, v in base_roles.items()}          # presented label -> role
            jobs.append((pa['case_id'], o, mp, roles, qa, qb))
    meta = {'set': args.set, 'pass': args.pass_no, 'model': dec['model'], 'decoding_sha256': dec_hash,
            'prompts': P.prompt_hashes(), 'prompts_file_sha256': sha((HERE / 'prompts.py').read_bytes()),
            'reader_file_sha256': sha(Path(__file__).read_bytes()), 'blinding_file_sha256': sha((HERE / 'blinding.py').read_bytes()),
            'packets_a_sha256': sha(Path(args.packets_a).read_bytes()),
            'packets_b_sha256': sha(Path(args.packets_b).read_bytes()) if args.packets_b else None,
            'order_salt_sha256': sha(args.order_salt.encode()), 'orders': orders, 'n_jobs': len(jobs),
            'blocked': blocked, 'started_utc': datetime.now(timezone.utc).isoformat()}
    (out / f'run_pass{args.pass_no}.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    sem = asyncio.Semaphore(args.concurrency)
    results = {}

    async with httpx.AsyncClient(timeout=args.timeout, trust_env=False) as client:
        r = await client.get(args.url + '/health')
        r.raise_for_status()
        served = [x['id'] for x in (await client.get(args.url + '/v1/models')).json()['data']]
        if dec['model'] not in served:
            raise SystemExit(f'served model {served} is not {dec["model"]}')

        async def one(job):
            cid, o, mp, roles, qa, qb = job
            if args.pass_no == 1:
                schema, msgs, items = P.schema_pass1(qa), P.messages_pass1(qa), None
            else:
                q1, q2 = P.pass2_items(qa, qb)
                items = (q1, q2)
                schema, msgs = P.schema_pass2(q1, q2), P.messages_pass2(qa, q1, q2)
            base_req = build_request(msgs, schema, dec)
            key = sha({'request': base_req, 'decoding': dec, 'pass': args.pass_no})
            path = out / 'cache' / f'{key}.json'
            if path.exists():
                results[(cid, o)] = json.loads(path.read_text())
                return
            async with sem:
                attempts, valid, feedback = [], None, None
                for k in range(dec.get('max_attempts', 3)):
                    req = base_req if feedback is None else dict(base_req, messages=msgs[:-1] + [dict(
                        msgs[-1], content=msgs[-1]['content'] + '\n\nYour previous response failed validation: '
                        + feedback + '. Produce a fresh, complete response.')])
                    t0 = time.monotonic()
                    rec = {'attempt': k + 1, 'request_sha256': sha(req)}
                    try:
                        resp = await client.post(args.url + '/v1/chat/completions', json=req)
                        rec['http_status'] = resp.status_code
                        resp.raise_for_status()
                        body = resp.json()
                        ch = body['choices'][0]
                        rec.update({'finish_reason': ch.get('finish_reason'), 'usage': body.get('usage'),
                                    'content': ch['message'].get('content'),
                                    'reasoning_chars': len(ch['message'].get('reasoning_content') or ch['message'].get('reasoning') or '')})
                        if ch.get('finish_reason') != 'stop':
                            raise ValueError('incomplete generation (finish_reason %s)' % ch.get('finish_reason'))
                        ans = json.loads(ch['message']['content'])
                        if args.pass_no == 1:
                            P.validate_pass1(ans, qa)
                        else:
                            P.validate_pass2(ans, *items)
                        valid = ans
                        rec['valid'] = True
                    except Exception as exc:                      # recorded; the reading becomes missing after retries
                        rec.update({'valid': False, 'error': f'{type(exc).__name__}: {exc}'[:500]})
                        feedback = None if 'HTTPStatusError' in rec['error'] else str(exc)[:300]
                    rec['latency_s'] = round(time.monotonic() - t0, 3)
                    attempts.append(rec)
                    if valid is not None:
                        break
            res = {'case_id': cid, 'order': o, 'label_map': mp, 'roles': roles, 'set': args.set, 'pass': args.pass_no,
                   'model': dec['model'], 'decoding_sha256': dec_hash, 'prompts': P.prompt_hashes(),
                   'request_sha256': sha(base_req), 'attempts': attempts, 'valid': valid is not None,
                   'answer': valid, 'answer_canonical': to_canonical(valid, roles, args.pass_no, items) if valid else None}
            path.write_text(json.dumps(res, sort_keys=True))
            results[(cid, o)] = res

        await asyncio.gather(*(one(j) for j in jobs))
    recs = [results[k] for k in sorted(results)]
    with gzip.open(out / f'readings_pass{args.pass_no}.jsonl.gz', 'wt') as f:
        for x in recs:
            f.write(json.dumps(x, sort_keys=True) + '\n')
    print(json.dumps({'jobs': len(jobs), 'valid': sum(x['valid'] for x in recs), 'blocked': len(blocked)}))


def freeze(out: Path, pass_no: int):
    out = Path(out)
    fz = out / f'FREEZE_pass{pass_no}.json'
    if fz.exists():
        raise SystemExit(f'{fz} exists; a freeze is never rewritten')
    f = out / f'readings_pass{pass_no}.jsonl.gz'
    run = json.loads((out / f'run_pass{pass_no}.json').read_text())
    rec = {'readings_sha256': sha(f.read_bytes()), 'run_sha256': sha((out / f'run_pass{pass_no}.json').read_bytes()),
           'n': sum(1 for _ in gzip.open(f, 'rt')), 'model': run['model'], 'set': run['set'], 'pass': pass_no,
           'frozen_utc': datetime.now(timezone.utc).isoformat()}
    fz.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps(rec))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('read')
    r.add_argument('--set', required=True, choices=('known', 'pilot', 'v3'))
    r.add_argument('--pass', dest='pass_no', type=int, required=True, choices=(1, 2))
    r.add_argument('--packets-a', required=True)
    r.add_argument('--packets-b')
    r.add_argument('--decoding', required=True)
    r.add_argument('--url', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--orders', default='0,1')
    r.add_argument('--order-salt', required=True)
    r.add_argument('--protocol')
    r.add_argument('--concurrency', type=int, default=4)
    r.add_argument('--timeout', type=float, default=900)
    fz = sub.add_parser('freeze')
    fz.add_argument('--out', required=True)
    fz.add_argument('--pass', dest='pass_no', type=int, required=True, choices=(1, 2))
    a = ap.parse_args(argv)
    if a.cmd == 'read':
        asyncio.run(read_set(a))
    else:
        freeze(a.out, a.pass_no)


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main()
