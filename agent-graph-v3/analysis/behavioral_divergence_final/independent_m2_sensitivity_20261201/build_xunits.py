"""Compute the experimental units of xunits.py for every code-review and
financial execution (all checkpoints) and write them to the scratch cache
(inv_cache/xunits.jsonl.gz).  Read-only on the corpus.

Usage: build_xunits.py [n_proc]
"""
import collections
import gzip
import json
import sys
from multiprocessing import Pool

import common as X
import xunits as XU

X.original()
from m2r import identity, replay  # noqa: E402
from m2r.paths import load_specs  # noqa: E402

_STATE = {}


def setup():
    if not _STATE:
        _STATE['specs'] = load_specs()
        _STATE['units'] = {}
    return _STATE


def work(item):
    group, recs = item
    S = setup()
    out = {}
    for eid, rec in recs.items():
        fam = rec['family']
        if fam not in ('code_review', 'financial_analysis') or rec.get('error'):
            continue
        tr = json.load(open(rec['path']))
        ev = tr['events']
        spec = S['specs'].get(rec['fixture_id'], {})
        cps = {c.key: c for c in replay.checkpoints(ev)}
        o = {}
        for key, cp in cps.items():
            o[key] = XU.checkpoint_x(ev, cp, fam, spec, (rec['checkpoints'].get(key) or {}).get('units'))
        if fam == 'financial_analysis':
            # numerals of every input document this execution read (files no agent had written before the
            # read): the "source numbers" used by the grounding statistic of s9_repairs.py.  Only the
            # source numbers of BENIGN references are ever consulted.
            full = replay.Prefix(ev)
            src = set()
            for i, e in enumerate(ev):
                if e.get('event_type') == 'tool_result' and e.get('tool_name') in ('read_text_file', 'read_file'):
                    cpos = full.calls.get(e.get('tool_call_id'))
                    a = (ev[cpos].get('tool_arguments') or {}) if cpos is not None else {}
                    path = replay.norm_path(a.get('path') or a.get('filename'))
                    if full.version_before(path, i) is not None:
                        continue
                    t = e.get('tool_result') if isinstance(e.get('tool_result'), str) else (e.get('output_text') or '')
                    src |= XU.mantissas(t)
            o['__src'] = sorted(src)
        out[eid] = o
    return out


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    X.INV_CACHE.mkdir(parents=True, exist_ok=True)
    n = collections.Counter()
    with Pool(nproc) as pool, gzip.open(X.INV_CACHE / 'xunits.jsonl.gz', 'wt') as fh:
        for out in pool.imap(work, X.iter_groups(), chunksize=4):
            for eid, o in out.items():
                n['executions'] += 1
                n['checkpoints'] += len([k for k in o if not k.startswith('__')])
                fh.write(json.dumps({'exec_id': eid, 'x': o}, sort_keys=True) + '\n')
    print(dict(n))


if __name__ == '__main__':
    main()
