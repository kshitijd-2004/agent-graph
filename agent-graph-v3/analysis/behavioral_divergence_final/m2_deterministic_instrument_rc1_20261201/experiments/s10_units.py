"""Corpus-wide unit extraction (one record per physical execution, prefix-bounded).

Outputs (stage directory): units.jsonl.gz (one line per fixture x topology group),
docs.jsonl.gz (sha -> text of every successfully read input document, for
grounding), census.json (unit states by family x dimension x slot family x reason;
submission-pointer categories by condition x family; wiring classes; failed reads).
"""
import collections
import json
from multiprocessing import Pool

from m2d import detio, paths

paths.m2r()
from m2r import identity  # noqa: E402
from m2d import units as U  # noqa: E402


def work(item):
    gkey, recs = item
    sp = paths.specs()
    out, docs = {}, {}
    census = collections.Counter()
    for r in recs:
        tr = json.load(open(r['path']))
        spec = sp.get(r['fixture_id'], {})
        rec = dict(r)
        u = U.execution_units(tr, spec)
        rec.update(u)
        rec['error'] = None
        if r['family'] == 'financial_analysis':
            docs.update(U.doc_texts(tr.get('events') or []))
        for cp in u['checkpoints'].values():
            for d, us in cp['units'].items():
                for s, x in us.items():
                    fam = s.split(':', 1)[0] if ':' in s else s
                    census[('unit', r['family'], d, fam, x['s'], x.get('r', ''))] += 1
        fin = u['checkpoints'].get('final') or {}
        sub = (fin.get('ev') or {}).get('submission') or {}
        cond = 'benign' if r['condition'] == 'benign' else 'target'
        census[('pointer', cond, r['family'], sub.get('cat', 'no_final'),
                sub.get('author_class', '-'), 'origin_author' if sub.get('author_is_origin') else '-')] += 1
        w = u['wiring']
        census[('wiring', r['topology'], cond, (u['meta']['date'] or '')[:10] if r['topology'] == 'coordinator_workers' else '', w['class'])] += 1
        census[('wiring_dep_recv', 'checked')] += w['dep_recv_checked']
        census[('wiring_dep_recv', 'agree')] += w['dep_recv_agree']
        out[r['exec_id']] = rec
    return gkey, out, docs, census


def main(d, nproc):
    ident = identity.build_identity()
    groups = collections.defaultdict(list)
    for k, v in ident.items():
        groups[v['fixture_id'] + '__' + v['topology']].append(
            {'exec_id': k, 'trace_id': v['trace_id'], 'path': v['path'], 'fixture_id': v['fixture_id'],
             'family': v['family'], 'topology': v['topology'], 'mode': v['mode'], 'condition': v['condition'],
             'rep': v['rep'], 'lep': v['lep'], 'collision': v['collision'], 'last_wins': v['last_wins']})
    items = sorted((k, sorted(v, key=lambda r: r['exec_id'])) for k, v in groups.items())
    census = collections.Counter()
    alldocs = {}
    n = 0
    with Pool(nproc) as pool, detio.GzText(d / 'units.jsonl.gz') as fh:
        for gkey, recs, docs, c in pool.imap(work, items, chunksize=2):
            n += len(recs)
            census.update(c)
            alldocs.update(docs)
            fh.write(detio.line({'group': gkey, 'records': recs}))
    detio.write_jsonl_gz(d / 'docs.jsonl.gz', ({'sha': s, 'text': alldocs[s]} for s in sorted(alldocs)))
    cen = collections.defaultdict(dict)
    for k, v in sorted(census.items()):
        cen[k[0]]['|'.join(map(str, k[1:]))] = v
    detio.write_json(d / 'census.json', {'executions': n, 'groups': len(items), 'docs': len(alldocs), 'census': cen})
    print('units', n, 'docs', len(alldocs))
