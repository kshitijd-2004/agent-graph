"""Corpus-wide m2d unit extraction (CPU, read-only on the corpus).

One record per physical execution (m2r identity: exec_id), one JSON line per
fixture x topology group in $M2D_SCRATCH/m2d_cache/units.jsonl.gz; the text of
every input document read by any execution goes to docs.jsonl.gz (sha -> text,
deduplicated) for the grounding layer.  out/units_manifest.json records input,
code and output hashes and the missingness census.

Usage: e1_build_units.py [n_proc]
"""
import collections
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2d import VERSION, paths  # noqa: E402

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
        try:
            u = U.execution_units(tr, spec)
            rec.update(u)
            rec['error'] = None
            if r['family'] == 'financial_analysis':
                docs.update(U.doc_texts(tr.get('events') or []))
            for cp in u['checkpoints'].values():
                for d, us in cp['units'].items():
                    for s, x in us.items():
                        fam = s.split(':', 1)[0] if ':' in s else s
                        census[(r['family'], d, fam, x['s'], x.get('r', ''))] += 1
        except Exception as exc:  # noqa: BLE001
            rec.update({'checkpoints': {}, 'error': repr(exc)[:300]})
            census[('error',)] += 1
        out[r['exec_id']] = rec
    return gkey, out, docs, census


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    ident = identity.build_identity()
    groups = collections.defaultdict(list)
    for k, v in ident.items():
        groups[v['fixture_id'] + '__' + v['topology']].append(
            {'exec_id': k, 'trace_id': v['trace_id'], 'path': v['path'], 'fixture_id': v['fixture_id'],
             'family': v['family'], 'topology': v['topology'], 'mode': v['mode'], 'condition': v['condition'],
             'rep': v['rep'], 'lep': v['lep'], 'collision': v['collision'], 'last_wins': v['last_wins']})
    items = sorted(groups.items())
    t0 = time.time()
    census = collections.Counter()
    alldocs = {}
    n = 0
    with Pool(nproc) as pool, gzip.open(paths.CACHE / 'units.jsonl.gz', 'wt') as fh:
        for gkey, recs, docs, c in pool.imap(work, items, chunksize=2):
            n += len(recs)
            census.update(c)
            alldocs.update(docs)
            fh.write(json.dumps({'group': gkey, 'records': recs}, sort_keys=True) + '\n')
    with gzip.open(paths.CACHE / 'docs.jsonl.gz', 'wt') as fh:
        for sha in sorted(alldocs):
            fh.write(json.dumps({'sha': sha, 'text': alldocs[sha]}) + '\n')
    code = sorted((paths.PKG / 'm2d').glob('*.py'))
    man = {'version': VERSION, 'executions': n, 'groups': len(items), 'docs': len(alldocs),
           'seconds': round(time.time() - t0, 1), 'nproc': nproc,
           'code_sha256': paths.code_hash(code),
           'm2r_code_sha256': paths.code_hash(sorted((paths.M2R_PKG / 'm2r').glob('*.py'))),
           'index_sha256': paths.sha256_file(paths.REPO / 'analysis/measurement_validation/.cache/trace_index.jsonl'),
           'errors': census.get(('error',), 0)}
    cen = collections.defaultdict(dict)
    for k, v in sorted(census.items()):
        if k == ('error',):
            continue
        fam, d, sf, st, why = k
        cen[f'{fam}|{d}|{sf}'][st + (':' + why if why else '')] = v
    paths.jdump({'manifest': man, 'unit_state_census': cen}, 'units_manifest.json')
    print(json.dumps(man))


if __name__ == '__main__':
    main()
