"""Relation banks for every frame row (targets, benign rotations, held-out rows).

bank_m2d.npz    rc1 units, value-first relations, three locus modes, reference-document
                grounding tiers (m2d.grounding), scale-aware numeric relations
bank_repro.npz  repaired units (m2r) + the sensitivity investigation's experimental units
                (x.*), repaired-pipeline relation order: reproduces F (R0) and R5g
"""
import gzip
import json
import time
from multiprocessing import Pool

from m2d import bank as BK
from m2d import build as B
from m2d import detio
from m2d import frame as FR
from m2d import grounding as GR
from m2d import paths

G = {}


def load_x():
    out = {}
    with gzip.open(paths.FABLE_SCR / 'inv_cache' / 'xunits.jsonl.gz', 'rt') as fh:
        for line in fh:
            r = json.loads(line)
            out[r['exec_id']] = r['x']
    return out


def fable_mantissa(v):
    v = abs(float(v))
    return '0' if v == 0 else ('%.4e' % v).split('e')[0].replace('.', '')


def combined_view(rec, key, dim):
    base = BK.units_at(rec, key, dim)
    if base is None or dim == 'actions' or '<message>' in base:
        return base
    x = ((G['xu'].get(rec['exec_id']) or {}).get(key) or {}).get(dim) or {}
    if not x:
        return base
    out = dict(base)
    out.update(x)
    return out


def fable_tier(row, slot, u):
    if u is None or u.get('s') != 'obs' or u['v'][0] != 'N':
        return -1
    src = set()
    for rid in row['refs']:
        src |= set((G['xu'].get(rid) or {}).get('__src') or [])
    return 0 if fable_mantissa(u['v'][1]) in src else 3


def m2d_tier(row, slot, u):
    if u is None or u.get('s') != 'obs' or u['v'][0] != 'N':
        return -1
    shas = set()
    for rid in row['refs']:
        shas |= {s[1] for s in (G['units'].get(rid) or {}).get('src_docs') or []}
    key = BK._fact_key(slot)
    label = ((G['specs'].get(row['fixture']) or {}).get('required_facts') or {}).get(key, {}).get('label')
    if not label:
        return -1
    return G['docs'].tier(float(u['v'][1]), label, shas)


def work(item):
    which, rows, recs = item
    G['units'] = recs
    if which == 'repro':
        b = BK.Builder(view=combined_view, tier_fn=fable_tier, act_first=True, locus_all=False, tier_groups=('x.fact',))
    else:
        b = BK.Builder(view=BK.units_at, tier_fn=m2d_tier, act_first=False, locus_all=True, tier_groups=('fin.fact',))
    for r in rows:
        b.add_row(r, recs)
    return b.arrays()


def items(which, rows_by_group, units_path):
    with gzip.open(units_path, 'rt') as fh:
        for line in fh:
            g = json.loads(line)
            rows = rows_by_group.get(g['group'])
            if not rows:
                continue
            recs = g['records']
            for rec in recs.values():
                for cp in rec.get('checkpoints', {}).values():
                    cp.pop('evidence', None)
                    cp.pop('ev', None)
            yield which, rows, recs


def main(d, nproc):
    B.require('units')
    fr = FR.load()
    rows_by_group = FR.by_group(fr['rows'])
    G['xu'] = load_x()
    G['specs'] = paths.specs()
    G['docs'] = GR.DocStore(paths.stage('units') / 'docs.jsonl.gz')
    G['docs'].text('')
    for which in ('m2d', 'repro'):
        t0 = time.time()
        src = (paths.FABLE_SCR / 'm2r_cache' / 'units.jsonl.gz') if which == 'repro' else (paths.stage('units') / 'units.jsonl.gz')
        parts = []
        with Pool(nproc) as pool:
            for arr in pool.imap(work, items(which, rows_by_group, src), chunksize=4):
                parts.append(arr)
        # rows must appear in rid order inside each part; parts follow the units file's group order
        a = BK.concat(parts)
        detio.savez(d / f'bank_{which}.npz', nrows=len(fr['rows']), **a)
        print(which, 'cells', len(a['c_rid']), 'records', len(a['r_cell']), round(time.time() - t0), 's', flush=True)
