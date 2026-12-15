"""Relation banks for every comparison row of the frame (CPU, scratch only).

bank_repro.npz        repaired units (m2r) + the sensitivity investigation's
                      experimental units (xunits, groups x.*), repaired-pipeline
                      relation order (act first), x.fact tiers from that
                      investigation's reference-source mantissas: reproduces
                      arms R0-R7 on one bank by group selection
bank_repro_artfix.npz the same with R6's unresolved-pointer rule
bank_m2d.npz          m2d units, value-first relations, three locus modes,
                      reference-document grounding tiers (m2d.grounding)

Usage: e2_build_banks.py [n_proc] [which ...]
"""
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2d import bank as BK  # noqa: E402
from m2d import frame as FR  # noqa: E402
from m2d import grounding as GR  # noqa: E402
from m2d import paths  # noqa: E402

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
    if v == 0:
        return '0'
    return ('%.4e' % v).split('e')[0].replace('.', '')


def combined_view(artfix=False):
    xu = G['xu']

    def view(rec, key, dim):
        base = BK.units_at(rec, key, dim)
        if base is None or dim == 'actions' or '<message>' in base:
            return base
        x = ((xu.get(rec['exec_id']) or {}).get(key) or {}).get(dim) or {}
        if not x:
            out = base
        else:
            out = dict(base)
            out.update(x)
        if artfix and dim == 'outcomes':
            st = out.get('submit_status')
            if st and st.get('s') == 'obs' and st['v'][1] != 'resolved':
                out = {k: ({'s': 'ns'} if k.startswith('art.') and v.get('s') == 'na' else v) for k, v in out.items()}
        return out
    return view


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
    units = G['units']
    shas = set()
    for rid in row['refs']:
        rec = units.get(rid) or {}
        shas |= {s[1] for s in rec.get('src_docs') or []}
    key = BK._fact_key(slot)
    label = ((G['specs'].get(row['fixture']) or {}).get('required_facts') or {}).get(key, {}).get('label')
    if not label:
        return -1
    return G['docs'].tier(float(u['v'][1]), label, shas)


def work(item):
    which, rows, recs = item
    G['units'] = recs
    if which in ('repro', 'repro_artfix'):
        b = BK.Builder(view=combined_view(which == 'repro_artfix'), tier_fn=fable_tier, act_first=True,
                       locus_all=False, tier_groups=('x.fact',))
    else:
        b = BK.Builder(view=BK.units_at, tier_fn=m2d_tier, act_first=False, locus_all=True,
                       tier_groups=('fin.fact',))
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


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    which_all = sys.argv[2:] or ['repro', 'repro_artfix', 'm2d']
    fr = FR.load(cache=False)
    rows_by_group = FR.by_group(fr['rows'])
    G['xu'] = load_x()
    G['specs'] = paths.specs()
    G['docs'] = GR.DocStore()
    G['docs'].text('')                         # load the doc store before forking
    for which in which_all:
        t0 = time.time()
        src = (paths.FABLE_SCR / 'm2r_cache' / 'units.jsonl.gz') if which.startswith('repro') \
            else (paths.CACHE / 'units.jsonl.gz')
        parts = []
        with Pool(nproc) as pool:
            for arr in pool.imap(work, items(which, rows_by_group, src), chunksize=4):
                parts.append(arr)
        a = BK.concat(parts)
        np.savez(paths.CACHE / f'bank_{which}.npz', nrows=len(fr['rows']), **a)
        print(which, 'cells', len(a['c_rid']), 'records', len(a['r_cell']), 'jcells', len(a['j_rid']),
              'jrecords', len(a['q_cell']), round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
