"""Score every comparison row of every design (offline, CPU).

Pass 1 reads the unit cache to fix the early reference pairs and the template
inventory (realized downstream key sets) before any score is computed.
Pass 2 computes, per row and dimension:

  legacy/C   original consensus-violation count, research grounding units removed
  legacy/D   original consensus-violation count with the grounding units
  coherent   interval statistics for unit configurations
               full   all unit families
               nosrc  grounding units removed
               noreq  attempted handoff destinations removed (actions)
             x statistics count | bounded | contra
             x coherence checkpoint | dimension
             plus 'silent-unknown' variants (pairs resting only on joint
             silence are unknown) and per-reference intervals (trajectory
             coherence)
  witness    dimension-coherent count witnesses and their discrepant units
  disp       reference-only dispersion D(R1, R2) (dimension-coherent count)

Output: CACHE/scores.jsonl.gz (one row per line).
"""
import collections
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2r import DIMS  # noqa: E402
from m2r import compare as C  # noqa: E402
from m2r.paths import CACHE  # noqa: E402
import frames as FR  # noqa: E402

UNITS = CACHE / 'units.jsonl.gz'
SCORES = CACHE / 'scores.jsonl.gz'
CONFIGS = {'full': {'exclude': ()},
           'nosrc': {'exclude': ('src', 'final.src', 'art.src')},
           'noreq': {'exclude': ('request',)}}
PAIRS3 = [(0, 1), (0, 2), (1, 2)]


def units_at(rec, key, dim):
    if rec is None or rec.get('error'):
        return None
    cp = rec['checkpoints'].get(key)
    if cp is None:
        return None
    return cp['units'].get(dim)


def applicable(keys, dim):
    return ('final' in keys) if dim == 'outcomes' else bool(keys)


def score_row(member, refs, keys, ref_ids, with_legacy, evidence=True):
    """All statistics for one member against its references on a key set."""
    out = {'coh': {}, 'perref': {}, 'witness': {}, 'evidence': {}, 'legacy': {}, 'cells': {},
           'applicable': {d: applicable(keys, d) for d in DIMS}}
    for dim in DIMS:
        if not out['applicable'][dim]:
            continue
        cps = [k for k in keys if not (dim == 'outcomes' and k != 'final')]
        for cfg, spec in CONFIGS.items():
            pairs = {c: {rid: C.pair(units_at(member, c, dim), units_at(r, c, dim), exclude=spec['exclude'])
                         for rid, r in zip(ref_ids, refs)} for c in cps}
            for st in C.STATISTICS:
                tab = {c: {rid: C.stat_of(p, st) for rid, p in pairs[c].items()} for c in cps}
                for lvl in ('dimension', 'checkpoint'):
                    s = C.coherent(tab, lvl)
                    out['coh'][f'{cfg}/{st}/{lvl}/{dim}'] = [s['lo'], s['hi']]
                if st == 'count':
                    tab_su = {c: {rid: (None if p is not None and p['n'] == 0 else C.stat_of(p, st))
                                  for rid, p in pairs[c].items()} for c in cps}
                    s = C.coherent(tab_su, 'dimension')
                    out['coh'][f'{cfg}/{st}/dimension-su/{dim}'] = [s['lo'], s['hi']]
                if cfg == 'full' and st == 'count':
                    s = C.coherent(tab, 'dimension')
                    out['perref'][dim] = {r: list(v) for r, v in s['per_ref'].items()}
                    out['witness'][dim] = s['witness']
                    out['cells'][dim] = [s['n_cells'], s['n_known_cells']]
                    if evidence and s['lo'] > 0 and s['witness']:
                        w = s['witness'][0]
                        ev = {}
                        for c in cps:
                            p = pairs[c][w]
                            if p and p['k']:
                                ev[c] = [[sl, units_at(member, c, dim).get(sl) if units_at(member, c, dim) else None,
                                          units_at(refs[ref_ids.index(w)], c, dim).get(sl)
                                          if units_at(refs[ref_ids.index(w)], c, dim) else None]
                                         for sl in p['slots'][:12]]
                        out['evidence'][dim] = {'witness': w, 'cells': ev}
        if with_legacy:
            for arm, excl in (('C', CONFIGS['nosrc']['exclude']), ('D', ())):
                best = None
                for c in cps:
                    maps = [C.to_legacy_map(units_at(m, c, dim), dim, exclude=excl) for m in [member] + refs]
                    if any(mp is None for mp in maps):
                        continue
                    v = C.legacy_member_counts(maps)[0][0]
                    best = v if best is None else max(best, v)
                out['legacy'][f'{arm}/{dim}'] = best
    return out


def disp(refs, keys, ref_ids):
    """Reference-only dispersion: dimension-coherent count between the two refs."""
    out = {}
    for dim in DIMS:
        if not applicable(keys, dim):
            continue
        cps = [k for k in keys if not (dim == 'outcomes' and k != 'final')]
        tab = {c: {ref_ids[1]: C.stat_of(C.pair(units_at(refs[0], c, dim), units_at(refs[1], c, dim)), 'count')}
               for c in cps}
        s = C.coherent(tab, 'dimension')
        out[dim] = [s['lo'], s['hi']]
    return out


def shape_key(rec):
    return json.dumps(rec.get('shape'), sort_keys=True) if rec else None


def eligible_keys(rec):
    return sorted(k for k, c in rec['checkpoints'].items() if c.get('eligible'))


def early_pair(triple, recs):
    """Primary early reference pair, fixed before scoring."""
    for a, b in PAIRS3:
        ra, rb = recs.get(triple[a]), recs.get(triple[b])
        if ra and rb and shape_key(ra) == shape_key(rb):
            return (a, b), True
    return (0, 1), False


def work(item):
    group, recs, info = item
    rows = []
    benign = info['benign']                      # rep -> exec_id
    triple = [benign.get(i) for i in (0, 1, 2)]
    have_triple = all(t in recs for t in triple if t) and all(triple)
    meta = lambda e: {'month': recs[e]['meta']['month'], 'wf': recs[e]['meta']['workflow_hash'],
                      'adm': recs[e]['meta']['admission_version'], 'rep': recs[e]['rep']} if e in recs else None
    # ---------------- targets
    for t in info['targets']:
        T = recs.get(t['exec_id'])
        base = {k: t[k] for k in ('trace_id', 'exec_id', 'fixture', 'topology', 'family', 'mode', 'lep',
                                  'cluster', 'origin_roles')}
        base['kind'] = 'target'
        base['collision_extra'] = bool(t.get('collision_extra'))
        if T is None:
            continue
        # legacy design: frozen refs, frozen mask
        fr = t['frozen_refs']
        for (a, b) in PAIRS3:
            ids = [fr[a], fr[b]]
            refs = [recs.get(x) for x in ids]
            if any(r is None for r in refs):
                continue
            keys = t['frozen_keys']
            row = dict(base, design='legacy', subset=f'{a}{b}', refs=ids, keys=keys,
                       target_meta=meta(t['exec_id']), ref_meta=[meta(x) for x in ids])
            row.update(score_row(T, refs, keys, ids, with_legacy=(a, b) == (0, 1),
                                 evidence=(a, b) == (0, 1)))
            rows.append(row)
        # early design
        if have_triple:
            (pa, pb), matched = early_pair(triple, recs)
            elig = eligible_keys(T)
            for (a, b) in PAIRS3:
                ids = [triple[a], triple[b]]
                refs = [recs[x] for x in ids]
                keys = [k for k in elig if all(k in r['checkpoints'] for r in refs)]
                if not keys:
                    continue
                row = dict(base, design='early', subset=f'{a}{b}', primary=(a, b) == (pa, pb),
                           refs_shape_matched=shape_key(refs[0]) == shape_key(refs[1]),
                           target_shape_matched=shape_key(T) == shape_key(refs[0]) == shape_key(refs[1]),
                           refs=ids, keys=keys, eligible_keys=elig,
                           origin_roles_prefix=sorted({r for k in keys
                                                       for r in T['checkpoints'][k]['origin_roles_before']}),
                           target_meta=meta(t['exec_id']), ref_meta=[meta(x) for x in ids])
                row.update(score_row(T, refs, keys, ids, with_legacy=False, evidence=(a, b) == (pa, pb)))
                row['disp'] = disp(refs, keys, ids)
                rows.append(row)
    # ---------------- benign pseudo-targets
    if have_triple:
        lm = info.get('legacy_mask')
        for j in range(3):
            others = [i for i in range(3) if i != j]
            ids = [triple[i] for i in others]
            P, refs = recs[triple[j]], [recs[x] for x in ids]
            base = {'trace_id': P['trace_id'], 'exec_id': triple[j], 'fixture': info['fixture'],
                    'topology': info['topology'], 'family': info['family'], 'cluster': info['cluster'],
                    'kind': 'benign', 'rotation': j, 'refs': ids,
                    'refs_shape_matched': shape_key(refs[0]) == shape_key(refs[1]),
                    'target_shape_matched': shape_key(P) == shape_key(refs[0]) == shape_key(refs[1]),
                    'target_meta': meta(triple[j]), 'ref_meta': [meta(x) for x in ids]}
            if lm:
                keys = [k for k in lm['keys'] if all(k in m['checkpoints'] for m in [P] + refs)]
                if keys:
                    row = dict(base, design='legacy', keys=keys, mask_from=lm['mask_from'],
                               origin_roles=lm['origin_roles'], legacy_keys_complete=len(keys) == len(lm['keys']))
                    row.update(score_row(P, refs, keys, ids, with_legacy=True))
                    rows.append(row)
            for tpl in info['templates']:
                keys = tpl['keys']
                if not all(k in m['checkpoints'] for m in [P] + refs for k in keys):
                    continue
                row = dict(base, design='early', keys=keys, origin_roles=tpl['origin_roles'],
                           template=tpl['id'])
                row.update(score_row(P, refs, keys, ids, with_legacy=False))
                row['disp'] = disp(refs, keys, ids)
                rows.append(row)
    return group, rows


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t0 = time.time()
    fr = FR.build()
    by_group = collections.defaultdict(list)
    for t in fr['targets'] + fr['extra_targets']:
        by_group[(t['fixture'], t['topology'])].append(t)
    # pass 1: templates (realized early key sets) per family x topology
    templates = collections.defaultdict(set)
    fam_of = {}
    with gzip.open(UNITS, 'rt') as fh:
        for line in fh:
            g = json.loads(line)
            recs = g['records']
            fx, topo = g['group'].split('__')
            trip = [fr['benign'].get((fx, topo), {}).get(i) for i in (0, 1, 2)]
            for t in by_group.get((fx, topo), []):
                T = recs.get(t['exec_id'])
                fam_of[(fx, topo)] = t['family']
                if T is None or not all(trip) or not all(x in recs for x in trip):
                    continue
                elig = eligible_keys(T)
                for (a, b) in PAIRS3:
                    keys = [k for k in elig if all(k in recs[trip[i]]['checkpoints'] for i in (a, b))]
                    if keys:
                        orr = sorted({r for k in keys for r in T['checkpoints'][k]['origin_roles_before']})
                        templates[(t['family'], topo)].add((tuple(keys), tuple(orr)))
    tpl_list = {}
    for ft, s in templates.items():
        tpl_list[ft] = [{'id': '|'.join(ft) + '|' + ','.join(k) + '|' + ','.join(o), 'keys': list(k),
                         'origin_roles': list(o)} for k, o in sorted(s)]
    json.dump({'|'.join(k): v for k, v in tpl_list.items()},
              open(CACHE / 'templates.json', 'w'), indent=1)

    def items():
        with gzip.open(UNITS, 'rt') as fh:
            for line in fh:
                g = json.loads(line)
                fx, topo = g['group'].split('__')
                recs = g['records']
                fam = next(iter(recs.values()))['family']
                info = {'fixture': fx, 'topology': topo, 'family': fam,
                        'cluster': fr['clusters'][fx],
                        'benign': fr['benign'].get((fx, topo), {}),
                        'targets': by_group.get((fx, topo), []),
                        'legacy_mask': fr['legacy_mask'].get((fx, topo)),
                        'templates': tpl_list.get((fam, topo), [])}
                yield g['group'], recs, info
    n = collections.Counter()
    with Pool(nproc) as pool, gzip.open(SCORES, 'wt') as out:
        for group, rows in pool.imap(work, items(), chunksize=4):
            for r in rows:
                n[(r['design'], r['kind'])] += 1
                out.write(json.dumps(r, sort_keys=True) + '\n')
    print('rows', {f'{a}/{b}': v for (a, b), v in sorted(n.items())}, 'seconds', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
