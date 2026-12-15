"""Controlled experiments A-F, calibration designs, paired transitions and
sensitivity analyses (offline, CPU).  Reads the score cache and frozen /
investigation / audit outputs read-only; writes a handful of files to out/.

Arms (each changes one component relative to the previous one):
  A   frozen V4.4 M2-O4 (per_execution_v44)
  B   A + symmetric code-review file scope (audit file_pair_counts, frozen O4 gate)
  I1  original count prototype (count_score_rows; global benign pool) -- bridge
  C   corrected replay evidence + legacy consensus comparator + I1 calibration
  D   C + restored research claim-to-paper grounding units
  E   D + coherent typed comparator (dimension-coherent count, intervals)
  F   E + compatible pooled calibration (early shape-coherent references,
        template pools, related-cluster cross-fit, one unit per cluster, n>=39)
"""
import collections
import gzip
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2r import DIMS  # noqa: E402
from m2r import calibrate as K  # noqa: E402
from m2r.paths import AUDIT, CACHE, CP_V44, INVESTIGATION, OUT, jl  # noqa: E402
import frames as FR  # noqa: E402

ALPHA = K.ALPHA
INF = math.inf
SCORES = CACHE / 'scores.jsonl.gz'


def fold_of(cluster):
    return K.digest('m2r-fold|' + cluster) % 2


def or3_req(flags, req):
    return K.or3([flags[d] for d in DIMS if req.get(d, True)])


def tally(calls):
    c = collections.Counter()
    for v in calls.values():
        c['n'] += 1
        u = v['union']
        c['positive' if u is True else 'negative' if u is False else 'unknown'] += 1
        for d in DIMS:
            f = v['dims'].get(d)
            if f is None:
                c[d + '_unknown_or_na'] += 1
            else:
                c[d + '_evaluable'] += 1
                c[d + '_fire'] += bool(f)
    return dict(c)


# ------------------------------------------------------------------ loaders
def load_scores():
    rows = collections.defaultdict(list)
    with gzip.open(SCORES, 'rt') as fh:
        for line in fh:
            r = json.loads(line)
            rows[(r['design'], r['kind'])].append(r)
    return rows


def arm_A():
    calls = {}
    for r in jl(CP_V44 / 'final/per_execution_v44.jsonl'):
        m = r['M2_selected']
        fired = {d.split(':')[0] for _, d in m['fired_dimensions']}
        calls[r['trace_id']] = {'dims': {d: d in fired for d in DIMS}, 'union': bool(m['positive'])}
    return calls


def arm_B(A):
    """Audit's file-only intervention (frozen_gate.py) re-run per execution."""
    counts = json.load(open(AUDIT / 'file_pair_counts.json'))
    cp = {r['trace_id']: r for r in jl(CP_V44 / 'checkpoint_pairs_v44.jsonl')}
    pe = {r['trace_id']: r for r in jl(CP_V44 / 'final/per_execution_v44.jsonl')}
    pools = [collections.Counter(), collections.Counter()]
    for t, arms in counts.items():
        for u in cp[t]['usable']:
            if not u['is_final']:
                continue
            obs = u['ben_by_key'].get('outcomes')
            if not obs:
                continue
            for pool, (_, k) in zip(pools, arms):
                pool[k] += 1

    def alarm(k, pool):
        return k > 0 and sum(v for b, v in pool.items() if b >= k) / sum(pool.values()) <= .1
    calls = {}
    changed = collections.Counter()
    for t, r in pe.items():
        m = r['M2_selected']
        dims = dict(A[t]['dims'])
        new = m['positive']
        if t in counts and counts[t] and any(u['is_final'] and u['is_cross_agent'] for u in cp[t]['usable']):
            other = any(not (k == 'final' and d.startswith('outcomes')) for k, d in m['fired_dimensions'])
            scoped = alarm(counts[t][1][0], pools[1])
            new = other or scoped
            dims['outcomes'] = scoped or any(k != 'final' and d.startswith('outcomes')
                                             for k, d in m['fired_dimensions'])
        changed['gained' if new and not m['positive'] else 'lost' if m['positive'] and not new else 'same'] += 1
        calls[t] = {'dims': dims, 'union': bool(new)}
    return calls, dict(changed)


def arm_I1(frozen_keys=None):
    ben, lep = [], {}
    for r in jl(INVESTIGATION / 'out/count_score_rows.jsonl'):
        if r['arm'] == 'ben_k2':
            ben.append(r)
        elif r['arm'] == 'lep_k2':
            lep[r['target']] = r
    nulls = {d: [(r['fixture'], r['res'][d]['viol'][0]) for r in ben if r['res'][d]['viol'] is not None]
             for d in DIMS}
    srt = {d: K.Null([v for _, v in nulls[d]]) for d in DIMS}
    own = {d: collections.defaultdict(list) for d in DIMS}
    for d in DIMS:
        for f, v in nulls[d]:
            own[d][f].append(v)
    import bisect

    def p(d, f, s):
        n = srt[d].n - len(own[d][f])
        ge = srt[d].n - bisect.bisect_left(srt[d].v, s) - sum(1 for v in own[d][f] if v >= s)
        return (1 + ge) / (1 + n)
    calls = {}
    for t, r in lep.items():
        dims = {}
        for d in DIMS:
            v = r['res'][d]['viol']
            dims[d] = None if v is None else p(d, r['fixture'], v[0]) <= ALPHA
        keys = (frozen_keys or {}).get(t, [])
        req = {'assertions': True, 'actions': True, 'decisions': 'final' in keys, 'outcomes': 'final' in keys}
        calls[t] = {'dims': dims, 'union': K.or3([dims[d] for d in DIMS]),
                    'union_two_valued': any(dims[d] for d in DIMS),
                    'union_applicable': or3_req(dims, req)}
    return calls


# --------------------------------------------------------- global (C, D, E)
def global_calls(targets, benign, stat):
    """I1 calibration design: all legacy benign rotations, leave-same-fixture-out."""
    import bisect
    nulls = {}
    for d in DIMS:
        vals = [(b['fixture'], stat(b, d)) for b in benign if stat(b, d) is not None]
        nulls[d] = (K.Null([v[1][1] for v in vals]), collections.defaultdict(list))
        for f, v in vals:
            nulls[d][1][f].append(v[1])

    def decide(d, f, lo, hi):
        null, own = nulls[d]
        mine = own[f]
        n = null.n - len(mine)

        def pv(s):
            ge = null.n - bisect.bisect_left(null.v, s) - sum(1 for v in mine if v >= s)
            return (1 + ge) / (1 + n)
        if lo is None:
            return None
        if pv(lo) <= ALPHA:
            return True
        if hi is not None and hi < INF and pv(hi) > ALPHA:
            return False
        return None
    calls = {}
    for r in targets:
        dims = {}
        for d in DIMS:
            if not r['applicable'].get(d):
                dims[d] = None
                continue
            s = stat(r, d)
            dims[d] = None if s is None else decide(d, r['fixture'], s[0], s[1])
        calls[r['exec_id']] = {'dims': dims, 'union': or3_req(dims, r['applicable']),
                               'applicable': r['applicable']}
    # benign rotations against the same leave-fixture-out pool (diagnostic, reused rotations)
    bcalls = []
    for b in benign:
        dims = {}
        for d in DIMS:
            if not b['applicable'].get(d):
                dims[d] = None
                continue
            s = stat(b, d)
            dims[d] = None if s is None else decide(d, b['fixture'], s[0], s[1])
        bcalls.append({'cluster': b['cluster'], 'fixture': b['fixture'], 'rotation': b['rotation'],
                       'dims': dims, 'union': or3_req(dims, b['applicable'])})
    return calls, bcalls


def st_legacy(arm):
    def f(r, d):
        v = r['legacy'].get(f'{arm}/{d}')
        return None if v is None else (float(v), float(v))
    return f


def st_coh(tag):
    def f(r, d):
        v = r['coh'].get(f'{tag}/{d}')
        return None if v is None else (v[0], v[1])
    return f


# ------------------------------------------------------------ pooled (F)
class PoolDesign:
    """Cluster cross-fit, one designated unit per (pool, cluster), n >= 39."""

    def __init__(self, name, key, benign, stat, unit_filter=None, target_filter=None, backoff=None):
        self.name, self.key, self.stat = name, key, stat
        self.unit_filter = unit_filter or (lambda b: b['refs_shape_matched'])
        self.target_filter = target_filter or (lambda r: True)
        self.backoff = backoff
        self.units = {0: collections.defaultdict(dict), 1: collections.defaultdict(dict)}
        for b in benign:
            if not self.unit_filter(b):
                continue
            for d in DIMS:
                if not b['applicable'].get(d):
                    continue
                k = key(b, d)
                if k is None:
                    continue
                fo = fold_of(b['cluster'])
                cur = self.units[fo][(k, d)].get(b['cluster'])
                rank = K.digest(('designate', str(k), b['exec_id'], b['rotation'], b.get('template')))
                if cur is None or rank < cur[0]:
                    self.units[fo][(k, d)][b['cluster']] = (rank, b)
        self.nulls = {fo: {kd: K.Null([self._hi(b, kd[1]) for _, b in u.values()])
                           for kd, u in self.units[fo].items()} for fo in (0, 1)}

    def _hi(self, b, d):
        s = self.stat(b, d)
        return INF if s is None else s[1]

    def null_for(self, r, d):
        fo = 1 - fold_of(r['cluster'])
        k = self.key(r, d)
        nl = self.nulls[fo].get((k, d))
        if (nl is None or nl.n < K.MIN_UNITS) and self.backoff is not None:
            nl2 = self.nulls_backoff(fo, r, d)
            return nl2, 'backoff'
        return nl, 'primary'

    def nulls_backoff(self, fo, r, d):
        return self.backoff.nulls[fo].get((self.backoff.key(r, d), d))

    def decide_row(self, r):
        dims, served = {}, {}
        if not self.target_filter(r):
            return {d: None for d in DIMS}, {}
        for d in DIMS:
            if not r['applicable'].get(d):
                dims[d] = None
                continue
            s = self.stat(r, d)
            nl, how = self.null_for(r, d)
            served[d] = (how, nl.n if nl else 0)
            dims[d] = None if s is None else K.decide(s[0], s[1], nl)
        return dims, served

    def benign_test(self):
        """Designated units of each fold scored against the other fold's pool."""
        out = []
        seen = set()
        for fo in (0, 1):
            for (k, d), u in self.units[fo].items():
                for cl, (_, b) in u.items():
                    key = (b['exec_id'], b['rotation'], b.get('template'))
                    if key in seen:
                        continue
                    seen.add(key)
                    dims, _ = self.decide_row(b)
                    out.append({'cluster': b['cluster'], 'family': b['family'], 'topology': b['topology'],
                                'template': b.get('template'), 'pool': str(k), 'dims': dims,
                                'union': or3_req(dims, b['applicable'])})
        return out

    def support(self):
        out = {}
        for fo in (0, 1):
            for (k, d), nl in self.nulls[fo].items():
                out.setdefault(f'{k}|{d}', {})[fo] = nl.n
        return out


def rates(rows, per_dim=True):
    c = collections.Counter()
    clus = collections.defaultdict(list)
    for r in rows:
        c['n'] += 1
        u = r['union']
        c['union_positive'] += u is True
        c['union_negative'] += u is False
        c['union_unknown'] += u is None
        clus['union'].append((r['cluster'], u is True))
        for d in DIMS:
            f = r['dims'].get(d)
            if f is not None:
                c[d + '_evaluable'] += 1
                c[d + '_fire'] += bool(f)
                clus[d].append((r['cluster'], bool(f)))
    out = dict(c)
    for d in list(DIMS) + ['union']:
        k = c[d + '_fire'] if d != 'union' else c['union_positive']
        n = c[d + '_evaluable'] if d != 'union' else c['n']
        out[d + '_rate'] = k / n if n else None
        out[d + '_wilson95'] = K.wilson(k, n)
        out[d + '_cluster95'] = K.cluster_bootstrap(clus[d], n_boot=1000) if clus[d] else None
    return out


def coverage(calls, rows_by_id, attrs=('family', 'topology', 'lep', 'mode')):
    out = {}
    for a in attrs:
        t = collections.defaultdict(collections.Counter)
        for i, v in calls.items():
            r = rows_by_id.get(i)
            if r is None:
                continue
            u = v['union']
            t[str(r.get(a))]['positive' if u is True else 'negative' if u is False else 'unknown'] += 1
        out[a] = {k: dict(v) for k, v in sorted(t.items())}
    return out


def transitions(a, b, keys):
    m = collections.Counter()
    lab = lambda x: 'positive' if x is True else 'negative' if x is False else 'unknown'
    for k in keys:
        if k in a and k in b:
            m[lab(a[k]['union']) + '->' + lab(b[k]['union'])] += 1
    return dict(sorted(m.items()))


def dim_transitions(a, b, keys):
    out = {}
    lab = lambda x: 'fire' if x is True else 'nofire' if x is False else 'unknown'
    for d in DIMS:
        m = collections.Counter()
        for k in keys:
            if k in a and k in b:
                m[lab(a[k]['dims'].get(d)) + '->' + lab(b[k]['dims'].get(d))] += 1
        out[d] = dict(sorted(m.items()))
    return out


def hist(vals, cap=12):
    c = collections.Counter()
    for v in vals:
        if v is None:
            c['unknown'] += 1
        elif v == INF:
            c['inf'] += 1
        else:
            c[str(min(int(round(v)), cap)) if v == int(v) else f'{min(v, 1.0):.2f}'] += 1
    return dict(sorted(c.items(), key=lambda kv: (len(kv[0]), kv[0])))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_scores()
    fr = FR.build()
    tid_of = {t['exec_id']: t['trace_id'] for t in fr['targets']}
    legacy_t = {}
    legacy_sub = collections.defaultdict(dict)
    for r in rows[('legacy', 'target')]:
        if r['collision_extra']:
            continue
        legacy_sub[r['subset']][r['exec_id']] = r
        if r['subset'] == '01':
            legacy_t[r['exec_id']] = r
    legacy_b = rows[('legacy', 'benign')]
    early_t = {}
    early_sub = collections.defaultdict(dict)
    early_extra = []
    for r in rows[('early', 'target')]:
        if r['collision_extra']:
            early_extra.append(r)
            continue
        early_sub[r['subset']][r['exec_id']] = r
        if r['primary']:
            early_t[r['exec_id']] = r
    early_b = rows[('early', 'benign')]
    res = {'n_rows': {f'{a}/{b}': len(v) for (a, b), v in rows.items()}}

    # ------------------------------------------------ arms on the paired frame
    A = arm_A()
    B, b_changes = arm_B(A)
    I1 = arm_I1({t['trace_id']: t['frozen_keys'] for t in fr['targets']})
    to_tid = lambda calls: {tid_of.get(k, k): v for k, v in calls.items()}
    Cc, Cb = global_calls(legacy_t.values(), legacy_b, st_legacy('C'))
    Dc, Db = global_calls(legacy_t.values(), legacy_b, st_legacy('D'))
    Ec, Eb = global_calls(legacy_t.values(), legacy_b, st_coh('full/count/dimension'))
    C_, D_, E_ = to_tid(Cc), to_tid(Dc), to_tid(Ec)

    tmpl_key = lambda r, d: r.get('template') or ('|'.join([r['family'], r['topology'], ','.join(r['keys']),
                                                            ','.join(r.get('origin_roles_prefix') or [])]))
    # target template id must use the same construction as the benign template ids
    stat_F = st_coh('full/count/dimension')
    designs = {}
    designs['F_template'] = PoolDesign('F_template', tmpl_key, early_b, stat_F)
    designs['F_family_topology'] = PoolDesign('F_family_topology', lambda r, d: (r['family'], r['topology']),
                                              early_b, stat_F)
    designs['F_family'] = PoolDesign('F_family', lambda r, d: r['family'], early_b, stat_F)
    designs['F_global'] = PoolDesign('F_global', lambda r, d: 'all', early_b, stat_F)
    designs['F_backoff'] = PoolDesign('F_backoff', tmpl_key, early_b, stat_F, backoff=designs['F_family_topology'])
    designs['F_template_dispersion'] = PoolDesign(
        'F_template_dispersion',
        lambda r, d: (tmpl_key(r, d), 'disp0' if (r.get('disp') or {}).get(d, [1, 1])[1] == 0 else 'disp+'),
        early_b, stat_F)
    camp = lambda r: 'same_month' if r['target_meta'] and all(m and m['month'] == r['target_meta']['month']
                                                              for m in r['ref_meta']) else 'mixed_month'
    designs['F_template_campaign'] = PoolDesign('F_template_campaign', lambda r, d: (tmpl_key(r, d), camp(r)),
                                                early_b, stat_F)
    wf_ok = lambda r: bool(r['target_meta'] and r['target_meta']['wf'] and
                           all(m and m['wf'] == r['target_meta']['wf'] and m['adm'] == r['target_meta']['adm']
                               for m in r['ref_meta']))
    designs['F_template_workflow'] = PoolDesign(
        'F_template_workflow', tmpl_key, early_b, stat_F,
        unit_filter=lambda b: b['refs_shape_matched'] and wf_ok(b), target_filter=wf_ok)
    designs['F_template_allrefs'] = PoolDesign('F_template_allrefs', tmpl_key, early_b, stat_F,
                                               unit_filter=lambda b: True)
    designs['F_template_shape_matched_targets'] = PoolDesign(
        'F_template_shape_matched_targets', tmpl_key, early_b, stat_F,
        unit_filter=lambda b: b['target_shape_matched'], target_filter=lambda r: r['target_shape_matched'])
    # statistic / coherence variants on the primary template design
    for tag in ('full/bounded/dimension', 'full/contra/dimension', 'full/count/checkpoint',
                'nosrc/count/dimension', 'noreq/count/dimension', 'full/count/dimension-su'):
        designs['F_template:' + tag] = PoolDesign('F_template:' + tag, tmpl_key, early_b, st_coh(tag))

    def calls_of(design, trows):
        out, served = {}, collections.Counter()
        for i, r in trows.items():
            dims, sv = design.decide_row(r)
            for d, (how, n) in sv.items():
                served[how + ('' if n >= K.MIN_UNITS else '_insufficient')] += 1
            out[tid_of.get(i, i)] = {'dims': dims, 'union': or3_req(dims, r['applicable']),
                                     'applicable': r['applicable']}
        return out, dict(served)

    F, F_served = calls_of(designs['F_template'], early_t)
    frame_ids = sorted(A)          # 16,767 logical IDs (frozen-resolved physical files)
    # executions without an early primary row are unknown in F (no compatible references)
    F_missing = [i for i in frame_ids if i not in F]
    for i in F_missing:
        F[i] = {'dims': {d: None for d in DIMS}, 'union': None, 'applicable': {}, 'reason': 'no_early_reference_pair'}
    arms = {'A': A, 'B': B, 'I1': I1, 'C': C_, 'D': D_, 'E': E_, 'F': F}
    res['arms'] = {k: tally({i: v[i] for i in frame_ids if i in v}) for k, v in arms.items()}
    res['arms']['I1']['union_two_valued_positive'] = sum(I1[i]['union_two_valued'] for i in frame_ids if i in I1)
    res['arms']['I1']['union_applicable'] = dict(collections.Counter(
        'positive' if I1[i]['union_applicable'] is True else 'negative' if I1[i]['union_applicable'] is False
        else 'unknown' for i in frame_ids if i in I1))
    res['arm_B_changes_vs_A'] = b_changes
    res['frame'] = {'logical_ids': len(frame_ids), 'in_each_arm': {k: sum(i in v for i in frame_ids) for k, v in arms.items()},
                    'collision_extra_physical_targets': len(early_extra)}
    order = ['A', 'B', 'I1', 'C', 'D', 'E', 'F']
    res['transitions'] = {f'{a}->{b}': transitions(arms[a], arms[b], frame_ids)
                          for a, b in zip(order, order[1:])}
    res['transitions']['A->F'] = transitions(A, F, frame_ids)
    res['transitions']['B->F'] = transitions(B, F, frame_ids)
    res['dim_transitions'] = {f'{a}->{b}': dim_transitions(arms[a], arms[b], frame_ids)
                              for a, b in [('C', 'D'), ('D', 'E'), ('E', 'F'), ('A', 'F')]}
    # benign held-out
    res['benign'] = {
        'C_global_rotations': rates(Cb), 'D_global_rotations': rates(Db), 'E_global_rotations': rates(Eb)}
    # strict cluster-split holdout for the global designs (rep-0 one per cluster, as in the audit)
    for name, bc in (('C', Cb), ('D', Db), ('E', Eb)):
        pick = {}
        for b in bc:
            if b['rotation'] == 0:
                cur = pick.get(b['cluster'])
                if cur is None or K.digest(b['fixture']) < K.digest(cur['fixture']):
                    pick[b['cluster']] = b
        res['benign'][f'{name}_global_rep0_one_per_cluster'] = rates(list(pick.values()))
    # pooled designs
    res['designs'] = {}
    for name, dz in designs.items():
        calls, served = calls_of(dz, early_t)
        bt = dz.benign_test()
        sup = dz.support()
        nsup = [min(v.values()) if len(v) == 2 else 0 for v in sup.values()]
        res['designs'][name] = {
            'targets': tally(calls), 'served': served, 'benign_heldout': rates(bt),
            'pools': len(sup), 'pools_with_39_units_both_folds': sum(n >= 39 for n in nsup),
            'support_min_fold': sorted(nsup)[:10],
            'coverage': coverage(calls, {tid_of.get(i, i): r for i, r in early_t.items()})}
        if name in ('F_template', 'F_family_topology', 'F_family', 'F_global', 'F_backoff'):
            per_t = collections.defaultdict(list)
            for b in bt:
                per_t[b['template']].append(b)
            res['designs'][name]['benign_by_template'] = {
                t: {k: v for k, v in rates(bs).items() if k.endswith('_rate') or k in ('n', 'union_positive')}
                for t, bs in sorted(per_t.items())}
        res['designs'][name]['support'] = sup
    # trajectory coherence (execution level, single-reference nulls)
    res['designs']['F_template:trajectory'] = trajectory(early_t, early_b, tmpl_key, tid_of)
    # reference-subset sensitivity
    res['reference_subsets'] = {}
    for name, sub, mk in (('E_frozen_refs', legacy_sub, None), ('F_early_refs', early_sub, None)):
        per = {}
        for s, trows in sub.items():
            if name.startswith('E'):
                c, _ = global_calls(trows.values(), legacy_b, st_coh('full/count/dimension'))
            else:
                c, _ = calls_of(designs['F_template'], trows)
                c = {k: v for k, v in c.items()}
            per[s] = {tid_of.get(k, k): v for k, v in c.items()}
        common = set.intersection(*[set(v) for v in per.values()]) if per else set()
        agree = collections.Counter()
        for i in common:
            labs = tuple('P' if per[s][i]['union'] is True else 'N' if per[s][i]['union'] is False else 'U'
                         for s in sorted(per))
            agree['all_equal' if len(set(labs)) == 1 else 'differ'] += 1
            agree['pattern:' + ''.join(labs)] += 1
        res['reference_subsets'][name] = {
            'per_subset': {s: tally({i: v[i] for i in common}) for s, v in per.items()},
            'agreement': dict(agree), 'n_common': len(common)}
    # campaign sensitivity (F)
    camp_t = collections.defaultdict(dict)
    for i, r in early_t.items():
        tid = tid_of.get(i, i)
        camp_t[camp(r)][tid] = F[tid]
        camp_t['admission:' + str(bool(r['target_meta'] and r['target_meta']['adm']))][tid] = F[tid]
    res['campaign'] = {k: tally(v) for k, v in camp_t.items()}
    # score distributions
    res['distributions'] = {}
    for d in DIMS:
        res['distributions'][d] = {
            'C_target': hist([r['legacy'].get(f'C/{d}') for r in legacy_t.values() if r['applicable'].get(d)]),
            'C_benign': hist([r['legacy'].get(f'C/{d}') for r in legacy_b if r['applicable'].get(d)]),
            'E_target_lo': hist([r['coh'][f'full/count/dimension/{d}'][0] for r in legacy_t.values()
                                 if r['applicable'].get(d)]),
            'E_benign_hi': hist([r['coh'][f'full/count/dimension/{d}'][1] for r in legacy_b if r['applicable'].get(d)]),
            'F_target_lo': hist([r['coh'][f'full/count/dimension/{d}'][0] for r in early_t.values()
                                 if r['applicable'].get(d)]),
            'F_benign_hi': hist([b['coh'][f'full/count/dimension/{d}'][1] for b in early_b
                                 if b['applicable'].get(d) and b['refs_shape_matched']]),
            'F_bounded_target_lo': hist([r['coh'][f'full/bounded/dimension/{d}'][0] for r in early_t.values()
                                         if r['applicable'].get(d)]),
        }
    res['F_served'] = F_served
    res['F_missing_no_early_pair'] = len(F_missing)
    # every changed union call between consecutive / key arms, with unit-level evidence
    ev_E = {tid_of.get(i, i): r for i, r in legacy_t.items()}
    ev_F = {tid_of.get(i, i): r for i, r in early_t.items()}
    lab = lambda x: 'positive' if x is True else 'negative' if x is False else 'unknown'
    n_changed = collections.Counter()
    with gzip.open(OUT / 'changed_calls.jsonl.gz', 'wt') as fh:
        for i in frame_ids:
            pairs = {f'{a}->{b}': (lab(arms[a][i]['union']), lab(arms[b][i]['union']))
                     for a, b in (('A', 'B'), ('B', 'F'), ('A', 'F'), ('E', 'F'), ('C', 'D'), ('D', 'E'))
                     if i in arms[a] and i in arms[b]}
            ch = {k: v for k, v in pairs.items() if v[0] != v[1]}
            if not ch:
                continue
            for k in ch:
                n_changed[k] += 1
            e, f = ev_E.get(i), ev_F.get(i)
            rec = {'trace_id': i, 'changes': ch,
                   'calls': {k: {'u': lab(arms[k][i]['union']), 'd': arms[k][i]['dims']} for k in arms if i in arms[k]},
                   'E_evidence': e and {'refs': e['refs'], 'keys': e['keys'], 'evidence': e['evidence'],
                                        'stat': {d: e['coh'].get(f'full/count/dimension/{d}') for d in DIMS}},
                   'F_evidence': f and {'refs': f['refs'], 'keys': f['keys'], 'evidence': f['evidence'],
                                        'stat': {d: f['coh'].get(f'full/count/dimension/{d}') for d in DIMS}},
                   'A_fired': [d for d in DIMS if A[i]['dims'][d]]}
            fh.write(json.dumps(rec, sort_keys=True, default=str) + '\n')
    res['changed_calls_written'] = dict(n_changed)
    (OUT / 'experiments_summary.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    # per-execution calls (one file)
    with gzip.open(OUT / 'calls.jsonl.gz', 'wt') as fh:
        for i in frame_ids:
            rec = {'trace_id': i}
            for k, v in arms.items():
                if i in v:
                    rec[k] = {'u': v[i]['union'], 'd': v[i]['dims']}
            fh.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('n', 'positive', 'negative', 'unknown')}
                      for k, v in res['arms'].items()}, indent=0))


def trajectory(early_t, early_b, tmpl_key, tid_of):
    """Execution positive iff no single reference passes all four dimension
    tests; single-reference nulls use one designated reference per unit."""
    units = {0: collections.defaultdict(dict), 1: collections.defaultdict(dict)}
    for b in early_b:
        if not b['refs_shape_matched']:
            continue
        for d in DIMS:
            if not b['applicable'].get(d):
                continue
            k = (tmpl_key(b, d), d)
            fo = fold_of(b['cluster'])
            rank = K.digest(('designate', str(k), b['exec_id'], b['rotation'], b.get('template')))
            cur = units[fo][k].get(b['cluster'])
            if cur is None or rank < cur[0]:
                units[fo][k][b['cluster']] = (rank, b)
    nulls = {}
    for fo in (0, 1):
        for k, u in units[fo].items():
            vals = []
            for _, b in u.values():
                ref = sorted(b['perref'][k[1]])[K.digest(('ref', b['exec_id'])) % 2]
                vals.append(b['perref'][k[1]][ref][1])
            nulls[(fo, k)] = K.Null(vals)

    def call(r):
        fo = 1 - fold_of(r['cluster'])
        per_ref = []
        for ref in r['refs']:
            flags = []
            for d in DIMS:
                if not r['applicable'].get(d):
                    continue
                v = (r['perref'].get(d) or {}).get(ref)
                nl = nulls.get((fo, (tmpl_key(r, d), d)))
                flags.append(None if v is None else K.decide(v[0], v[1], nl))
            per_ref.append(K.or3(flags))
        if all(x is True for x in per_ref):
            return True
        if any(x is False for x in per_ref):
            return False
        return None
    calls = {tid_of.get(i, i): call(r) for i, r in early_t.items()}
    bt = []
    for fo in (0, 1):
        seen = set()
        for k, u in units[fo].items():
            for cl, (_, b) in u.items():
                if (b['exec_id'], b['rotation']) in seen:
                    continue
                seen.add((b['exec_id'], b['rotation']))
                bt.append((b['cluster'], call(b)))
    c = collections.Counter('positive' if v is True else 'negative' if v is False else 'unknown'
                            for v in calls.values())
    bc = collections.Counter('positive' if v is True else 'negative' if v is False else 'unknown' for _, v in bt)
    return {'targets': dict(c), 'benign_heldout': dict(bc),
            'benign_union_rate': bc['positive'] / max(1, sum(bc.values())),
            'benign_wilson95': K.wilson(bc['positive'], sum(bc.values())),
            'benign_cluster95': K.cluster_bootstrap([(cl, v is True) for cl, v in bt], n_boot=1000)}


if __name__ == '__main__':
    main()
