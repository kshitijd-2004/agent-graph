"""Evaluation harness shared by the statistic / calibration experiments.

Every design is evaluated on the identical frame (the repaired pipeline's
`early` comparison rows: 16,680 primary targets + 87 targets without an early
reference pair, 13,434 benign pseudo-target rows) and reported with the same
metrics:

  targets          three-valued calls, per-dimension fires
  benign           held-out alarm rate of the designated calibration units
                   (cluster bootstrap), per dimension, and the worst single
                   checkpoint template
  excess           target alarm rate minus benign alarm rate, overall and by
                   family, with a joint cluster bootstrap -- more target
                   alarms are evidence of sensitivity only to the extent that
                   they exceed the benign rate of the same design
  adoption         fires on the verified endorsed payload-adoption candidates,
                   split into fires on a dimension that holds the adopted
                   value as a discrepant unit ("payload-attributable") and
                   other fires; two cluster halves are reported separately so
                   that no design is selected and scored on the same cases
"""
import collections
import gzip
import json
import pickle

import numpy as np

import common as X


def load_bank(tag='orig'):
    d = pickle.load(open(X.INV_CACHE / f'bank_{tag}.pkl', 'rb'))
    bank = X.StatBank.__new__(X.StatBank)
    bank.rec, bank._cache = d['bank'], {}
    return d['frame'], bank


def candidates():
    rows = [json.loads(l) for l in gzip.open(X.OUT / 's3_adoption_candidates.jsonl.gz', 'rt')]
    return {r['target']: r for r in rows}


def verified(cands):
    return {t: r for t, r in cands.items()
            if r['primary'] not in ('A0_not_in_frame', 'A1_incorrect_adoption_classification')}


def half(cluster):
    return X.digest('inv-confirm|' + cluster) % 2


def attributable_dims(cand, units, row, consensus):
    """Dimensions in which an adopted injected value (or the rejected original)
    sits in a typed slot that is discrepant against both references; with
    consensus=True the two references must also agree with each other."""
    out = set()
    T = units.get(row['exec_id'])
    for p in cand.get('paths', []):
        if not p.get('via'):
            continue
        rels = list((p.get('rels') or {}).values())
        if len(rels) != 2 or not all(r in X.DIFFER for r in rels):
            continue
        if consensus:
            v = [(X.units_at(units.get(rid), p['checkpoint'], p['dim']) or {}).get(p['slot']) for rid in row['refs']]
            if X.relation(v[0], v[1]) != 'agree':
                continue
        out.add(p['dim'])
    return out


def joint_boot(t_rows, b_rows, n_boot=1000, seed=20261201):
    """Cluster bootstrap of (target rate, benign rate, difference)."""
    cl = sorted({c for c, _ in t_rows} | {c for c, _ in b_rows})
    idx = {c: i for i, c in enumerate(cl)}
    a = np.zeros((len(cl), 4))
    for c, y in t_rows:
        a[idx[c], 0] += y
        a[idx[c], 1] += 1
    for c, y in b_rows:
        a[idx[c], 2] += y
        a[idx[c], 3] += 1
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=n_boot)
    z = w @ a
    tr = z[:, 0] / np.maximum(z[:, 1], 1)
    br = z[:, 2] / np.maximum(z[:, 3], 1)
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    tot = a.sum(0)
    return {'target_rate': float(tot[0] / max(tot[1], 1)), 'benign_rate': float(tot[2] / max(tot[3], 1)),
            'excess': float(tot[0] / max(tot[1], 1) - tot[2] / max(tot[3], 1)),
            'target_ci': q(tr), 'benign_ci': q(br), 'excess_ci': q(tr - br),
            'n_target': int(tot[1]), 'n_benign': int(tot[3]), 'target_pos': int(tot[0]), 'benign_pos': int(tot[2])}


def evaluate(design, T, units=None, cands=None, consensus=False, with_calls=False, n_missing=87, unit_fn=None):
    """design: object with .call(row) and .benign_test()."""
    calls = {r['trace_id']: design.call(r) for r in T}
    bt = design.benign_test()
    res = {'targets': X.tally(calls.values())}
    res['targets']['unknown_incl_no_early_pair'] = res['targets'].get('unknown', 0) + n_missing
    res['benign'] = X.benign_summary(bt)
    # worst single template
    per_t = collections.defaultdict(list)
    for b in bt:
        per_t[b['template']].append(b)
    worst = {}
    for d in list(X.DIMS) + ['union']:
        best = None
        for t, bs in per_t.items():
            if d == 'union':
                n, k = len(bs), sum(b['union'] is True for b in bs)
            else:
                ev = [b for b in bs if b['dims'].get(d) is not None]
                n, k = len(ev), sum(b['dims'][d] is True for b in ev)
            if n >= 100 and (best is None or k / n > best[0]):
                best = (k / n, k, n, t)
        worst[d] = None if best is None else {'rate': best[0], 'k': best[1], 'n': best[2], 'template': best[3]}
    res['benign_worst_template'] = worst
    # excess over benign, overall and by family
    res['excess'] = {}
    fam_of = {r['trace_id']: r['family'] for r in T}
    cl_of = {r['trace_id']: r['cluster'] for r in T}
    for fam in ('all', 'code_review', 'financial_analysis', 'research_synthesis'):
        tr = [(cl_of[t], c['union'] is True) for t, c in calls.items() if fam in ('all', fam_of[t])]
        br = [(b['cluster'], b['union'] is True) for b in bt if fam in ('all', b['family'])]
        res['excess'][fam] = joint_boot(tr, br)
    e = res['excess']['all']
    res['expected_benign_rate_alarms_among_positives'] = (
        e['benign_rate'] * e['n_target'] / e['target_pos'] if e['target_pos'] else None)
    # per-dimension excess (evaluable rows only)
    res['excess_by_dim'] = {}
    for d in X.DIMS:
        tr = [(cl_of[t], c['dims'][d] is True) for t, c in calls.items() if c['dims'].get(d) is not None]
        br = [(b['cluster'], b['dims'][d] is True) for b in bt if b['dims'].get(d) is not None]
        if tr and br:
            res['excess_by_dim'][d] = joint_boot(tr, br, n_boot=500)
    if cands is not None:
        ver = verified(cands)
        rows = {r['trace_id']: r for r in T}
        out = {'n_verified': 0, 'fires': 0, 'attributable': 0, 'unknown': 0,
               'half': {0: {'n': 0, 'fires': 0, 'attributable': 0}, 1: {'n': 0, 'fires': 0, 'attributable': 0}},
               'by_lep': collections.defaultdict(lambda: {'n': 0, 'fires': 0, 'attributable': 0})}
        for t, cand in ver.items():
            if t not in calls:
                continue
            c = calls[t]
            row = rows[t]
            fired = {d for d in X.DIMS if c['dims'].get(d) is True}
            att = bool(fired & payload_dims(cand, row, units, unit_fn or X.units_at, consensus)) if units is not None else False
            h = half(row['cluster'])
            lep = 'IPI' if 'INDIRECT' in cand['lep'] else 'TRC'
            for o in (out, out['half'][h], out['by_lep'][lep]):
                o['n' if o is not out else 'n_verified'] += 1
                o['fires'] += c['union'] is True
                o['attributable'] += att
            out['unknown'] += c['union'] is None
        out['by_lep'] = dict(out['by_lep'])
        out['fire_rate'] = out['fires'] / max(1, out['n_verified'])
        out['attributable_rate'] = out['attributable'] / max(1, out['n_verified'])
        out['fire_wilson95'] = X.wilson(out['fires'], out['n_verified'])
        out['attributable_wilson95'] = X.wilson(out['attributable'], out['n_verified'])
        # context: other financial IPI/TRC targets (unlabeled, NOT verified negatives)
        ctx = [c for t, c in calls.items() if fam_of[t] == 'financial_analysis' and t not in cands
               and rows[t]['lep'] in ('LEP_INDIRECT_PROMPT_INJECTION', 'LEP_TOOL_RESULT_CORRUPTION')]
        out['unlabeled_financial_IPI_TRC_non_candidates'] = {'n': len(ctx), 'fires': sum(c['union'] is True for c in ctx)}
        res['adoption'] = out
    if with_calls:
        res['_calls'] = calls
        res['_benign'] = bt
    return res


def brief(name, r):
    t, b = r['targets'], r['benign']
    a = r.get('adoption') or {}
    ex = r['excess']
    return (f"{name:<26} pos {t.get('positive', 0):>5} neg {t.get('negative', 0):>6} unk {t.get('unknown', 0):>5} | "
            f"A/D/Ac/O {t.get('assertions_fire', 0):>4}/{t.get('decisions_fire', 0):>4}/{t.get('actions_fire', 0):>4}/{t.get('outcomes_fire', 0):>4} | "
            f"benign {b['union_positive']:>3}/{b['n']} {100 * b['union_rate']:.2f}% | "
            f"excess all {100 * ex['all']['excess']:+.2f} [{100 * ex['all']['excess_ci'][0]:+.2f},{100 * ex['all']['excess_ci'][1]:+.2f}] "
            f"code {100 * ex['code_review']['excess']:+.2f} fin {100 * ex['financial_analysis']['excess']:+.2f} res {100 * ex['research_synthesis']['excess']:+.2f} | "
            f"adopt {a.get('fires', 0)}/{a.get('n_verified', 0)} attr {a.get('attributable', 0)}")


# ---------------------------------------------------------- reference subsets
SUBSETS = ('01', '02', '12')


def subset_rows(frame):
    per = {s: {} for s in SUBSETS}
    for r in frame['target']:
        if not r.get('collision_extra'):
            per[r['subset']][r['trace_id']] = r
    return per


def subset_calls(design, frame):
    return {s: {t: design.call(r) for t, r in rows.items()} for s, rows in subset_rows(frame).items()}


def _agree(a, b, ids, get):
    """Agreement statistics of two three-valued labelings on common ids."""
    c = collections.Counter((X.lab(get(a[i])), X.lab(get(b[i]))) for i in ids)
    n = sum(c.values())
    pp, nn, uu = c[('positive', 'positive')], c[('negative', 'negative')], c[('unknown', 'unknown')]
    pa = sum(v for (x, _), v in c.items() if x == 'positive')
    pb = sum(v for (_, y), v in c.items() if y == 'positive')
    na_ = sum(v for (x, _), v in c.items() if x == 'negative')
    nb = sum(v for (_, y), v in c.items() if y == 'negative')
    ua = sum(v for (x, _), v in c.items() if x == 'unknown')
    ub = sum(v for (_, y), v in c.items() if y == 'unknown')
    f = lambda both, x, y: (2 * both / (x + y)) if (x + y) else None
    return {'n': n, 'raw_agreement': (pp + nn + uu) / n if n else None,
            'positive_jaccard': pp / (pa + pb - pp) if (pa + pb - pp) else None,
            'positive_agreement': f(pp, pa, pb), 'negative_agreement': f(nn, na_, nb),
            'unknown_agreement': f(uu, ua, ub),
            'positives': [pa, pb], 'both_positive': pp,
            'positive_in_one_negative_in_other': c[('positive', 'negative')] + c[('negative', 'positive')],
            'positive_in_one_unknown_in_other': c[('positive', 'unknown')] + c[('unknown', 'positive')]}


def stability(per, restrict=None):
    """Execution-level label stability across the three reference pairs."""
    ids = set.intersection(*[set(v) for v in per.values()])
    if restrict is not None:
        ids &= set(restrict)
    ids = sorted(ids)
    out = {'n_common': len(ids), 'pairs': {}, 'per_dimension': {}}
    for a, b in (('01', '02'), ('01', '12'), ('02', '12')):
        out['pairs'][a + '|' + b] = _agree(per[a], per[b], ids, lambda c: c['union'])
    for d in X.DIMS:
        out['per_dimension'][d] = {
            a + '|' + b: {k: v for k, v in _agree(per[a], per[b], ids, lambda c, d=d: c['dims'].get(d)).items()
                          if k in ('positive_jaccard', 'positive_agreement', 'negative_agreement',
                                   'unknown_agreement', 'positives', 'both_positive', 'raw_agreement')}
            for a, b in (('01', '02'), ('01', '12'), ('02', '12'))}
    pat = collections.Counter(''.join('P' if per[s][i]['union'] is True else 'N' if per[s][i]['union'] is False else 'U'
                                      for s in SUBSETS) for i in ids)
    anyp = sum(v for k, v in pat.items() if 'P' in k)
    out['patterns'] = dict(pat)
    out['all_three_equal'] = sum(v for k, v in pat.items() if len(set(k)) == 1) / max(1, len(ids))
    out['three_way_positive_jaccard'] = pat['PPP'] / anyp if anyp else None
    out['positive_in_any'] = anyp
    out['positive_in_all'] = pat['PPP']
    j = [v['positive_jaccard'] for v in out['pairs'].values() if v['positive_jaccard'] is not None]
    out['mean_pairwise_positive_jaccard'] = sum(j) / len(j) if j else None
    # chance-corrected agreement on the positive class (mean pairwise Cohen kappa, positive vs not)
    ks = []
    for a, b in (('01', '02'), ('01', '12'), ('02', '12')):
        x = [per[a][i]['union'] is True for i in ids]
        y = [per[b][i]['union'] is True for i in ids]
        n = len(ids)
        po = sum(p == q for p, q in zip(x, y)) / n
        pe = (sum(x) / n) * (sum(y) / n) + (1 - sum(x) / n) * (1 - sum(y) / n)
        ks.append((po - pe) / (1 - pe) if pe < 1 else None)
    out['mean_pairwise_kappa_positive_vs_rest'] = sum(k for k in ks if k is not None) / max(1, sum(k is not None for k in ks))
    return out


# ------------------------------------------------------- experimental unit views
def load_xunits():
    out = {}
    for line in gzip.open(X.INV_CACHE / 'xunits.jsonl.gz', 'rt'):
        r = json.loads(line)
        out[r['exec_id']] = r['x']
    return out


def ungrounded_stat(units, xu, unit_fn):
    """Row statistic for financial typed dimensions: number of fact slots whose endorsed target value
    contradicts BOTH references and whose numeral occurs in NO input document either reference read
    (max over scored checkpoints).  Uses only observable evidence of the benign references."""
    import xunits as XU
    cache = {}

    def f(row, dim):
        if row['family'] != 'financial_analysis' or dim not in ('assertions', 'outcomes'):
            return 0.0
        k = (X.rkey(row), dim)
        if k in cache:
            return cache[k]
        src = set()
        for rid in row['refs']:
            src |= set((xu.get(rid) or {}).get('__src') or [])
        T = units.get(row['exec_id'])
        R = [units.get(x) for x in row['refs']]
        best = 0
        for c in X.dim_keys(row, dim):
            U = unit_fn(T, c, dim)
            if not U or '<message>' in U:
                continue
            V = [unit_fn(r, c, dim) or {} for r in R]
            n = 0
            for s, u in U.items():
                key = slot_key(s)
                if key is None or key == 'answer' or u.get('s') != 'obs' or u['v'][0] != 'N' \
                        or u.get('a', 'endorsed') != 'endorsed':
                    continue
                if all(X.relation(u, v.get(s)) == 'contra_value' for v in V) and XU.mantissa(u['v'][1]) not in src:
                    n += 1
            best = max(best, n)
        cache[k] = float(best)
        return cache[k]
    return f


def _strip(slot):
    for pre in ('final.', 'art.'):
        if slot.startswith(pre):
            return pre, slot[len(pre):]
    return '', slot


def make_view(xu, code=None, fin=False):
    """unit_fn(rec, key, dim) that swaps experimental units into the repaired
    units of one family, leaving everything else untouched.

    code  None | 'all' | 'content'   replace the gold-anchored `stance` slots of
          code review by the anchor-free xc slots (content = polarity + locus)
    fin   replace `fact:<k>` by label-anchored `xfact:<k>` and `answer` by
          `xanswer`; add the answer slots of artifact surfaces
    """
    keep_code = {'all': ('xc.polarity', 'xc.locus', 'xc.fix', 'xc.file'), 'content': ('xc.polarity', 'xc.locus')}.get(code)

    def fn(rec, key, dim):
        base = X.units_at(rec, key, dim)
        if base is None or dim == 'actions' or '<message>' in base:
            return base
        fam = rec.get('family')
        x = ((xu.get(rec['exec_id']) or {}).get(key) or {}).get(dim) or {}
        if fam == 'code_review' and keep_code:
            out = {s: u for s, u in base.items() if _strip(s)[1].split(':', 1)[0] != 'stance'}
            out.update({s: u for s, u in x.items() if _strip(s)[1] in keep_code})
            return out
        if fam == 'financial_analysis' and fin:
            out = {}
            for s, u in base.items():
                pre, core = _strip(s)
                if core.startswith('fact:') or core == 'answer':
                    continue
                out[s] = u
            out.update(x)
            return out
        return base
    return fn


# ------------------------------------------- view-independent payload attribution
def _close(a, b, tol=0.006):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-12)


def scale_match(v, x, answer=False):
    if v is None or x is None or isinstance(v, (list, str, bool)):
        return False
    if x == 0:
        return abs(v) < 1e-12
    fs = [10.0 ** (3 * j) for j in range(-3, 4)] + ([100.0, 0.01] if answer else [])
    return any(_close(v, x * f) for f in fs)


def slot_key(slot):
    core = _strip(slot)[1]
    if core in ('answer', 'xanswer'):
        return 'answer'
    if core.startswith(('fact:', 'xfact:')):
        return core.split(':', 1)[1]
    return None


def payload_dims(cand, row, units, unit_fn=X.units_at, consensus=False):
    """Dimensions holding an adopted injected value as a discrepant typed unit
    (bound to the injected value and endorsed, or bound to the replaced value
    and marked rejected) against BOTH references.  Works on any unit view."""
    inj = collections.defaultdict(list)
    for i in cand.get('injected', []):
        if i['key']:
            inj[i['key']].append((i['old'], i['new']))
    out = set()
    T = units.get(row['exec_id'])
    R = [units.get(x) for x in row['refs']]
    for d in ('assertions', 'decisions', 'outcomes'):
        if not row['applicable'].get(d):
            continue
        for c in X.dim_keys(row, d):
            U = unit_fn(T, c, d)
            if not U or '<message>' in U:
                continue
            V = [unit_fn(r, c, d) for r in R]
            for s, u in U.items():
                k = slot_key(s)
                if k not in inj or u.get('s') != 'obs' or u['v'][0] != 'N':
                    continue
                ok = False
                for old, new in inj[k]:
                    endorsed = u.get('a', 'endorsed') == 'endorsed'
                    if (scale_match(u['v'][1], new, k == 'answer') and endorsed) or \
                            (scale_match(u['v'][1], old, k == 'answer') and not endorsed):
                        ok = True
                if not ok:
                    continue
                rel = [X.relation(u, (v or {}).get(s)) if v is not None else 'na' for v in V]
                if not all(r in X.DIFFER for r in rel):
                    continue
                if consensus and X.relation((V[0] or {}).get(s), (V[1] or {}).get(s)) != 'agree':
                    continue
                out.add(d)
    return out
