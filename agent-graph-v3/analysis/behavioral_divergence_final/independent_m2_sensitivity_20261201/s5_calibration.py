"""Section 5: calibration and statistical power.

Controlled experiments on the identical frame, each isolating one candidate
explanation of the low sensitivity:

  null_composition     what the benign null of each dimension is made of
                       (contradiction vs novelty vs omission vs unavailable)
  saturation           pools in which the alpha = .025 threshold is unattainable
  calibration_support  2-fold cross-fit (n ~ 130 per pool) vs leave-one-cluster-
                       out (n ~ 260-300)
  conservativeness     conservative vs randomized conformal p-values (the
                       randomized version is reported only to bound the cost
                       of ties; it is never proposed for individual decisions)
  template_3p8         the research coordinator-workers outcome template:
                       distribution of its benign alarm rate over random fold
                       assignments
  compatibility        campaign (same vs mixed collection month), execution
                       shape, workflow hash: benign alarm rates inside the
                       template pools
  pooling              template vs campaign-aware vs partially pooled keys
  missingness          dropping unavailable slots (as the repaired pipeline
                       does) vs honest intervals, with and without treating an
                       unresolved submission pointer as "no authored artifact"
  design_matrix        every statistic x calibration design with the common
                       metric set of harness.evaluate

Output: out/s5_calibration.json
"""
import collections
import math
import random

import common as X
import harness as H


def tail(nl, s):
    return nl.ge(s) / max(1, nl.n)


def main():
    frame, bank = H.load_bank('orig')
    units = X.load_units()
    T = X.primary_targets(frame)
    B = frame['benign']
    cands = H.candidates()
    res = {}
    brow = {(b['exec_id'], b['rotation'], b.get('template')): b for b in B}
    fam_short = {'code_review': 'code', 'financial_analysis': 'fin', 'research_synthesis': 'res'}

    # ------------------------------------------------ null composition
    base = X.Engine(B, bank.stat('count'), mode='loco')
    des = base.benign_units()
    comp = {}
    for fam in fam_short:
        for d in X.DIMS:
            rows = [b for b in des if b['family'] == fam and b['applicable'].get(d)]
            if not rows:
                continue
            c = collections.Counter()
            for b in rows:
                c['n'] += 1
                for nm in ('count', 'contra', 'novel', 'omit', 'cc', 'om', 'nv'):
                    lo, hi = bank.stat(nm)(b, d)
                    if nm == 'count':
                        c['undetermined'] += hi == X.INF
                        c['count>=2'] += lo >= 2 and hi < X.INF
                        c['count>=4'] += lo >= 4 and hi < X.INF
                    c[nm + '>=1'] += lo >= 1 and hi < X.INF
            comp[fam_short[fam] + '|' + d] = {k: (v if k == 'n' else round(v / c['n'], 4)) for k, v in c.items()}
    res['null_composition'] = {
        'note': 'share of designated benign calibration units (one per related cluster per template pool) whose '
                'dimension statistic is >= the stated value; pairwise statistics use min over references of max '
                'over checkpoints, consensus statistics (cc/om/nv) use max over checkpoints',
        'by_family_dimension': comp}

    # ------------------------------------------------ saturation
    sat = {}
    tmpl = sorted({b['template'] for b in des})
    for nm in ('count', 'contra'):
        for mode in ('crossfit', 'loco'):
            e = X.Engine(B, bank.stat(nm), mode=mode)
            dead = collections.Counter()
            rows_dead = collections.Counter()
            total = collections.Counter()
            detail = {}
            for r in T:
                for d in X.DIMS:
                    if not r['applicable'].get(d):
                        continue
                    th = e.threshold(r, d)
                    total[(r['family'], d)] += 1
                    if th is None:
                        continue
                    if th == X.INF:
                        rows_dead[(r['family'], d)] += 1
            sat[f'{nm}/{mode}'] = {
                'target_dimension_tests_with_unattainable_threshold':
                    {fam_short[f] + '|' + d: {'n': total[(f, d)], 'dead': rows_dead[(f, d)],
                                              'share': rows_dead[(f, d)] / total[(f, d)]}
                     for (f, d) in sorted(total)},
                'note': 'threshold unattainable = more than alpha of the null sample is undetermined (infinite upper '
                        'bound), so no finite statistic can reach p <= alpha'}
    # the highest finite value any target reaches vs the threshold, count statistic, cross-fit (F)
    e = X.Engine(B, bank.stat('count'))
    cap = {}
    for r in T:
        for d in X.DIMS:
            if not r['applicable'].get(d):
                continue
            th = e.threshold(r, d)
            lo, hi = bank.stat('count')(r, d)
            k = (fam_short[r['family']] + '|' + d)
            c = cap.setdefault(k, {'n': 0, 'lo>=1': 0, 'lo>=1_and_below_threshold': 0, 'fires': 0, 'threshold_values': collections.Counter()})
            c['n'] += 1
            c['lo>=1'] += lo >= 1
            c['fires'] += th is not None and lo >= th
            c['lo>=1_and_below_threshold'] += lo >= 1 and (th is None or lo < th)
            c['threshold_values']['none' if th is None else 'inf' if th == X.INF else str(int(math.floor(th)) + 1)] += 1
    for c in cap.values():
        c['threshold_values'] = dict(c['threshold_values'])
        c['share_of_discrepant_targets_below_threshold'] = c['lo>=1_and_below_threshold'] / max(1, c['lo>=1'])
    sat['F_count_crossfit_minimum_count_needed_to_fire'] = cap
    res['saturation'] = sat

    # ------------------------------------------------ conservativeness (ties)
    cons = {}
    for nm in ('count', 'contra'):
        e = X.Engine(B, bank.stat(nm), mode='loco')
        c = collections.Counter()
        rng = random.Random(20261201)
        for r in T:
            for d in X.DIMS:
                if not r['applicable'].get(d):
                    continue
                s = bank.stat(nm)(r, d)
                nl = e.null_for(r, d)
                if s is None or nl is None or nl.n < X.MIN_UNITS or s[1] == X.INF:
                    continue
                gt = nl.n - __import__('bisect').bisect_right(nl.v, s[0])
                eq = nl.ge(s[0]) - gt
                p_cons = (1 + gt + eq) / (nl.n + 1)
                p_rand = (gt + rng.random() * (eq + 1)) / (nl.n + 1)
                c['tests'] += 1
                c['conservative_fire'] += p_cons <= X.ALPHA
                c['randomized_fire'] += p_rand <= X.ALPHA
                c['strict_only_fire'] += (1 + gt) / (nl.n + 1) <= X.ALPHA
        cons[nm] = dict(c)
    res['conservativeness'] = {
        'note': 'determinate target dimension tests, LOCO pools.  conservative: ties count against rejection (used '
                'for decisions).  randomized: ties broken uniformly (valid on average, unusable for individual '
                'calls).  strict_only: ties ignored entirely (an upper bound that is NOT a valid test).',
        'by_statistic': cons}

    # ------------------------------------------------ the 3.8% template
    t38 = 'research_synthesis|coordinator_workers|final,handoff:specialist_b#1,handoff:synthesizer#1|specialist_a'
    e = X.Engine(B, bank.stat('count'))
    vals = e.vals[(t38, 'outcomes')]
    dist = collections.Counter('inf' if v == X.INF else int(v) for v in vals.values())
    obs = {}
    for mode in ('crossfit', 'loco'):
        em = X.Engine(B, bank.stat('count'), mode=mode)
        bt = [b for b in em.benign_test() if b['template'] == t38 and b['dims'].get('outcomes') is not None]
        obs[mode] = {'k': sum(b['dims']['outcomes'] is True for b in bt), 'n': len(bt)}
    rng = random.Random(7)
    cl = sorted(vals)
    sims = []
    for _ in range(2000):
        f = {c: rng.random() < .5 for c in cl}
        a = sorted(v for c, v in vals.items() if f[c])
        b = sorted(v for c, v in vals.items() if not f[c])
        k = 0
        for mine, other in ((a, b), (b, a)):
            nl = X.Null(other)
            if nl.n < X.MIN_UNITS:
                continue
            k += sum(nl.p(v) <= X.ALPHA for v in mine)
        sims.append(k / len(cl))
    sims.sort()
    res['template_3p8'] = {
        'template': t38, 'dimension': 'outcomes', 'null_distribution': dict(sorted(dist.items(), key=lambda kv: str(kv[0]))),
        'observed': obs,
        'random_two_fold_splits': {'n_splits': len(sims), 'mean_rate': sum(sims) / len(sims),
                                   'q025': sims[int(.025 * len(sims))], 'median': sims[len(sims) // 2],
                                   'q975': sims[int(.975 * len(sims))],
                                   'share_of_splits_with_rate_at_least_observed':
                                       sum(s >= obs['crossfit']['k'] / max(1, obs['crossfit']['n']) for s in sims) / len(sims)},
        'binomial_p_of_observed_vs_nominal': H_binom(obs['crossfit']['k'], obs['crossfit']['n'], X.ALPHA)}

    # ------------------------------------------------ compatibility inside template pools
    camp = lambda r: 'same_month' if r['target_meta'] and all(m and m['month'] == r['target_meta']['month']
                                                              for m in r['ref_meta']) else 'mixed_month'
    wf_ok = lambda r: bool(r['target_meta'] and r['target_meta']['wf'] and all(
        m and m['wf'] == r['target_meta']['wf'] and m['adm'] == r['target_meta']['adm'] for m in r['ref_meta']))
    compat = {}
    for nm in ('count', 'contra'):
        e = X.Engine(B, bank.stat(nm), mode='loco')
        bt = e.benign_test()
        calls = {r['trace_id']: e.call(r) for r in T}
        out = {}
        for label, fn in (('campaign', camp), ('target_shape_matched', lambda r: str(bool(r.get('target_shape_matched')))),
                          ('workflow_and_admission_identical', lambda r: str(wf_ok(r)))):
            g = collections.defaultdict(lambda: collections.Counter())
            for b in bt:
                k = fn(brow[(b['exec_id'], b['rotation'], b['template'])])
                g[k]['benign_n'] += 1
                g[k]['benign_pos'] += b['union'] is True
            for r in T:
                k = fn(r)
                g[k]['target_n'] += 1
                g[k]['target_pos'] += calls[r['trace_id']]['union'] is True
            tab = {}
            for k, c in g.items():
                tab[k] = dict(c, benign_rate=c['benign_pos'] / max(1, c['benign_n']),
                              target_rate=c['target_pos'] / max(1, c['target_n']),
                              benign_wilson95=X.wilson(c['benign_pos'], c['benign_n']))
            ks = sorted(tab)
            if len(ks) == 2:
                a, b_ = tab[ks[0]], tab[ks[1]]
                tab['fisher_p_benign_rates_differ'] = fisher(a['benign_pos'], a['benign_n'] - a['benign_pos'],
                                                             b_['benign_pos'], b_['benign_n'] - b_['benign_pos'])
            out[label] = tab
        compat[nm] = out
    res['compatibility'] = compat

    # ------------------------------------------------ pooling keys
    tk = X.template_key
    keys = {
        'template': tk,
        'template_x_campaign': lambda r, d=None: tk(r) + '|' + camp(r),
        'template_same_month__family_topology_mixed': lambda r, d=None: tk(r) if camp(r) == 'same_month' else
        r['family'] + '|' + r['topology'] + '|mixed',
        'template_same_month__family_mixed': lambda r, d=None: tk(r) if camp(r) == 'same_month' else r['family'] + '|mixed',
        'family_topology': lambda r, d=None: r['family'] + '|' + r['topology'],
        'family': lambda r, d=None: r['family'],
    }
    typed_contra = lambda row, dim: bank.stat('count' if dim == 'actions' else 'contra')(row, dim)
    pool = {}
    for kname, kf in keys.items():
        for sname, sf in (('count', bank.stat('count')), ('contra_typed+count_actions', typed_contra)):
            dz = X.Engine(B, sf, key=kf, mode='loco')
            r = H.evaluate(dz, T, units, cands, with_calls=True)
            bt = r.pop('_benign')
            r.pop('_calls')
            # benign rate inside each campaign stratum and worst template, to expose hidden miscalibration
            st = collections.defaultdict(collections.Counter)
            for b in bt:
                k = camp(brow[(b['exec_id'], b['rotation'], b['template'])])
                st[k]['n'] += 1
                st[k]['pos'] += b['union'] is True
            r['benign_by_campaign'] = {k: dict(v, rate=v['pos'] / max(1, v['n'])) for k, v in st.items()}
            pool[f'{sname}|{kname}'] = r
            print(H.brief(f'{sname[:14]}|{kname[:28]}', r), {k: round(v['rate'], 4) for k, v in r['benign_by_campaign'].items()})
    res['pooling'] = pool

    # ------------------------------------------------ missingness
    def art_fix(rec, key, dim):
        """Experimental unit view: when the final submission pointer does not resolve to an
        agent-authored artifact (it names a source document, nothing, or a never-written path),
        the delivered-artifact slots are 'not stated' (no authored artifact exists; the inventory
        is complete) instead of 'unavailable'.  The pointer status itself stays a compared unit."""
        u = X.units_at(rec, key, dim)
        if u is None or dim != 'outcomes':
            return u
        st = u.get('submit_status')
        if st and st.get('s') == 'obs' and st['v'][1] != 'resolved':
            return {k: ({'s': 'ns'} if k.startswith('art.') and v.get('s') == 'na' else v) for k, v in u.items()}
        return u
    rows_all = [r for r in frame['target'] if r.get('primary') and not r.get('collision_extra')] + B
    bank_fix = X.StatBank(rows_all, units, unit_fn=art_fix)
    miss = {}
    for name, bk, st in (('drop_unavailable (repaired pipeline rule) count', bank, 'count'),
                         ('honest_interval count', bank, 'count_na'),
                         ('honest_interval count + unresolved pointer = no artifact', bank_fix, 'count_na'),
                         ('drop_unavailable contra', bank, 'contra'),
                         ('honest_interval contra', bank, 'contra_na'),
                         ('honest_interval contra + unresolved pointer = no artifact', bank_fix, 'contra_na')):
        dz = X.Engine(B, bk.stat(st), mode='loco')
        r = H.evaluate(dz, T, units, cands)
        miss[name] = r
        print(H.brief(name[:26], r))
    # how many F negatives contain a dropped unavailable slot in the witness comparison
    f_eng = X.Engine(B, bank.stat('count'))
    neg_with_na = collections.Counter()
    for r in T:
        c = f_eng.call(r)
        if c['union'] is not False:
            continue
        neg_with_na['F_negatives'] += 1
        anyna = False
        dims_na = 0
        for d in X.DIMS:
            if not r['applicable'].get(d):
                continue
            lo, hi = bank.stat('count')(r, d)
            lo2, hi2 = bank.stat('count_na')(r, d)
            if hi2 > hi:
                dims_na += 1
                anyna = True
        neg_with_na['negatives_with_a_dropped_unavailable_slot'] += anyna
        neg_with_na['by_family:' + r['family'] + ':with_na'] += anyna
        neg_with_na['by_family:' + r['family'] + ':n'] += 1
    res['missingness'] = {'designs': miss, 'F_negatives_resting_on_dropped_unavailable_slots': dict(neg_with_na)}

    # ------------------------------------------------ design matrix
    DS = {'assertions': 'cc', 'decisions': 'cc', 'outcomes': 'cc', 'actions': 'ca'}
    matrix = {}
    for name, dz, cns in (
            ('F: count / crossfit', X.Engine(B, bank.stat('count')), False),
            ('count / loco', X.Engine(B, bank.stat('count'), mode='loco'), False),
            ('bounded / crossfit', X.Engine(B, bank.stat('bounded')), False),
            ('bounded / loco', X.Engine(B, bank.stat('bounded'), mode='loco'), False),
            ('contra / crossfit', X.Engine(B, bank.stat('contra')), False),
            ('contra / loco', X.Engine(B, bank.stat('contra'), mode='loco'), False),
            ('contra typed + count actions / crossfit', X.Engine(B, typed_contra), False),
            ('contra typed + count actions / loco', X.Engine(B, typed_contra, mode='loco'), False),
            ('lexicographic / loco', X.Engine(B, bank.stat('lex'), mode='loco'), False),
            ('consensus contradiction / crossfit', X.Engine(B, bank.stat('cc')), True),
            ('consensus contradiction / loco', X.Engine(B, bank.stat('cc'), mode='loco'), True),
            ('consensus any violation / loco', X.Engine(B, bank.stat('ca'), mode='loco'), True),
            ('consensus dimension-specific / loco', X.Engine(B, bank.stat(DS), mode='loco'), True),
            ('Bonferroni cc|om|nv inside dimension / loco', X.Combined(B, bank, {
                'assertions': ['cc', 'om', 'nv'], 'decisions': ['cc', 'om', 'nv'], 'outcomes': ['cc', 'om', 'nv'],
                'actions': ['om', 'nv']}), True),
            ('Bonferroni contradiction|presence inside dimension / loco', X.Combined(B, bank, {
                'assertions': ['contra', 'presence'], 'decisions': ['contra', 'presence'],
                'outcomes': ['contra', 'presence'], 'actions': ['count']}), False)):
        matrix[name] = H.evaluate(dz, T, units, cands, consensus=cns)
        print(H.brief(name[:26], matrix[name]))
    res['design_matrix'] = matrix
    X.jdump(res, 's5_calibration.json')


def H_binom(k, n, p):
    q = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k))
    return max(0.0, 1 - q)


def fisher(a, b, c, d):
    """Two-sided Fisher exact p-value for the table [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    N = n1 + n2
    lg = math.lgamma
    logp = lambda x: (lg(n1 + 1) - lg(x + 1) - lg(n1 - x + 1) + lg(n2 + 1) - lg(k - x + 1) - lg(n2 - k + x + 1)
                      - (lg(N + 1) - lg(k + 1) - lg(N - k + 1)))
    lo, hi = max(0, k - n2), min(k, n1)
    p0 = logp(a)
    return float(min(1.0, sum(math.exp(logp(x)) for x in range(lo, hi + 1) if logp(x) <= p0 + 1e-9)))


if __name__ == '__main__':
    main()
