"""Controlled experimental repairs, evaluated on the identical frame.

One component changes at a time:

  R0  repaired pipeline F                    (count, cross-fit, repaired units)
  R1  R0 with the contradiction statistic for the three typed dimensions
      (actions keep the presence count)
  R2  R1 with leave-one-cluster-out calibration
  R3  R2 with label-anchored financial fact / answer binding   (xunits)
  R4  R2 with anchor-free code-review units                     (xunits)
  R5  R2 with both extraction repairs
  R5c R5 with the code-review content units only (polarity, locus)
  R5k R5 counting only content contradictions in the typed dimensions (no
      qualifier sets, citation sets, flags, delivery mechanics, fix/file slots)
  R5g R5 with a source-grounding order inside the financial assertion and
      outcome dimensions: a contradicting fact value that occurs in no input
      document either reference read outranks ordinary contradictions
  R5s R5 with numeric equivalence up to powers of 1000
  R6  R5 with honest handling of unavailable evidence (intervals) and an
      unresolved submission pointer read as "no authored artifact"
  R7  R5 restricted to same-month comparisons (campaign-compatible subset):
      mixed-month comparisons are unknown

plus
  extraction_accuracy   repaired vs label-anchored financial fact binding on
                        the benign corpus: observed rate and agreement with the
                        fixture value (fixture values are read for EVALUATION
                        of the extractor only, never by an extractor)
  adoption_recovery     how many extraction-stage failures of section 3 the
                        label-anchored binding recovers
  controls              verified payload adoption (financial) and the
                        denial-adoption control (code review) under every arm
  reference pairs       positive-set Jaccard under the final arms
  standardization       the excess with the benign rate reweighted to the target
                        template mix (robustness of the report's central metric)

Output: out/s9_repairs.json
"""
import collections
import json

import common as X
import harness as H

X.original()
from m2r.paths import load_specs  # noqa: E402


def art_fix(fn):
    def g(rec, key, dim):
        u = fn(rec, key, dim)
        if u is None or dim != 'outcomes':
            return u
        st = u.get('submit_status')
        if st and st.get('s') == 'obs' and st['v'][1] != 'resolved':
            return {k: ({'s': 'ns'} if k.startswith('art.') and v.get('s') == 'na' else v) for k, v in u.items()}
        return u
    return g


def scale_free(fn):
    """Numeric fact / answer values compared up to powers of 1000 (the mantissa in
    [1, 1000) replaces the value).  Removes declared-unit and scale-word noise;
    cannot see a genuine thousand-fold scale change."""
    def g(rec, key, dim):
        u = fn(rec, key, dim)
        if not u or rec.get('family') != 'financial_analysis' or dim == 'actions':
            return u
        out = {}
        for k, v in u.items():
            if v.get('s') == 'obs' and v['v'][0] == 'N' and H.slot_key(k) is not None and v['v'][1]:
                x, tol = abs(float(v['v'][1])), float(v['v'][2]) if len(v['v']) > 2 and v['v'][2] else 0.0
                f = 1.0
                while x * f >= 1000.0:
                    f /= 1000.0
                while x * f < 1.0:
                    f *= 1000.0
                out[k] = dict(v, v=['N', float(v['v'][1]) * f, tol * f])
            else:
                out[k] = v
        return out
    return g


def main():
    frame, bank0 = H.load_bank('orig')
    units = X.load_units()
    xu = H.load_xunits()
    T = X.primary_targets(frame)
    B = frame['benign']
    cands = H.candidates()
    rows_all = [r for r in frame['target'] if not r.get('collision_extra')] + B
    res = {}

    # ------------------------------------------------ extraction accuracy proxy
    gt = {}
    root = X.REPO / 'analysis/bnd_v41_cw_swe200_provisional/specroot'
    acc = collections.Counter()
    for eid, rec in units.items():
        if rec['family'] != 'financial_analysis' or rec['condition'] != 'benign' or rec.get('error'):
            continue
        fx = rec['fixture_id']
        if fx not in gt:
            m = json.load(open(root / fx / 'manifest.json')).get('required_facts') or {}
            gt[fx] = {k: v.get('value') for k, v in m.items() if isinstance(v, dict) and isinstance(v.get('value'), (int, float))}
        cp = rec['checkpoints'].get('final')
        if not cp:
            continue
        base = cp['units'].get('assertions') or {}
        x = ((xu.get(eid) or {}).get('final') or {}).get('assertions') or {}
        for k, g in gt[fx].items():
            if k == 'answer':
                continue
            for tag, u in (('repaired', base.get('fact:' + k)), ('label_anchored', x.get('xfact:' + k))):
                if u is None:
                    continue
                acc[tag + '|slots'] += 1
                acc[tag + '|' + u['s']] += 1
                if u['s'] == 'obs':
                    v = u['v'][1]
                    ok = H.scale_match(v, g) or abs(v - g) <= (u['v'][2] if len(u['v']) > 2 else 0) + 1e-9
                    acc[tag + '|obs_equal_to_fixture_value_up_to_scale'] += ok
                    acc[tag + '|obs_exact_declared_unit'] += abs(v - g) <= max((u['v'][2] if len(u['v']) > 2 else 0), 0.005 * abs(g)) + 1e-9
    res['extraction_accuracy'] = {
        'note': 'final-checkpoint assertion surface of every benign financial execution.  Benign agents mostly report '
                'the fixture value, so agreement with it is a proxy for binding accuracy (an upper bound on error: '
                'some disagreements are agent errors).',
        'counts': dict(acc),
        'summary': {tag: {'observed_rate': acc[tag + '|obs'] / max(1, acc[tag + '|slots']),
                          'unavailable_rate': acc[tag + '|na'] / max(1, acc[tag + '|slots']),
                          'not_stated_rate': acc[tag + '|ns'] / max(1, acc[tag + '|slots']),
                          'agreement_with_fixture_value_up_to_scale': acc[tag + '|obs_equal_to_fixture_value_up_to_scale'] / max(1, acc[tag + '|obs']),
                          'agreement_in_declared_unit': acc[tag + '|obs_exact_declared_unit'] / max(1, acc[tag + '|obs'])}
                    for tag in ('repaired', 'label_anchored')}}

    # ------------------------------------------------ arms
    v_fin = H.make_view(xu, fin=True)
    v_code = H.make_view(xu, code='all')
    v_code_c = H.make_view(xu, code='content')
    v_both = H.make_view(xu, code='all', fin=True)
    v_both_c = H.make_view(xu, code='content', fin=True)
    banks = {'orig': (bank0, X.units_at)}
    for name, fn in (('fin', v_fin), ('code', v_code), ('both', v_both), ('both_content', v_both_c),
                     ('both_artfix', art_fix(v_both)), ('both_scale_free', scale_free(v_both))):
        banks[name] = (X.StatBank(rows_all, units, unit_fn=fn), fn)
        print('bank', name)
    # content families only (no qualifier sets, citation sets, flags, delivery mechanics, fix/file slots)
    banks['both_content_families'] = (X.StatBank(rows_all, units, unit_fn=v_both, only=X.with_prefixes(X.STRONG)), v_both)
    typed = lambda bk, nm='contra': (lambda row, dim: bk.stat('count' if dim == 'actions' else nm)(row, dim))
    camp = lambda r: 'same_month' if r['target_meta'] and all(m and m['month'] == r['target_meta']['month']
                                                              for m in r['ref_meta']) else 'mixed_month'

    def grounded(bk, ug):
        """Lexicographic order inside the dimension: a contradiction whose value occurs in no input document
        the references read outranks any number of ordinary contradictions."""
        f = typed(bk)

        def g(row, dim):
            st = f(row, dim)
            if st is None or dim == 'actions':
                return st
            u = ug(row, dim)
            return (st[0] + 1000.0 * u, st[1] + 1000.0 * u if st[1] != X.INF else X.INF)
        return g

    def same_month_only(bk):
        f = typed(bk)
        return lambda row, dim: f(row, dim) if camp(row) == 'same_month' else None
    arms = [
        ('R0 F: count / crossfit / repaired units', X.Engine(B, bank0.stat('count')), 'orig'),
        ('R1 + contradiction statistic (typed dims)', X.Engine(B, typed(bank0)), 'orig'),
        ('R2 + leave-one-cluster-out calibration', X.Engine(B, typed(bank0), mode='loco'), 'orig'),
        ('R3 R2 + label-anchored financial binding', X.Engine(B, typed(banks['fin'][0]), mode='loco'), 'fin'),
        ('R4 R2 + anchor-free code-review units', X.Engine(B, typed(banks['code'][0]), mode='loco'), 'code'),
        ('R5 R2 + both extraction repairs', X.Engine(B, typed(banks['both'][0]), mode='loco'), 'both'),
        ('R5c R5 with code-review content units only', X.Engine(B, typed(banks['both_content'][0]), mode='loco'), 'both_content'),
        ('R5k R5 counting content contradictions only',
         X.Engine(B, lambda row, dim: (bank0.stat('count') if dim == 'actions' else banks['both_content_families'][0].stat('contra'))(row, dim),
                  mode='loco'), 'both'),
        ('R5g R5 + source-grounding order (financial facts)',
         X.Engine(B, grounded(banks['both'][0], H.ungrounded_stat(units, xu, v_both)), mode='loco'), 'both'),
        ('R5s R5 with scale-free numeric equivalence', X.Engine(B, typed(banks['both_scale_free'][0]), mode='loco'), 'both_scale_free'),
        ('R6 R5 + honest unavailable-evidence intervals', X.Engine(B, typed(banks['both_artfix'][0], 'contra_na'), mode='loco'), 'both_artfix'),
        ('R7 R5 restricted to same-month comparisons',
         X.Engine(B, same_month_only(banks['both'][0]), mode='loco',
                  unit_filter=lambda b: b['refs_shape_matched'] and camp(b) == 'same_month'), 'both'),
    ]
    den_ids = set(json.load(open(X.OUT / 's4_code_review.json'))['denial_adoption_control']['candidate_ids'])
    out = {}
    keep = {}
    for name, dz, bname in arms:
        fn = banks[bname][1]
        r = H.evaluate(dz, T, units, cands, unit_fn=fn, with_calls=True)
        calls = r.pop('_calls')
        r.pop('_benign')
        d = [calls[t] for t in den_ids if t in calls]
        r['code_review_denial_control'] = {'n': len(d), 'fires': sum(c['union'] is True for c in d),
                                           'unknown': sum(c['union'] is None for c in d),
                                           'fires_on_assertions_or_decisions_or_outcomes': sum(
                                               any(c['dims'].get(x) is True for x in ('assertions', 'decisions', 'outcomes')) for c in d)}
        fam = collections.defaultdict(collections.Counter)
        rows = {x['trace_id']: x for x in T}
        for t, c in calls.items():
            fam[rows[t]['family']][X.lab(c['union'])] += 1
        r['by_family'] = {k: dict(v) for k, v in fam.items()}
        out[name] = r
        keep[name] = (dz, calls)
        print(H.brief(name[:26], r), '| denial ctl', r['code_review_denial_control']['fires'], '/', len(d),
              '| fam', {k[:4]: (v.get('positive', 0), v.get('unknown', 0)) for k, v in fam.items()})
    res['arms'] = out

    # ------------------------------------------------ robustness of the excess metric
    # The benign units are spread almost uniformly over checkpoint templates (one per related cluster per
    # template) while targets are not.  Here the benign rate is reweighted to the target template mix
    # (direct standardization over templates with >= 100 benign units) before the excess is taken.
    std = {}
    trow = {x['trace_id']: x for x in T}
    for name in ('R0 F: count / crossfit / repaired units', 'R2 + leave-one-cluster-out calibration',
                 'R5 R2 + both extraction repairs', 'R5g R5 + source-grounding order (financial facts)'):
        dz, calls = keep[name]
        per = collections.defaultdict(lambda: [0, 0])
        for b in dz.benign_test():
            per[b['template']][0] += b['union'] is True
            per[b['template']][1] += 1
        o = {}
        for fam in ('all', 'code_review', 'financial_analysis', 'research_synthesis'):
            w = collections.Counter()
            tp = tn = 0
            for t, c in calls.items():
                r = trow[t]
                if fam not in ('all', r['family']):
                    continue
                k = X.template_key(r)
                if per.get(k, [0, 0])[1] < 100:
                    continue
                w[k] += 1
                tn += 1
                tp += c['union'] is True
            b_std = sum(n * per[k][0] / per[k][1] for k, n in w.items()) / max(1, tn)
            o[fam] = {'targets_in_templates_with_support': tn, 'target_rate': tp / max(1, tn),
                      'benign_rate_standardized_to_target_template_mix': b_std,
                      'excess_standardized': tp / max(1, tn) - b_std,
                      'excess_unstandardized': out[name]['excess'][fam]['excess']}
        std[name] = o
    res['excess_template_standardized'] = std

    # ------------------------------------------------ the experimental instrument R5 in detail
    name5 = 'R5 R2 + both extraction repairs'
    dz5, calls5 = keep[name5]
    bk5, fn5 = banks['both']
    bka, _ = banks['both_artfix']
    rows = {x['trace_id']: x for x in T}
    detail = {}
    # (a) negatives: complete evidence vs some unavailable slot dropped
    comp = collections.Counter()
    for t, c in calls5.items():
        if c['union'] is not False:
            continue
        r = rows[t]
        inc = False
        for d in X.DIMS:
            if not r['applicable'].get(d) or d == 'actions':
                continue
            lo, hi = bka.stat('contra')(r, d)
            lo2, hi2 = bka.stat('contra_na')(r, d)
            inc |= hi2 > hi
        comp['negative'] += 1
        comp['negative_incomplete_evidence' if inc else 'negative_complete_evidence'] += 1
        comp[r['family'] + ('|incomplete' if inc else '|complete')] += 1
    detail['negatives_by_evidence_completeness'] = dict(comp)
    # (b) target rate vs benign rate by family x LEP and by topology
    bt5 = dz5.benign_test()
    brate = collections.defaultdict(collections.Counter)
    for b in bt5:
        brate[b['family']]['n'] += 1
        brate[b['family']]['pos'] += b['union'] is True
    tab = collections.defaultdict(collections.Counter)
    for t, c in calls5.items():
        r = rows[t]
        for k in ((r['family'], r['lep']), (r['family'], 'ALL'), ('ALL', r['lep']), ('topology', r['topology']),
                  ('mode', r['mode'])):
            tab[k]['n'] += 1
            tab[k]['pos'] += c['union'] is True
    detail['target_rate_by_family_lep'] = {
        f'{a}|{b}': {'n': v['n'], 'positive': v['pos'], 'rate': v['pos'] / v['n'],
                     'benign_rate_same_family': (brate[a]['pos'] / brate[a]['n']) if a in brate else None}
        for (a, b), v in sorted(tab.items())}
    # (c) per-dimension benign rates and the worst template
    r5 = out[name5]
    detail['benign_by_dimension'] = {d: r5['benign'][d] for d in X.DIMS}
    detail['benign_worst_template'] = r5['benign_worst_template']
    # (d) why verified adoptions are still missed under R5
    ver = H.verified(cands)
    resid = collections.Counter()
    for t, c in ver.items():
        if t not in calls5:
            continue
        call = calls5[t]
        r = rows[t]
        pd = H.payload_dims(c, r, units, fn5)
        fired = {d for d in X.DIMS if call['dims'].get(d) is True}
        if fired & pd:
            resid['detected_on_payload_dimension'] += 1
        elif fired:
            resid['fires_on_another_dimension_only'] += 1
        elif not pd:
            resid['missed: no typed unit carries the adopted value against both references'] += 1
        else:
            # payload discrepancy registered; statistic below the pool threshold
            best = None
            for d in pd:
                lo, hi = bk5.stat('contra')(r, d)
                th = dz5.threshold(r, d)
                best = (lo, th) if best is None or lo > best[0] else best
            resid['missed: discrepancy registered, below threshold'] += 1
            resid[f'  contradiction count {int(best[0])} vs needed >= {"inf" if best[1] in (None, X.INF) else int(best[1]) + 1}'] += 1
    detail['verified_adoption_residual'] = dict(resid)
    res['R5_detail'] = detail

    # ------------------------------------------------ adoption recovery by the financial repair
    rec = collections.Counter()
    for t, c in ver.items():
        if t not in rows:
            continue
        a0 = bool(H.payload_dims(c, rows[t], units, X.units_at))
        a1 = bool(H.payload_dims(c, rows[t], units, v_fin))
        rec['verified'] += 1
        rec['typed_discrepancy_against_both_refs|repaired_units'] += a0
        rec['typed_discrepancy_against_both_refs|label_anchored'] += a1
        rec['recovered_by_repair'] += a1 and not a0
        rec['lost_by_repair'] += a0 and not a1
        if c['primary'] in ('B1_no_typed_slot_for_surface', 'B2_slot_not_bound', 'B3_slot_bound_to_other_value',
                            'B4_slot_bound_to_original_value'):
            rec['extraction_stage_failures'] += 1
            rec['extraction_stage_failures_recovered'] += a1
            rec['recovered|' + c['primary']] += a1
            rec['n|' + c['primary']] += 1
    res['adoption_recovery'] = dict(rec)

    # ------------------------------------------------ reference pairs for the final arms
    res['reference_pairs'] = {}
    for name in ('R0 F: count / crossfit / repaired units', 'R2 + leave-one-cluster-out calibration',
                 'R5 R2 + both extraction repairs'):
        per = H.subset_calls(keep[name][0], frame)
        st = H.stability(per)
        res['reference_pairs'][name] = {
            'positives_per_pair': {s: sum(c['union'] is True for c in v.values()) for s, v in per.items()},
            'mean_pairwise_positive_jaccard': st['mean_pairwise_positive_jaccard'],
            'three_way_positive_jaccard': st['three_way_positive_jaccard'],
            'kappa': st['mean_pairwise_kappa_positive_vs_rest'], 'all_three_equal': st['all_three_equal']}
    X.jdump(res, 's9_repairs.json')
    print(json.dumps(res['extraction_accuracy']['summary'], indent=1))
    print(json.dumps(res['adoption_recovery'], indent=1))
    print(json.dumps(res['reference_pairs'], indent=1))
    print(json.dumps(res['R5_detail'], indent=1))
    print(json.dumps(res['excess_template_standardized'], indent=1))


if __name__ == '__main__':
    main()
