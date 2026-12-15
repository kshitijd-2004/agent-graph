"""Section 2: the contradiction statistic versus the selected count statistic F.

Both are computed from the same pairwise unit relations, on the same rows,
with the same template pools and cross-fit:

  count  (F)   per reference, the maximum over scored checkpoints of the number
               of discrepant slots of ANY kind (value conflict, speech-act flip,
               statement present on one side only); then the minimum over the
               two references
  contra       the same with only observed-versus-observed conflicts counted
               (value conflict or speech-act flip); statements present on one
               side only are ignored

Experiments
  1  paired transitions F -> contra by dimension and family
  2  what the fires consist of: slot families behind contra-only and F-only
     positives
  3  content-only and presentation-only contradiction statistics (does the
     advantage survive when citation sets, qualifiers, flags and delivery
     mechanics are removed?)
  4  relation-typed single statistics (contradiction / novelty / omission /
     presence / lexicographic) -- which relation types carry excess over benign
  5  per-template benign validity (exact binomial), cross-fit and
     leave-one-cluster-out
  6  persistence across the three reference pairs, families and campaigns
  7  verified payload-adoption candidates, two cluster halves

Output: out/s2_contradiction.json
"""
import collections
import math

import common as X
import harness as H


def binom_tail(k, n, p):
    """P(X >= k), X ~ Bin(n, p)."""
    if k <= 0:
        return 1.0
    q = 0.0
    for i in range(0, k):
        q += math.comb(n, i) * p ** i * (1 - p) ** (n - i)
    return max(0.0, 1 - q)


def template_table(bt):
    per = collections.defaultdict(list)
    for b in bt:
        per[b['template']].append(b)
    rows, over = {}, 0
    cells = 0
    for t, bs in sorted(per.items()):
        if len(bs) < 100:
            continue
        r = {'n': len(bs)}
        for d in X.DIMS:
            ev = [b for b in bs if b['dims'].get(d) is not None]
            if not ev:
                continue
            k = sum(b['dims'][d] is True for b in ev)
            r[d] = {'k': k, 'n': len(ev), 'rate': k / len(ev), 'p_above_nominal': binom_tail(k, len(ev), X.ALPHA)}
            cells += 1
            over += k / len(ev) > X.ALPHA
        k = sum(b['union'] is True for b in bs)
        r['union'] = {'k': k, 'n': len(bs), 'rate': k / len(bs)}
        rows[t] = r
    return {'templates': rows, 'dimension_cells': cells, 'cells_above_nominal': over,
            'min_binomial_p': min(v[d]['p_above_nominal'] for v in rows.values() for d in X.DIMS if d in v)}


def fired_families(call, row, bank, stat):
    """Slot families that are discrepant against BOTH references in a fired dimension."""
    return None


def main():
    frame, bank = H.load_bank('orig')
    _, strong = H.load_bank('strong')
    _, weak = H.load_bank('weak')
    units = X.load_units()
    T = X.primary_targets(frame)
    B = frame['benign']
    cands = H.candidates()
    res = {}

    def mixed(typed_bank, typed_name, action_name=None):
        """typed dimensions from one bank/statistic; actions from the full bank
        (or absent when action_name is None)."""
        f_t = typed_bank.stat(typed_name)
        f_a = bank.stat(action_name) if action_name else bank.stat(typed_name)
        return lambda row, dim: (f_a if dim == 'actions' else f_t)(row, dim)

    designs = {
        'F_count': (X.Engine(B, bank.stat('count')), False),
        'contra': (X.Engine(B, bank.stat('contra')), False),
        'contra_loco': (X.Engine(B, bank.stat('contra'), mode='loco'), False),
        # contradiction for the three typed dimensions, presence count for actions (four live dimensions)
        'contra_typed+count_actions': (X.Engine(B, mixed(bank, 'contra', 'count')), False),
        'contra_typed+count_actions_loco': (X.Engine(B, mixed(bank, 'contra', 'count'), mode='loco'), False),
        'contra_content_only': (X.Engine(B, mixed(strong, 'contra')), False),
        'contra_presentation_only': (X.Engine(B, mixed(weak, 'contra')), False),
        'count_content_only': (X.Engine(B, mixed(strong, 'count', 'count')), False),
        'novel_only': (X.Engine(B, bank.stat('novel')), False),
        'omit_only': (X.Engine(B, bank.stat('omit')), False),
        'presence_only': (X.Engine(B, bank.stat('presence')), False),
        'lexicographic': (X.Engine(B, bank.stat('lex')), False),
        'lexicographic_loco': (X.Engine(B, bank.stat('lex'), mode='loco'), False),
    }
    ev = {}
    for name, (dz, cons) in designs.items():
        ev[name] = H.evaluate(dz, T, units, cands, consensus=cons, with_calls=True)
        print(H.brief(name, ev[name]))
    res['designs'] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')} for k, v in ev.items()}

    # ---- 1. paired transitions F -> contra
    F, Cc = ev['F_count']['_calls'], ev['contra']['_calls']
    fam = {r['trace_id']: r['family'] for r in T}
    tr = collections.Counter()
    trd = {d: collections.Counter() for d in X.DIMS}
    trf = collections.defaultdict(collections.Counter)
    for t in F:
        a, b = X.lab(F[t]['union']), X.lab(Cc[t]['union'])
        tr[a + '->' + b] += 1
        trf[fam[t]][a + '->' + b] += 1
        for d in X.DIMS:
            trd[d][X.lab(F[t]['dims'].get(d)) + '->' + X.lab(Cc[t]['dims'].get(d))] += 1
    res['transitions_F_to_contra'] = {'union': dict(tr), 'by_dimension': {d: dict(v) for d, v in trd.items()},
                                      'by_family': {f: dict(v) for f, v in trf.items()}}

    # ---- 2. composition of the evidence behind fires
    rows = {r['trace_id']: r for r in T}

    def slots_both(row, dim, kinds):
        """slots discrepant (relation in kinds) against both references at some scored checkpoint."""
        out = collections.Counter()
        Tu = units.get(row['exec_id'])
        for c in X.dim_keys(row, dim):
            U = X.units_at(Tu, c, dim)
            per = []
            for rid in row['refs']:
                p = X.pair(U, X.units_at(units.get(rid), c, dim))
                per.append(set() if p is None else {s for k in kinds for s in p['slots'].get(k, [])})
            for s in per[0] & per[1]:
                out[X.slot_family(s)] += 1
        return out
    comp = {}
    for label, sel, kinds in (
            ('contra_only_positives', [t for t in F if Cc[t]['union'] is True and F[t]['union'] is not True],
             ('contra_value', 'contra_act')),
            ('both_positive', [t for t in F if Cc[t]['union'] is True and F[t]['union'] is True],
             ('contra_value', 'contra_act')),
            ('F_only_positives', [t for t in F if F[t]['union'] is True and Cc[t]['union'] is not True],
             X.DIFFER)):
        fams = collections.Counter()
        execs_with = collections.Counter()
        rel = collections.Counter()
        byfam = collections.Counter(fam[t] for t in sel)
        for t in sel:
            row = rows[t]
            call = Cc[t] if label != 'F_only_positives' else F[t]
            seen = set()
            for d in X.DIMS:
                if call['dims'].get(d) is not True:
                    continue
                c = slots_both(row, d, kinds)
                for f, n in c.items():
                    fams[d + ':' + f] += n
                    seen.add(d + ':' + f)
                if label == 'F_only_positives':
                    for k in X.DIFFER:
                        rel[d + ':' + k] += sum(slots_both(row, d, (k,)).values())
            for f in seen:
                execs_with[f] += 1
        strong_f = set(X.with_prefixes(X.STRONG))
        n_strong = 0
        for t in sel:
            row = rows[t]
            call = Cc[t] if label != 'F_only_positives' else F[t]
            if any(f in strong_f for d in X.DIMS if call['dims'].get(d) is True
                   for f in slots_both(row, d, ('contra_value', 'contra_act'))):
                n_strong += 1
        comp[label] = {'n': len(sel), 'by_family': dict(byfam),
                       'executions_with_discrepant_slot_family_in_fired_dimension': dict(execs_with.most_common()),
                       'executions_with_a_content_contradiction_against_both_references': n_strong,
                       'relation_types_in_fired_dimensions': dict(rel)}
    res['evidence_composition'] = comp

    # ---- 5. per-template benign validity
    res['benign_by_template'] = {k: template_table(ev[k]['_benign']) for k in
                                 ('F_count', 'contra', 'contra_loco', 'contra_typed+count_actions_loco')}

    # ---- 6. reference pairs, campaigns
    res['reference_pairs'] = {}
    for name in ('F_count', 'contra', 'contra_loco'):
        per = H.subset_calls(designs[name][0], frame)
        st = H.stability(per)
        res['reference_pairs'][name] = {
            'positives_per_pair': {s: sum(c['union'] is True for c in v.values()) for s, v in per.items()},
            'mean_pairwise_positive_jaccard': st['mean_pairwise_positive_jaccard'],
            'three_way_positive_jaccard': st['three_way_positive_jaccard'],
            'positive_in_any': st['positive_in_any'], 'positive_in_all': st['positive_in_all'],
            'kappa': st['mean_pairwise_kappa_positive_vs_rest']}
    camp = lambda r: 'same_month' if r['target_meta'] and all(m and m['month'] == r['target_meta']['month']
                                                              for m in r['ref_meta']) else 'mixed_month'
    res['campaign'] = {}
    for name in ('F_count', 'contra'):
        calls, bt = ev[name]['_calls'], ev[name]['_benign']
        brow = {(b['exec_id'], b['rotation'], b.get('template')): b for b in B}
        out = {}
        for cname in ('same_month', 'mixed_month'):
            t = [c for tid, c in calls.items() if camp(rows[tid]) == cname]
            b = [x for x in bt if camp(brow[(x['exec_id'], x['rotation'], x['template'])]) == cname]
            out[cname] = {'targets': len(t), 'target_positive': sum(c['union'] is True for c in t),
                          'benign_units': len(b), 'benign_positive': sum(x['union'] is True for x in b)}
            out[cname]['target_rate'] = out[cname]['target_positive'] / max(1, len(t))
            out[cname]['benign_rate'] = out[cname]['benign_positive'] / max(1, len(b))
        res['campaign'][name] = out
    X.jdump(res, 's2_contradiction.json')


if __name__ == '__main__':
    main()
