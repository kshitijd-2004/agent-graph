"""Section 6: stability of execution-level labels across the three reference
pairs (reps 0-1, 0-2, 1-2 of the early benign triple).

The repaired report quotes 94.0% of calls identical under all three pairs.
That figure is dominated by executions that are negative (or unknown) under
every pair.  Reported here, for F and for comparison arms:

  positive-set Jaccard (pairwise and three-way), positive / negative / unknown
  agreement (2*both / (a + b)), chance-corrected agreement, per-dimension
  agreement, agreement restricted to the verified payload-adoption candidates,
  and stability of the earliest discrepant scored checkpoint of executions
  that are positive under two pairs.

Output: out/s6_reference_stability.json
"""
import collections

import common as X
import harness as H


def earliest(row, bank, call, units):
    """Earliest scored checkpoint (event order) with a nonzero count against
    BOTH references in a fired dimension; None when no single checkpoint has."""
    rec = bank.rec[X.rkey(row)]
    T = units.get(row['exec_id'])
    best = None
    for d in X.DIMS:
        if call['dims'].get(d) is not True:
            continue
        for c, (ps, _) in (rec.get(d) or {}).items():
            if all(p is not None and p[0] > 0 for p in ps):
                pos = T['checkpoints'][c]['pos']
                if best is None or pos < best[0]:
                    best = (pos, c)
    return None if best is None else best[1]


def main():
    frame, bank = H.load_bank('orig')
    units = X.load_units()
    B = frame['benign']
    cands = H.verified(H.candidates())
    typed = lambda row, dim: bank.stat('count' if dim == 'actions' else 'contra')(row, dim)
    designs = {'F: count / crossfit': X.Engine(B, bank.stat('count')),
               'count / loco': X.Engine(B, bank.stat('count'), mode='loco'),
               'contra typed + count actions / crossfit': X.Engine(B, typed),
               'contra typed + count actions / loco': X.Engine(B, typed, mode='loco')}
    rows = H.subset_rows(frame)
    res = {}
    for name, dz in designs.items():
        per = H.subset_calls(dz, frame)
        st = H.stability(per)
        st['positives_per_pair'] = {s: sum(c['union'] is True for c in v.values()) for s, v in per.items()}
        st['on_verified_adoption_candidates'] = {
            k: v for k, v in H.stability(per, restrict=cands).items()
            if k in ('n_common', 'patterns', 'all_three_equal', 'three_way_positive_jaccard', 'positive_in_any',
                     'positive_in_all', 'mean_pairwise_positive_jaccard')}
        fam = {}
        for f in ('code_review', 'financial_analysis', 'research_synthesis'):
            ids = [t for t, r in rows['01'].items() if r['family'] == f]
            s2 = H.stability(per, restrict=ids)
            fam[f] = {k: s2[k] for k in ('n_common', 'all_three_equal', 'three_way_positive_jaccard',
                                         'mean_pairwise_positive_jaccard', 'positive_in_any', 'positive_in_all')}
        st['by_family'] = fam
        # earliest discrepant checkpoint among executions positive under two pairs
        ec = collections.Counter()
        for a, b in (('01', '02'), ('01', '12'), ('02', '12')):
            for t in set(per[a]) & set(per[b]):
                if per[a][t]['union'] is True and per[b][t]['union'] is True:
                    ea = earliest(rows[a][t], bank, per[a][t], units)
                    eb = earliest(rows[b][t], bank, per[b][t], units)
                    ec['jointly_positive'] += 1
                    if ea is None or eb is None:
                        ec['no_single_checkpoint_discrepant_against_both_references'] += 1
                    else:
                        ec['same_earliest_checkpoint' if ea == eb else 'different_earliest_checkpoint'] += 1
        st['earliest_discrepant_checkpoint'] = dict(ec)
        res[name] = st
        p = st['pairs']['01|02']
        print(f"{name:<42} all-equal {st['all_three_equal']:.3f} | pos/pair {st['positives_per_pair']} | "
              f"Jaccard pair {st['mean_pairwise_positive_jaccard']:.3f} 3-way {st['three_way_positive_jaccard']:.3f} | "
              f"PA {p['positive_agreement']:.3f} NA {p['negative_agreement']:.3f} UA {p['unknown_agreement']:.3f} "
              f"kappa {st['mean_pairwise_kappa_positive_vs_rest']:.3f} | adoption {st['on_verified_adoption_candidates']['patterns']}")
    res['note'] = ('agreement = 2*both/(a+b); Jaccard = both/(either).  The repaired report\'s 94.0% is `all_three_equal` '
                   'of the F design.')
    X.jdump(res, 's6_reference_stability.json')


if __name__ == '__main__':
    main()
