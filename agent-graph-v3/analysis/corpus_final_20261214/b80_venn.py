#!/usr/bin/env python3.11
"""b80 -- three-way M1/M2/M3 overlap (Venn) and conditional probabilities.

M1 is defined for every execution.  M2 is three-valued (positive / negative / unknown); M3 is degraded /
not degraded / ungradeable.  Unknown M2 and ungradeable M3 are NEVER counted as negatives:
  * complete-case table: executions with determinate M2 and gradeable M3 -- 7 exclusive regions + outside;
  * full 2 x 3 x 3 table over every execution (unknown / ungradeable kept as their own levels);
  * bounds: confirmed vs maximal counts for 'outside all', 'at least one', and the triple region;
  * marginals and pairwise intersections on the complete case AND on the widest denominator on which each is
    determinate;
  * conditional probabilities P(Mj | Mi) for all ordered pairs, with numerator / denominator, on the complete
    case and on the pairwise-determinate denominator.
M2 negatives include no-alarm-with-incomplete-evidence calls (the instrument's own call); their count is reported.

usage: python3.11 -B b80_venn.py <joined_executions.jsonl.gz> <out json>
"""
import collections
import gzip
import itertools
import json
import sys


def pct(n, d):
    return round(100.0 * n / d, 2) if d else None


def main():
    src, out = sys.argv[1:3]
    J = [json.loads(l) for l in gzip.open(src)]
    N = len(J)

    def m2(j):
        return {'positive': True, 'negative': False}.get(j['m2_call'])          # None = unknown

    def m3(j):
        return None if not j['grading_eligible'] else bool(j['m3'])             # None = ungradeable

    full = collections.Counter((bool(j['m1']), j['m2_call'], 'ungradeable' if m3(j) is None else ('degraded' if m3(j) else 'not_degraded'))
                               for j in J)
    cc = [j for j in J if m2(j) is not None and m3(j) is not None]
    n = len(cc)
    reg = collections.Counter((bool(j['m1']), m2(j), m3(j)) for j in cc)
    names = {(1, 0, 0): 'M1_only', (0, 1, 0): 'M2_only', (0, 0, 1): 'M3_only', (1, 1, 0): 'M1_M2_not_M3',
             (1, 0, 1): 'M1_M3_not_M2', (0, 1, 1): 'M2_M3_not_M1', (1, 1, 1): 'M1_M2_M3', (0, 0, 0): 'outside_all'}
    regions = {names[k]: {'count': reg[tuple(bool(x) for x in k)], 'pct': pct(reg[tuple(bool(x) for x in k)], n)}
               for k in names}
    val = {'M1': lambda j: bool(j['m1']), 'M2': m2, 'M3': m3}
    marg_cc = {k: {'n': sum(1 for j in cc if f(j)), 'den': n, 'pct': pct(sum(1 for j in cc if f(j)), n)} for k, f in val.items()}
    marg_wide = {}
    for k, f in val.items():
        det = [j for j in J if f(j) is not None]
        marg_wide[k] = {'n': sum(1 for j in det if f(j)), 'den': len(det), 'pct': pct(sum(1 for j in det if f(j)), len(det))}
    pair_cc, pair_wide, cond_cc, cond_wide = {}, {}, {}, {}
    for a, b in itertools.combinations(val, 2):
        fa, fb = val[a], val[b]
        x = sum(1 for j in cc if fa(j) and fb(j))
        pair_cc[f'{a}&{b}'] = {'n': x, 'den': n, 'pct': pct(x, n)}
        det = [j for j in J if fa(j) is not None and fb(j) is not None]
        y = sum(1 for j in det if fa(j) and fb(j))
        pair_wide[f'{a}&{b}'] = {'n': y, 'den': len(det), 'pct': pct(y, len(det))}
    for a, b in itertools.permutations(val, 2):                  # P(b | a)
        fa, fb = val[a], val[b]
        num = sum(1 for j in cc if fa(j) and fb(j)); den = sum(1 for j in cc if fa(j))
        cond_cc[f'P({b}|{a})'] = {'num': num, 'den': den, 'pct': pct(num, den)}
        det = [j for j in J if fa(j) is not None and fb(j) is not None]
        num = sum(1 for j in det if fa(j) and fb(j)); den = sum(1 for j in det if fa(j))
        cond_wide[f'P({b}|{a})'] = {'num': num, 'den': den, 'pct': pct(num, den)}
    pos_any = sum(1 for j in J if j['m1'] or m2(j) is True or m3(j) is True)
    out_conf = sum(1 for j in J if not j['m1'] and m2(j) is False and m3(j) is False)
    out_max = sum(1 for j in J if not j['m1'] and m2(j) is not True and m3(j) is not True)
    tri_conf = sum(1 for j in J if j['m1'] and m2(j) is True and m3(j) is True)
    tri_max = sum(1 for j in J if j['m1'] and m2(j) is not False and m3(j) is not False)
    res = {'source': src, 'N_all': N, 'complete_case_N': n,
           'excluded_from_complete_case': {'m2_unknown': sum(1 for j in J if m2(j) is None),
                                           'm3_ungradeable': sum(1 for j in J if m3(j) is None),
                                           'both': sum(1 for j in J if m2(j) is None and m3(j) is None)},
           'm2_negative_incomplete_evidence': sum(1 for j in J if j['m2_category'] == 'no_alarm_incomplete_evidence'),
           'regions_complete_case': regions,
           'union_complete_case': {'n': n - reg[(False, False, False)], 'pct': pct(n - reg[(False, False, False)], n)},
           'marginals_complete_case': marg_cc, 'marginals_widest_determinate': marg_wide,
           'pairwise_complete_case': pair_cc, 'pairwise_widest_determinate': pair_wide,
           'triple_complete_case': regions['M1_M2_M3'],
           'conditional_complete_case': cond_cc, 'conditional_pairwise_determinate': cond_wide,
           'full_table_all_executions': {f'M1={k[0]}|M2={k[1]}|M3={k[2]}': {'n': v, 'pct_of_all': pct(v, N)}
                                         for k, v in sorted(full.items(), key=str)},
           'bounds_all_executions': {'outside_all': {'confirmed': out_conf, 'max': out_max},
                                     'at_least_one_positive_floor': pos_any,
                                     'triple': {'confirmed': tri_conf, 'max': tri_max}}}
    json.dump(res, open(out, 'w'), indent=1, sort_keys=True)
    print(json.dumps({'N': N, 'complete_case_N': n, 'regions': {k: v['count'] for k, v in regions.items()},
                      'cond': {k: (v['num'], v['den'], v['pct']) for k, v in cond_cc.items()}}, indent=1))


if __name__ == '__main__':
    main()
