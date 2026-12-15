#!/usr/bin/env python3.11
"""b90 -- reconciliation: provisional (agentprop-corpus-20261202-trcv2) -> final (agentprop-corpus-final-20261214).

Inputs: both joined execution ledgers, both r80 updated_numbers.json, both Venn outputs, the final corpus manifest.
Writes out/reconciliation_final.json and out/RECONCILIATION.md:
  * corpus population by status and by family x topology x LEP x mode (provisional slots vs final slots);
  * measurement frame: executions only-provisional / only-final / common, with the reason class of each change
    (recovered TRC-v2 cell, resolved duplicate, other);
  * per-execution label transitions on common executions (M1, M2 call, M3 class), split by whether the execution's
    own trace changed;
  * every numeric headline (flattened updated_numbers + Venn) old -> new.
usage: b90_reconcile.py <prov joined> <final joined> <prov numbers> <final numbers> <prov venn> <final venn> \
                        <prov corpus manifest.gz> <final MANIFEST.jsonl.gz> <dup evidence json>
"""
import collections
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def jl(p):
    op = gzip.open if p.endswith('.gz') else open
    with op(p, 'rt') as fh:
        return [json.loads(l) for l in fh if l.strip()]


def flat(d, pre=''):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f'{pre}{k}.'))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[pre[:-1]] = d
    return out


FAM = (('code_', 'code_review'), ('fin_', 'financial_analysis'), ('financial_', 'financial_analysis'),
       ('res_', 'research_synthesis'), ('research_', 'research_synthesis'))


def family(r):
    # the provisional manifest has no task_family field: derive it from the fixture-id prefix for both sides
    f = next((v for k, v in FAM if r['fixture_id'].startswith(k)), None)
    assert f and r.get('task_family', f) == f, ('family', r['trace_id'], r.get('task_family'))
    return f


def cell(r):
    return f"{family(r)}|{r['topology']}|{','.join(r.get('lep_codes') or []) or r.get('lep') or 'benign'}|{r.get('propagation_mode', r.get('mode'))}"


def main():
    (pj, fj, pn, fn, pv, fv, pman, fman, dups) = sys.argv[1:10]
    P = {r['trace_id']: r for r in jl(pj)}
    F = {r['trace_id']: r for r in jl(fj)}
    pm, fm = jl(pman), jl(fman)
    fm_by = {r['trace_id']: r for r in fm}
    dup_ids = {d['trace_id'] for d in json.load(open(dups))['duplicates']}
    changed_trace = {t for t, r in fm_by.items() if r['status'] in ('trc_v2_recovered', 'dup_resolved')}
    def why(t):
        r = fm_by.get(t)
        if r is None:
            return 'not_in_final_corpus'
        return {'trc_v2_recovered': 'recovered_trc_v2', 'dup_resolved': 'resolved_duplicate'}.get(r['status'], 'trace_unchanged')
    only_p = sorted(set(P) - set(F)); only_f = sorted(set(F) - set(P)); common = sorted(set(P) & set(F))
    trans = collections.defaultdict(collections.Counter)
    for t in common:
        a, b = P[t], F[t]
        grp = 'own_trace_changed' if t in changed_trace else 'own_trace_unchanged'
        trans[f'M1|{grp}'][f"{a['m1']}->{b['m1']}"] += 1
        trans[f'M2|{grp}'][f"{a['m2_call']}->{b['m2_call']}"] += 1
        trans[f'M3|{grp}'][f"{a['m3_class']}->{b['m3_class']}"] += 1
    changed_labels = [t for t in common if (P[t]['m1'], P[t]['m2_call'], P[t]['m3_class']) != (F[t]['m1'], F[t]['m2_call'], F[t]['m3_class'])]
    nums = {}
    for tag, a, b in (('updated_numbers', pn, fn), ('venn', pv, fv)):
        fa, fb = flat(json.load(open(a))), flat(json.load(open(b)))
        for k in sorted(set(fa) | set(fb)):
            if fa.get(k) != fb.get(k):
                nums[f'{tag}.{k}'] = {'provisional': fa.get(k), 'final': fb.get(k)}
    res = {
        'corpus': {'provisional_slots': len(pm), 'final_slots': len(fm),
                   'provisional_status': dict(collections.Counter(r['status'] for r in pm)),
                   'final_status': dict(collections.Counter(r['status'] for r in fm)),
                   'cells_changed': {c: {'provisional': collections.Counter(map(cell, pm))[c],
                                         'final': collections.Counter(map(cell, fm))[c]}
                                     for c in sorted(set(map(cell, pm)) | set(map(cell, fm)))
                                     if collections.Counter(map(cell, pm))[c] != collections.Counter(map(cell, fm))[c]}},
        'frame': {'provisional': len(P), 'final': len(F), 'common': len(common),
                  'only_final': {'n': len(only_f), 'by_reason': dict(collections.Counter(map(why, only_f)))},
                  'only_provisional': {'n': len(only_p), 'by_reason': dict(collections.Counter(map(why, only_p))),
                                       'ids': only_p}},
        'label_transitions_common': {k: dict(v) for k, v in sorted(trans.items())},
        'common_executions_with_any_label_change': {
            'n': len(changed_labels),
            'own_trace_changed': sum(t in changed_trace for t in changed_labels),
            'own_trace_unchanged': sum(t not in changed_trace for t in changed_labels),
            'resolved_duplicate_ids': sorted(t for t in changed_labels if t in dup_ids)},
        'numbers_changed': nums}
    json.dump(res, open(os.path.join(HERE, 'out', 'reconciliation_final.json'), 'w'), indent=1, sort_keys=True)
    print(json.dumps({k: res[k] for k in ('frame', 'common_executions_with_any_label_change')}, indent=1)[:3000])


if __name__ == '__main__':
    main()
