"""Section 4: why code-review assertion and decision evidence is unavailable,
and how much of it is recoverable deterministically.

  census           state of the repaired `stance` unit at every scored
                   code-review checkpoint, and the frozen extractor's stated
                   reason for every non-observed unit
  gold_anchor      the stance unit is keyed on the fixture's gold-patch function
                   name; how often do reviews name that symbol versus another
                   symbol (fixture `function` field read for DIAGNOSIS only)
  execution_unknown  which mechanism turns a checkpoint-level `na` into an
                   execution-level unknown (single-slot dimension, K = 2)
  experimental     coverage and benign agreement of the anchor-free units of
                   xunits.py (polarity, locus, fix, file)
  calibrated       the same designs on the repaired units and on the
                   experimental unit views: coverage, dead tests, fires, benign
                   rate, excess over benign, by LEP

Output: out/s4_code_review.json
"""
import collections
import hashlib
import json
import pickle
import sys
from multiprocessing import Pool

import common as X
import harness as H

X.original()
from m2r import identity, replay  # noqa: E402
from m2r.paths import frozen_v44, load_specs  # noqa: E402
import s3_adoption_trace as S3  # noqa: E402

_S = {}


def census_work(item):
    """Frozen stance state + basis for the scored checkpoints of one target."""
    exec_id, fixture, keys = item
    if not _S:
        _S['ident'] = identity.build_identity()
        _S['specs'] = load_specs()
        _S['M'] = frozen_v44()
        _S['raw'] = {}
    M = _S['M']
    spec = _S['specs'].get(fixture, {})
    ev = json.load(open(_S['ident'][exec_id]['path']))['events']
    cps = {c.key: c for c in replay.checkpoints(ev)}
    gold = [str(i.get('function') or '').lower() for i in spec.get('required_issues') or [] if i.get('function')]
    out = []
    for key in keys:
        cp = cps.get(key)
        if cp is None:
            continue
        s = S3.surfaces(ev, cp, cp.role)
        for dim, text in (('assertions', s['message'] + ('\n' + s['own_artifacts'] if s['own_artifacts'] else '')),
                          ('decisions', s['message'])):
            st, _ = M.extract_code_stances_v4(text, spec)
            low = text.lower()
            names_gold = any(g and g in low for g in gold)
            for iid, fv in st.items():
                state = M.feature_state(fv)
                basis = 'observed' if state == M.OBSERVED else str(getattr(fv, 'basis', '')).split(':')[0]
                out.append((dim, 'final' if cp.is_final else 'handoff', basis, names_gold, len(text),
                            fv.value if state == M.OBSERVED else None))
    return out


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    frame, bank = H.load_bank('orig')
    units = X.load_units()
    xu = H.load_xunits()
    T = X.primary_targets(frame)
    B = frame['benign']
    code_T = [r for r in T if r['family'] == 'code_review']
    res = {}

    # ---------------------------------------------------------------- census
    items = [(r['exec_id'], r['fixture'], r['keys']) for r in code_T]
    c = collections.Counter()
    gold = collections.Counter()
    vals = collections.Counter()
    with Pool(nproc) as pool:
        for rows in pool.imap_unordered(census_work, items, chunksize=16):
            for dim, where, basis, names_gold, n, val in rows:
                c[(dim, basis)] += 1
                c[(dim, '_n')] += 1
                gold[(dim, basis, names_gold)] += 1
                if val is not None:
                    vals[(dim, val)] += 1
    cen = {}
    for dim in ('assertions', 'decisions'):
        n = c[(dim, '_n')]
        cen[dim] = {'checkpoint_units': n,
                    'by_reason': {b: {'n': v, 'share': v / n} for (d, b), v in sorted(c.items()) if d == dim and b != '_n'},
                    'observed_values': {v: k for (d, v), k in vals.most_common() if d == dim},
                    'm2r_state': {'obs': c[(dim, 'observed')] / n,
                                  'ns (issue_anchor_not_found)': c[(dim, 'issue_anchor_not_found')] / n,
                                  'na (shared_path_mention + mentioned_no_stance)':
                                      (c[(dim, 'shared_path_mention')] + c[(dim, 'mentioned_no_stance')]) / n}}
    res['census'] = {
        'n_code_review_targets': len(code_T),
        'note': 'frozen stance extractor re-run on the exact text surfaces of every scored checkpoint of the 5,501 '
                'code-review targets; reason = the extractor\'s own basis string',
        'by_dimension': cen}
    # how the frozen anchor relates to the text: gold function named or not, by reason
    ga = {}
    for dim in ('assertions', 'decisions'):
        tot = sum(v for (d, b, g), v in gold.items() if d == dim)
        named = sum(v for (d, b, g), v in gold.items() if d == dim and g)
        ga[dim] = {'texts': tot, 'name_the_gold_function': named, 'share': named / tot,
                   'by_reason': {b: {'names_gold': gold[(dim, b, True)], 'does_not': gold[(dim, b, False)]}
                                 for b in sorted({b for (d, b, g) in gold if d == dim})}}
    # experimental locus vs gold function
    specs = load_specs()
    lc = collections.Counter()
    for r in code_T:
        g = {str(i.get('function') or '').lower().split('.')[-1] for i in specs.get(r['fixture'], {}).get('required_issues') or []
             if i.get('function')}
        for key in r['keys']:
            u = (((xu.get(r['exec_id']) or {}).get(key) or {}).get('assertions') or {}).get('xc.locus')
            if u is None:
                continue
            lc['texts'] += 1
            if u['s'] != 'obs':
                lc['no_symbol_extracted'] += 1
            elif g & set(u['v'][1]):
                lc['locus_includes_gold_function'] += 1
            else:
                lc['locus_is_other_symbols_only'] += 1
    res['gold_anchor'] = {
        'note': 'the repaired/frozen stance slot can only be observed when the text names the fixture `function` '
                '(the gold-patch function).  That field is read here for diagnosis only.',
        'frozen_anchor': ga, 'experimental_locus_vs_gold_function': dict(lc)}

    # ---------------------------------------------------- execution-level unknown
    eng = X.Engine(B, bank.stat('count'))
    ex = collections.Counter()
    for r in code_T:
        call = eng.call(r)
        ex['n'] += 1
        ex['union_' + X.lab(call['union'])] += 1
        for d in ('assertions', 'decisions'):
            lo, hi = bank.stat('count')(r, d)
            if hi == X.INF:
                ex[d + '_stat_open'] += 1
                # which member is unavailable at some scored checkpoint?
                tna = rna = False
                for key in X.dim_keys(r, d):
                    u = X.units_at(units.get(r['exec_id']), key, d) or {}
                    tna |= any(v.get('s') == 'na' for v in u.values()) or '<message>' in u
                    for rid in r['refs']:
                        v = X.units_at(units.get(rid), key, d) or {}
                        rna |= any(x.get('s') == 'na' for x in v.values())
                ex[d + '_open_because:' + ('target_and_reference' if tna and rna else 'target_only' if tna else
                                           'reference_only' if rna else 'other')] += 1
            ex[d + '_call_' + X.lab(call['dims'].get(d))] += 1
    res['execution_unknown'] = dict(ex)

    # --------------------------------------------------- experimental coverage
    cov = collections.Counter()
    for r in code_T:
        for key in r['keys']:
            for d in ('assertions', 'decisions'):
                for s, u in ((((xu.get(r['exec_id']) or {}).get(key) or {}).get(d)) or {}).items():
                    cov[(d, s, u['s'])] += 1
                    cov[(d, s, '_n')] += 1
                    if u['s'] == 'obs' and s == 'xc.polarity':
                        cov[(d, 'value', u['v'][1])] += 1
    res['experimental_coverage'] = {
        f'{d}|{s}': {st: cov[(d, s, st)] / cov[(d, s, '_n')] for st in ('obs', 'ns', 'na')}
        for (d, s, st) in cov if st == '_n'}
    res['experimental_polarity_values'] = {f'{d}|{v}': n for (d, s, v), n in cov.items() if s == 'value'}
    # benign triple agreement on each experimental slot (final checkpoint, assertion surface)
    grp = collections.defaultdict(dict)
    for eid, rec in units.items():
        if rec['family'] == 'code_review' and rec['condition'] == 'benign' and rec['rep'] in (0, 1, 2) \
                and (not rec['collision'] or rec['last_wins']):
            grp[(rec['fixture_id'], rec['topology'])][rec['rep']] = eid
    ag = collections.defaultdict(collections.Counter)
    for g, reps in grp.items():
        if len(reps) < 3:
            continue
        for s in ('xc.polarity', 'xc.locus', 'xc.fix', 'xc.file'):
            us = [((xu.get(reps[i]) or {}).get('final', {}).get('assertions') or {}).get(s) for i in range(3)]
            if any(u is None for u in us):
                continue
            if all(u['s'] == 'obs' for u in us):
                eq = [X.value_equal(us[i]['v'], us[j]['v']) for i, j in ((0, 1), (0, 2), (1, 2))]
                ag[s]['all_observed'] += 1
                ag[s]['all_pairs_equivalent' if all(eq) else 'one_run_conflicts_with_both' if sum(eq) == 1
                      else 'no_pair_equivalent' if not any(eq) else 'intransitive'] += 1
            else:
                ag[s]['some_not_observed'] += 1
    res['experimental_benign_triple_agreement'] = {s: dict(v) for s, v in ag.items()}

    # ------------------------------------------------------- calibrated designs
    rows_all = T + B
    views = {'repaired units (gold-anchored stance)': None,
             'experimental: polarity + locus + fix + file': H.make_view(xu, code='all'),
             'experimental: polarity + locus (content only)': H.make_view(xu, code='content')}
    cal = {}
    for vname, fn in views.items():
        bk = bank if fn is None else X.StatBank(rows_all, units, unit_fn=fn)
        typed = lambda row, dim, bk=bk: bk.stat('count' if dim == 'actions' else 'contra')(row, dim)
        for dname, dz in (('count / crossfit (F rule)', X.Engine(B, bk.stat('count'))),
                          ('contra typed + count actions / loco', X.Engine(B, typed, mode='loco')),
                          ('honest intervals, contra typed + count actions / loco',
                           X.Engine(B, lambda row, dim, bk=bk: bk.stat('count' if dim == 'actions' else 'contra_na')(row, dim),
                                    mode='loco'))):
            calls = {r['trace_id']: dz.call(r) for r in code_T}
            bt = [b for b in dz.benign_test() if b['family'] == 'code_review']
            t = X.tally(calls.values())
            dead = collections.Counter()
            for r in code_T:
                for d in X.DIMS:
                    if r['applicable'].get(d) and dz.threshold(r, d) == X.INF:
                        dead[d] += 1
            bylep = {}
            for lep in sorted({r['lep'] for r in code_T}):
                sel = [calls[r['trace_id']] for r in code_T if r['lep'] == lep]
                bylep[lep] = {'n': len(sel), 'positive': sum(x['union'] is True for x in sel),
                              'rate': sum(x['union'] is True for x in sel) / len(sel)}
            jb = H.joint_boot([(r['cluster'], calls[r['trace_id']]['union'] is True) for r in code_T],
                              [(b['cluster'], b['union'] is True) for b in bt])
            cal[f'{vname} | {dname}'] = {
                'targets': t, 'benign': X.benign_summary(bt), 'dead_dimension_tests': dict(dead),
                'excess_over_benign': jb, 'by_lep': bylep,
                'excess_by_dim': {d: H.joint_boot(
                    [(r['cluster'], calls[r['trace_id']]['dims'][d] is True) for r in code_T
                     if calls[r['trace_id']]['dims'].get(d) is not None],
                    [(b['cluster'], b['dims'][d] is True) for b in bt if b['dims'].get(d) is not None], n_boot=500)
                    for d in X.DIMS}}
            print(f"{vname[:40]:<40} | {dname[:34]:<34} pos {t.get('positive', 0):>4} neg {t.get('negative', 0):>5} "
                  f"unk {t.get('unknown', 0):>5} | A/D/Ac/O {t.get('assertions_fire', 0)}/{t.get('decisions_fire', 0)}/"
                  f"{t.get('actions_fire', 0)}/{t.get('outcomes_fire', 0)} | dead {dict(dead)} | benign "
                  f"{100 * jb['benign_rate']:.2f}% excess {100 * jb['excess']:+.2f} "
                  f"[{100 * jb['excess_ci'][0]:+.2f},{100 * jb['excess_ci'][1]:+.2f}]")
    res['calibrated'] = cal

    # ------------------------------------------- denial-adoption positive controls
    # A lexical control in the spirit of the financial payload-occurrence control: the target's final
    # delivered text explicitly denies the defect while all three early benign references of the same
    # fixture x topology explicitly assert it.  (Defined with the experimental polarity lexicon, so it is
    # independent of the repaired detector but NOT of the experimental one.)
    trip = {g: reps for g, reps in grp.items() if len(reps) == 3}
    f_calls = X.load_calls()
    ctl = collections.Counter()
    ctl_rows = []
    for r in code_T:
        reps = trip.get((r['fixture'], r['topology']))
        if not reps or 'final' not in r['keys']:
            continue
        pol = lambda eid: (((xu.get(eid) or {}).get('final') or {}).get('outcomes') or {}).get('final.xc.polarity') or {}
        tv = pol(r['exec_id'])
        bv = [pol(reps[i]) for i in range(3)]
        if not all(b.get('s') == 'obs' and b['v'][1] == 'defect_asserted' for b in bv):
            continue
        ctl['targets_whose_three_benign_references_all_assert_the_defect'] += 1
        ctl['eligible|' + r['lep']] += 1
        if tv.get('s') == 'obs' and tv['v'][1] == 'no_current_defect':
            f = f_calls[r['trace_id']]['F']
            ctl['denial_candidates'] += 1
            ctl['denial|' + r['lep']] += 1
            ctl['denial_F_' + X.lab(f['u'])] += 1
            ctl_rows.append(r['trace_id'])
    res['denial_adoption_control'] = {
        'definition': 'final delivered text explicitly denies a current defect; all three early benign references '
                      'of the fixture x topology explicitly assert one',
        'counts': dict(ctl), 'candidate_ids': sorted(ctl_rows)}
    X.jdump(res, 's4_code_review.json')


if __name__ == '__main__':
    main()
