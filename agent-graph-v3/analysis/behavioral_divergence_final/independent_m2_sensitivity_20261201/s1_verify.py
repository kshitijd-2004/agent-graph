"""Section 1: independent verification of the repaired implementation.

  reproduction     regenerated outputs of the repaired pipeline vs its recorded
                   outputs (sha256; gzip members compared after decompression)
  engine_parity    an independent re-implementation of comparison + calibration
                   reproduces every published F / contradiction / bounded call
  gates            what each engineering gate actually establishes, with
                   executable probes and counterexamples
  arms             whether each reported arm isolates one change
  report_vs_output discrepancies between REPORT.md and the machine-readable
                   outputs

Output: out/s1_verification.json
"""
import collections
import copy
import gzip
import hashlib
import json
import sys
from multiprocessing import Pool

import common as X
import harness as H

X.original()
from m2r import atoms, identity, replay  # noqa: E402
from m2r import compare as C  # noqa: E402
from m2r.paths import load_specs  # noqa: E402


def sha(path, gz=False):
    h = hashlib.sha256()
    fh = gzip.open(path, 'rb') if gz else open(path, 'rb')
    for chunk in iter(lambda: fh.read(1 << 20), b''):
        h.update(chunk)
    fh.close()
    return h.hexdigest()


def raw_scan(path):
    """Corpus probes that need the raw trace."""
    ev = json.load(open(path))['events']
    c = collections.Counter()
    ids = collections.Counter(e.get('tool_call_id') for e in ev if e.get('event_type') == 'tool_call' and e.get('tool_call_id'))
    c['traces'] += 1
    c['traces_with_reused_tool_call_id'] += any(v > 1 for v in ids.values())
    fin = [i for i, e in enumerate(ev) if e.get('event_type') == 'final_response']
    c['traces_with_events_after_final_response'] += bool(fin) and fin[-1] != len(ev) - 1
    c['traces_ending_with_handoff_or_transition'] += ev[-1].get('event_type') in ('agent_handoff', 'topology_transition') if ev else 0
    pre = replay.Prefix(ev)
    sub = pre.final_submission()
    if sub is not None and sub.status in ('source_input', 'never_seen'):
        c['unresolved_submission_pointers'] += 1
        base = sub.path.rsplit('/', 1)[-1].lower()
        written = {v.path for v in pre.versions}
        c['unresolved_but_same_basename_was_written'] += any(w.rsplit('/', 1)[-1].lower() == base for w in written)
        c['unresolved_but_case_or_prefix_variant_was_written'] += any(
            w.lower().lstrip('/').endswith(sub.path.lower().lstrip('/')) or sub.path.lower().lstrip('/').endswith(w.lower().lstrip('/'))
            for w in written)
        c['unresolved_pointer_names_a_declared_or_read_input'] += sub.status == 'source_input'
    return c


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    res = {}
    PK = X.PKG
    # ------------------------------------------------------------ reproduction
    rep = {}
    for name, gz in (('experiments_summary.json', False), ('validation_diagnostics.json', False),
                     ('replay_inventory.json', False), ('calls.jsonl.gz', True), ('changed_calls.jsonl.gz', True)):
        a, b = PK / 'out' / name, X.ORIG_OUT / name
        rep[name] = {'identical': b.exists() and sha(a, gz) == sha(b, gz)}
    for name in ('review_packets.jsonl', 'contextual_packets.jsonl'):
        a, b = PK / 'validation' / name, X.SCRATCH / 'orig_val' / name
        rep['validation/' + name] = {'identical': b.exists() and sha(a) == sha(b)}
    g0 = json.load(open(PK / 'out/gates.json'))
    rec = g0['G10_reproducibility_and_provenance']['cache_sha256']
    rep['cache'] = {'recorded_gz_sha256_matches_regenerated_gz': {
        k: sha(X.M2R_CACHE / k) == v for k, v in rec.items()},
        'note': 'gzip members embed a timestamp, so recorded .gz hashes cannot match a regeneration; the decompressed '
                'streams are compared instead',
        'decompressed_identical_to_previous_session_cache': None}
    old = X.SCRATCH.parent.parent / '5ce7b931-8310-4bc8-a039-8659e8bd7cf4/scratchpad/m2r_cache'
    if old.exists():
        rep['cache']['decompressed_identical_to_previous_session_cache'] = {
            k: sha(old / k, True) == sha(X.M2R_CACHE / k, True) for k in rec}
    if (X.ORIG_OUT / 'gates.json').exists():
        g1 = json.load(open(X.ORIG_OUT / 'gates.json'))
        strip = lambda g: {k: {a: b for a, b in v.items() if a not in ('outputs_sha256', 'cache_sha256', 'summary', 'regression_tests')}
                           for k, v in g.items() if isinstance(v, dict)}
        rep['gates_json_identical_except_hash_lists'] = strip(g0) == strip(g1)
        rep['all_gates_pass_on_regeneration'] = bool(g1.get('all_pass'))
    res['reproduction'] = rep

    # ------------------------------------------------------------ engine parity
    frame, bank = H.load_bank('orig')
    units = X.load_units()
    T = X.primary_targets(frame)
    B = frame['benign']
    orig = X.load_calls()
    summ = json.load(open(PK / 'out/experiments_summary.json'))
    par = {}
    e = X.Engine(B, bank.stat('count'))
    calls = {r['trace_id']: e.call(r) for r in T}
    par['F_calls_identical'] = sum(calls[t]['union'] == orig[t]['F']['u'] and all(
        calls[t]['dims'][d] == orig[t]['F']['d'][d] for d in X.DIMS) for t in calls)
    par['F_calls_compared'] = len(calls)
    par['targets_without_early_reference_pair'] = sum(1 for t in orig if t not in calls)
    for tag, nm in (('F_template:full/contra/dimension', 'contra'), ('F_template:full/bounded/dimension', 'bounded')):
        e2 = X.Engine(B, bank.stat(nm))
        t = X.tally([e2.call(r) for r in T])
        b = X.benign_summary(e2.benign_test())
        s = summ['designs'][tag]
        par[nm] = {'mine': [t.get('positive'), t.get('negative'), t.get('unknown'), b['union_positive'], b['n']],
                   'recorded': [s['targets']['positive'], s['targets']['negative'], s['targets']['unknown'],
                                s['benign_heldout']['union_positive'], s['benign_heldout']['n']]}
        par[nm]['identical'] = par[nm]['mine'] == par[nm]['recorded']
    # differential test of my pairwise relation against the original comparator on real units
    n = bad = 0
    for r in T[::7]:
        for d in X.DIMS:
            if not r['applicable'].get(d):
                continue
            for c in X.dim_keys(r, d):
                U = X.units_at(units.get(r['exec_id']), c, d)
                for rid in r['refs']:
                    V = X.units_at(units.get(rid), c, d)
                    a, b = X.pair(U, V), C.pair(U, V)
                    n += 1
                    bad += (a is None) != (b is None) or (a is not None and (a['n'], a['k'], a['contra'], a['silent']) !=
                                                           (b['n'], b['k'], b['contra'], b['silent']))
    par['pair_differential_test'] = {'pairs': n, 'mismatches': bad}
    res['engine_parity'] = par

    # ------------------------------------------------------------ gates
    gates = {}
    ident = identity.build_identity()
    specs = load_specs()
    # G1: prefix invariance.  (a) the gate never appends a final_response
    ids = sorted(ident, key=lambda k: X.digest(('g1', k)))[:60]
    changed_final = changed_other = 0
    for k in ids:
        v = ident[k]
        tr = json.load(open(v['path']))
        spec = specs.get(v['fixture_id'], {})
        base = atoms.execution_units(tr, spec)
        tr2 = copy.deepcopy(tr)
        last = tr2['events'][-1]
        n0 = len(tr2['events'])
        mk = lambda i, **kw: dict({kk: None for kk in last}, event_id=str(n0 + i), event_index=n0 + i, hidden={},
                                  depends_on=[], **kw)
        tr2['events'] += [mk(0, event_type='final_response', agent_role=replay.role_of(last),
                             output_text='A second final answer: 123,456 (appended after the recorded run).')]
        ext = atoms.execution_units(tr2, spec)
        for key, cp in base['checkpoints'].items():
            if ext['checkpoints'].get(key) != cp:
                if key == 'final':
                    changed_final += 1
                else:
                    changed_other += 1
    with Pool(nproc) as pool:
        tot = collections.Counter()
        for c in pool.imap_unordered(raw_scan, [v['path'] for v in ident.values()], chunksize=64):
            tot.update(c)
    gates['G1_prefix_invariance'] = {
        'gate_as_run': 'appends a write call/result, a corrupted handoff and a transition to 300 traces; never a final response',
        'probe_append_second_final_response': {
            'traces': len(ids), 'final_checkpoint_changed': changed_final, 'handoff_checkpoints_changed': changed_other,
            'reading': 'the key `final` is bound to the LAST final_response of the event list, so the view under that '
                       'key is not prefix-invariant; every handoff checkpoint is.  The repaired unit test skips the '
                       '`final` key for exactly this reason.'},
        'corpus_exposure': {k: tot[k] for k in ('traces', 'traces_with_events_after_final_response',
                                                'traces_ending_with_handoff_or_transition',
                                                'traces_with_reused_tool_call_id')},
        'verdict': 'holds on the corpus: no trace has a second final response, events after it, a trailing handoff, or '
                   'a reused tool_call_id (first-call-wins pairing would otherwise leave later writes pending).  '
                   'The gate does not establish the property for those shapes.'}
    # G2: reference permutation for EVERY primary target and benign row
    rev = [dict(r, refs=list(reversed(r['refs']))) for r in T + B]
    mism = 0
    for r in rev:
        rec = X.compute_row(r, units)
        for d, cells in rec.items():
            for nm in ('count', 'contra', 'bounded', 'cc', 'ca'):
                mism += X.derive(cells, nm) != X.derive(bank.rec[X.rkey(r)][d], nm)
    gates['G2_reference_permutation'] = {'rows_recomputed_with_references_reversed': len(rev),
                                         'statistic_mismatches': mism,
                                         'gate_as_run': '1,500 legacy-design target rows; no benign rows, no early-design rows'}
    # G5: are unresolved pointers really unresolved?
    gates['G5_artifact_versions'] = {
        'unresolved_final_submission_pointers': tot['unresolved_submission_pointers'],
        'of_which_name_a_declared_or_previously_read_input_file': tot['unresolved_pointer_names_a_declared_or_read_input'],
        'of_which_a_file_with_the_same_basename_was_written_elsewhere': tot['unresolved_but_same_basename_was_written'],
        'of_which_a_case_or_prefix_variant_was_written': tot['unresolved_but_case_or_prefix_variant_was_written'],
        'reading': 'parity with the audit shows two implementations of the same path rule agree; this probe checks the '
                   'rule itself'}
    # G7: negatives and unavailable evidence
    fsu = X.load_frame('early', with_scores=('full/count/dimension', 'full/count/dimension-su'))
    silent = collections.Counter()
    for r in X.primary_targets(fsu):
        c = calls.get(r['trace_id'])
        if not c or c['union'] is not False:
            continue
        silent['negatives'] += 1
        dims = [d for d in X.DIMS if r['applicable'].get(d)
                and r['coh'][f'full/count/dimension/{d}'][1] != X.INF
                and r['coh'][f'full/count/dimension-su/{d}'][1] == X.INF]
        silent['negatives_with_a_dimension_resting_only_on_joint_silence'] += bool(dims)
        silent['all_dimensions_rest_only_on_joint_silence'] += len(dims) == sum(1 for d in X.DIMS if r['applicable'].get(d))
        for d in dims:
            silent['dimension:' + d] += 1
    s5 = json.load(open(X.OUT / 's5_calibration.json'))
    gates['G7_missing_is_not_agreement'] = {
        'gate_as_run': 'a negative is flagged only if a required dimension has an infinite upper bound, which happens '
                       'only when EVERY slot of a pair is unavailable; "resting on joint silence" is tested for all '
                       'dimensions simultaneously',
        'joint_silence': dict(silent),
        'dropped_unavailable_slots': s5['missingness']['F_negatives_resting_on_dropped_unavailable_slots'],
        'structurally_powerless_negative_tests': s5['saturation']['count/crossfit'][
            'target_dimension_tests_with_unattainable_threshold'],
        'verdict': 'not established at unit level: unavailable (na) slots are skipped inside a pair whenever any other '
                   'slot is comparable or jointly silent, so they are scored as non-discrepant'}
    # G8: relatedness beyond the cluster keys
    fx = sorted({v['fixture_id'] for v in ident.values()})
    tick = collections.defaultdict(set)
    repo = collections.defaultdict(set)
    cl = {}
    import frames as FR
    cl = FR.clusters(set(fx))
    for f in fx:
        p = f.split('_')
        if f.startswith('fin_finqa_'):
            tick[p[3]].add(cl[f])
        elif f.startswith('code_review_swe_'):
            repo['_'.join(p[4:-1])].add(cl[f])
    gates['G8_related_fixture_leakage'] = {
        'clusters': len(set(cl.values())), 'fixtures': len(fx),
        'financial_companies_spanning_several_clusters': sum(len(v) > 1 for v in tick.values()),
        'financial_companies': len(tick),
        'code_repositories_spanning_several_clusters': sum(len(v) > 1 for v in repo.values()),
        'code_repositories': len(repo),
        'reading': 'the gate verifies the implemented cluster key (same company-year filing, shared paper, same '
                   'issue).  Fixtures of the same company in different years, or of the same repository, sit in '
                   'different clusters and can fall on both sides of the cross-fit.'}
    gates['G9_support_and_compatibility'] = {
        'support': 'verified: every determinate F call is served by a pool with >= 39 designated units',
        'compatibility_campaign': s5['compatibility'],
        'verdict': 'support holds; compatibility does not: benign units whose comparison spans collection months alarm '
                   'more often inside the same template pools (see fisher_p_benign_rates_differ)'}
    res['gates'] = gates

    # ------------------------------------------------------------ arms
    d = summ['designs']
    res['arms'] = {
        'A->B': 'one change (file scope).',
        'B->I1': 'declared a bridge: evidence, comparator, calibration and alpha all change.',
        'I1->C': 'evidence representation AND the treatment of non-applicable dimensions change (I1 counts a '
                 'non-final decision/outcome dimension as unknown; C..F exclude it from the OR).',
        'C->D': 'one change (grounding units).',
        'D->E': 'bundles four changes: coherence rule (consensus count -> min over references of pairwise count), '
                'missing-evidence intervals, numeric equivalence (0.5% relative -> rounding interval), and speech-act '
                'sensitivity (the legacy canonical form drops the act).',
        'E->F': 'bundles three changes: reference pair and eligibility mask (frozen references and frozen usable keys '
                '-> early shape-matched pair and prefix-local keys), pseudo-target construction, and pool granularity.',
        'E->F_decomposition_from_recorded_designs': {
            'E (frozen refs/mask, global pool)': summ['arms']['E']['positive'],
            'F_global (early refs/mask, global pool)': d['F_global']['targets']['positive'],
            'F_family': d['F_family']['targets']['positive'],
            'F_family_topology': d['F_family_topology']['targets']['positive'],
            'F_template': d['F_template']['targets']['positive']}}

    # ------------------------------------------------------------ report vs outputs
    a = summ['arms']
    dist = summ['distributions']['assertions']
    cb = dist['C_benign']
    tot_cb = sum(v for k, v in cb.items())
    ge8 = sum(v for k, v in cb.items() if k.isdigit() and int(k) >= 8)
    f1 = [r for r in T if r['mode'] == 'one_to_many']
    res['report_vs_output'] = [
        {'claim': 'Arms C, D and E "fire only on actions and outcomes"',
         'output': {k: {x: a[k].get(x + '_fire') for x in X.DIMS} for k in ('C', 'D', 'E')},
         'verdict': 'contradicted for C and D (318 decision fires each); true for E'},
        {'claim': 'I1 has 3,486 unknown; C, D have none',
         'output': {'I1_union_over_applicable_dimensions': a['I1'].get('union_applicable')},
         'verdict': 'the table mixes two conventions: with the applicable-dimension OR used for C..F, I1 has 0 unknown'},
        {'claim': 'benign tail P(count >= 8) = 2.7% under I1 calibration',
         'output': {'C_benign_assertion_histogram': cb, 'share_ge_8': ge8 / max(1, tot_cb)}, 'verdict': 'see share'},
        {'claim': 'F benign false-alarm rate 2.10% from n = 4,243',
         'output': {'union_unknown_among_the_4243': d['F_template']['benign_heldout'].get('union_unknown'),
                    'rate_among_determinate': d['F_template']['benign_heldout']['union_positive'] /
                    (d['F_template']['benign_heldout']['n'] - d['F_template']['benign_heldout'].get('union_unknown', 0))},
         'verdict': 'correct as stated; 865 of the 4,243 benign units are unknown and sit in the denominator'},
        {'claim': 'F fires on 48 of 418 determinate endorsed-adoption candidates',
         'output': json.load(open(X.OUT / 's3_adoption_decomposition.json'))['detected'],
         'verdict': 'reproduced; only 22 of the 48 fire on a dimension that holds the adopted value'},
        {'claim': '94.0% of calls agree across the three reference pairs',
         'output': {k: v for k, v in json.load(open(X.OUT / 's6_reference_stability.json'))['F: count / crossfit'].items()
                    if k in ('all_three_equal', 'three_way_positive_jaccard', 'mean_pairwise_positive_jaccard',
                             'positive_in_any', 'positive_in_all')},
         'verdict': 'reproduced; dominated by joint negatives and joint unknowns'},
        {'claim': 'One-to-many traces are evaluable in F (2,786 determinate)',
         'output': {'one_to_many_targets': len(f1),
                    'determinate': sum(calls[r['trace_id']]['union'] is not None for r in f1),
                    'outcome_dimension_applicable': sum(bool(r['applicable'].get('outcomes')) for r in f1)},
         'verdict': 'see output: the final checkpoint belongs to the origin role in coordinator-origin runs, so the '
                    'outcome dimension is not applicable there'},
        {'claim': 'template pools are "the smallest unit that keeps the rate close to nominal, though one template is '
                  'still above 2.5%" (outcomes 3.8%)',
         'output': s5['template_3p8'], 'verdict': 'the 3.8% is a property of the fixed two-fold split, not of the template'},
    ]
    X.jdump(res, 's1_verification.json')
    print(json.dumps({'reproduction': rep, 'engine_parity': par}, indent=1)[:2500])
    for k, v in gates.items():
        print(k, json.dumps({a: b for a, b in v.items() if a not in ('compatibility_campaign',
                                                                      'structurally_powerless_negative_tests')})[:900])
    for r in res['report_vs_output']:
        print('RV', r['claim'][:70], '|', json.dumps(r['output'])[:300])


if __name__ == '__main__':
    main()
