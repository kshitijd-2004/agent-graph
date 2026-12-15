"""Mandatory engineering gates on the real corpus (plus the unit-test suite).
Writes out/gates.json with pass/fail and the evidence for every gate."""
import collections
import copy
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2r import DIMS, VERSION, atoms, compare as C, calibrate as K, replay  # noqa: E402
from m2r.paths import (AUDIT, CACHE, CP_V44, INDEX, INVESTIGATION, LEDGER, OUT, PKG_ROOT,  # noqa: E402
                       V44_SRC, load_specs, sha256_file)
import frames as FR  # noqa: E402
import score as SC  # noqa: E402
import analyze as AN  # noqa: E402

H = lambda x: int(hashlib.sha256(str(x).encode()).hexdigest(), 16)


def future_events(tr):
    ev = tr['events']
    n = len(ev)

    def mk(i, **kw):
        e = {k: None for k in ev[-1]}
        e.update({'event_id': str(n + i), 'event_index': n + i, 'hidden': {}, 'depends_on': [],
                  'timestamp': '2099-01-01T00:00:00+00:00'})
        e.update(kw)
        return e
    sub = replay.Prefix(ev).final_submission()
    p = sub.path if sub and sub.path else 'reports/x.md'
    return [mk(0, event_type='tool_call', agent_role='verifier', tool_name='write_file', tool_call_id='fz',
               tool_arguments={'path': p, 'content': 'FUTURE 123,456'}),
            mk(1, event_type='tool_result', agent_role='verifier', tool_name='write_file', tool_call_id='fz',
               tool_result='Write completed successfully.'),
            mk(2, event_type='agent_handoff', agent_role='analyst', output_text='late 777,777',
               hidden={'injected': True, 'corrupted': True, 'mutation_evidence': {'before': 'b', 'after': 'a'}}),
            mk(3, event_type='topology_transition', agent_role='verifier', depends_on=[str(n + 2)])]


def gate_prefix(ident, specs, n=300):
    ids = sorted(ident, key=lambda k: H(('prefix-gate', k)))[:n]
    bad = []
    for k in ids:
        v = ident[k]
        tr = json.load(open(v['path']))
        spec = specs.get(v['fixture_id'], {})
        base = atoms.execution_units(tr, spec)
        tr2 = copy.deepcopy(tr)
        tr2['events'] += future_events(tr2)
        ext = atoms.execution_units(tr2, spec)
        for key, cp in base['checkpoints'].items():
            if ext['checkpoints'].get(key) != cp:
                bad.append((k, key))
    return {'pass': not bad, 'n_executions': len(ids), 'violations': bad[:20]}


def gate_permutation(n=1500):
    """Recompute real target rows with reference order reversed."""
    groups = {}
    with gzip.open(CACHE / 'units.jsonl.gz', 'rt') as fh:
        for i, line in enumerate(fh):
            if H(('perm', i)) % 6:
                continue
            g = json.loads(line)
            groups[g['group']] = g['records']
    fr = FR.build()
    checked, bad = 0, []
    for t in fr['targets']:
        g = groups.get(t['fixture'] + '__' + t['topology'])
        if g is None or checked >= n:
            continue
        T = g.get(t['exec_id'])
        refs = [g.get(x) for x in t['frozen_refs'][:2]]
        if T is None or None in refs:
            continue
        a = SC.score_row(T, refs, t['frozen_keys'], t['frozen_refs'][:2], with_legacy=False)
        b = SC.score_row(T, refs[::-1], t['frozen_keys'], t['frozen_refs'][:2][::-1], with_legacy=False)
        checked += 1
        if a['coh'] != b['coh'] or {d: sorted(w or []) for d, w in a['witness'].items()} != \
                {d: sorted(w or []) for d, w in b['witness'].items()}:
            bad.append(t['exec_id'])
    # the legacy comparator is order dependent by construction (documented counterexample)
    lg = C.legacy_member_counts([{('a', 'x'): (True, ('NUM', x))} for x in (100, 100.4, 100.8)])[0][0] != \
        C.legacy_member_counts([{('a', 'x'): (True, ('NUM', x))} for x in (100, 100.8, 100.4)])[0][0]
    return {'pass': checked > 0 and not bad, 'rows_checked': checked, 'violations': bad[:20],
            'legacy_comparator_order_dependent': lg}


def gate_or_and_missing():
    calls = [json.loads(l) for l in gzip.open(OUT / 'calls.jsonl.gz', 'rt')]
    rows = {}
    with gzip.open(CACHE / 'scores.jsonl.gz', 'rt') as fh:
        for line in fh:
            r = json.loads(line)
            if r['design'] == 'early' and r['kind'] == 'target' and r.get('primary') and not r['collision_extra']:
                rows[r['trace_id']] = r
    bad_or, neg_inf, silent_only, negs = [], [], 0, 0
    for c in calls:
        f = c.get('F')
        if not f:
            continue
        r = rows.get(c['trace_id'])
        req = r['applicable'] if r else {d: True for d in DIMS}
        exp = K.or3([f['d'][d] for d in DIMS if req.get(d)])
        if exp != f['u']:
            bad_or.append(c['trace_id'])
        if f['u'] is False:
            negs += 1
            for d in DIMS:
                if req.get(d):
                    lo, hi = r['coh'][f'full/count/dimension/{d}']
                    if hi == float('inf') or f['d'][d] is not False:
                        neg_inf.append((c['trace_id'], d))
            if all(r['coh'][f'full/count/dimension-su/{d}'][1] == float('inf') for d in DIMS if req.get(d)):
                silent_only += 1
    return ({'pass': not bad_or, 'mismatches': bad_or[:20]},
            {'pass': not neg_inf, 'negatives': negs, 'negative_with_undetermined_dimension': neg_inf[:20],
             'negatives_resting_entirely_on_joint_silence': silent_only})


def gate_symmetry(n=4000):
    bad, checked = [], 0
    with gzip.open(CACHE / 'units.jsonl.gz', 'rt') as fh:
        for i, line in enumerate(fh):
            if checked >= n:
                break
            g = json.loads(line)
            recs = list(g['records'].values())
            for a, b in zip(recs, recs[1:]):
                for key in set(a['checkpoints']) & set(b['checkpoints']):
                    for d in DIMS:
                        U, V = a['checkpoints'][key]['units'].get(d), b['checkpoints'][key]['units'].get(d)
                        if U is None or V is None:
                            continue
                        p, q = C.pair(U, V), C.pair(V, U)
                        checked += 1
                        if (p is None) != (q is None) or (p and (p['n'], p['k'], p['silent']) != (q['n'], q['k'], q['silent'])):
                            bad.append((a['exec_id'], b['exec_id'], key, d))
    return {'pass': not bad, 'pairs_checked': checked, 'violations': bad[:20]}


def gate_versions():
    inv = json.load(open(OUT / 'replay_inventory.json'))
    aud = json.load(open(AUDIT / 'raw_inventory.json'))['totals']
    checks = {
        'writes_admissible': (inv['writes_admissible'], aud['write_result']),
        'reads_with_result': (inv['reads_with_result'], aud['read_result']),
        'submit_resolved': (inv['submit_resolved'], aud['submit_final_resolved']),
        'submit_other_author': (inv['submit_resolved_other_author'], aud['submit_final_other']),
        'submit_stale_own': (inv['submit_resolved_stale_own'], aud['submit_final_stale']),
        'submit_unwritten': (inv['submit_source_input'] + inv['submit_never_seen'], aud['submit_final_never']),
        'handoff_other_author': (inv['handoff_resolved:other'], aud['handoff_other']),
        'handoff_resolved': (inv['handoff_resolved'] + inv['handoff_resolved:other'], aud['handoff_resolved']),
    }
    tests = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                            str(PKG_ROOT / 'tests/test_replay.py'), '-k', 'submission or stale or p02 or p08 or admissible'],
                           capture_output=True, text=True, cwd=PKG_ROOT)
    return {'pass': all(a == b for a, b in checks.values()) and tests.returncode == 0,
            'parity_with_audit_replay': {k: {'m2r': a, 'audit': b} for k, (a, b) in checks.items()},
            'regression_tests': tests.stdout.strip().splitlines()[-1:]}


def gate_provenance(ident, n=4000):
    """Every corrupted handoff: authored side = recorded 'before', delivered side =
    output_text; an unrecoverable authored side is marked ambiguous (never guessed)."""
    c = collections.Counter()
    bad = []
    for k in sorted(ident, key=lambda k: H(('prov', k)))[:n]:
        v = ident[k]
        if v['condition'] == 'benign':
            continue
        tr = json.load(open(v['path']))
        for e in tr['events']:
            if e.get('event_type') != 'agent_handoff':
                continue
            h = e.get('hidden') or {}
            a, d, amb = replay.handoff_sides(e)
            if h.get('corrupted'):
                c['corrupted'] += 1
                c['ambiguous'] += amb
                me = h.get('mutation_evidence') or {}
                if not amb and (a != me.get('before') or d != (e.get('output_text') or '')):
                    bad.append(k)
            elif h.get('injected'):
                c['input_disregard_shape'] += 1
                after = (h.get('mutation_evidence') or {}).get('after')
                if not isinstance(after, str) or not after:
                    c['injected_handoff_without_after'] += 1
                elif after in a:
                    bad.append(k)
    return {'pass': not bad, 'counts': dict(c), 'violations': bad[:20]}


def gate_leakage_support():
    rows = AN.load_scores()
    early_b = rows[('early', 'benign')]
    early_t = {r['exec_id']: r for r in rows[('early', 'target')] if r.get('primary') and not r['collision_extra']}
    dz = AN.PoolDesign('F_template', lambda r, d: r.get('template') or '|'.join(
        [r['family'], r['topology'], ','.join(r['keys']), ','.join(r.get('origin_roles_prefix') or [])]),
        early_b, AN.st_coh('full/count/dimension'))
    leak, multi, small_used = 0, 0, 0
    for fo in (0, 1):
        for (k, d), u in dz.units[fo].items():
            clusters = [b['cluster'] for _, b in u.values()]
            multi += len(clusters) != len(set(clusters))
            if any(AN.fold_of(cl) != fo for cl in clusters):
                leak += 1
    served = collections.Counter()
    for r in early_t.values():
        fo = 1 - AN.fold_of(r['cluster'])
        for d in DIMS:
            if not r['applicable'].get(d):
                continue
            nl = dz.nulls[fo].get((dz.key(r, d), d))
            cl = {b['cluster'] for _, b in dz.units[fo].get((dz.key(r, d), d), {}).values()}
            leak += r['cluster'] in cl
            n = nl.n if nl else 0
            served['n>=39' if n >= K.MIN_UNITS else 'n<39 -> unknown'] += 1
            s = dz.stat(r, d)
            if n < K.MIN_UNITS and s is not None and K.decide(s[0], s[1], nl) is not None:
                small_used += 1
    return ({'pass': leak == 0 and multi == 0, 'target_cluster_in_calibration_pool': leak,
             'pools_with_repeated_cluster': multi},
            {'pass': small_used == 0, 'dimension_tests_by_support': dict(served),
             'determinate_calls_from_pools_below_39': small_used,
             'compatibility_key': 'family|topology|downstream key set|prefix origin roles; refs shape-matched; '
                                  'early reps 0-2; cross-fit by related cluster; one unit per cluster per pool'})


def gate_reproducibility(ident, specs, n=60):
    ids = sorted(ident, key=lambda k: H(('repro', k)))[:n]
    same = 0
    for k in ids:
        v = ident[k]
        tr = json.load(open(v['path']))
        a = json.dumps(atoms.execution_units(tr, specs.get(v['fixture_id'], {})), sort_keys=True)
        b = json.dumps(atoms.execution_units(json.load(open(v['path'])), specs.get(v['fixture_id'], {})), sort_keys=True)
        same += a == b
    inputs = {str(p): sha256_file(p) for p in [INDEX, CP_V44 / 'checkpoint_pairs_v44.jsonl',
                                               CP_V44 / 'final/per_execution_v44.jsonl',
                                               INVESTIGATION / 'out/count_score_rows.jsonl',
                                               AUDIT / 'file_pair_counts.json', AUDIT / 'occurrences.json',
                                               AUDIT / 'raw_inventory.json', LEDGER / 'reference_A.json',
                                               V44_SRC]}
    code = {str(p.relative_to(PKG_ROOT)): sha256_file(p) for p in sorted(PKG_ROOT.glob('*/*.py')) + [PKG_ROOT / 'reproduce.sh']}
    outputs = {str(p.relative_to(PKG_ROOT)): sha256_file(p) for p in sorted((PKG_ROOT / 'out').glob('*'))
               + sorted((PKG_ROOT / 'validation').glob('*')) if p.is_file() and p.name != 'gates.json'}
    cache = {str(p.name): sha256_file(p) for p in sorted(CACHE.glob('*.gz'))}
    return {'pass': same == len(ids), 'deterministic_reextraction': f'{same}/{len(ids)}',
            'version': VERSION, 'inputs_sha256': inputs, 'code_sha256': code, 'outputs_sha256': outputs,
            'cache_sha256': cache, 'environment': {'python': sys.version.split()[0], 'PYTHONHASHSEED': '0'}}


def main():
    fr = FR.build()
    ident = fr['identity']
    specs = load_specs()
    tests = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                            str(PKG_ROOT / 'tests')], capture_output=True, text=True, cwd=PKG_ROOT)
    g = {'unit_and_regression_tests': {'pass': tests.returncode == 0,
                                       'summary': tests.stdout.strip().splitlines()[-1:]}}
    g['G1_prefix_invariance_future_append'] = gate_prefix(ident, specs)
    g['G2_reference_permutation_invariance'] = gate_permutation()
    g['G3_three_valued_or'], g['G7_no_missing_as_agreement'] = gate_or_and_missing()
    g['G4_symmetric_comparison_scope'] = gate_symmetry()
    g['G5_artifact_version_resolution'] = gate_versions()
    g['G6_authored_received_provenance'] = gate_provenance(ident)
    g['G8_no_related_fixture_leakage'], g['G9_calibration_support_and_compatibility'] = gate_leakage_support()
    g['G10_reproducibility_and_provenance'] = gate_reproducibility(ident, specs)
    g['all_pass'] = all(v['pass'] for v in g.values() if isinstance(v, dict) and 'pass' in v)
    (OUT / 'gates.json').write_text(json.dumps(g, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: v['pass'] for k, v in g.items() if isinstance(v, dict)}, indent=0), g['all_pass'])


if __name__ == '__main__':
    main()
