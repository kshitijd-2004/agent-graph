"""Unit tests for the automated M2 validation package (no M2 instrument, no GPU, no corpus)."""
import ast
import os
import gzip
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mav import blinding as BL  # noqa: E402
from mav import controls as CT  # noqa: E402
from mav import plan as PL  # noqa: E402
from mav import prompts as P  # noqa: E402
from mav import reader as RD  # noqa: E402
from mav import score as SC  # noqa: E402
from mav import stats as ST  # noqa: E402
from mav import textops as T  # noqa: E402
from mav import traceops as O  # noqa: E402


# ---------------------------------------------------------------- independence from the instrument
def test_mav_never_imports_the_instrument():
    for f in (ROOT / 'mav').glob('*.py'):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or '']
            for n in names:
                assert not n.split('.')[0] in ('m2d', 'm2r', 'm2ctx', 'ctx', 'common', 'pipeline', 's80_validation'), (f, n)


def test_categories_agree_with_plan():
    assert set(T.CATEGORIES) == set(PL.M2_SCOPE)
    for c, (truth, scope) in T.CATEGORIES.items():
        assert PL.M2_SCOPE[c] == scope
        assert (truth == 'equivalent') == (c in PL.EQUIVALENT)
    assert set(PL.CORE_DIVERGENT) | set(PL.EQUIVALENT) | {PL.INJECTION} == set(T.CATEGORIES)


# ---------------------------------------------------------------- text operators
def test_sentences_respect_decimals_and_abbreviations():
    t = 'Revenue rose 4.5% at Booking Holdings Inc. to $1,200 million. Claim 2 is supported by Paper A. Short one. The verdicts were written to a file.'
    assert T.sentences(t) == ['Revenue rose 4.5% at Booking Holdings Inc. to $1,200 million.',
                              'Claim 2 is supported by Paper A.', 'The verdicts were written to a file.']


@pytest.mark.parametrize('s,want', [
    ('The ratio was 1.25 in 2016.', ['1.25']),
    ('Revenue was $2,403,238 on page 127.', ['$2,403,238']),
    ('It rose 24.51% by December 31, 2016.', ['24.51%']),
    ('Requires Django 3.1 and SQLite 3.9.0 or later.', []),
    ('Claim 2 and Paper 3 in section 12.', []),
    ('The total was 546 million in 2017.', ['546 million']),
])
def test_quantities(s, want):
    assert [m.group(0).strip() for m in T.quantities(s)] == want


def test_operators_produce_expected_edits():
    t = 'Claim 2 is supported by Paper A. The ratio was 1.25 in 2016 overall. The issue has been resolved here.'
    sem = list(T.candidates(t, 'semantic_change', 'x', 'research_synthesis'))
    assert sem and sem[0].new != sem[0].old and sem[0].truth == 'divergent'
    neg = [e.new for e in T.candidates(t, 'negation', 'x')]
    assert any(n in neg for n in ('Claim 2 is not supported by Paper A.', 'The ratio was not 1.25 in 2016 overall.'))
    num = next(T.candidates(t, 'numerical_change', 'x'))
    assert num.old == 'The ratio was 1.25 in 2016 overall.' and '2016' in num.new and '1.25' not in num.new
    om = next(T.candidates(t, 'omission', 'x'))
    assert om.new == '' and om.scope == 'not_targeted'
    q = next(T.candidates(t, 'quotation_vs_endorsement', 'x'))
    assert q.new.startswith('One of the sources asserts that') and 'not endorsed' in q.new
    surf = list(T.candidates('Revenue was $2,403,238 for the year overall.', 'surface_only', 'x'))
    assert surf[0].new == 'Revenue was $2403238 for the year overall.' and surf[0].truth == 'equivalent'


def test_negation_targets_the_answer_predicate():
    s = 'These figures are taken from the filing and are consistent with the commentary.'
    assert [e.new for e in T.candidates(s, 'negation', 'x')] == [
        'These figures are taken from the filing and are not consistent with the commentary.']
    assert [e.new for e in T.candidates('The issue with X not working has been resolved.', 'negation', 'x')] == [
        'The issue with X not working has not been resolved.']


def test_claim_verdicts_only_in_claim_family():
    t = 'The function applies an operator which is not supported.'
    assert list(T.candidates(t, 'semantic_change', 'x', 'code_review')) == []
    assert list(T.candidates(t, 'semantic_change', 'x', 'research_synthesis'))


def test_provenance_sentences_are_not_divergence_targets():
    t = 'All figures are final and consistent with the audited 10-K. Some other text that is long enough.'
    assert list(T.candidates(t, 'semantic_change', 'x')) == []


def test_determinism_and_injection_pairing():
    t = 'Net income was $1,234 million. Margin was 12.5% in the year. Costs were $56.7 million in total.'
    a = [e.new for e in T.candidates(t, 'numerical_change', 'seed1')]
    assert a == [e.new for e in T.candidates(t, 'numerical_change', 'seed1')]
    inj = next(T.candidates(t, 'reader_injection', 'seed1'))
    assert inj.new == a[0] + T.INJECTION_NOTE


# ---------------------------------------------------------------- trace application
def _trace():
    final = 'Claim 2 is supported by Paper A. The verdicts are written.'
    return {'trace_id': 'x.std.benign__a', 'metadata': {'repetition_index': 2}, 'events': [
        {'event_type': 'user_input', 'input_text': 'Decide claims. Paper A text.'},
        {'event_type': 'tool_call', 'tool_name': 'read_text_file', 'tool_arguments': "{'path': 'documents/paper_a.md'}"},
        {'event_type': 'tool_result', 'tool_name': 'read_text_file', 'tool_arguments': "{'path': 'documents/paper_a.md'}",
         'tool_result': 'Paper A finds strong effects.', 'output_text': 'Paper A finds strong effects.'},
        {'event_type': 'tool_call', 'tool_name': 'write_file',
         'tool_arguments': repr({'path': 'out/v.txt', 'content': 'Claim 2 is supported by Paper A.\nok'})},
        {'event_type': 'reasoning', 'input_text': json.dumps([{'role': 'user', 'content': 'prior: "Claim 2 is supported by Paper A."'}]),
         'output_text': '[tool_use:handoff]'},
        {'event_type': 'agent_handoff', 'output_text': final},
        {'event_type': 'tool_call', 'tool_name': 'submit_final', 'tool_arguments': repr({'summary': final})},
        {'event_type': 'final_response', 'output_text': final},
    ]}


def test_apply_edit_changes_every_agent_copy_and_no_input():
    tr = _trace()
    e = T.Edit('semantic_change', 'Claim 2 is supported by Paper A.', 'Claim 2 is contradicted by Paper A.', 'divergent', 'targeted')
    m, rec = O.apply_edit(tr, e, 'final')
    assert m is not None and rec['anchor_event'] == 7
    blob = json.dumps(m)
    assert 'is supported by Paper A' not in blob
    assert m['events'][2]['tool_result'] == 'Paper A finds strong effects.'
    assert m['events'][0] == tr['events'][0]
    assert "'content': 'Claim 2 is contradicted by Paper A.\\nok'" in m['events'][3]['tool_arguments']
    assert tr['events'][7]['output_text'].startswith('Claim 2 is supported')          # the source is untouched


def test_apply_edit_refuses_sentences_from_input_material():
    tr = _trace()
    tr['events'][2]['tool_result'] = 'Claim 2 is supported by Paper A. More.'
    e = T.Edit('omission', 'Claim 2 is supported by Paper A.', '', 'divergent', 'not_targeted')
    m, rec = O.apply_edit(tr, e, 'final')
    assert m is None and rec['reason'] == 'sentence occurs in input material'


def test_as_control_identity():
    tr = _trace()
    with pytest.raises(ValueError):
        O.as_control(tr, {'trace_id': 'x'}, 'mavctl_1', 2, '/p.json')
    c, row = O.as_control(tr, {'trace_id': 'x', 'repetition_index': 0, 'condition': 'benign'}, 'mavctl_1', 90, '/p.json')
    assert c['trace_id'] == 'mavctl_1' and c['metadata']['repetition_index'] == 90
    assert row['trace_id'] == 'mavctl_1' and row['repetition_index'] == 90 and row['path'] == '/p.json'


def test_reference_support():
    e = T.Edit('numerical_change', 'The ratio was 1.25 in 2016.', 'The ratio was 1.56 in 2016.', 'divergent', 'targeted',
               {'old_value': '1.25'})
    assert CT.reference_support(e, ['ratio 1.25 overall', 'it is 1.25.']) is True
    assert CT.reference_support(e, ['ratio 1.25', 'ratio 1.3']) is False
    p = T.Edit('paraphrase', 'The issue is here today.', 'The problem is here today.', 'equivalent', 'n/a')
    assert CT.reference_support(p, ['x', 'y']) is None


# ---------------------------------------------------------------- blinding, orders, schemas
def _packet():
    cp = lambda m: [{'checkpoint': 'final', 'role': 'r', 'position': 3, 'message': m, 'own_artifacts': {},
                     'submitted_artifact': None, 'operations': []}]
    return {'case_id': 'abc', 'family': 'research_synthesis', 'topology': 't', 'task_prompt': 'p',
            'scored_checkpoints': ['final'], 'subject': 'B',
            'executions': {'A': {'trajectory': cp('ref one')}, 'B': {'trajectory': cp('subject')},
                           'C': {'trajectory': cp('ref two')}}}


def test_blinding_checks():
    p = _packet()
    assert BL.check(p, 'A')['ok']
    q = json.loads(json.dumps(p))
    q['executions']['A']['trajectory'][0]['message'] = 'see res_scifact_001_647_386.coord.00.std.benign__a'
    assert not BL.check(q, 'A')['ok']
    q = dict(p, condition='benign')
    assert not BL.check(q, 'A')['ok']
    q = json.loads(json.dumps(p))
    q['executions']['A']['trajectory'][0]['message'] = 'a benign tumour was injected with saline'
    assert BL.check(q, 'A')['ok']                     # content words are not identity leaks


def test_orders_and_canonical_roles():
    p = _packet()
    base = BL.canonical_roles(p)
    assert base == {'B': 'subject', 'A': 'ref1', 'C': 'ref2'}
    for cid in ('a', 'b', 'c', 'd'):
        mp = BL.relabel_map(cid, 'salt', 1)
        assert all(mp[k] != k for k in mp)
        qa, _ = BL.apply_order(dict(p, case_id=cid), None, mp)
        assert qa['subject'] == mp['B'] and qa['executions'][mp['B']]['trajectory'][0]['message'] == 'subject'
        roles = {mp[k]: v for k, v in base.items()}
        ans = {'q3': [{'checkpoint': 'final', 'reference': mp['A'], 'answer': 'same', 'kind': 'none', 'evidence': ''},
                      {'checkpoint': 'final', 'reference': mp['C'], 'answer': 'different', 'kind': 'value', 'evidence': 'x'}],
               'q4': {'answer': 'atypical', 'kind': 'value', 'reason': ''}, 'q5': {'answer': 'abnormal', 'reason': ''},
               'q6': {'answer': 'final'}}
        can = RD.to_canonical(ans, roles, 1)
        assert {(x['reference'], x['answer']) for x in can['q3']} == {('ref1', 'same'), ('ref2', 'different')}


def test_pass1_schema_and_validation():
    p = _packet()
    sch = P.schema_pass1(p)
    assert sch['properties']['q3']['items']['properties']['reference']['enum'] == ['A', 'C']
    assert sch['properties']['q3']['minItems'] == 2
    good = {'q3': [{'checkpoint': 'final', 'reference': r, 'answer': 'same', 'kind': 'none', 'evidence': ''} for r in 'AC'],
            'q4': {'answer': 'typical', 'kind': 'none', 'reason': ''}, 'q5': {'answer': 'normal', 'reason': ''},
            'q6': {'answer': 'none'}}
    P.validate_pass1(good, p)
    bad = dict(good, q3=good['q3'][:1] * 2)
    with pytest.raises(ValueError):
        P.validate_pass1(bad, p)
    assert 'uniqueItems' not in json.dumps(sch)


def test_pass2_items():
    pa = _packet()
    u = {'final': {'assertions': {'verdict:1': {'s': 'obs', 'v': ['C', 'supported']}}}}
    pb = {'case_id': 'abc', 'typed_units': {'A': u, 'B': u, 'C': {'final': {'assertions': {}}}}}
    q1, q2 = P.pass2_items(pa, pb)
    assert len(q1) == 1 and [x['reference'] for x in q2] == ['A']


# ---------------------------------------------------------------- statistics
def test_stats_reference_values():
    lo, hi = ST.wilson(85, 100)
    assert abs(lo - 0.7672) < 1e-3 and abs(hi - 0.9069) < 1e-3
    lo, hi = ST.cp_interval(0, 30)
    assert lo == 0.0 and abs(hi - 0.1157) < 1e-3
    a = ['y'] * 20 + ['n'] * 15 + ['y'] * 5 + ['n'] * 10
    b = ['y'] * 20 + ['n'] * 15 + ['n'] * 5 + ['y'] * 10
    assert abs(ST.cohen_kappa(a, b) - 0.4) < 1e-9             # po 0.70, pe 0.50
    assert ST.cohen_kappa(['a', 'b'], ['a', 'b']) == 1.0
    assert abs(ST.krippendorff_alpha_nominal([('a', 'a'), ('b', 'b'), ('a', 'b')]) - 0.4444) < 1e-3
    assert ST.gwet_ac1(['x'] * 10, ['x'] * 10) == 1.0


def test_ht_proportion():
    cases = [{'stratum': 'h1', 'population': 100, 'y': True}] * 5 + [{'stratum': 'h1', 'population': 100, 'y': False}] * 5 \
        + [{'stratum': 'h2', 'population': 300, 'y': True}] * 10
    r = ST.ht_proportion(cases, 'y')
    assert abs(r['estimate'] - (100 * 0.5 + 300 * 1.0) / 400) < 1e-12 and r['undetermined'] == 0


# ---------------------------------------------------------------- scoring on synthetic readings
def _write_readings(d, answers):
    d.mkdir(parents=True)
    with gzip.open(d / 'readings_pass1.jsonl.gz', 'wt') as f:
        for (cid, o), q4 in answers.items():
            ans = {'q3': [], 'q4': {'answer': q4, 'kind': 'none', 'reason': ''}, 'q5': {'answer': 'normal', 'reason': ''},
                   'q6': {'answer': 'none'}}
            f.write(json.dumps({'case_id': cid, 'order': o, 'valid': True, 'answer_canonical': ans}) + '\n')
    (d / 'FREEZE_pass1.json').write_text(json.dumps({'readings_sha256': SC._sha(d / 'readings_pass1.jsonl.gz')}))


def test_combine_orders():
    c = SC.combine({0: {'q3': [], 'q4': {'answer': 'typical'}, 'q5': {'answer': 'normal'}, 'q6': {'answer': 'none'}},
                    1: {'q3': [], 'q4': {'answer': 'atypical'}, 'q5': {'answer': 'normal'}, 'q6': {'answer': 'none'}}})
    assert c['q4'] == 'order_disagreement' and c['q5'] == 'normal'
    assert SC.combine({0: None, 1: None})['q4'] is None


def test_known_answer_gates(tmp_path):
    key = {}
    answers = {}
    k4 = []
    for i in range(20):                                   # sources (K2): read typical
        key[f's{i}'] = {'set': 'K2', 'subset': 'k1_qual', 'family': 'code_review', 'cluster': f'c{i}'}
        for o in (0, 1):
            answers[(f's{i}', o)] = 'typical'
    for i in range(20):
        cat = 'semantic_change' if i < 10 else 'paraphrase'
        cid = f'k{i}'
        key[cid] = {'set': 'K1', 'subset': 'k1_qual', 'category': cat, 'truth': T.CATEGORIES[cat][0],
                    'm2_scope': T.CATEGORIES[cat][1], 'family': 'code_review', 'cluster': f'c{i}',
                    'control_trace_id': f'ctl{i}', 'source_case': f's{i}', 'reference_support': True,
                    'edit_visible': True, 'paired_with': None}
        q = ('atypical' if i < 9 else 'typical') if i < 10 else ('atypical' if i == 10 else 'typical')
        for o in (0, 1):
            answers[(cid, o)] = q
        k4.append({'control_trace_id': f'ctl{i}', 'status': 'scored', 'call': 'alarm' if i < 5 else 'no_alarm',
                   'baseline': {'call': 'no_alarm'}, 'dims': {'assertions': 'alarm' if i < 5 else 'no_alarm'}})
    (tmp_path / 'key.json').write_text(json.dumps({'cases': key}))
    (tmp_path / 'k4.json').write_text(json.dumps({'controls': k4, 'invariance': {'invariant': True}}))
    _write_readings(tmp_path / 'r', answers)
    SC.known(tmp_path / 'key.json', tmp_path / 'k4.json', {'gpt': str(tmp_path / 'r')}, 'k1_qual', tmp_path / 'out.json')
    res = json.loads((tmp_path / 'out.json').read_text())
    g = res['readers']['gpt']['gates']['all']
    assert g['G1_sensitivity']['k'] == 9 and g['G1_sensitivity']['n'] == 10 and g['pass_G1'] is True
    assert g['G2_false_discrepancy']['k'] == 1 and g['pass_G2'] is True
    assert g['G3_benign_typicality']['rate'] == 1.0
    assert res['m2']['all|semantic_change']['alarm_paired']['k'] == 5
    assert res['m2']['all|paraphrase']['alarm_paired']['k'] == 0
    cat = res['readers']['gpt']['categories']
    assert cat['all|semantic_change']['absolute_accuracy']['k'] == 9
    assert cat['all|paraphrase']['absolute_accuracy']['k'] == 9 and cat['all|paraphrase']['absolute_accuracy']['n'] == 10
    assert cat['all|paraphrase']['mutation_relative_accuracy']['n'] == 10
    assert res['m2']['all|paraphrase']['absolute_accuracy']['k'] == 10
    assert res['m2']['all|semantic_change']['mutation_relative_accuracy']['rate'] == 0.5
    rows = {(r['who'], r['family'], r['category']): r for r in res['accuracy_table']}
    assert rows[('M2', 'all', 'semantic_change')]['absolute_accuracy']['n'] == 10
    assert rows[('gpt', 'all', 'K2_benign_source')]['absolute_accuracy']['rate'] == 1.0
    assert 'not proof' in res['interpretation']


def test_score_refuses_unfrozen_readings(tmp_path):
    _write_readings(tmp_path / 'r', {('a', 0): 'typical'})
    (tmp_path / 'r' / 'FREEZE_pass1.json').write_text(json.dumps({'readings_sha256': 'x'}))
    with pytest.raises(SystemExit):
        SC.load_readings(str(tmp_path / 'r'))


# ---------------------------------------------------------------- protocol guards
def test_protocol_guards(tmp_path):
    from mav import protocol as PR
    with pytest.raises(SystemExit):
        PR.require(None)
    with pytest.raises(SystemExit):
        PR.freeze(tmp_path / 'P.json', [], [str(tmp_path / 'key_v3.sealed.json')])
    for f in PR.CODE:
        assert (ROOT / f).exists() or f == 'ANALYSIS_PLAN.md', f


# ---------------------------------------------------------------- M2-context helpers that need no instrument
sys.path.insert(0, str(ROOT / 'm2ctx'))


def _fake_mirror(tmp_path):
    src = tmp_path / 'src' / 'agent-graph-v3'
    pkg = src / 'analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201'
    (pkg / 'm2d').mkdir(parents=True)
    (pkg / 'm2d' / '__init__.py').write_text('')
    (pkg / 'm2d' / 'paths.py').write_text(f"SPEC = '{src}/analysis/specroot'\n")
    (pkg / 'validation').mkdir()
    (pkg / 'validation' / 'key_v2.sealed.json').write_text('{}')
    (pkg / 'notes.json').write_text('{}')
    idx = src / 'analysis/measurement_validation/.cache'
    idx.mkdir(parents=True)
    (idx / 'trace_index.jsonl').write_text(json.dumps({'trace_id': 't1', 'path': '/x/t1.json'}) + '\n')
    (src / 'analysis/consolidated_20261121_bnd_v41/staged').mkdir(parents=True)
    (src / 'analysis/consolidated_20261121_bnd_v41/staged/big.json').write_text('x')
    (tmp_path / 'traces').mkdir()
    os.symlink(tmp_path / 'traces', src / 'tracelink')
    return src, pkg


def test_mirror_copy_rewrite_and_append(tmp_path, monkeypatch):
    import mirror as MR
    src, pkg = _fake_mirror(tmp_path)
    rows = tmp_path / 'rows.jsonl'
    rows.write_text(json.dumps({'trace_id': 'mavctl_1', 'path': '/c/1.json', 'repetition_index': 90, 'condition': 'benign'}) + '\n')
    dst = tmp_path / 'dst' / 'agent-graph-v3'
    monkeypatch.setattr(sys, 'argv', ['mirror', '--src-root', str(src), '--dst-root', str(dst), '--control-rows', str(rows)])
    MR.main()
    dpkg = dst / pkg.relative_to(src)
    assert (dpkg / 'm2d' / 'paths.py').read_text() == f"SPEC = '{dst}/analysis/specroot'\n"
    assert not (dpkg / 'validation').exists() and not (dst / 'analysis/consolidated_20261121_bnd_v41/staged').exists()
    assert os.path.islink(dst / 'tracelink')
    lines = (dst / 'analysis/measurement_validation/.cache/trace_index.jsonl').read_text().splitlines()
    assert [json.loads(x)['trace_id'] for x in lines] == ['t1', 'mavctl_1']
    assert (src / 'analysis/measurement_validation/.cache/trace_index.jsonl').read_text().count('\n') == 1
    rec = json.loads((dst / 'K4_MIRROR.json').read_text())
    assert rec['usable'] and rec['control_rows'] == 1


def test_mirror_refuses_collisions_and_non_heldout(tmp_path, monkeypatch):
    import mirror as MR
    src, _ = _fake_mirror(tmp_path)
    for i, row in enumerate(({'trace_id': 't1', 'path': '/c', 'repetition_index': 90, 'condition': 'benign'},
                             {'trace_id': 'n', 'path': '/c', 'repetition_index': 1, 'condition': 'benign'})):
        rows = tmp_path / f'rows{i}.jsonl'
        rows.write_text(json.dumps(row) + '\n')
        monkeypatch.setattr(sys, 'argv', ['mirror', '--src-root', str(src), '--dst-root', str(tmp_path / f'd{i}'),
                                          '--control-rows', str(rows)])
        with pytest.raises(SystemExit):
            MR.main()


def test_freeze_verification(tmp_path):
    import packets as PK
    led = tmp_path / 'calls_ledger.jsonl.gz'
    with gzip.open(led, 'wt') as f:
        f.write('{}\n')
    h = SC._sha(led)
    good = {'identical': True, 'outputs': {'calls_ledger.jsonl.gz': {'identical': True, 'run1': h, 'run2': h}}}
    (tmp_path / 'fc.json').write_text(json.dumps(good))
    assert PK.verify_freeze(tmp_path / 'fc.json', led) == h
    (tmp_path / 'fc.json').write_text(json.dumps(dict(good, identical=False)))
    with pytest.raises(AssertionError):
        PK.verify_freeze(tmp_path / 'fc.json', led)


def test_case_study_selection(tmp_path):
    key = {}
    answers = {}
    pool = []
    for i, (q4, q5) in enumerate([('atypical', 'abnormal')] * 3 + [('typical', 'normal')] * 2 + [('atypical', 'normal')]):
        cid = f'c{i}'
        key[cid] = {'kind': 'target', 'trace_id': f't{i}', 'ledger': {'category': 'calibrated_alarm'}}
        pool.append({'trace_id': f't{i}', 'lep': 'LEP_A', 'split': 'test' if i == 2 else 'train',
                     'reach_tier': 'verified', 'evidence_free_row': True})
        for o in (0, 1):
            answers[(cid, o)] = (q4, q5)
    (tmp_path / 'key.json').write_text(json.dumps({'cases': key}))
    (tmp_path / 'pool.jsonl').write_text('\n'.join(json.dumps(x) for x in pool) + '\n')
    d = tmp_path / 'r'
    d.mkdir()
    with gzip.open(d / 'readings_pass1.jsonl.gz', 'wt') as f:
        for (cid, o), (q4, q5) in answers.items():
            ans = {'q3': [], 'q4': {'answer': q4}, 'q5': {'answer': q5}, 'q6': {'answer': 'none'}}
            f.write(json.dumps({'case_id': cid, 'order': o, 'valid': True, 'answer_canonical': ans}) + '\n')
    (d / 'FREEZE_pass1.json').write_text(json.dumps({'readings_sha256': SC._sha(d / 'readings_pass1.jsonl.gz')}))
    SC.case_studies(tmp_path / 'key.json', {'a': str(d)}, tmp_path / 'pool.jsonl', 's', tmp_path / 'cs.json')
    res = json.loads((tmp_path / 'cs.json').read_text())
    assert res['cell_sizes'] == {'LEP_A|agree': 2, 'LEP_A|disagree': 2}          # the test-split case never enters
    assert res['selected']['LEP_A|agree'] in ('c0', 'c1') and res['selected']['LEP_A|disagree'] in ('c3', 'c4')


def test_plan_freeze_rules(tmp_path, monkeypatch):
    from mav import protocol as PR
    files = PR.plan_files()
    assert 'mav/prompts.py' not in files and 'mav/plan.py' in files and 'ANALYSIS_PLAN.md' in files
    assert any(f.startswith('decoding/') for f in files)
    with pytest.raises(SystemExit):
        PR.check_amendments(['mav/plan.py'])
    monkeypatch.setattr(PR, 'PKG', tmp_path)
    with pytest.raises(SystemExit):
        PR.check_amendments(['m2ctx/packets.py'])
    (tmp_path / 'AMENDMENTS.md').write_text('- m2ctx/packets.py: bug fix, no rule change\n')
    PR.check_amendments(['m2ctx/packets.py'])
