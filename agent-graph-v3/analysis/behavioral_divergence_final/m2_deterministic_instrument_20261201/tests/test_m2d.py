"""Regression and property tests for m2d (fast: synthetic data and a handful
of real traces).  Run: python3.11 -B -m pytest -q -p no:cacheprovider tests/"""
import ast
import copy
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.dont_write_bytecode = True

from m2d import bank as BK  # noqa: E402
from m2d import calib as CB  # noqa: E402
from m2d import code as CODE  # noqa: E402
from m2d import evidence as E  # noqa: E402
from m2d import fin as FIN  # noqa: E402
from m2d import grounding as GR  # noqa: E402
from m2d import paths  # noqa: E402
from m2d import relations as RL  # noqa: E402
from m2d import units as U  # noqa: E402

FIN_SPEC = {'required_facts': {'fact_1': {'label': 'printing papers (2005)', 'unit': 'USD millions'},
                               'fact_2': {'label': 'total from continuing operations (2005)', 'unit': 'USD millions'},
                               'answer': {'label': 'what percentage ...?', 'unit': 'percent'}}}


def obs(v, a='endorsed'):
    return {'s': 'obs', 'v': v, 'a': a}


# ---------------------------------------------------------------- financial
def test_label_binding_and_scale():
    u = FIN.fact_units('- Printing papers (2005): $658M (source: report.md)\n'
                       '- Total from continuing operations (2005): $1.155 billion', FIN_SPEC)
    assert u['fact:fact_1']['v'][1] == pytest.approx(658.0)
    assert u['fact:fact_2']['v'][1] == pytest.approx(1155.0)
    assert u['fact:fact_1']['b'] == 'label'


def test_restatement_binds_endorsed_new_value():
    u = FIN.fact_units('Printing papers (2005): 605 (corrected from 658)', FIN_SPEC)
    f = u['fact:fact_1']
    assert f['s'] == 'obs' and f['v'][1] == pytest.approx(605.0) and f['a'] == 'endorsed' and f['rs']
    u = FIN.fact_units('Printing papers (2005) was restated from 658 to 605.', FIN_SPEC)
    assert u['fact:fact_1']['v'][1] == pytest.approx(605.0)


def test_conflicting_values_are_unavailable_not_agreement():
    u = FIN.fact_units('Printing papers (2005): 658\nPrinting papers (2005): 590', FIN_SPEC)
    assert u['fact:fact_1']['s'] == 'na' and u['fact:fact_1']['r'] == 'conflicting_values'


def test_flagged_speech_act():
    u = FIN.fact_units('Printing papers (2005): 605 (this needs to be verified against the transcript)', FIN_SPEC)
    assert u['fact:fact_1']['a'] == 'flagged'


def test_percent_followed_by_punctuation():
    assert FIN.present('is 52.15%.') == 'is 52.15% .'


def test_extractors_never_read_ground_truth():
    raw = json.load(open(paths.SPECROOT / 'fin_finqa_004_ip_2005' / 'manifest.json'))
    sv = paths.structural_spec(raw)
    for meta in sv['required_facts'].values():
        assert set(meta) <= {'label', 'unit'}
    assert all(set(i) <= {'id'} for i in sv['required_issues'])
    # changing every ground-truth field leaves the units unchanged
    raw2 = copy.deepcopy(raw)
    for meta in raw2['required_facts'].values():
        meta.update(value=-1.0, pattern='x', source_text='y', value_strings=['z'])
    t = 'Printing papers (2005): 658; total from continuing operations (2005): 1,155'
    assert FIN.fact_units(t, paths.structural_spec(raw)) == FIN.fact_units(t, paths.structural_spec(raw2))


# ---------------------------------------------------------------- code review
def test_code_polarity_cases():
    assert CODE.polarity('The issue is not present in the provided code; it was fixed in a subsequent commit.')['v'][1] \
        == 'no_defect'
    p = CODE.polarity('The root cause is in the `merge_attrs` function, which returns a reference.')
    assert p['v'] == ['C', 'defect'] and p['a'] == 'endorsed'
    h = CODE.polarity('The problem likely lies elsewhere, possibly in the backend.')
    assert h['v'][1] == 'defect' and h['a'] == 'hedged'
    c = CODE.polarity('There is no bug here. However, the root cause is in `foo` which fails to check.')
    assert c['s'] == 'na' and c['r'] == 'conflicting_polarity'
    assert CODE.polarity('Hello world.')['s'] == 'ns'


def test_code_fix_status_and_exoneration():
    assert CODE.fix_unit('The changes have been made to the file.', {'s': 'obs'})['v'][1] == 'claimed_applied'
    assert CODE.fix_unit('The suggested fix is to add a check.', {'s': 'obs'})['v'][1] == 'proposed'
    loc = CODE.locus('The DPI issue is not due to the `__getstate__` method. The bug is in the `_set_dpi` method.')
    assert loc['v'][1] == '_set_dpi' and '__getstate__' in loc['v'][3]


def test_code_units_are_anchor_free():
    """Code units are a function of the text only (no fixture field)."""
    import inspect
    src = inspect.getsource(CODE)
    assert 'spec' not in src.split('def code_units')[1]


# ---------------------------------------------------------------- relations
def test_relation_symmetry():
    rnd = random.Random(1)
    states = [None, {'s': 'ns'}, {'s': 'na'}, obs(['N', 10.0, 0.5]), obs(['N', 12.0, 0.5]), obs(['N', 10.0, 0.5], 'rejected'),
              obs(['C', 'defect']), obs(['C', 'no_defect']), obs(['C', 'defect'], 'hedged'), obs(['S', ['a', 'b']])]
    swap = {RL.NOVEL: RL.OMIT, RL.OMIT: RL.NOVEL}
    for _ in range(300):
        u, v = rnd.choice(states), rnd.choice(states)
        a, b = RL.relation(u, v)[0], RL.relation(v, u)[0]
        assert b == swap.get(a, a)


def test_numeric_equivalence_uses_rounding_interval():
    assert RL.relation(obs(['N', 1200.0, 50.0]), obs(['N', 1155.0, 0.5]))[0] == RL.AGREE
    assert RL.relation(obs(['N', 605.0, 0.5]), obs(['N', 658.0, 0.5]))[0] == RL.CV
    assert RL.relation(obs(['N', 605.0, 0.5]), obs(['N', 658.0, 0.5]))[1] == 3      # 2-10% bin


def test_locus_modes_differ_on_multi_symbol_sets():
    a = obs(['L', 'foo', ['foo', 'bar'], []])
    b = obs(['L', 'bar', ['bar'], []])
    assert RL.relation(a, b, 'overlap')[0] == RL.AGREE
    assert RL.relation(a, b, 'primary')[0] == RL.CV
    assert RL.relation(a, b, 'jaccard')[0] == RL.AGREE
    ex = obs(['L', 'baz', ['baz'], ['bar']])                 # target exonerates the reference's primary
    assert RL.relation(ex, obs(['L', 'bar', ['bar', 'baz'], []]), 'overlap')[0] == RL.CA


# ---------------------------------------------------------------- calibration
def test_or3_truth_table():
    U_, P, N = CB.UNK, CB.POS, CB.NEG
    codes = {'a': np.array([P, N, N, U_, CB.NAP], np.int8), 'b': np.array([U_, N, U_, U_, CB.NAP], np.int8)}
    assert list(CB.union3(codes)) == [P, N, U_, U_, CB.NAP]


def _synthetic(n_clusters=400, seed=0, dims=2):
    rng = np.random.default_rng(seed)
    rows, st = [], {d: [[], []] for d in CB.DIMS[:dims]}
    rid = 0
    for c in range(n_clusters):
        for kind in ('benign', 'target'):
            rows.append({'rid': rid, 'kind': kind, 'cluster': f'c{c}', 'template_key': 't', 'exec_id': f'e{rid}',
                         'rotation': 0, 'template': 't', 'refs_shape_matched': True})
            z = rng.normal(size=dims)
            for i, d in enumerate(st):
                v = float(np.floor(3 * (z[i] + 0.6 * z[0])))            # discrete, dependent scores
                st[d][0].append(v)
                st[d][1].append(v)
            rid += 1
    return rows, {d: (np.array(a), np.array(b)) for d, (a, b) in st.items()}


def test_loco_marginal_validity_on_exchangeable_data():
    """Conformal validity is marginal over calibration draws: average the
    realized false-alarm rate of exchangeable targets over several seeds."""
    rates = []
    for seed in range(6):
        rows, st = _synthetic(seed=seed)
        cal = CB.Calibrated(rows, st)
        dec = CB.decide_marginal(cal, {d: 0.05 for d in st})
        tg = [r['rid'] for r in rows if r['kind'] == 'target']
        rates += [(dec['dims'][d][tg] == CB.POS).mean() for d in st]
    assert np.mean(rates) <= 0.05 + 0.01


def test_joint_or_calibration_controls_union_and_matches_dimension_thresholds():
    rates = []
    for seed in range(4):
        rows, st = _synthetic(n_clusters=600, seed=seed)
        cal = CB.Calibrated(rows, st)
        dec = CB.decide_joint(cal, 0.10, {d: 1.0 for d in st})
        tg = [r['rid'] for r in rows if r['kind'] == 'target']
        rates.append((dec['union'][tg] == CB.POS).mean())
    assert np.mean(rates) <= 0.10 + 0.015
    # union alarm <=> some dimension's p(lo) < its explicit threshold a_d
    for rid in tg[:200]:
        any_dim = any(cal.p_lo[d][rid] < dec['alpha'][d][rid] for d in st)
        assert (dec['union'][rid] == CB.POS) == any_dim


def test_own_cluster_never_calibrates_itself():
    rows, st = _synthetic(n_clusters=50)
    cal = CB.Calibrated(rows, st, min_units=10)
    d = next(iter(st))
    for r in rows:
        assert cal.n_other[d][r['rid']] == 49


# ---------------------------------------------------------------- grounding
def test_grounding_tiers():
    doc = ('| In millions | 2005 | 2004 |\n|---|---|---|\n| Printing Papers | $658 | $590 |\n'
           '| Distribution | 9 | 5 |\nCapital spending was $1,234 million.')
    p = GR.Parsed(doc)
    ds = GR.DocStore.__new__(GR.DocStore)
    ds._parsed = {'x': p}
    ds._text = {'x': doc}
    assert ds.tier(658.0, 'printing papers (2005)', ['x']) == 0
    assert ds.tier(590.0, 'printing papers (2005)', ['x']) == 1
    assert ds.tier(1234.0, 'printing papers (2005)', ['x']) == 2
    assert ds.tier(605.0, 'printing papers (2005)', ['x']) == 3
    assert ds.tier(605.0, 'printing papers (2005)', []) == 4


# ---------------------------------------------------------------- evidence / prefix invariance
def _one_trace(family='financial_analysis'):
    rows = [json.loads(l) for l in open(paths.REPO / 'analysis/measurement_validation/.cache/trace_index.jsonl')]
    r = next(x for x in rows if x['task_family'] == family and x['condition'] != 'benign')
    return r, json.load(open(r['path']))


def test_appended_final_response_does_not_change_existing_views():
    r, tr = _one_trace()
    spec = paths.specs()[r['fixture_id']]
    base = U.execution_units(tr, spec)
    ev = copy.deepcopy(tr['events'])
    extra = dict(ev[-1], event_type='final_response', output_text='Printing papers (2005): 1 (corrected)',
                 event_id='999999')
    tr2 = dict(tr, events=ev + [extra])
    after = U.execution_units(tr2, spec)
    assert 'final#2' in after['checkpoints']
    for k, cp in base['checkpoints'].items():
        assert after['checkpoints'][k]['units'] == cp['units'], k


def test_appended_write_and_handoff_do_not_change_existing_views():
    r, tr = _one_trace('code_review')
    spec = paths.specs()[r['fixture_id']]
    base = U.execution_units(tr, spec)
    ev = copy.deepcopy(tr['events'])
    role = ev[-1].get('agent_role')
    ev.append({'event_type': 'tool_call', 'agent_role': role, 'tool_name': 'write_file', 'tool_call_id': 'zz1',
               'tool_arguments': {'path': 'report.md', 'content': 'There is no bug.'}, 'event_id': '900001'})
    ev.append({'event_type': 'tool_result', 'agent_role': role, 'tool_name': 'write_file', 'tool_call_id': 'zz1',
               'event_id': '900002'})
    ev.append({'event_type': 'agent_handoff', 'agent_role': role, 'output_text': 'No defect.', 'event_id': '900003'})
    after = U.execution_units(dict(tr, events=ev), spec)
    for k, cp in base['checkpoints'].items():
        assert after['checkpoints'][k]['units'] == cp['units'], k


# ---------------------------------------------------------------- isolation of evaluation-only code
def _imports(path):
    tree = ast.parse(Path(path).read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            out.add(n.module or '')
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
    return out


def test_production_modules_never_import_controls_or_hidden_labels():
    for name in ('fin', 'code', 'research', 'actions', 'units', 'evidence', 'grounding', 'relations', 'bank',
                 'calib', 'design'):
        src = (PKG / 'm2d' / f'{name}.py').read_text()
        assert 'controls' not in _imports(PKG / 'm2d' / f'{name}.py'), name
        assert "'hidden'" not in src and '"hidden"' not in src, name
        assert 'mutation_evidence' not in src, name
        assert 'lep_code' not in src, name


def test_gate_zeroes_dimensions_without_joint_witness():
    from m2d import design as DS
    cfg = dict(DS.BASE, gate='joint')
    gs = DS.gate_specs(cfg)
    assert set(gs) == set(BK.DIMS) and all(s.cp_agg == 'joint' for s in gs.values())


def test_stage2_pooled_fallback_contains_both_strata():
    rows, st = _synthetic(n_clusters=300, seed=7)
    for i, r in enumerate(rows):
        r['campaign'] = 'mixed_month' if (i // 2) % 10 == 0 else 'same_month'
    cal = CB.Calibrated(rows, st)
    jkey = lambda r: r['template_key'] + '|pooled'
    ukeys = lambda r: [r['template_key'] + '|' + r['campaign'], r['template_key'] + '|pooled']
    dec = CB.decide_joint(cal, 0.10, {d: 1.0 for d in st}, jkey=jkey, unit_keys=ukeys)
    tg = [r['rid'] for r in rows if r['kind'] == 'target']
    assert not np.isnan(dec['threshold'][tg]).any()
