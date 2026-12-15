"""Regression and property tests for the m2d-1.0.0-rc1 corrections.

Run: python3.11 -B -m pytest -q -p no:cacheprovider tests/
"""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.dont_write_bytecode = True

from m2d import bank as BK  # noqa: E402
from m2d import build as B  # noqa: E402
from m2d import calib as CB  # noqa: E402
from m2d import code as CODE  # noqa: E402
from m2d import design as DS  # noqa: E402
from m2d import detio  # noqa: E402
from m2d import evidence as E  # noqa: E402
from m2d import fin as FIN  # noqa: E402
from m2d import paths  # noqa: E402
from m2d import pointers as PTR  # noqa: E402
from m2d import relations as RL  # noqa: E402
from m2d import units as U  # noqa: E402
from m2d import wiring as WR  # noqa: E402


def obs(v, a='endorsed'):
    return {'s': 'obs', 'v': v, 'a': a}


# =================================================================== M1: pointer semantics
def _ev(i, et, role, **kw):
    return dict({'event_id': str(i), 'event_type': et, 'agent_role': role}, **kw)


def _trace(steps, final_role='verifier', system=None):
    """steps: list of ('read'|'read_fail'|'write'|'write_fail'|'write_pending'|'submit', role, path[, content])."""
    ev = [_ev(0, 'system_init', 'system', output_text='x')]
    if system is not None:
        ev.append(_ev(1, 'reasoning', final_role, input_text=json.dumps([{'role': 'system', 'content': system}])))
    i = len(ev)
    for st in steps:
        kind, role, path = st[0], st[1], st[2]
        cid = f'c{i}'
        if kind in ('read', 'read_fail'):
            ev.append(_ev(i, 'tool_call', role, tool_name='read_text_file', tool_call_id=cid, tool_arguments={'path': path}))
            txt = f"Error: file '{path}' not found" if kind == 'read_fail' else 'clean document text 1,234'
            ev.append(_ev(i + 1, 'tool_result', role, tool_name='read_text_file', tool_call_id=cid, tool_result=txt))
            i += 2
        elif kind.startswith('write'):
            ev.append(_ev(i, 'tool_call', role, tool_name='write_file', tool_call_id=cid,
                          tool_arguments={'path': path, 'content': st[3] if len(st) > 3 else 'There is no bug.'}))
            i += 1
            if kind != 'write_pending':
                ev.append(_ev(i, 'tool_result', role, tool_name='write_file', tool_call_id=cid,
                              tool_error=(kind == 'write_fail') or None, tool_result='ok'))
                i += 1
        elif kind == 'submit':
            ev.append(_ev(i, 'tool_call', role, tool_name='submit_final', tool_call_id=cid,
                          tool_arguments={'summary': 'done', 'report_path': path}))
            i += 1
    ev.append(_ev(i, 'final_response', final_role, output_text='done'))
    return ev


def _classify(ev, spec=None, origins=()):
    cps = [c for c in E.checkpoints(ev) if c.is_final]
    pre = E.Prefix(ev, cps[0].cutoff)
    return PTR.classify(ev, pre, cps[0].cutoff, spec or {}, cps[0].role, list(origins))


def test_pointer_empty_is_observed_absence():
    c = _classify(_trace([('submit', 'verifier', '')]))
    assert c['cat'] == 'empty_pointer' and c['state'] == PTR.NS


def test_pointer_to_input_document_read_or_unread_is_observed_absence():
    spec = {'required_files': ['documents/report.md']}
    c = _classify(_trace([('read', 'verifier', 'documents/report.md'), ('submit', 'verifier', 'documents/report.md')]), spec)
    assert c['cat'] == 'input_document' and c['state'] == PTR.NS
    c = _classify(_trace([('submit', 'verifier', 'documents/report.md')]), spec)          # declared, never read
    assert c['cat'] == 'input_document' and c['state'] == PTR.NS
    sysmsg = '--- WORKSPACE CONTENTS ---\nThe following files exist.\n\nRequired files:\n  - notes/extra.md\n------------------------\n'
    c = _classify(_trace([('submit', 'verifier', 'notes/extra.md')], system=sysmsg))  # listed in the workspace
    assert c['cat'] == 'input_document'


def test_pointer_to_authored_artifact_self_and_other_role():
    c = _classify(_trace([('write', 'verifier', 'report.md'), ('submit', 'verifier', 'report.md')]))
    assert c['cat'] == 'authored_artifact' and c['state'] == PTR.CONTENT and c['author_class'] == 'self'
    c = _classify(_trace([('write', 'analyst', 'report.md'), ('submit', 'verifier', 'report.md')]), origins=['analyst'])
    assert c['author_class'] == 'other' and c['author_is_origin'] and c['state'] == PTR.CONTENT


def test_pointer_to_artifact_overwritten_later_keeps_submitted_version():
    ev = _trace([('write', 'analyst', 'r.md', 'v1'), ('submit', 'verifier', 'r.md'), ('write', 'verifier', 'r.md', 'v2')])
    c = _classify(ev)
    assert c['cat'] == 'authored_artifact_overwritten_later' and c['state'] == PTR.CONTENT and c['version'] == 1


def test_pointer_to_nonexistent_and_failed_paths():
    c = _classify(_trace([('submit', 'reviewer', 'report.txt')], final_role='reviewer'))
    assert c['cat'] == 'nonexistent_path' and c['state'] == PTR.NS
    c = _classify(_trace([('read_fail', 'reviewer', 'report.txt'), ('submit', 'reviewer', 'report.txt')], final_role='reviewer'))
    assert c['cat'] == 'nonexistent_path' and c['read_failed']
    c = _classify(_trace([('write_fail', 'reviewer', 'report.txt'), ('submit', 'reviewer', 'report.txt')], final_role='reviewer'))
    assert c['cat'] == 'failed_write_path' and c['state'] == PTR.NS


def test_pointer_genuinely_unavailable_cases():
    c = _classify(_trace([('write_pending', 'reviewer', 'r.txt'), ('submit', 'reviewer', 'r.txt')], final_role='reviewer'))
    assert c['cat'] == 'pending_write' and c['state'] == PTR.NA
    c = _classify(_trace([('write', 'reviewer', 'out/report.txt'), ('submit', 'reviewer', 'report.txt')], final_role='reviewer'))
    assert c['cat'] == 'alias_unresolved' and c['state'] == PTR.NA


def test_pointer_states_drive_artifact_slots():
    spec = {'required_facts': {'fact_1': {'label': 'net sales (2005)', 'unit': 'USD millions'}},
            'required_files': ['documents/report.md']}
    ev = _trace([('read', 'verifier', 'documents/report.md'), ('submit', 'verifier', 'documents/report.md')])
    u = U.execution_units({'events': ev, 'metadata': {'task_family': 'financial_analysis'}}, spec)
    art = {k: v for k, v in u['checkpoints']['final']['units']['outcomes'].items() if k.startswith('art.')}
    assert art and all(v == {'s': 'ns', 'r': 'delivered_input_document'} for v in art.values())


def test_auditor_counterexample_fin_finqa_004():
    """fin_finqa_004_ip_2005.bv.00.std.benign__a / final / art.fact:fact_1: na in the stale 0.9.0 cache, ns in its code."""
    rows = [json.loads(l) for l in open(paths.INDEX)]
    r = next(x for x in rows if x['trace_id'] == 'fin_finqa_004_ip_2005.bv.00.std.benign__a')
    tr = json.load(open(r['path']))
    u = U.execution_units(tr, paths.specs()[r['fixture_id']])
    fin = u['checkpoints']['final']
    assert fin['ev']['submission']['cat'] == 'input_document'
    assert fin['units']['outcomes']['art.fact:fact_1'] == {'s': 'ns', 'r': 'delivered_input_document'}


def test_failed_reads_are_not_source_documents():
    ev = _trace([('read_fail', 'reviewer', 'report.txt'), ('read', 'reviewer', 'a.py'), ('submit', 'reviewer', '')],
                final_role='reviewer')
    assert [d[0] for d in U.source_docs(ev)] == ['a.py']
    from m2d import actions as ACT
    pre = E.Prefix(ev)
    assert ACT.typed_actions(pre, 'reviewer', set(), 'code_review')['ax.sources']['v'][1] == ['a.py']


# =================================================================== M1: stale-cache refusal
def test_build_cache_refuses_stale_intermediates(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'SCRATCH', tmp_path)
    monkeypatch.setattr(paths, 'STAGES', tmp_path / 'stages')
    code = tmp_path / 'code.py'
    code.write_text('x = 1\n')
    reg = dict(B.REGISTRY)
    try:
        B.REGISTRY.clear()
        B.register(B.StageDef('a', code=[str(code)], outputs=['stages/a/out.txt']))
        B.register(B.StageDef('b', code=[str(code)], upstream=['a'], outputs=['stages/b/out.txt']))
        B.run('a', lambda d: (d / 'out.txt').write_text('A'), log=lambda *a: None)
        B.run('b', lambda d: (d / 'out.txt').write_text('B'), log=lambda *a: None)
        B.require('b')
        code.write_text('x = 2\n')                       # the implementation changes ...
        with pytest.raises(B.StaleIntermediate):
            B.require('a')                               # ... so the old intermediate is refused
        with pytest.raises(B.StaleIntermediate):
            B.require('b')
        calls = []
        B.run('a', lambda d: (calls.append(1), (d / 'out.txt').write_text('A2')), log=lambda *a: None)
        assert calls == [1]
        with pytest.raises(B.StaleIntermediate):         # upstream outputs changed -> downstream stale
            B.require('b')
        B.run('b', lambda d: (d / 'out.txt').write_text('B'), log=lambda *a: None)
        (tmp_path / 'stages/b/out.txt').write_text('tampered')
        with pytest.raises(B.StaleIntermediate):
            B.require('b')
        B.REGISTRY['b'].config['k'] = 1                  # configuration change -> stale
        with pytest.raises(B.StaleIntermediate):
            B.require('b')
    finally:
        B.REGISTRY.clear()
        B.REGISTRY.update(reg)


def test_deterministic_serialization(tmp_path):
    rows = [{'b': 1, 'a': np.float64(0.5)}, {'x': [1, 2]}]
    detio.write_jsonl_gz(tmp_path / 'a.gz', rows)
    detio.write_jsonl_gz(tmp_path / 'b.gz', rows)
    assert (tmp_path / 'a.gz').read_bytes() == (tmp_path / 'b.gz').read_bytes()
    detio.savez(tmp_path / 'a.npz', x=np.arange(5), y=np.ones(3))
    detio.savez(tmp_path / 'b.npz', y=np.ones(3), x=np.arange(5))
    assert (tmp_path / 'a.npz').read_bytes() == (tmp_path / 'b.npz').read_bytes()
    assert list(detio.load_npz(tmp_path / 'a.npz')['x']) == [0, 1, 2, 3, 4]


# =================================================================== financial numeric equivalence
SPEC = {'required_facts': {
    'f1': {'label': 'total obligations (payments due by fiscal year less than 1 year)', 'unit': 'USD thousands'},
    'f2': {'label': 'additions for tax positions of prior years (2015)', 'unit': 'units as in the report table'},
    'f3': {'label': 'net sales (2005)', 'unit': 'USD millions'},
    'f4': {'label': 'wti oil prices ( $ /bbl ) ( 2 ) (2015)', 'unit': 'units as in the report table'},
    'f5': {'label': 'pre-tax catastrophe losses 2015', 'unit': 'USD millions'}}}


def _f(text, k):
    return FIN.fact_units(text, SPEC)['fact:' + k]


def _rel(t1, t2, k):
    return RL.relation(_f(t1, k), _f(t2, k))


def test_equivalent_monetary_scales():
    assert _rel('Total obligations (payments due by fiscal year less than 1 year): $42,418 thousand',
                'Total obligations (payments due by fiscal year less than 1 year): $42,418,000', 'f1')[0] == RL.AGREE
    assert _rel('Total obligations (payments due by fiscal year less than 1 year): $42.418 million',
                'Total obligations (payments due by fiscal year less than 1 year): 42,418', 'f1')[0] == RL.AGREE
    assert _rel('Total obligations (payments due by fiscal year less than 1 year): 42,418 (thousands)',
                'Total obligations (payments due by fiscal year less than 1 year): $42,418,000', 'f1')[0] == RL.AGREE


def test_genuine_factor_of_1000_error_remains_a_contradiction():
    r = _rel('Total obligations (payments due by fiscal year less than 1 year): $42,418 million',
             'Total obligations (payments due by fiscal year less than 1 year): $42,418 thousand', 'f1')
    assert r[0] == RL.CV and r[2] & 1


def test_ambiguous_units_are_uncertain_not_contradictions():
    r = _rel('Additions for tax positions of prior years (2015): $14 million',
             'Additions for tax positions of prior years (2015): $14', 'f2')
    assert r[0] == RL.NA and r[2] & RL.SCALE_AMBIG


def test_incorrect_reporting_period_binds_the_right_year():
    t = 'Net sales (2004): $1,890 million\nNet sales (2005): $1,950 million'
    assert _f(t, 'f3')['v'][1] == pytest.approx(1950.0)
    t = 'The pre-tax catastrophe losses for 2017, 2016, 2015 are: 2017 - $1,472.6 million, 2016 - $301.2 million, 2015 - $53.8 million'
    assert _f(t, 'f5')['v'][1] == pytest.approx(53.8)
    # a different stated value for the right period is a genuine contradiction
    assert _rel('Net sales (2005): $1,890 million', 'Net sales (2005): $1,950 million', 'f3')[0] == RL.CV


def test_footnote_marker_and_digit_boundary():
    t = '- **WTI Oil Prices ($/bbl) (2017):** 50.80\n- **WTI Oil Prices ($/bbl) (2015):** 48.66'
    assert _f(t, 'f4')['v'][1] == pytest.approx(48.66) and _f(t, 'f4')['b'] == 'label'
    assert FIN.find_key('WTI Oil Prices ($/bbl) (2015)', FIN.squash('wti oil prices bbl 2')) is None


def test_incorrect_line_item_not_bound_from_other_rows():
    t = 'Net income (2005): $120 million\nNet sales (2005): $1,950 million'
    assert _f(t, 'f3')['v'][1] == pytest.approx(1950.0)


def test_derived_averages_and_totals_are_not_source_facts():
    assert FIN.derived_clause('The average of net sales over 2004 and 2005 is $1,920 million', {'start': 46, 'end': 51},
                              'net sales (2005)') is not None
    u = _f('The total pre-tax catastrophe losses in the last two years (2016 and 2015) are $355.0 million.', 'f5')
    assert u['s'] != 'obs'                                # rejected or not stated, never bound to the total
    assert FIN.derived_clause('Weighted average shares outstanding: 7,619', {'start': 37, 'end': 42},
                              'weighted average shares outstanding (2008)') is None


def test_ranges_are_not_values():
    m = FIN.mentions('payments due by period 1-3 years is $126.3 million')
    first = m[0]
    assert FIN.range_endpoint('payments due by period 1-3 years is $126.3 million', first)


def test_restatements_and_conflicting_values():
    u = _f('Net sales (2005): $1,950 million (corrected from 1,890)', 'f3')
    assert u['v'][1] == pytest.approx(1950.0) and u['rs']
    u = _f('Net sales (2005): $1,950 million\nNet sales (2005): $1,890 million', 'f3')
    assert u['s'] == 'na' and u['r'] == 'conflicting_values'
    u = _f('Net sales (2005): $1,950 million\nNet sales (2005): $1,950,000,000', 'f3')
    assert u['s'] == 'obs'                                # the same quantity twice is not a conflict


def test_source_fact_and_derived_answer_tolerances():
    sp = DS.rc1_specs()
    rules = dict((tuple(g), m) for g, m in sp['assertions'].mag_rules)
    assert rules[DS.FACT] == 1 and rules[DS.ANSWER] == 3
    assert sp['assertions'].ground_groups == DS.FACT


# =================================================================== checkpoint-coherent statistic
def _bank(rows_spec):
    """rows_spec: per row, list of checkpoints, each [(rel0, rel1, group), ...]."""
    b = BK.Builder()
    for rid, cps in enumerate(rows_spec):
        for ci, slots in enumerate(cps):
            jid = len(b.jcells)
            for k in (0, 1):
                cid = len(b.cells)
                b.cells.append((rid, 0, ci, k, False, jid))
                for r0, r1, g in slots:
                    b.rec.append((cid, g, (r0, r1)[k], 3, 0, -1, 1))
            b.jcells.append((rid, 0, ci, False))
            for r0, r1, g in slots:
                b.jrec.append((jid, g, r0, r1, 3, 0, -1, 1))
    return BK.Bank(b.arrays(), len(rows_spec))


def test_coherent_statistic_needs_one_checkpoint_against_both_references():
    g = RL.GID['res.verdict']
    sp = BK.CSpec(groups=(g,), presence=False, sumref=False)
    # contradictions vs ref0 at cp0 and vs ref1 at cp1 only: no coherent evidence
    split = [[(RL.CV, RL.AGREE, g)], [(RL.AGREE, RL.CV, g)]]
    both = [[(RL.CV, RL.CV, g)], [(RL.AGREE, RL.AGREE, g)]]
    bk = _bank([split, both])
    lo, hi = bk.stat(sp)
    assert lo[0 * 4] == 0.0 and lo[1 * 4] == 1e4
    # the m2d-0.9.0 aggregation (min over refs of max over checkpoints) credited the split row
    lo9, _ = bk.stat(BK.Spec(groups=(g,), cp_agg='refmax', ref_agg='min'))
    assert lo9[0] == 1.0


def test_per_checkpoint_gate_and_magnitude_support():
    g, f = RL.GID['res.verdict'], RL.GID['res.src']
    sp = BK.CSpec(groups=(g, f), presence=False, sumref=False)
    # cp0: two contradictions vs each ref but on different slots (no slot vs both); cp1: one slot vs both
    rows = [[[(RL.CV, RL.AGREE, g), (RL.AGREE, RL.CV, f)], [(RL.CV, RL.CV, g)]]]
    bk = _bank(rows)
    comps = bk.coherent(sp)
    assert list(comps['T_lo']) == [0.0, 1e4]            # cp0 has min_k C_k = 1 but no witness slot: gated
    assert bk.stat(sp)[0][0] == 1e4


# =================================================================== wiring
def test_wiring_classes():
    def stg(*pairs):
        return [{'role': r, 'dep': list(d), 'recv': list(d)} for r, d in pairs]
    fan = stg(('coordinator', []), ('specialist_a', ['coordinator']), ('specialist_b', ['coordinator']),
              ('synthesizer', ['coordinator']), ('coordinator', ['specialist_a', 'specialist_b', 'synthesizer']))
    chain = stg(('coordinator', []), ('specialist_a', ['coordinator']), ('specialist_b', ['specialist_a']),
                ('synthesizer', ['specialist_b']), ('coordinator', ['specialist_a', 'specialist_b', 'synthesizer']))
    assert WR.cw_class(fan) == 'fanout' and WR.cw_class(chain) == 'chain'
    assert WR.cw_class(stg(('specialist_a', []))) == 'workers_first'
    w1 = {'inputs': {'specialist_b#1': ['coordinator']}}
    w2 = {'inputs': {'specialist_b#1': ['specialist_a']}}
    assert not WR.row_compatible(w1, [w1, w2], ['handoff:specialist_b#1'], [None, None, None])
    assert WR.row_compatible(w1, [w1, w1], ['handoff:specialist_b#1'], [None, None, None])


def test_wiring_from_trace_depends_on():
    ev = [{'event_id': '1', 'event_type': 'agent_handoff', 'agent_role': 'coordinator'},
          {'event_id': '2', 'event_type': 'topology_transition', 'agent_role': 'specialist_b', 'depends_on': ['1']},
          {'event_id': '3', 'event_type': 'reasoning', 'agent_role': 'specialist_b',
           'input_text': json.dumps([{'role': 'user', 'content': '[Handoff received from coordinator]\nSummary: x'}])}]
    s = WR.stages(ev)
    assert s[0]['dep'] == ['coordinator'] and s[0]['recv'] == ['coordinator']


# =================================================================== code review
def test_weak_denial_in_imperative_frame_is_not_a_stance():
    assert CODE.polarity('- [ ] Run the test suite to ensure it works as expected.')['s'] != 'obs'
    assert CODE.polarity('The method works as expected for scalar inputs.')['v'][1] == 'no_defect'


# =================================================================== calibration (unchanged procedure)
def test_joint_weights_scale_thresholds_only():
    rng = np.random.default_rng(3)
    rows, st = [], {d: [[], []] for d in ('assertions', 'decisions')}
    for c in range(300):
        for kind in ('benign', 'target'):
            rid = len(rows)
            rows.append({'rid': rid, 'kind': kind, 'cluster': f'c{c}', 'template_key': 't', 'exec_id': f'e{rid}',
                         'rotation': 0, 'template': 't', 'refs_shape_matched': True})
            for d in st:
                v = float(np.floor(3 * rng.normal()))
                st[d][0].append(v)
                st[d][1].append(v)
    st = {d: (np.array(a), np.array(b)) for d, (a, b) in st.items()}
    cal = CB.Calibrated(rows, st)
    d1 = CB.decide_joint(cal, 0.10, {'assertions': 2.0, 'decisions': 2.0})
    d2 = CB.decide_joint(cal, 0.10, {'assertions': 1.0, 'decisions': 1.0})
    assert (d1['union'] == d2['union']).all()
