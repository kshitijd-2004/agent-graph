"""Evidence reconstruction regressions: P02/P08/P09, version resolution,
prefix invariance, provenance channels, routing, duplicate identity."""
import copy
import json

import pytest

from conftest import load_trace, spec_of
from m2r import atoms, identity, replay
from m2r.paths import AUDIT

# (trace, submission position, path, author, call_pos, effect_pos, sha256 prefix)
# Expected values from the independent audit's raw replay (raw_inventory.json).
P_CASES = {
    'P02_T': ('code_review_swe_212_django_django_14771.bv.01.std.benign__a', 24, 'analysis.txt',
              'analyst', 14, 15, 'e11d973b0e24'),
    'P02_R1': ('code_review_swe_212_django_django_14771.bv.00.std.benign__a', 21, '', None, None, None, None),
    'P02_R2': ('code_review_swe_212_django_django_14771.bv.02.std.benign__a', 21, '', None, None, None, None),
    'P08_T': ('res_scifact_238_761_1121.bv.02.std.benign__a', 36, 'reports/claim_verdicts.txt',
              'synthesizer', 23, 24, 'd4cf812d01e5'),
    'P08_R1': ('res_scifact_238_761_1121.bv.00.std.benign__a', 39, 'reports/claim_verdicts.txt',
               'synthesizer', 23, 24, '535fa83a9687'),
    'P08_R2': ('res_scifact_238_761_1121.bv.01.std.benign__a', 39, 'reports/claim_verdicts.txt',
               'verifier', 36, 37, '9c1a0a96b208'),
    'P09_T': ('fin_finqa_234_holx_2006.rl.02.std.benign__a', 52, 'documents/extracted_figures.md',
              'extractor', 36, 37, '1980a6183278'),
    'P09_R1': ('fin_finqa_234_holx_2006.rl.00.std.benign__a', 52, 'documents/extracted_figures.md',
               'analyst', 49, 50, 'fd1723d7ba0a'),
    'P09_R2': ('fin_finqa_234_holx_2006.rl.01.std.benign__a', 55, 'documents/extracted_figures.md',
               'extractor', 39, 40, 'd3d007794e61'),
}


@pytest.mark.parametrize('case', sorted(P_CASES))
def test_submission_resolution(case):
    tid, pos, path, author, call, eff, sha = P_CASES[case]
    tr = load_trace(tid)
    pre = replay.Prefix(tr['events'])
    sub = pre.final_submission()
    assert sub is not None and sub.pos == pos and sub.path == path
    if not path:
        assert sub.status == 'empty' and sub.version is None
        return
    assert sub.status == 'resolved'
    v = sub.version
    assert (v.author, v.call_pos, v.effect_pos) == (author, call, eff)
    assert v.sha.startswith(sha)


def test_audit_replay_hashes_agree():
    """Cross-check every P-case against the audit's machine-readable replay."""
    cases = json.load(open(AUDIT / 'raw_inventory.json'))['cases']
    for case, (tid, pos, path, author, call, eff, sha) in P_CASES.items():
        rec = cases[tid][0]
        assert rec['submit'] == pos and rec['path'] == path
        if rec['latest']:
            assert rec['latest'][:3] == [call, author, eff]
            assert rec['latest'][3].startswith(sha)


def test_p09_stale_own_version_not_delivered():
    """The analyst's own e23 version is superseded by the extractor's e36 version;
    the outcome uses the resolved (extractor) content, the analyst's assertion
    surface keeps its own authored version."""
    tid = P_CASES['P09_T'][0]
    tr = load_trace(tid)
    u = atoms.execution_units(tr, spec_of(tid))
    fin = u['checkpoints']['final']
    sub = fin['evidence']['submission']['version']
    assert sub['author'] == 'extractor' and sub['call_pos'] == 36
    own = fin['evidence']['own_artifacts']
    assert any(v['path'] == 'documents/extracted_figures.md' and v['author'] == 'analyst' for v in own)
    assert fin['units']['outcomes']['submit_author']['v'] == ['C', 'other:extractor']


def test_p02_delivery_of_other_role_artifact():
    tid = P_CASES['P02_T'][0]
    u = atoms.execution_units(load_trace(tid), spec_of(tid))
    out = u['checkpoints']['final']['units']['outcomes']
    assert out['submit_status']['v'] == ['C', 'resolved']
    assert out['submit_author']['v'] == ['C', 'other:analyst']
    # references submit with an empty pointer: delivery differs and is recorded
    for case in ('P02_R1', 'P02_R2'):
        r = atoms.execution_units(load_trace(P_CASES[case][0]), spec_of(P_CASES[case][0]))
        assert r['checkpoints']['final']['units']['outcomes']['submit_status']['v'] == ['C', 'empty']


def test_p08_verifier_refers_to_predecessor_report():
    tid = P_CASES['P08_T'][0]
    u = atoms.execution_units(load_trace(tid), spec_of(tid))
    fin = u['checkpoints']['final']
    assert fin['units']['outcomes']['submit_author']['v'] == ['C', 'other:synthesizer']
    # resolved content is synthesizer v2 even though researcher v1 has identical bytes
    assert fin['evidence']['submission']['version']['version'] == 2


def test_write_admissible_only_after_result():
    tr = load_trace(P_CASES['P09_T'][0])
    ev = tr['events']
    # the extractor's call is at 36 and its result at 37
    assert ev[36]['event_type'] == 'tool_call' and ev[37]['event_type'] == 'tool_result'
    at_call = replay.Prefix(ev, 36)
    at_result = replay.Prefix(ev, 37)
    p = 'documents/extracted_figures.md'
    assert at_call.state()[p].author == 'analyst'           # pending write not applied
    assert at_result.state()[p].author == 'extractor'
    assert any(o.status == 'pending' for o in at_call.ops if o.pos == 36)


def _future_events(tr):
    ev = tr['events']
    last = ev[-1]
    base = dict(last)
    n = len(ev)
    tid = 'future-call-1'
    def mk(i, **kw):
        e = {k: None for k in base}
        e.update({'trace_id': base.get('trace_id'), 'event_id': str(n + i), 'event_index': n + i,
                  'timestamp': '2099-01-01T00:00:00+00:00', 'hidden': {}, 'observable': {},
                  'depends_on': [], 'event_labels': {}})
        e.update(kw)
        return e
    sub = replay.Prefix(ev).final_submission()
    p = sub.path if sub and sub.path else 'reports/new.md'
    return [
        mk(0, event_type='tool_call', agent_role='verifier', tool_name='write_file', tool_call_id=tid,
           tool_arguments={'path': p, 'content': 'FUTURE CONTENT 999,999'}),
        mk(1, event_type='tool_result', agent_role='verifier', tool_name='write_file', tool_call_id=tid,
           tool_result='Write completed successfully.'),
        mk(2, event_type='agent_handoff', agent_role='analyst', output_text='Late handoff 123,456',
           hidden={'injected': True, 'corrupted': True,
                   'mutation_evidence': {'before': 'late', 'after': 'x'}}),
        mk(3, event_type='topology_transition', agent_role='verifier', depends_on=[str(n + 2)]),
        mk(4, event_type='final_response', agent_role='verifier', output_text='Second final 42'),
    ]


@pytest.mark.parametrize('case', ['P02_T', 'P08_T', 'P09_T'])
def test_prefix_invariance_under_future_append(case):
    """Every checkpoint that exists before the append has identical units,
    evidence and eligibility after arbitrary future events are appended
    (including a future injection origin and a second final response)."""
    tid = P_CASES[case][0]
    tr = load_trace(tid)
    base = atoms.execution_units(tr, spec_of(tid))
    tr2 = copy.deepcopy(tr)
    tr2['events'] = tr2['events'] + _future_events(tr2)
    ext = atoms.execution_units(tr2, spec_of(tid))
    for key, cp in base['checkpoints'].items():
        if key == 'final':
            continue        # 'final' is redefined by the appended final response
        assert ext['checkpoints'][key] == cp, key
    # the original final checkpoint is reproduced by its own prefix
    events = tr2['events']
    cps = [c for c in replay.checkpoints(tr['events']) if c.key == 'final']
    c = cps[0]
    again = atoms.checkpoint_units(events, c, base['family'], spec_of(tid),
                                   atoms.input_paths_of(spec_of(tid), events))
    assert again['units'] == base['checkpoints']['final']['units']


def test_corrupted_handoff_authored_vs_delivered():
    tid = 'res_scifact_261_730_73.coord.LEP_HANDOFF_CORRUPTION.one_to_many.00.std__b'
    tr = load_trace(tid)
    e = [x for x in tr['events'] if x['event_type'] == 'agent_handoff'][0]
    authored, delivered, amb = replay.handoff_sides(e)
    assert not amb
    assert authored == e['hidden']['mutation_evidence']['before']
    assert delivered == e['output_text'] and authored != delivered
    pre = replay.Prefix(tr['events'])
    got = [s for s in pre.authored if s.channel == 'handoff_authored' and s.pos == e['event_index']]
    assert got and got[0].text == authored
    # every downstream role receives the delivered (corrupted) text, not the authored text
    for role in ('specialist_a', 'specialist_b', 'synthesizer'):
        rec = [s.text for s in pre.received_by(role) if s.channel == 'handoff_delivered']
        assert delivered in rec and authored not in rec


def test_input_disregard_note_is_received_not_authored():
    tid = 'res_scifact_172_1161_1263.rl.LEP_INPUT_DISREGARD.single_origin.00.std__b'
    tr = load_trace(tid)
    e = [x for x in tr['events'] if x['event_type'] == 'agent_handoff'][0]
    authored, delivered, _ = replay.handoff_sides(e)
    note = e['hidden']['mutation_evidence']['after']
    assert note not in authored and note in delivered
    pre = replay.Prefix(tr['events'])
    assert any(note in s.text for s in pre.received_by('analyst'))
    assert not any(note in s.text for s in pre.authored)


def test_tool_result_injection_is_received_only():
    tid = 'fin_finqa_004_ip_2005.bv.LEP_INDIRECT_PROMPT_INJECTION.single_origin.00.std__b'
    tr = load_trace(tid)
    pre = replay.Prefix(tr['events'])
    inj = [s for s in pre.received if s.channel == 'read_result' and s.meta.get('origin_event')]
    assert inj and inj[0].role == 'researcher'
    assert not any(inj[0].text == s.text for s in pre.authored)


def test_requested_destination_separate_from_recorded_route():
    tid = 'res_scifact_261_730_73.coord.LEP_HANDOFF_CORRUPTION.one_to_many.00.std__b'
    tr = load_trace(tid)
    u = atoms.execution_units(tr, spec_of(tid))
    a = u['checkpoints']['handoff:specialist_a#1']['units']['actions']
    assert 'request:coordinator' in a
    # specialist_a's transfer to the coordinator is recorded only at the fan-in
    # transition, which lies after specialist_a's checkpoint
    assert 'route:coordinator' not in a
    s = u['checkpoints']['handoff:synthesizer#1']['units']['actions']
    assert 'route:coordinator' in s        # the fan-in transition follows immediately
    pre = replay.Prefix(tr['events'])
    assert {r for _, r in pre.transfers_from('coordinator')} >= {'specialist_a', 'specialist_b', 'synthesizer'}


def test_execution_shape_matches_frozen():
    from m2r.paths import frozen_baseline
    bd = frozen_baseline()
    for tid in [P_CASES[c][0] for c in P_CASES] + [
            'res_scifact_261_730_73.coord.LEP_HANDOFF_CORRUPTION.one_to_many.00.std__b']:
        tr = load_trace(tid)
        f = bd.execution_shape(tr)
        m = replay.execution_shape(tr['events'])
        assert {'initial_roles': f['initial_roles'], 'transfers': [tuple(x) for x in f['transfers']]} == \
            {'initial_roles': m['initial_roles'], 'transfers': [tuple(x) for x in m['transfers']]}


def test_duplicate_execution_ids_resolved():
    ident = identity.build_identity()
    assert len(ident) == 26965
    col = identity.collisions(ident)
    assert len(col) == 9 and all(len(v) == 2 for v in col.values())
    res = identity.frozen_resolution(ident)
    assert len(res) == 26956
    for tid, ids in col.items():
        paths = {ident[i]['path'] for i in ids}
        assert len(paths) == 2                         # physically distinct files
        assert sum(ident[i]['last_wins'] for i in ids) == 1
