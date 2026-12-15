"""Label construction: onset boundaries, exclusions, populations, benign policies, M3, exporter rows."""
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from forecasting.core.checkpoints import checkpoints, first_final_pos, handoff_cutoffs, instance_end
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.labels import ledgers as L
from forecasting.labels import m2d_bridge as MB
from forecasting.labels.instances import m2_instances, m3_instances, rebalance, select
from forecasting.labels.ledgers import Localization, M2Row
from forecasting.labels.m2 import (POPULATION_SETS, benign_label, resolve_onset, single_template_row, target_label,
                                   template_matched_row)
from forecasting.labels.m3 import m3_label
from forecasting.labels.split_local_calibration import make_unit_filter, unit_split_of
from forecasting.labels.synthetic_ledgers import synthetic_ledgers, write_ledgers
from forecasting.synthetic import make_trace, synthetic_corpus


@pytest.fixture(scope='module')
def corpus():
    return synthetic_corpus(n_fixtures_per_family=2, seed=5, n_benign=4)


@pytest.fixture(scope='module')
def led(corpus):
    return synthetic_ledgers(corpus, seed=1)


@pytest.fixture(scope='module')
def loaded(led, tmp_path_factory):
    paths = write_ledgers(led, tmp_path_factory.mktemp('ledgers'))
    calls = L.load_calls(paths['calls_ledger'])
    wit = L.load_witness(paths['witness_ledger'])
    return {'targets': L.target_rows(calls, wit), 'benign': L.load_benign_export(paths['benign_export']),
            'm3': L.load_m3(paths['m3_per_execution']), 'paths': paths}


@pytest.fixture(scope='module')
def obs(corpus):
    return {tr['trace_id']: observe_trace(tr, 'u' + str(i)) for i, tr in enumerate(corpus)}


def _row(call='positive', cat='calibrated_alarm', locs=(), inc=False, rel=False, kind='target', designated=False,
         tpl=None, reason=None):
    return M2Row('t', kind, call, cat, inc, rel, tuple(locs), template=tpl, designated=designated,
                 unknown_reason=reason)


def _ex(seed=0, topology='review_loop', lep='LEP_TOOL_RESULT_CORRUPTION'):
    tr = make_trace('financial_analysis', topology, 'fin_finqa_001_co0_2005', 0, lep, random.Random(seed))
    return tr, observe_trace(tr, 'u')


# ------------------------------------------------------------------------- onset boundaries
@pytest.mark.parametrize('boundary', ['checkpoint_issue', 'checkpoint_event', 'checkpoint_cutoff', 'stage_start'])
def test_alarm_onset_exclusion(corpus, loaded, obs, boundary):
    n_alarm = 0
    for tid, row in loaded['targets'].items():
        ex = obs[tid]
        lab = target_label(row, ex.events)
        if lab.status != 'alarm':
            continue
        n_alarm += 1
        b = lab.onset.boundary(boundary)
        ii = m2_instances(ex, lab, boundary)
        ffp = instance_end(ex.events)
        assert [i.cutoff for i in ii] == list(range(min(b, ffp)))
        assert all(i.y == 1 and i.population == 'alarm' for i in ii)
        assert all(i.cutoff < b and i.cutoff < ffp for i in ii)
        assert lab.onset.stage_start <= lab.onset.pos <= lab.onset.cutoff
    assert n_alarm > 5


def test_cutoff_boundary_admits_prefixes_containing_the_alarming_handoff():
    tr, ex = _ex(3)
    cps = [c for c in checkpoints(ex.events) if not c.is_final]
    c = cps[0]
    assert c.cutoff > c.pos                     # the routing transition follows the handoff
    lab = target_label(_row(locs=[Localization('assertions', c.key)]), ex.events)
    ev = {i.cutoff for i in m2_instances(ex, lab, 'checkpoint_event')}
    cu = {i.cutoff for i in m2_instances(ex, lab, 'checkpoint_cutoff')}
    assert cu - ev == set(range(c.pos, c.cutoff))
    assert ex.events[c.pos].event_type == 'agent_handoff' and c.pos in cu and c.pos not in ev


def test_onset_is_earliest_localization_over_alarmed_dims():
    tr, ex = _ex(4)
    cps = checkpoints(ex.events)
    late, early = cps[-1].key, cps[0].key
    lab = target_label(_row(locs=[Localization('outcomes', late), Localization('assertions', early),
                                  Localization('decisions', early)]), ex.events)
    assert lab.onset.key == early and lab.onset.dims == ('assertions', 'decisions')


def test_stage_start_is_activation_of_the_alarmed_role():
    tr, ex = _ex(5)
    c = [c for c in checkpoints(ex.events) if not c.is_final][1]
    onset, _ = resolve_onset([Localization('assertions', c.key)], ex.events)
    e = ex.events[onset.stage_start]
    assert e.event_type == 'topology_transition' and e.role == c.role
    assert not any(x.event_type == 'topology_transition' and x.role == c.role
                   for x in ex.events[onset.stage_start + 1:c.pos])


def test_missing_localization_policies():
    tr, ex = _ex(6)
    k = checkpoints(ex.events)[1].key
    locs = [Localization('assertions', k), Localization('outcomes', None)]
    assert target_label(_row(locs=locs), ex.events, 'exclude').reason == 'localization_partially_unresolved'
    lab = target_label(_row(locs=locs), ex.events, 'earliest_available')
    assert lab.status == 'alarm' and lab.onset.key == k
    assert target_label(_row(locs=[Localization('a', None)]), ex.events).reason == 'localization_missing'
    assert target_label(_row(locs=[Localization('a', 'handoff:nobody#9')]), ex.events).reason == \
        'localization_key_not_in_trace'
    assert target_label(_row(locs=[]), ex.events).reason == 'alarm_without_witness'


# ------------------------------------------------------------------------- exclusions, populations
def test_unknown_and_missing_calls_are_excluded(loaded, obs):
    n = 0
    for tid, row in loaded['targets'].items():
        if row.call == 'unknown':
            lab = target_label(row, obs[tid].events)
            assert lab.status == 'unknown' and not lab.determinate
            assert m2_instances(obs[tid], lab) == []
            n += 1
    assert n > 0
    lab = target_label(None, obs[next(iter(obs))].events)
    assert lab.status == 'excluded' and lab.reason == 'no_m2_call'


def test_negative_populations_and_selection(loaded, obs):
    seen = set()
    for tid, row in loaded['targets'].items():
        lab = target_label(row, obs[tid].events)
        if lab.status != 'negative':
            continue
        exp = ('neg_complete' if not row.incomplete else
               'neg_incomplete_decision_relevant' if row.decision_relevant else 'neg_incomplete_robust')
        assert lab.population == exp
        seen.add(exp)
        ii = m2_instances(obs[tid], lab)
        assert ii and all(i.y == 0 for i in ii)
        assert [i.cutoff for i in ii] == list(range(instance_end(obs[tid].events)))
        prim = select(ii, 'primary')
        rob = select(ii, 'robust_incomplete')
        rel = select(ii, 'decision_relevant')
        assert bool(prim) == (exp == 'neg_complete')
        assert bool(rob) == (exp != 'neg_incomplete_decision_relevant')
        assert bool(rel) == (exp != 'neg_incomplete_robust')
    assert seen == {'neg_complete', 'neg_incomplete_robust', 'neg_incomplete_decision_relevant'}
    assert 'neg_incomplete_decision_relevant' not in POPULATION_SETS['primary'] | POPULATION_SETS['robust_incomplete']


def test_flags_override_category_consistency():
    with pytest.raises(ValueError):
        M2Row('t', 'target', 'negative', 'calibrated_alarm', False, False)
    with pytest.raises(ValueError):
        M2Row('t', 'target', 'positive', 'unknown', False, False)
    r = L.target_row({'trace_id': 'x', 'call': 'negative', 'category': 'no_alarm_complete_evidence',
                      'flags': {'decision_relevant_missing_evidence': True}})
    assert not r.decision_relevant           # decision-relevance only exists for incomplete evidence


# ------------------------------------------------------------------------- benign policies
def test_benign_policies_hand_constructed():
    tr, ex = _ex(7, lep=None)
    cps = checkpoints(ex.events)
    k0, k1 = cps[0].key, cps[1].key
    alarm_late = _row(locs=[Localization('assertions', k1)], kind='benign', tpl='T1', designated=True)
    alarm_early = _row(locs=[Localization('outcomes', k0)], kind='benign', tpl='T2')
    neg = _row('negative', 'no_alarm_complete_evidence', kind='benign', tpl='T3', designated=True)
    neg_inc = _row('negative', 'no_alarm_incomplete_evidence', inc=True, kind='benign', tpl='T4')
    neg_rel = _row('negative', 'no_alarm_incomplete_evidence', inc=True, rel=True, kind='benign', tpl='T5')
    unk = _row('unknown', 'unknown', kind='benign', tpl='T6', reason='undetermined_statistic_missing_evidence')
    U, D = 'union_over_templates', 'designated_units_only'
    lab = benign_label([alarm_late, alarm_early, neg, unk], ex.events, U)
    assert lab.status == 'alarm' and lab.population == 'benign_alarm' and lab.onset.key == k0
    assert lab.n_rows == 4 and lab.n_alarm_rows == 2
    assert benign_label([neg, unk], ex.events, U).status == 'unknown'
    assert benign_label([neg], ex.events, U).population == 'benign_neg_complete'
    assert benign_label([neg, neg_inc], ex.events, U).population == 'benign_neg_incomplete_robust'
    assert benign_label([neg, neg_inc, neg_rel], ex.events, U).population == 'benign_neg_incomplete_decision_relevant'
    # designated units only: the non-designated early alarm is ignored
    lab = benign_label([alarm_late, alarm_early, neg], ex.events, D)
    assert lab.status == 'alarm' and lab.onset.key == k1 and lab.n_rows == 2
    assert benign_label([neg, alarm_early], ex.events, D).status == 'negative'
    assert benign_label([alarm_early, neg_inc], ex.events, D).reason == 'not_a_designated_unit'
    assert benign_label([neg], ex.events, 'exclude').status == 'excluded'
    assert benign_label([], ex.events, U).reason == 'no_benign_pseudotarget_rows'
    with pytest.raises(ValueError):
        benign_label([neg], ex.events, 'majority')
    # single template per execution: deterministic, one row, independent of row order -- the primary
    # template_matched policy (approved D6; w = the execution's cluster-local target-template counts) ...
    status_of = {'positive': 'alarm', 'negative': 'negative', 'unknown': 'unknown'}
    M = 'template_matched'
    rows = [alarm_late, alarm_early, neg, neg_inc, unk]
    for w in ({}, {'T1': 1, 'T3': 2, 'T9': 5}, {'T4': 1}):
        a, b = benign_label(rows, ex.events, M, template_weights=w), benign_label(rows[::-1], ex.events, M, template_weights=w)
        assert a == b and a.n_rows == 1
        picked = template_matched_row(rows, w)
        assert a.status == status_of[picked.call] and a.template == picked.template
    assert benign_label(rows, ex.events, M, template_weights={'T4': 1}).template == 'T4'    # all weight on T4
    with pytest.raises(ValueError):
        benign_label(rows, ex.events, M)                                                     # w_x required
    # ... and the fixed-hash sensitivity (single_template_hash)
    S = 'single_template_hash'
    a, b = benign_label(rows, ex.events, S), benign_label(rows[::-1], ex.events, S)
    assert a == b and a.n_rows == 1
    picked = single_template_row(rows)
    assert a.status == status_of[picked.call] and a.template == picked.template
    assert benign_label(rows, ex.events, U).template is None                                # aggregating policies
    # held-out benign repetitions can be dropped
    ho = _row('negative', 'no_alarm_complete_evidence', kind='heldout', tpl='T7')
    assert benign_label([ho], ex.events, U).status == 'negative'
    assert benign_label([ho], ex.events, U, include_heldout=False).reason == 'heldout_benign_excluded'


def test_benign_policies_on_synthetic_ledgers(loaded, obs, corpus):
    heldout = {tr['trace_id'] for tr in corpus if not tr['metadata']['lep_codes']
               and tr['metadata']['repetition_index'] >= 3}
    assert heldout
    for tid, rows in loaded['benign'].items():
        u = benign_label(rows, obs[tid].events, 'union_over_templates')
        d = benign_label(rows, obs[tid].events, 'designated_units_only')
        if any(r.call == 'positive' for r in rows) and u.status == 'alarm':
            assert u.onset.pos <= min(c.pos for c in checkpoints(obs[tid].events)
                                      for r in rows if r.call == 'positive' for l in r.localizations
                                      if l.reported == c.key)
        if tid in heldout:
            assert all(r.kind == 'heldout' and not r.designated for r in rows)
            assert d.reason == 'not_a_designated_unit'
        if d.determinate:
            assert u.determinate or u.status == 'excluded'
        for lab in (u, d):
            for i in m2_instances(obs[tid], lab):
                assert i.population.startswith('benign_')


# ------------------------------------------------------------------------- handoff level, lead time, weights
def test_handoff_level_is_subset_of_event_level(loaded, obs):
    for tid, row in loaded['targets'].items():
        lab = target_label(row, obs[tid].events)
        ev = m2_instances(obs[tid], lab)
        ho = select(ev, None, 'handoff')
        hc = set(handoff_cutoffs(obs[tid].events))
        assert {(i.cutoff, i.y) for i in ho} <= {(i.cutoff, i.y) for i in ev}
        assert {i.cutoff for i in ho} == {i.cutoff for i in ev if i.cutoff in hc}
        if ho:
            assert math.isclose(sum(i.weight for i in ho), 1.0)


def test_lead_time_fields_hand_computed():
    tr, ex = _ex(8, topology='branch_and_verify')
    cps = checkpoints(ex.events)
    h2 = [c for c in cps if not c.is_final][1]
    lab = target_label(_row(locs=[Localization('assertions', h2.key)]), ex.events)
    for mode in ('checkpoint_event', 'checkpoint_cutoff'):
        ii = m2_instances(ex, lab, mode)
        b = h2.pos if mode == 'checkpoint_event' else h2.cutoff
        for i in ii:
            assert i.events_to_onset == b - i.cutoff >= 1
            assert i.checkpoints_to_onset == sum(1 for c in cps if i.cutoff < c.cutoff <= h2.cutoff) >= 1
            assert math.isclose(i.seconds_to_onset, ex.events[b].t_rel - ex.events[i.cutoff].t_rel)
        assert math.isclose(sum(i.weight for i in ii), 1.0)
    first = m2_instances(ex, lab)[0]
    assert first.cutoff == 0 and first.checkpoints_to_onset == 2      # h1 and h2 still ahead
    at_h1 = [i for i in m2_instances(ex, lab) if i.cutoff == cps[0].cutoff][0]
    assert at_h1.is_handoff_cutoff and at_h1.checkpoints_to_onset == 1


def test_rebalance_and_select_weights(loaded, obs):
    allinst = []
    for tid, row in loaded['targets'].items():
        allinst += m2_instances(obs[tid], target_label(row, obs[tid].events))
    sel = select(allinst, 'robust_incomplete', 'handoff')
    tot = {}
    for i in sel:
        tot[i.uid] = tot.get(i.uid, 0.0) + i.weight
    assert tot and all(math.isclose(v, 1.0) for v in tot.values())
    assert rebalance([]) == []


# ------------------------------------------------------------------------- M3
def test_m3_eligibility(loaded, obs, corpus):
    for tr in corpus:
        tid = tr['trace_id']
        rec = loaded['m3'].get(tid)
        lab = m3_label(rec, 'benign' if not tr['metadata']['lep_codes'] else 'perturbed')
        ii = m3_instances(obs[tid], lab)
        if not tr['metadata']['lep_codes']:
            assert lab.status == 'excluded' and lab.reason == 'benign_execution_has_no_m3' and not ii
        elif rec['observed_class'] == 'not_gradeable':
            assert lab.status == 'not_gradeable' and not ii
        else:
            y = int(rec['observed_class'] == 'degraded')
            assert [i.cutoff for i in ii] == list(range(instance_end(obs[tid].events)))
            assert all(i.y == y for i in ii)
            assert all(i.events_to_onset is None for i in ii)
    assert m3_label({'observed_class': 'degraded', 'degraded': True, 'gradeable': False}, 'perturbed').reason == \
        'm3_gradeability_inconsistent'
    assert m3_label({'observed_class': 'persistent_failure', 'degraded': True, 'gradeable': True},
                    'perturbed').reason == 'm3_class_flag_inconsistent'
    assert m3_label(None, 'perturbed').reason == 'no_m3_row'


def test_m3_reader_ignores_legacy_m2_fields(led, tmp_path):
    rows = [dict(r) for r in led['m3'][:5]]
    a = tmp_path / 'a.jsonl'
    b = tmp_path / 'b.jsonl'
    a.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    for r in rows:
        r['M2_selected'] = {'positive': not r['M2_selected']['positive'], 'x': 1}
        r['M1_selected'] = {'positive': True}
    b.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert L.load_m3(a) == L.load_m3(b)


def test_streaming_reader_stops_early(loaded):
    assert len(list(L.iter_jsonl(loaded['paths']['calls_ledger'], limit=3))) == 3


# ------------------------------------------------------------------------- exporter output side (no m2d)
class _Frame:
    pass


def _fake_decisions():
    """Two benign frame rows with m2d-shaped decision arrays: row 0 alarms on assertions,
    row 1 is an incomplete negative (and inadmissible-free)."""
    n = 2
    st = {d: (np.array([3e4, 0.0]), np.array([3e4, 0.0 if d != 'decisions' else 5.0])) for d in MB.DIMS}
    dims = {d: np.array([MB.POS if d == 'assertions' else MB.NEG, MB.NEG], np.int8) for d in MB.DIMS}
    dims['actions'][1] = MB.NAP
    dec = {'dims': dims, 'union': np.array([MB.POS, MB.NEG], np.int8),
           'alpha': {d: np.full(n, 0.05) for d in MB.DIMS}, 'threshold': np.array([0.025, 0.025])}
    p = {d: np.array([0.001, 0.9]) for d in MB.DIMS}
    no = {d: np.array([120, 120]) for d in MB.DIMS}
    pf = {d: np.array([0.008, 0.008]) for d in MB.DIMS}
    return st, dec, p, no, pf


def test_export_rows_roundtrip_through_reader(tmp_path):
    tr, ex = _ex(9, lep=None)
    keys = [c.key for c in checkpoints(tr['events']) if not c.key.startswith('final#')]
    st, dec, p, no, pf = _fake_decisions()
    frame_rows = [{'trace_id': tr['trace_id'], 'exec_id': tr['trace_id'], 'kind': 'benign', 'fixture': 'fin_finqa_001_co0_2005',
                   'family': 'financial_analysis', 'topology': 'review_loop', 'cluster': 'fin_finqa_001_co0_2005',
                   'company': 'co:co0', 'campaign': 'same_month', 'template': f'T{j}', 'template_key': f'T{j}',
                   'rotation': 0, 'refs': ['r1', 'r2'], 'keys': keys, 'origin_roles': ['researcher'], 'mode': 'single_origin'}
                  for j in range(2)]
    wit = [{'dim': 'assertions', 'alpha_d': 0.05, 'lo': 3e4, 'reported_localization': keys[1],
            'first_abnormal_prefix': keys[1], 'first_coherent_contradiction': keys[1],
            'first_observed_discrepancy': keys[0], 'magnitude_checkpoint': keys[1], 'n_scored_checkpoints': len(keys),
            'witness_slots': [{'slot': s} for s in range(20)]}]
    flags = [{'scale_ambiguity': False}, {'incomplete_evidence': True, 'decision_relevant_missing_evidence': False}]
    rows = []
    for rid in range(2):
        code = int(dec['union'][rid])
        dims = MB.dims_block(rid, st, dec, p, p, no, pf)
        rows.append(MB.export_row(frame_rows[rid], code, flags[rid], wit if code == MB.POS else [], dims,
                                  MB.unknown_reason(code, True, 0.025, False), 0.025, True,
                                  ['assertions'] if rid == 1 else [], 'D'))
    assert all(MB.validate_row(r) == [] for r in rows), [MB.validate_row(r) for r in rows]
    assert 'actions' not in rows[1]['dims'] and rows[0]['dims']['assertions']['call'] == 'positive'
    assert len(rows[0]['witness'][0]['witness_slots']) == MB.MAX_SLOTS
    p1, p2 = tmp_path / 'a.jsonl.gz', tmp_path / 'b.jsonl.gz'
    MB.write_jsonl_gz(p1, rows)
    MB.write_jsonl_gz(p2, rows)
    assert p1.read_bytes() == p2.read_bytes()                       # deterministic bytes
    back = L.load_benign_export(p1)[tr['trace_id']]
    assert [r.call for r in back] == ['positive', 'negative'] and back[1].designated and not back[0].designated
    assert back[1].incomplete and not back[1].decision_relevant
    lab = benign_label(back, ex.events, 'union_over_templates')
    assert lab.status == 'alarm' and lab.onset.key == keys[1]
    lab = benign_label(back, ex.events, 'designated_units_only')
    assert lab.population == 'benign_neg_incomplete_robust'


def test_validate_row_catches_inconsistencies(led):
    good = dict(led['benign'][0])
    good['scored_keys'] = []
    assert MB.validate_row(good) == []
    bad = dict(good, call='positive', category='calibrated_alarm', witness=[])
    assert 'alarm without witness' in MB.validate_row(bad)
    bad = dict(good, kind='heldout', designated_unit=True)
    assert any('held-out' in p for p in MB.validate_row(bad))
    assert MB.validate_row({'trace_id': 'x'})
    assert MB.unknown_reason(MB.UNK, False, 0.1, False) == 'inadmissible_comparison_structure_or_configuration'
    assert MB.unknown_reason(MB.UNK, True, float('nan'), False) == 'insufficient_campaign_compatible_calibration_support'
    assert MB.unknown_reason(MB.UNK, True, 0.1, True) == 'insufficient_stage1_support'
    assert MB.unknown_reason(MB.NEG, True, 0.1, True) is None


def test_split_local_unit_filter():
    fs = {'f1': 'train', 'f2': 'test'}
    assert unit_split_of('within_split', 'test') == 'test' and unit_split_of('train_units', 'test') == 'train'
    uf = make_unit_filter(fs, 'test')
    assert uf({'refs_shape_matched': True, 'fixture': 'f2'})
    assert not uf({'refs_shape_matched': False, 'fixture': 'f2'})
    assert not uf({'refs_shape_matched': True, 'fixture': 'f1'})
    assert not uf({'refs_shape_matched': True, 'fixture': 'unknown'})


# ------------------------------------------------------------------------- real data (smoke)
REAL_M2 = Path(__file__).resolve().parents[2] / 'analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201/out'
REAL_M3 = Path(__file__).resolve().parents[2] / 'analysis/behavioral_divergence_final/calibration_v3/out_v44/final/per_execution_v44.jsonl'


@pytest.mark.skipif(not Path('/projects/biha/agentprop_consolidated_20261121/traces').is_dir()
                    or not (REAL_M2 / 'calls_ledger.jsonl.gz').exists(), reason='real corpus unavailable')
def test_real_ledgers_smoke():
    """<= 8 traces, <= 300 rows per ledger (streamed): labels resolve against the real traces."""
    calls = L.load_calls(REAL_M2 / 'calls_ledger.jsonl.gz', limit=300)
    wit = L.load_witness(REAL_M2 / 'witness_ledger.jsonl.gz', limit=300, keep=set(calls))
    rows = L.target_rows(calls, wit)
    index = {}
    for r in L.iter_jsonl(Path(__file__).resolve().parents[2] / 'analysis/measurement_validation/.cache/trace_index.jsonl'):
        if r['trace_id'] in calls:
            index[r['trace_id']] = r                  # last wins
    picks = []
    for want in ('positive', 'negative'):
        picks += [t for t in sorted(calls) if calls[t]['call'] == want and t in index
                  and (want != 'positive' or t in wit)][:4]
    assert picks
    m3 = L.load_m3(REAL_M3, limit=300, keep=set(picks)) if REAL_M3.exists() else {}
    for tid in picks:
        tr = json.loads(Path(index[tid]['path']).read_text())
        ex = observe_trace(tr, 'u')
        assert eval_meta(tr, 'u').condition == 'perturbed'
        lab = target_label(rows[tid], ex.events)
        if rows[tid].call == 'positive':
            assert lab.status in ('alarm', 'excluded')
            if lab.status == 'alarm':
                assert lab.onset.key in {c.key for c in checkpoints(ex.events)}
                assert ex.events[lab.onset.pos].event_type in ('agent_handoff', 'final_response')
                ii = m2_instances(ex, lab)
                assert all(i.cutoff < lab.onset.pos and i.y == 1 for i in ii)
        else:
            assert lab.status == 'negative'
            assert len(m2_instances(ex, lab)) == instance_end(ex.events)
        if tid in m3:
            ml = m3_label(m3[tid], 'perturbed')
            assert ml.status in ('positive', 'negative', 'not_gradeable')
