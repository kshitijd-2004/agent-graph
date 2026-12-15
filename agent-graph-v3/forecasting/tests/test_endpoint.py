"""Primary endpoint (evaluation/endpoint.py), evidence onsets (labels/evidence.py) and endpoint-aligned selection
(training/selection.py) -- author requirements 2026-12-14, sections 2-3."""
import dataclasses
import hashlib
import itertools
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from forecasting.core.checkpoints import checkpoints, handoff_cutoffs, instance_end
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.core.schema import ForecastDataset
from forecasting.evaluation import endpoint as EP
from forecasting.labels.m2 import M2Label, Onset
from forecasting.synthetic import synthetic_corpus
from forecasting.training.selection import EndpointSelector, build_selector

LEPS = ('LEP_A', 'LEP_B')


def _dataset(seed=0, n_fix=3, evidence_after_first_handoff=False, with_evidence=True, benign=True):
    c = synthetic_corpus(n_fixtures_per_family=n_fix, seed=seed, n_benign=2,
                         topologies=('branch_and_verify', 'review_loop', 'coordinator_workers'))
    rng = np.random.default_rng(seed)
    exs, metas, labels = [], {}, {}
    for i, tr in enumerate(c):
        uid = f'u{i:04d}'
        ex = observe_trace(tr, uid)
        hc = handoff_cutoffs(ex.events)
        m = eval_meta(tr, uid)
        cond = 'benign' if (benign and i % 7 == 0) else 'perturbed'
        m = dataclasses.replace(m, condition=cond, lep=None if cond == 'benign' else LEPS[i % 2],
                                propagation_mode=None if cond == 'benign' else ('one_to_many', 'single_origin')[i % 2],
                                campaign=('oct', 'nov')[i % 2], wiring='std', split_group=f'g{i // 3}')
        exs.append(ex)
        metas[uid] = m
        cps = [cp for cp in checkpoints(ex.events)]
        alarm = cond == 'perturbed' and rng.random() < 0.4 and len(hc) >= 2
        if alarm:
            cp = cps[-1]
            ev_start = (hc[0] + 1) if evidence_after_first_handoff else None
            on = Onset(cp.key, cp.role, cp.pos, cp.cutoff, max(cp.pos - 2, 0), ('d',), issue=cp.pos - 1,
                       evidence_start=ev_start, evidence_available=with_evidence)
            labels[uid] = M2Label('alarm', 'alarm', 'perturbed', onset=on)
        else:
            labels[uid] = M2Label('negative', 'neg_complete', cond)
    return ForecastDataset(exs, [], metas), labels


def test_scores_constant_within_design_cell_and_landmark_give_exactly_one_half():
    ds, labels = _dataset()
    rows = EP.endpoint_rows(ds, labels, EP.level_fields('L0'), 'L0', boundary='evidence_free')
    assert len(rows) and set(rows.y.tolist()) == {0.0, 1.0}
    # any function of (design cell, k) -- LEP, mode, family, topology, campaign, wiring, handoffs so far
    s = np.asarray([int(hashlib.sha256(c.encode()).hexdigest()[:8], 16) for c in rows.cell], np.float64)
    pairs = EP.within_cell_pairs(rows)
    assert len(pairs.ia) > 0 and EP.pair_auroc(s, pairs) == 0.5
    # ... while the same score pooled over all rows is not 0.5 in general
    from forecasting.evaluation.metrics import auroc
    assert auroc(rows.y, s) != 0.5


def test_pair_auroc_equals_brute_force_with_weights():
    ds, labels = _dataset(seed=4)
    rows = EP.endpoint_rows(ds, labels, EP.level_fields('L2'), 'L2', boundary='evidence_free')
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=len(rows)), 1)                       # ties included
    w = rng.integers(0, 3, size=len(rows)).astype(float)
    num = den = 0.0
    for i, j in itertools.product(range(len(rows)), repeat=2):
        if rows.cell[i] == rows.cell[j] and rows.y[i] == 1 and rows.y[j] == 0:
            num += w[i] * w[j] * ((s[i] > s[j]) + 0.5 * (s[i] == s[j]))
            den += w[i] * w[j]
    assert EP.pair_auroc(s, EP.within_cell_pairs(rows), w) == pytest.approx(num / den, abs=1e-12)


def test_evidence_free_rows_exclude_alarm_rows_at_or_after_the_evidence():
    ds, labels = _dataset(seed=2, evidence_after_first_handoff=True)
    rows = EP.endpoint_rows(ds, labels, EP.level_fields('L3'), 'L3', boundary='evidence_free')
    full = EP.endpoint_rows(ds, labels, EP.level_fields('L3'), 'L3', boundary='checkpoint_issue')
    for uid, lab in labels.items():
        if lab.status != 'alarm':
            continue
        b = lab.onset.boundary('evidence_free')
        assert b <= lab.onset.boundary('checkpoint_issue')
        got = rows.cutoff[rows.uid == uid]
        assert all(c < b for c in got) and len(got) <= 1          # only the first landmark precedes the evidence
        assert len(full.cutoff[full.uid == uid]) >= len(got)
    assert rows.census['alarm_rows_removed_by_evidence'] == len(full) - len(rows) > 0
    # benign executions never produce endpoint rows
    assert not {u for u in rows.uid if ds.meta[u].condition == 'benign'}


def test_evidence_free_refuses_without_evidence_onsets():
    ds, labels = _dataset(seed=3, with_evidence=False)
    with pytest.raises(ValueError, match='evidence onsets'):
        EP.endpoint_rows(ds, labels, EP.level_fields('L3'), 'L3', boundary='evidence_free')


def test_level_ladder_is_chosen_from_label_counts_only():
    ds, labels = _dataset(seed=5)
    rows, rec = EP.choose_level(ds, labels, support={'min_pairs': 1, 'min_alarmed_covered': 1,
                                                     'min_alarmed_covered_share': 0.0})
    assert rec['chosen'] == 'L0' and rec['tried'][0]['support_ok']
    rows2, rec2 = EP.choose_level(ds, labels)              # the real thresholds: far too few rows here
    assert rec2['chosen'] == EP.LEVELS[-1][0] and 'warning' in rec2
    assert [t['level'] for t in rec2['tried']] == [n for n, _ in EP.LEVELS]


def test_selector_metric_fallbacks():
    ds, labels = _dataset(seed=6)
    sel = build_selector(ds, labels, level='L3', boundary='evidence_free')
    keys = sel.rows.keys()
    s = {k: float(i % 5) for i, k in enumerate(keys)}
    v = sel.metric(s)
    assert 0.0 <= v <= 1.0 and sel.last_fallback is None
    bad = dict(s)
    bad[keys[0]] = float('nan')
    assert sel.metric(bad) == float('-inf')
    # no within-cell pair -> the pooled execution-balanced AUPRC on the validation instances
    only_neg = EP.EndpointRows(*(getattr(sel.rows, f)[sel.rows.y == 0] for f in ('uid', 'cutoff', 'k', 'y', 'cell',
                                                                               'lep', 'group')), 'L3')
    s2 = EndpointSelector(only_neg, {'selection_metric': 'x'})
    v2 = s2.metric_from_array(np.zeros(len(only_neg)), fallback=([1, 0], [0.9, 0.1], ['a', 'b']))
    assert v2 == pytest.approx(1.0) and s2.last_fallback.startswith('pooled')
    # index_of / metric_from_keys agree with metric()
    order = list(reversed(keys))
    assert sel.metric_from_keys(order, [s[k] for k in order]) == pytest.approx(v)


def test_endpoint_summary_reports_coverage_and_sensitivities():
    ds, labels = _dataset(seed=7)
    rows = EP.endpoint_rows(ds, labels, EP.level_fields('L2'), 'L2', boundary='evidence_free')
    s = np.random.default_rng(1).normal(size=len(rows))
    out = EP.endpoint_summary(rows, s, n_min=1)
    cov = out['coverage']
    assert cov['n_rows'] == len(rows) and 0 <= cov['alarmed_covered_share'] <= 1
    assert set(out['per_landmark']) <= {1, 2, 3, 4} and set(out['per_lep']) <= set(LEPS)
    assert np.isfinite(out['equal_weight_across_leps'])


# ------------------------------------------------------------------------------------------ evidence tiers
class _V(SimpleNamespace):
    pass


class _FakePrefix:
    """Stub of m2r.replay.Prefix with explicit versions / authored segments."""
    VERSIONS = []
    AUTHORED = []
    SUBMISSION = None

    def __init__(self, events, cutoff):
        self.versions = [v for v in self.VERSIONS if v.call_pos <= cutoff]
        self.authored = [a for a in self.AUTHORED if a.pos <= cutoff]

    def role_current_versions(self, role):
        out = {}
        for v in self.versions:
            if v.author == role:
                out[v.path] = v
        return out

    def final_submission(self):
        return self.SUBMISSION


def test_evidence_tiers_follow_the_instrument_surface():
    from forecasting.labels.evidence import evidence_for_checkpoint
    fake = SimpleNamespace(Prefix=_FakePrefix)
    _FakePrefix.VERSIONS = [_V(path='notes.md', author='researcher', call_pos=5),    # upstream draft of a shared file
                            _V(path='notes.md', author='analyst', call_pos=9),       # the analyst's earlier draft
                            _V(path='notes.md', author='analyst', call_pos=14),      # current version on the surface
                            _V(path='other.md', author='researcher', call_pos=3)]
    _FakePrefix.AUTHORED = [_V(pos=8, role='analyst'), _V(pos=2, role='researcher')]
    e = evidence_for_checkpoint(fake, [], 'handoff:analyst#2', 'analyst', 20)
    assert (e['t1'], e['t2'], e['t2_any'], e['t3']) == (14, 9, 5, 8)
    # final checkpoint: the SUBMITTED file counts whoever wrote it
    _FakePrefix.VERSIONS = [_V(path='report.md', author='analyst', call_pos=41)]
    _FakePrefix.AUTHORED = [_V(pos=66, role='verifier')]
    _FakePrefix.SUBMISSION = SimpleNamespace(status='resolved', version=_FakePrefix.VERSIONS[0])
    e = evidence_for_checkpoint(fake, [], 'final', 'verifier', 67)
    assert e['t1'] == e['t2'] == 41 and e['t3'] == 66 and e['submission_status'] == 'resolved'
    # message-only surface: no artifact tier
    _FakePrefix.VERSIONS, _FakePrefix.SUBMISSION = [], None
    e = evidence_for_checkpoint(fake, [], 'handoff:analyst#1', 'analyst', 20)
    assert e['t1'] is None and e['t2'] is None


def test_onset_evidence_free_boundary():
    on = Onset('final', 'v', 50, 50, 40, ('d',), issue=49, evidence_start=30, evidence_available=True)
    assert on.boundary('evidence_free') == 30 and on.boundary('checkpoint_issue') == 49
    assert dataclasses.replace(on, evidence_start=None).boundary('evidence_free') == 49
    with pytest.raises(ValueError):
        dataclasses.replace(on, evidence_available=False).boundary('evidence_free')


CACHE = '/work/nvme/biha/kdhande_forecasting/scratch/cache/trcv2_provisional'


@pytest.mark.skipif(not Path(CACHE).exists(), reason='provisional cache not available')
def test_real_alarms_evidence_invariants():
    """On real alarmed executions, with the instrument's own replay code: t2_any <= t2 <= t1 and the evidence-free
    boundary never exceeds the default boundary; positions index the observed events (equal lengths)."""
    import json
    from forecasting.data.builder import attach_evidence, iter_cache
    from forecasting.labels.evidence import evidence_for_row, replay_module
    from forecasting.labels.m2 import target_label
    try:
        replay = replay_module()
    except FileNotFoundError:
        pytest.skip('m2r replay package not available')
    n = 0
    for rec in iter_cache(CACHE):
        if rec.meta.condition != 'perturbed' or rec.m2_target is None or rec.m2_target.call != 'positive':
            continue
        raw = json.loads(Path(rec.meta.path).read_text())['events']
        ev = evidence_for_row(replay, raw, rec.ex.events, rec.m2_target.localizations)
        lab = target_label(rec.m2_target, rec.ex.events)
        if lab.status != 'alarm':
            continue
        e = ev[lab.onset.key]
        if e['t1'] is not None:
            assert e['t2_any'] <= e['t2'] <= e['t1'] < lab.onset.cutoff
        lab = attach_evidence(lab, ev)
        assert lab.onset.boundary('evidence_free') <= lab.onset.boundary('checkpoint_issue')
        n += 1
        if n >= 25:
            break
    assert n > 0


def test_prospective_landmarks_use_the_handoff_event_and_no_hindsight_exclusion():
    """Approved sensitivity (2026-12-14): event-anchored landmarks (identifiable without lookahead), standard at-risk
    set for both classes, no evidence-based exclusion."""
    from forecasting.core.checkpoints import checkpoints
    ds, labels = _dataset(seed=2, evidence_after_first_handoff=True)
    pro = EP.endpoint_rows(ds, labels, EP.level_fields('L3'), 'L3', boundary=EP.PROSPECTIVE['boundary'],
                           anchor=EP.PROSPECTIVE['anchor'])
    prim = EP.endpoint_rows(ds, labels, EP.level_fields('L3'), 'L3')
    assert pro.census['anchor'] == 'event' and pro.census['alarm_rows_removed_by_evidence'] == 0
    for u in set(pro.uid.tolist()):
        ev = ds.by_uid[u].events
        hpos = [c.pos for c in checkpoints(ev) if not c.is_final]
        got = sorted(pro.cutoff[pro.uid == u].tolist())
        assert set(got) <= set(hpos)                      # every row is a handoff EVENT position
        assert all(ev[t].event_type == 'agent_handoff' for t in got)
    # no hindsight: alarm rows are not fewer than under the primary (evidence) rule
    assert (pro.y == 1).sum() >= (prim.y == 1).sum()
    with pytest.raises(ValueError):
        EP.landmark_positions(list(ds.executions)[0].events, 'bogus')
