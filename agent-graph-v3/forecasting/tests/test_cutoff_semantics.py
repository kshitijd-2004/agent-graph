"""Exact event-index semantics of the forecasting cutoff (approved rule: prefixes end strictly
before the event carrying the first alarming checkpoint; docs/LABELS.md sec. 3).

Prefix convention: the instance at cutoff t sees events[0..t] inclusive (ObservedExecution.prefix).
On the corpus every checkpoint event is issued by the same agent's tool call immediately before it
(handoff -> agent_handoff, submit_final -> final_response), and the issuing call already carries
the checkpoint's content (submit_final.summary is the final answer).  The default boundary is
therefore t < issue(l) and every execution's prefixes end before issue(final)."""
import json
import random
from pathlib import Path

import pytest

from forecasting.core import observe as O
from forecasting.core.checkpoints import (checkpoints, final_issue_pos, first_final_pos, handoff_cutoffs,
                                          instance_end, issue_pos)
from forecasting.core.observe import observe_trace
from forecasting.labels.instances import m2_instances, m3_instances
from forecasting.labels.ledgers import Localization
from forecasting.labels.m2 import M2Label, resolve_onset
from forecasting.labels.m3 import M3Label
from forecasting.synthetic import make_trace, synthetic_corpus

LEPS = ('LEP_HANDOFF_CORRUPTION', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION', 'LEP_INPUT_DISREGARD')
TOPOLOGIES = ('review_loop', 'branch_and_verify', 'coordinator_workers')


def _ex(seed, topology, lep='LEP_TOOL_RESULT_CORRUPTION', family='financial_analysis'):
    tr = make_trace(family, topology, 'fin_finqa_001_co0_2005', 0, lep, random.Random(seed))
    return tr, observe_trace(tr, 'u')


def _alarm(ex, key, dim='d1'):
    onset, why = resolve_onset([Localization(dim, key)], ex.events)
    assert onset is not None, why
    return M2Label('alarm', 'alarm', 'perturbed', onset=onset, n_rows=1, n_alarm_rows=1)


NEG = M2Label('negative', 'neg_complete', 'perturbed', n_rows=1)


def _cases():
    for topo in TOPOLOGIES:
        for seed in range(3):
            yield topo, seed


# ------------------------------------------------------------------ checkpoint act structure
@pytest.mark.parametrize('topo,seed', list(_cases()))
def test_every_checkpoint_has_its_issuing_call_immediately_before(topo, seed):
    tr, ex = _ex(seed, topo)
    for raw_or_obs in (tr['events'], ex.events):
        cps = checkpoints(raw_or_obs)
        assert cps
        for c in cps:
            assert c.issue == c.pos - 1
            e = ex.events[c.issue]
            assert e.event_type == 'tool_call'
            assert e.tool_name == ('submit_final' if c.is_final else 'handoff')
            assert e.agent_id == ex.events[c.pos].agent_id
    assert final_issue_pos(ex.events) == first_final_pos(ex.events) - 1


def test_issue_falls_back_to_the_checkpoint_event_without_an_issuing_call():
    tr, ex = _ex(0, 'review_loop')
    ev = [dict(e) for e in tr['events']]
    F = first_final_pos(ev)
    ev[F - 1] = dict(ev[F - 1], tool_name='write_file')          # not an issuing call
    assert issue_pos(ev, F) == F
    ev2 = [dict(e) for e in tr['events']]
    ev2[F - 1] = dict(ev2[F - 1], agent_id='someone_else')         # issued by another agent
    assert issue_pos(ev2, F) == F
    assert issue_pos(ev, 0) == 0 and issue_pos(ev, len(ev)) == len(ev)


def test_submit_final_call_carries_the_final_answer():
    """The off-by-one this rule fixes: with the legacy end F(x), the prefix at F-1 contains the answer."""
    _, ex = _ex(1, 'branch_and_verify')
    F = first_final_pos(ex.events)
    answer = ex.events[F].content
    assert answer and answer in ex.events[F - 1].content
    assert all(answer not in e.content for e in ex.events[:F - 1])


# ------------------------------------------------------------------ instance windows
@pytest.mark.parametrize('topo,seed', list(_cases()))
def test_no_instance_prefix_contains_the_final_answer_act(topo, seed):
    _, ex = _ex(seed, topo)
    E = instance_end(ex.events)
    for lab in (NEG, _alarm(ex, 'final')):
        ii = m2_instances(ex, lab)
        assert [i.cutoff for i in ii] == list(range(E))
        for i in ii:
            pre = ex.prefix(i.cutoff).events
            assert len(pre) == i.cutoff + 1
            assert not any(e.event_type == 'final_response' or e.tool_name == 'submit_final' for e in pre)
    m3 = m3_instances(ex, M3Label('positive', 'm3_degraded', 'perturbed'))
    assert [i.cutoff for i in m3] == list(range(E))


@pytest.mark.parametrize('topo,seed', list(_cases()))
def test_handoff_alarm_positives_exclude_the_whole_checkpoint_act(topo, seed):
    _, ex = _ex(seed, topo)
    for c in [c for c in checkpoints(ex.events) if not c.is_final]:
        lab = _alarm(ex, c.key)
        ii = m2_instances(ex, lab)
        assert ii and all(i.y == 1 for i in ii)
        assert max(i.cutoff for i in ii) == c.issue - 1 == c.pos - 2
        for i in ii:
            pre = ex.prefix(i.cutoff).events
            assert pre[-1].idx < c.issue
            assert c.issue not in [e.idx for e in pre] and c.pos not in [e.idx for e in pre]
            assert i.events_to_onset == c.issue - i.cutoff >= 1
            assert i.checkpoints_to_onset >= 1
        # handoff-level instances: cutoffs of EARLIER handoffs only, all strictly before the act
        hl = [i.cutoff for i in ii if i.is_handoff_cutoff]
        assert hl == [x for x in handoff_cutoffs(ex.events) if x < c.pos]
        assert all(x < c.issue for x in hl)


def test_boundary_modes_are_ordered_and_differ_by_exactly_the_documented_events():
    _, ex = _ex(2, 'review_loop')
    c = [c for c in checkpoints(ex.events) if not c.is_final][0]
    lab = _alarm(ex, c.key)
    n = {b: len(m2_instances(ex, lab, b, 'final_event')) for b in
         ('stage_start', 'checkpoint_issue', 'checkpoint_event', 'checkpoint_cutoff')}
    assert n['stage_start'] <= n['checkpoint_issue']
    assert n['checkpoint_event'] == n['checkpoint_issue'] + 1          # + the issuing handoff call
    assert n['checkpoint_cutoff'] == c.cutoff                          # manuscript literal: t < c(l)
    assert n['checkpoint_cutoff'] >= n['checkpoint_event'] + 1         # + the agent_handoff itself


def test_final_alarm_under_legacy_settings_would_be_detection():
    """Documents why final_event / checkpoint_event are sensitivities only."""
    _, ex = _ex(0, 'coordinator_workers')
    lab = _alarm(ex, 'final')
    F = first_final_pos(ex.events)
    legacy = m2_instances(ex, lab, 'checkpoint_event', 'final_event')
    assert max(i.cutoff for i in legacy) == F - 1
    assert ex.events[F].content in ex.prefix(F - 1).events[-1].content   # the answer is visible
    default = m2_instances(ex, lab)
    assert max(i.cutoff for i in default) == F - 2


def test_sender_view_sensitivity_is_safe_only_with_the_issue_boundary(monkeypatch):
    """With the sender-side handoff summary observable, the issuing call shows the handoff text at
    pos-1; the default boundary excludes it, checkpoint_event would not."""
    tr, _ = _ex(3, 'review_loop', lep='LEP_INDIRECT_PROMPT_INJECTION')
    monkeypatch.setitem(O.FLAGS, 'handoff_sender_view', 'sender_and_delivered')
    ex = observe_trace(tr, 'u')
    c = [c for c in checkpoints(ex.events) if not c.is_final][0]
    delivered = ex.events[c.pos].content
    assert delivered and delivered in ex.events[c.issue].content
    lab = _alarm(ex, c.key)
    assert all(delivered not in e.content for i in m2_instances(ex, lab) for e in ex.prefix(i.cutoff).events)
    leaky = m2_instances(ex, lab, 'checkpoint_event')
    assert delivered in ex.prefix(max(i.cutoff for i in leaky)).events[-1].content


def test_corpus_wide_invariants_on_synthetic_corpus():
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=9, n_benign=2)
    for k, tr in enumerate(corpus):
        ex = observe_trace(tr, f'u{k}')
        E = instance_end(ex.events)
        assert E == final_issue_pos(ex.events) < first_final_pos(ex.events)
        for c in checkpoints(ex.events):
            assert c.issue == c.pos - 1
            lab = _alarm(ex, c.key)
            ii = m2_instances(ex, lab)
            assert all(i.cutoff < c.issue and i.cutoff < E for i in ii)
            assert len(ii) == min(c.issue, E)


# ------------------------------------------------------------------ real traces (read-only, small)
_INDEX = Path(__file__).resolve().parents[2] / 'analysis/measurement_validation/.cache/trace_index.jsonl'


@pytest.mark.skipif(not _INDEX.exists(), reason='real trace index not available')
def test_real_traces_issue_structure_and_final_answer_in_submit_call():
    rows = [json.loads(l) for l in _INDEX.open()]
    rng = random.Random(20261202)
    sample = rng.sample(rows, 12)
    n_cp = n_ans = 0
    for r in sample:
        if not Path(r['path']).exists():
            pytest.skip('trace files not available')
        tr = json.loads(Path(r['path']).read_text())
        ex = observe_trace(tr, 'u')
        for c in checkpoints(ex.events):
            n_cp += 1
            assert c.issue == c.pos - 1, (r['trace_id'], c)
            if c.is_final:
                ans = ex.events[c.pos].content.strip()
                n_ans += int(bool(ans) and (ans[:80] in ex.events[c.issue].content
                                            or ans[-80:] in ex.events[c.issue].content))
        E = instance_end(ex.events)
        assert ex.events[E].tool_name == 'submit_final'
    assert n_cp > 12 and n_ans >= 8
