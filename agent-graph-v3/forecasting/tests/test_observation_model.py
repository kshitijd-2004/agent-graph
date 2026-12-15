"""Receiver-visible observation model (docs/OBSERVATION_MODEL.md).

The handoff visibility restriction (FLAGS['handoff_sender_view'] = 'delivered_only') must be
applied identically to every execution and method, must not consult hidden perturbation metadata,
and must not itself reveal whether an execution was perturbed."""
import copy
import inspect
import json
import random

import pytest

from forecasting.core import observe as O
from forecasting.core.checkpoints import checkpoints
from forecasting.core.observe import observe_trace
from forecasting.synthetic import make_trace, synthetic_corpus

LEPS = (None, 'LEP_HANDOFF_CORRUPTION', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION',
        'LEP_INPUT_DISREGARD')


def _handoff_calls(tr):
    return [(i, e) for i, e in enumerate(tr['events']) if e.get('event_type') == 'tool_call'
            and e.get('tool_name') == 'handoff']


def _corrupted_trace(seed=0, topology='review_loop'):
    for s in range(seed, seed + 50):
        tr = make_trace('financial_analysis', topology, 'fin_finqa_001_co0_2005', 0, 'LEP_HANDOFF_CORRUPTION',
                        random.Random(s))
        for i, e in _handoff_calls(tr):
            summ = O._text(O._args(e).get('summary'))
            if summ != O._text(tr['events'][i + 1].get('output_text')):
                return tr, i
    raise AssertionError('no corrupted handoff generated')


def _uncorrupted_twin(tr, i):
    """The same execution had the handoff at i been delivered unmodified (and no provenance)."""
    tw = copy.deepcopy(tr)
    s = O._text(O._args(tw['events'][i]).get('summary'))
    d = O._text(tw['events'][i + 1].get('output_text'))
    for e in tw['events']:
        for k in ('hidden', 'event_labels'):
            e.pop(k, None)
        for k in ('output_text', 'input_text'):
            if isinstance(e.get(k), str) and d in e[k]:
                e[k] = e[k].replace(d, s)
        ob = e.get('observable')
        if isinstance(ob, dict) and isinstance(ob.get('handoff_summary'), str):
            ob['handoff_summary'] = ob['handoff_summary'].replace(d, s)
    return tw, s, d


def test_default_view_is_delivered_only():
    assert O.FLAGS['handoff_sender_view'] == 'delivered_only'


@pytest.mark.parametrize('lep', LEPS)
def test_handoff_call_content_has_the_same_form_in_every_condition(lep):
    """Masked sender calls expose exactly the routing arguments, whatever the condition."""
    for topo in ('review_loop', 'branch_and_verify', 'coordinator_workers'):
        tr = make_trace('financial_analysis', topo, 'fin_finqa_001_co0_2005', 0, lep, random.Random(4))
        ex = observe_trace(tr, 'u')
        for i, e in _handoff_calls(tr):
            c = ex.events[i].content
            assert c.startswith('handoff {')
            assert set(json.loads(c[len('handoff '):])) == set(O._args(e)) - {'summary'}
            assert O._text(O._args(e).get('summary')) not in c


def test_masked_sender_call_is_identical_for_corrupted_and_uncorrupted_twins():
    """Masking cannot reveal corruption: between an execution whose handoff was corrupted in transit
    and its uncorrupted twin, the observed views differ ONLY in events that carry the DELIVERED text
    (the delivery, the routed transition, the receiver's prompt), never in the sender's call, and
    never in structure, roles, tools, artifacts, dependencies or the clock."""
    tr, i = _corrupted_trace()
    tw, s, d = _uncorrupted_twin(tr, i)
    a, b = observe_trace(tr, 'u'), observe_trace(tw, 'u')
    assert len(a.events) == len(b.events)
    assert a.events[i].content == b.events[i].content                 # the masked sender call
    differing = []
    for ea, eb in zip(a.events, b.events):
        da, db = ea.__dict__.copy(), eb.__dict__.copy()
        ca, cb = da.pop('content'), db.pop('content')
        assert da == db                                               # everything but content
        if ca != cb:
            differing.append(ea.idx)
            assert d in ca and s in cb and ca.replace(d, s) == cb
    assert differing and min(differing) == i + 1                      # first difference = the delivery
    types = {a.events[k].event_type for k in differing}
    assert types <= {'agent_handoff', 'topology_transition', 'reasoning'}


def test_sender_view_sensitivity_exposes_the_mutation_and_is_therefore_not_default(monkeypatch):
    tr, i = _corrupted_trace()
    tw, s, d = _uncorrupted_twin(tr, i)
    monkeypatch.setitem(O.FLAGS, 'handoff_sender_view', 'sender_and_delivered')
    a = observe_trace(tr, 'u')
    assert s in a.events[i].content and d in a.events[i + 1].content and s != d


def test_masking_policy_reads_no_hidden_metadata():
    """The content policy is a function of event type, tool name and the event's own public fields."""
    src = inspect.getsource(O.content_of)
    for f in O.PRIVILEGED_EVENT_FIELDS:
        assert repr(f) not in src and f'"{f}"' not in src
    for f in ('lep', 'condition', 'perturb', 'corrupt'):
        assert f not in src.lower()
    tr, i = _corrupted_trace()
    stripped = copy.deepcopy(tr)
    for e in stripped['events']:
        e.pop('hidden', None)
        e.pop('event_labels', None)
    stripped['metadata'] = dict(stripped['metadata'], condition='benign', lep_codes=[])
    assert observe_trace(tr, 'u') == observe_trace(stripped, 'u')


def test_observation_is_shared_by_every_method_and_the_content_store():
    """One observation module: models only receive ObservedExecution (built by observe_trace), and
    the embedding collector embeds observed content (both views are collected only to serve the
    sender-view sensitivity cache)."""
    import forecasting.data.builder as B
    src = inspect.getsource(B)
    assert 'observe_trace' in src
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=3, n_benign=1)
    for k, tr in enumerate(corpus):
        ex = observe_trace(tr, f'u{k}')
        for i, e in _handoff_calls(tr):
            assert O._text(O._args(e).get('summary')) not in ex.events[i].content or not O._args(e).get('summary')


def test_checkpoint_positions_do_not_depend_on_the_view(monkeypatch):
    tr, _ = _corrupted_trace()
    a = checkpoints(observe_trace(tr, 'u').events)
    monkeypatch.setitem(O.FLAGS, 'handoff_sender_view', 'sender_and_delivered')
    b = checkpoints(observe_trace(tr, 'u').events)
    assert a == b
