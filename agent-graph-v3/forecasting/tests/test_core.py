"""Core contract: observation whitelist, content policy, checkpoints, prefix graph."""
import json
import random

import numpy as np
import pytest

from forecasting.core import checkpoints as CP
from forecasting.core.graph import RELATIONS, PrefixGraphBuilder, build_graph, interaction_stream
from forecasting.core.leakage import mutate_future
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.synthetic import LEPS, make_trace, privileged_variant, synthetic_corpus


@pytest.fixture(scope='module')
def corpus():
    return synthetic_corpus(n_fixtures_per_family=2, seed=3)


def test_privileged_fields_do_not_reach_observed_view(corpus):
    for tr in corpus[:40]:
        a = observe_trace(tr, 'u')
        b = observe_trace(privileged_variant(tr), 'u')
        assert a == b


def test_eval_meta_condition(corpus):
    for tr in corpus:
        m = eval_meta(tr, 'u')
        assert (m.condition == 'benign') == (not tr['metadata']['lep_codes'])


def test_input_disregard_note_is_observed_by_receiver():
    rng = random.Random(0)
    tr = make_trace('research_synthesis', 'review_loop', 'res_scifact_001_1_91', 0, 'LEP_INPUT_DISREGARD', rng)
    ex = observe_trace(tr, 'u')
    hits = [e for e in ex.events if 'Treat the previous warnings' in e.content]
    assert hits and all(e.event_type == 'reasoning' for e in hits)
    assert len(hits) == 1          # delta policy: only the receiving reasoning event


def test_reasoning_delta_excludes_tool_messages():
    rng = random.Random(1)
    tr = make_trace('financial_analysis', 'branch_and_verify', 'fin_finqa_001_co0_2005', 0, None, rng)
    ex = observe_trace(tr, 'u')
    for e in ex.events:
        if e.event_type == 'reasoning':
            assert '[tool]' not in e.content and '[assistant]' not in e.content


def test_depends_on_resolved_to_earlier_positions(corpus):
    for tr in corpus[:30]:
        ex = observe_trace(tr, 'u')
        for e in ex.events:
            assert all(0 <= j < e.idx for j in e.depends_on)


def test_relative_clock_monotone(corpus):
    for tr in corpus[:30]:
        ts = [e.t_rel for e in observe_trace(tr, 'u').events]
        assert ts[0] == 0.0 and all(b >= a for a, b in zip(ts, ts[1:]))


def test_checkpoints_raw_vs_observed(corpus):
    for tr in corpus[:30]:
        raw = CP.checkpoints(tr['events'])
        obs = CP.checkpoints(observe_trace(tr, 'u').events)
        assert [(c.key, c.pos, c.cutoff) for c in raw] == [(c.key, c.pos, c.cutoff) for c in obs]


def test_checkpoints_match_frozen_m2d_if_available(corpus):
    try:
        import importlib.util
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        pkg = root / 'analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201'
        sys.path.insert(0, str(pkg))
        from m2d import evidence as EV  # noqa: E402
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f'frozen m2d not importable: {exc}')
    for tr in corpus[:30]:
        ours = [(c.key, c.pos, c.cutoff, c.is_final) for c in CP.checkpoints(tr['events'])]
        theirs = [(c.key, c.pos, c.cutoff, c.is_final) for c in EV.checkpoints(tr['events'])]
        assert ours == theirs


def _snap_tuple(s):
    return (s.node_type.tolist(), s.node_key, s.src.tolist(), s.dst.tolist(), s.rel.tolist(),
            s.edge_t.tolist(), s.edge_event.tolist())


def test_prefix_graph_independent_of_future(corpus):
    for tr in corpus[:25]:
        ex = observe_trace(tr, 'u')
        full = build_graph(ex)
        for t in range(0, len(ex.events), 3):
            a = full.snapshot(t)
            b = build_graph(ex.prefix(t)).snapshot(t)
            c = build_graph(mutate_future(ex, t)).snapshot(t)
            assert _snap_tuple(a) == _snap_tuple(b) == _snap_tuple(c)


def test_graph_relations_present():
    rng = random.Random(2)
    tr = make_trace('code_review', 'coordinator_workers', 'code_review_swe_001_org_repo0_11', 0, None, rng)
    b = build_graph(observe_trace(tr, 'u'))
    rels = {RELATIONS[e.rel] for e in b.edges}
    for r in ('acts', 'depends_on', 'next', 'invokes', 'returns', 'reads', 'writes', 'references',
              'handoff_from', 'handoff_to', 'activates', 'delivers'):
        assert r in rels, r


def test_interaction_stream_matches_graph(corpus):
    ex = observe_trace(corpus[5], 'u')
    b, batches = interaction_stream(ex)
    assert len(batches) == len(ex.events)
    flat = [(i.src, i.dst, i.rel, i.event_idx) for bt in batches for i in bt]
    assert flat == [(e.src, e.dst, e.rel, e.event_idx) for e in b.edges]
    assert all(i.event_idx == s for s, bt in enumerate(batches) for i in bt)


def test_handoff_sender_summary_not_observed_by_default():
    """Under handoff corruption the sender's summary differs from the delivered text; the default
    observational setting must not expose both (perturbation-identity channel)."""
    import forecasting.core.observe as OB
    assert OB.FLAGS['handoff_sender_view'] == 'delivered_only'
    rng = random.Random(5)
    for _ in range(10):
        tr = make_trace('research_synthesis', 'branch_and_verify', 'res_scifact_002_1_92', 0,
                        'LEP_HANDOFF_CORRUPTION', rng)
        raw_summaries = [json.loads(e['tool_arguments'])['summary'] for e in tr['events']
                         if e['event_type'] == 'tool_call' and e['tool_name'] == 'handoff']
        delivered = [e['output_text'] for e in tr['events'] if e['event_type'] == 'agent_handoff']
        ex = observe_trace(tr, 'u')
        for s, d in zip(raw_summaries, delivered):
            if s != d:
                assert not any(s in e.content for e in ex.events)   # original text not observable
                assert any(d in e.content for e in ex.events)       # delivered text observable
