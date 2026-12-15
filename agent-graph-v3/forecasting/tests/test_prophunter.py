"""PropHunter (TGN adapted to prefix-level forecasting).

Covers: training on synthetic data, the leakage contract (truncation, adversarial future,
privileged metadata), execution-local memory, the event-processing order (incl. the official
TGN one-batch lag), cutoff-bounded neighbour retrieval, checkpoint/resume, determinism, the
ablation switches, and numerical agreement of the core computations with the OFFICIAL TGN code
(github.com/twitter-research/tgn @ d55bbe6, imported from the local clone by explicit path).
"""
import dataclasses
import importlib
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from forecasting.core.content import HashingContentEncoder
from forecasting.core.graph import REL_ID, interaction_stream
from forecasting.core.leakage import check_prefix_invariance
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.core.schema import ForecastDataset, ObservedExecution, PredictionInstance
from forecasting.models.base import REGISTRY
from forecasting.models.graph_inputs import event_tensors, node_layout
from forecasting.models.prophunter import (PROPHUNTER_DEFAULTS, IdentityMessageFunction, MLPMessageFunction,
                                           PropHunter, TemporalAttentionLayer, TemporalNeighbourhood, TimeEncode,
                                           aggregate_messages, interaction_entries, memory_recurrence, memory_step,
                                           message_schedule, temporal_embedding)
from forecasting.synthetic import privileged_variant, synthetic_corpus
from forecasting.training.neural import TrainingInterrupted

torch.set_num_threads(4)

OFFICIAL_TGN = Path(os.environ.get('OFFICIAL_TGN', '/work/nvme/biha/kdhande_forecasting/official/tgn'))
OFFICIAL_REV = 'd55bbe678acabb9fc3879c408fd1f2e15919667c'
CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs'
SMALL = {'hidden_dim': 16, 'n_neighbors': 4, 'cat_dim': 4, 'content_proj_dim': 8, 'rel_dim': 4,
         'context_dim': 4, 'device': 'cpu'}


# ----------------------------------------------------------------------------- data helpers
def make_ds(traces, seed=0):
    rng = random.Random(seed)
    exs, inst = [], []
    for k, tr in enumerate(traces):
        uid = f'x{k:04d}'
        ex = observe_trace(tr, uid)
        m = eval_meta(tr, uid)
        y = int(m.condition == 'perturbed' and rng.random() < .7)
        ts = list(range(0, len(ex.events) - 1))
        exs.append(ex)
        inst += [PredictionInstance(uid, t, y, False, 'alarm' if y else 'neg_complete', weight=1 / len(ts)) for t in ts]
    return ForecastDataset(exs, inst)


@pytest.fixture(scope='module')
def data():
    c = synthetic_corpus(n_fixtures_per_family=1, seed=11, topologies=('branch_and_verify', 'coordinator_workers'))
    return make_ds(c[::2]), make_ds(c[1::2], seed=1), c


def untrained(tr, seed=0, enc=None, **cfg):
    """Featurizer fitted on train, randomly initialised network (no training)."""
    m = PropHunter({**SMALL, **cfg}, enc if enc is not None else HashingContentEncoder(16))
    m.featurizer.fit(tr.executions)
    torch.manual_seed(seed)
    m.module = m.build_module()
    m.module.eval()
    return m


def every(ex, k=3):
    return list(range(0, len(ex.events) - 1, k))


def replace_event(ex: ObservedExecution, i: int, **chg) -> ObservedExecution:
    evs = list(ex.events)
    evs[i] = dataclasses.replace(evs[i], **chg)
    return ObservedExecution(ex.uid, tuple(evs), ex.context)


def state(m, ex, cutoffs):
    arr = m.featurizer.transform(ex)
    p = m.plan(ex, arr, cutoffs)
    with torch.no_grad():
        out, st = m.module.forward_plans([p], [arr], torch.device('cpu'), return_state=True)
    return out[0], st, p


# ----------------------------------------------------------------------------- training
def test_registered():
    assert REGISTRY['prophunter'] is PropHunter


def test_fit_two_epochs_and_scores(data, tmp_path):
    tr, va, _ = data
    m = PropHunter({**SMALL, 'epochs': 2, 'patience': 5, 'run_dir': str(tmp_path / 'r')}, HashingContentEncoder(16))
    rep = m.fit(tr.model_view(), va.model_view())
    assert len(rep['history']) == 2 and np.isfinite(rep['best_val_selection_metric'])
    assert rep['n_parameters'] == sum(p.numel() for p in m.module.parameters()) > 0
    ex = va.executions[0]
    s = m.score_execution(ex, every(ex, 1))
    assert s.shape == (len(ex.events) - 1,) and np.all((s > 0) & (s < 1))


def test_handoff_level_is_same_readout(data):
    """Handoff-level risk = the event-level readout evaluated at handoff cutoffs (no second model)."""
    from forecasting.core.checkpoints import handoff_cutoffs
    tr, va, _ = data
    m = untrained(tr)
    ex = va.executions[3]
    hc = handoff_cutoffs(ex.events)
    full = m.score_execution(ex, every(ex, 1))
    np.testing.assert_allclose(m.score_execution(ex, hc), full[hc], atol=1e-6)


# ----------------------------------------------------------------------------- leakage contract
VARIANTS = [{}, {'n_layers': 2}, {'aggregator': 'last', 'message_function': 'mlp'},
            {'embedding_module': 'identity'}, {'use_memory': False}, {'drop_dependency_edges': True},
            {'relation_mode': 'untyped', 'use_time_encoding': False, 'time_mode': 'zero'}]


@pytest.mark.parametrize('cfg', VARIANTS, ids=lambda c: ','.join(f'{k}={v}' for k, v in c.items()) or 'default')
def test_prefix_invariance_truncation_and_adversarial_future(data, cfg):
    tr, va, _ = data
    m = untrained(tr, **cfg)
    for ex in (va.executions[0], va.executions[5]):
        check_prefix_invariance(m.score_execution, ex, every(ex, 4), atol=1e-6)


def test_privileged_metadata_invariance(data):
    tr, _, c = data
    m = untrained(tr)
    for t in c[:6]:
        a = m.score_execution(observe_trace(t, 'u'), [3, 7, 20])
        b = m.score_execution(observe_trace(privileged_variant(t), 'u'), [3, 7, 20])
        np.testing.assert_array_equal(a, b)


# ----------------------------------------------------------------------------- execution-local memory
def test_memory_isolation_across_executions(data):
    tr, va, _ = data
    m = untrained(tr)
    A, B = va.executions[0], va.executions[4]
    cb = every(B, 2)
    b_alone = m.score_execution(B, cb)
    m.score_execution(A, every(A, 2))
    np.testing.assert_array_equal(m.score_execution(B, cb), b_alone)       # A then B == B alone
    # lock-step batch (block-diagonal memory) == separate executions, in either order
    dev = torch.device('cpu')
    ca = every(A, 2)
    with torch.no_grad():
        arrs = [m.featurizer.transform(x) for x in (A, B)]
        sep = [m.forward_execution(m.module, x, a, torch.as_tensor(c), dev) for x, a, c in zip((A, B), arrs, (ca, cb))]
        for order in ((0, 1), (1, 0)):
            xs = [(A, B)[i] for i in order]
            res = m.forward_batch(m.module, xs, [arrs[i] for i in order], [torch.as_tensor((ca, cb)[i]) for i in order], dev)
            for i, r in zip(order, res):
                np.testing.assert_allclose(r.numpy(), sep[i].numpy(), atol=1e-6)


# ----------------------------------------------------------------------------- processing order
def reference_memory(m, ex, t):
    """Independent, naive TGN memory after events 0..t, rebuilt from scratch on ex.prefix(t) with
    per-node python bookkeeping (no plan / schedule / neighbour code of the model)."""
    net = m.module
    cfg = m.config
    pre = ex.prefix(t)
    arr = m.featurizer.transform(pre)
    b, batches = interaction_stream(pre)
    lay = node_layout(b, pre, m.featurizer)
    V = net.encoder.nodes(lay, event_tensors(arr, t + 1, torch.device('cpu')))
    EV = V[torch.as_tensor(lay.event_node)]
    mem, last = {}, {}
    get = lambda n: mem.get(n, torch.zeros(net.d))      # noqa: E731
    for s, batch in enumerate(batches):
        ts = float(arr.t_rel[s])
        src_msgs, dst_msgs = [], []
        for it in batch:
            if cfg['drop_dependency_edges'] and it.rel == REL_ID['depends_on']:
                continue
            r_out, r_in = 2 * it.rel, 2 * it.rel + 1
            if cfg['relation_mode'] == 'untyped':
                r_out, r_in = 0, 1
            e_out = torch.cat([net.rel_emb.weight[r_out], EV[s]])
            e_in = torch.cat([net.rel_emb.weight[r_in], EV[s]])
            ph = lambda n: net.phi(torch.tensor([ts - last.get(n, 0.0)], dtype=torch.float32))[0]   # noqa: E731
            src_msgs.append((it.src, torch.cat([get(it.src), get(it.dst), e_out, ph(it.src)])))
            dst_msgs.append((it.dst, torch.cat([get(it.dst), get(it.src), e_in, ph(it.dst)])))
        msgs = {}
        for n, raw in src_msgs + dst_msgs:
            msgs.setdefault(n, []).append(net.message_function(raw.unsqueeze(0))[0])
        new = {}
        for n in sorted(msgs):
            agg = msgs[n][-1] if cfg['aggregator'] == 'last' else torch.stack(msgs[n]).mean(0)
            new[n] = net.memory_updater(agg.unsqueeze(0), get(n).unsqueeze(0))[0]
        for n, v in new.items():
            mem[n] = v
            last[n] = ts
    return mem, len(b.node_type)


@pytest.mark.parametrize('cfg', [{'aggregator': 'mean'}, {'aggregator': 'last', 'message_function': 'mlp'},
                                 {'drop_dependency_edges': True, 'relation_mode': 'untyped'}])
def test_incremental_memory_equals_naive_rebuild(data, cfg):
    """Memory read at cutoff t (one incremental pass) == naive from-scratch TGN on the prefix x[:t+1]."""
    tr, va, _ = data
    m = untrained(tr, **cfg)
    ex = va.executions[2]
    cut = [0, 1, 5, 12, 25, len(ex.events) - 2]
    _, st, _ = state(m, ex, cut)
    with torch.no_grad():
        for i, t in enumerate(cut):
            ref, n_t = reference_memory(m, ex, t)
            got = st['snapshots'][i]
            for node in range(n_t):
                exp = ref.get(node, torch.zeros(m.module.d))
                torch.testing.assert_close(got[node], exp, atol=1e-5, rtol=1e-5)


def test_each_event_processed_once(data):
    """Incremental: scoring C cutoffs runs the GRU once per event up to max(C), not C times."""
    tr, va, _ = data
    m = untrained(tr)
    ex = va.executions[1]
    calls = []
    h = m.module.memory_updater.register_forward_hook(lambda *a: calls.append(1))
    m.score_execution(ex, every(ex, 1))
    h.remove()
    assert len(calls) == len(ex.events) - 1        # events 0 .. T-2 (every event creates >= 1 interaction)


def test_score_at_t_includes_event_t_excludes_event_t_plus_1(data):
    tr, va, _ = data
    m = untrained(tr)
    ex = va.executions[0]
    t = 15
    base = m.score_execution(ex, [t - 1, t, t + 1])
    ex_t = replace_event(ex, t, content='entirely different observed content at t ' * 3, tool_error=True)
    mod = m.score_execution(ex_t, [t - 1, t, t + 1])
    assert mod[0] == base[0]                        # past cutoff unaffected
    assert abs(mod[1] - base[1]) > 1e-7             # event t enters the score at t
    ex_t1 = replace_event(ex, t + 1, content='changed future content ' * 5, tool_error=True)
    # same cutoff set -> bitwise identical (different cutoff sets change batched GEMM shapes, so
    # scores may then differ by float rounding only, ~1e-7; core.leakage checks use atol=1e-6)
    np.testing.assert_array_equal(m.score_execution(ex_t1, [t - 1, t]), m.score_execution(ex, [t - 1, t]))
    # ... and event t enters the MEMORY read at t (not only the embedding of the event node)
    _, s0, _ = state(m, ex, [t])
    _, s1, _ = state(m, ex_t, [t])
    assert not torch.allclose(s0['snapshots'][0], s1['snapshots'][0])


def test_official_previous_batch_convention_lags_one_event(data):
    """Official TGN (memory_update_at_start=True) applies batch-s messages only at the start of
    batch s+1, so the memory read at cutoff s would equal OUR memory at s-1 and ignore event s.
    PropHunter reads memory after batch s (event s is input, not a prediction target)."""
    tr, va, _ = data
    m = untrained(tr)
    lag = untrained(tr, memory_update_at_start=True)
    lag.module.load_state_dict(m.module.state_dict())
    ex = va.executions[0]
    cut = list(range(0, 30))
    _, ours, _ = state(m, ex, cut)
    _, theirs, _ = state(lag, ex, cut)
    assert torch.count_nonzero(theirs['snapshots'][0]) == 0          # nothing applied before batch 0
    for s in cut[1:]:
        torch.testing.assert_close(theirs['snapshots'][s], ours['snapshots'][s - 1], atol=0, rtol=0)
    # under the lag, changing event t leaves the memory read at t untouched
    t = 15
    ex_t = replace_event(ex, t, content='entirely different observed content', tool_error=True)
    _, lt, _ = state(lag, ex_t, [t])
    _, l0, _ = state(lag, ex, [t])
    torch.testing.assert_close(lt['snapshots'][0], l0['snapshots'][0], atol=0, rtol=0)


# ----------------------------------------------------------------------------- neighbour retrieval
def test_neighbour_retrieval_cutoff_bounded(data):
    tr, va, _ = data
    m = untrained(tr)
    ex = va.executions[3]
    T = len(ex.events) - 1
    arr = m.featurizer.transform(ex)
    full = m.plan(ex, arr, [T])
    nb = TemporalNeighbourhood(full.e_owner, full.e_step, full.n_nodes)
    rng = np.random.RandomState(0)
    K = 5
    for _ in range(300):
        s = int(rng.randint(0, T + 1))
        node = int(rng.randint(0, full.node_first.searchsorted(s, side='right')))
        ent, valid = nb.query(np.asarray([node]), np.asarray([s]), K)
        brute = [e for e in range(len(full.e_owner)) if full.e_owner[e] == node and full.e_step[e] <= s][-K:]
        got = list(ent[0][valid[0]])
        assert got == brute                                      # K most recent, chronological
        assert all(full.e_step[e] <= s for e in got)             # bound: event index <= s
        assert valid[0].sum() == len(brute) and (not valid[0].any() or valid[0][-1])   # left padding
        if (full.e_owner[full.e_step == s] == node).any():
            assert full.e_step[got[-1]] == s                     # event s itself is included
    # identical neighbourhoods from the full plan and from the plan of the truncated prefix
    for s in (4, 17, 30):
        pre = m.plan(ex.prefix(s), m.featurizer.transform(ex.prefix(s)), [s])
        nbp = TemporalNeighbourhood(pre.e_owner, pre.e_step, pre.n_nodes)
        nodes = np.arange(pre.n_nodes)
        e1, v1 = nb.query(nodes, np.full(len(nodes), s), K)
        e2, v2 = nbp.query(nodes, np.full(len(nodes), s), K)
        np.testing.assert_array_equal(v1, v2)
        for f in ('e_other', 'e_reldir', 'e_step'):
            np.testing.assert_array_equal(getattr(full, f)[e1][v1], getattr(pre, f)[e2][v2])


# ----------------------------------------------------------------------------- persistence / determinism
def test_save_load_roundtrip(data, tmp_path):
    tr, va, _ = data
    enc = HashingContentEncoder(16)
    m = PropHunter({**SMALL, 'epochs': 1}, enc)
    m.fit(tr, va)
    m.save(tmp_path / 'm')
    m2 = PropHunter.load(tmp_path / 'm', enc)
    ex = va.executions[1]
    np.testing.assert_array_equal(m.score_execution(ex, [2, 5, 30]), m2.score_execution(ex, [2, 5, 30]))
    with pytest.raises(ValueError):
        PropHunter.load(tmp_path / 'm', HashingContentEncoder(32))


def test_interrupt_and_resume_equals_uninterrupted(data, tmp_path):
    tr, va, _ = data
    enc = HashingContentEncoder(16)
    cfg = {**SMALL, 'epochs': 3, 'patience': 99, 'seed': 3}
    full = PropHunter({**cfg, 'run_dir': str(tmp_path / 'full')}, enc)
    full.fit(tr, va)

    class StopAfter(PropHunter):
        calls = 0

        def forward_execution(self, *a, **k):
            StopAfter.calls += 1
            # stop requested during epoch 0's last validation call -> detected before the first
            # minibatch of epoch 1 (an epoch boundary; a MID-epoch stop is not exactly resumable
            # with the shared trainer -- see docs/PROPHUNTER_SPEC.md section 14)
            if StopAfter.calls == len(tr.executions) + len(va.executions):
                self.request_stop()
            return super().forward_execution(*a, **k)

    part = StopAfter({**cfg, 'run_dir': str(tmp_path / 'part')}, enc)
    with pytest.raises(TrainingInterrupted):
        part.fit(tr, va)
    res = PropHunter({**cfg, 'resume': True, 'run_dir': str(tmp_path / 'part')}, enc)
    res.fit(tr, va)
    ex = va.executions[2]
    np.testing.assert_allclose(full.score_execution(ex, [1, 4, 9, 33]), res.score_execution(ex, [1, 4, 9, 33]),
                               atol=1e-5)


def test_determinism(data):
    """Same seed -> bitwise-identical model under torch's deterministic mode (every op of the
    PropHunter forward/backward has a deterministic CPU implementation: none raises).  Without it,
    multi-threaded CPU kernels reorder float sums and two runs differ at the ~1e-6 level."""
    tr, va, _ = data
    enc = HashingContentEncoder(16)
    ex = va.executions[4]

    def run(seed):
        m = PropHunter({**SMALL, 'epochs': 1, 'seed': seed}, enc)
        m.fit(tr, va)
        s = m.score_execution(ex, every(ex, 2))
        np.testing.assert_array_equal(s, m.score_execution(ex, every(ex, 2)))   # repeat scoring
        return s

    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        r0, r1, r2 = run(5), run(5), run(6)
    finally:
        torch.use_deterministic_algorithms(prev)
    np.testing.assert_array_equal(r0, r1)
    assert not np.array_equal(r0, r2)
    np.testing.assert_allclose(run(5), r0, atol=1e-4)


def test_bf16_autocast_forward(data):
    tr, va, _ = data
    m = untrained(tr)
    ex = va.executions[0]
    arr = m.featurizer.transform(ex)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        lo = m.forward_execution(m.module, ex, arr, torch.as_tensor(every(ex)), torch.device('cpu'))
    with torch.no_grad():
        hi = m.forward_execution(m.module, ex, arr, torch.as_tensor(every(ex)), torch.device('cpu'))
    assert lo.dtype == torch.float32 and torch.isfinite(lo).all()
    assert (lo - hi).abs().max() < 0.1


# ----------------------------------------------------------------------------- ablations
ABLATIONS = {   # file -> keys it may change relative to the base config
    'no_memory': {'use_memory'},
    'no_temporal_neighbourhood': {'embedding_module'},
    'no_time_encoding': {'use_time_encoding'},
    'no_temporal_scalars': {'time_mode'},
    'no_temporal_information': {'use_time_encoding', 'time_mode'},
    'no_relation_types': {'relation_mode'},
    'no_content': {'content_mode'},
    'no_telemetry': {'telemetry_mode'},
    'no_dependency_edges': {'drop_dependency_edges'},
    'no_dependency_information': {'drop_dependency_edges', 'dependency_mode'},
}


def load_cfg(path):
    return yaml.safe_load(Path(path).read_text())


def test_config_files_consistent():
    from forecasting.training.neural import NEURAL_DEFAULTS
    base = load_cfg(CONFIG_DIR / 'prophunter.yaml')
    assert base['method'] == 'prophunter'
    assert set(base['model']) == set(PROPHUNTER_DEFAULTS)
    assert set(base['trainer']) <= set(NEURAL_DEFAULTS) and not set(base['trainer']) & set(base['model'])
    assert {k: v for k, v in base['model'].items()} == PROPHUNTER_DEFAULTS
    from forecasting.models.prophunter import EXCLUDED_CELLS
    from forecasting.training.hpo import NEURAL_N_TRIALS, excluded_by, space_dimensions
    hpo = base['hpo']
    assert hpo['n_trials'] == NEURAL_N_TRIALS == 8 and hpo['max_epochs'] == base['trainer']['epochs']
    space = hpo['space']
    assert set(space['default']) == set(space_dimensions(space))
    assert set(space_dimensions(space)) <= set(base['model']) | set(base['trainer'])
    assert space['exclude'] == [dict(c) for c in EXCLUDED_CELLS]          # D5, mirrored by the model
    assert excluded_by(space['default'], space) is None
    files = sorted(p.stem for p in (CONFIG_DIR / 'prophunter_ablations').glob('*.yaml'))
    assert files == sorted(ABLATIONS) == sorted(base['ablations'])
    for name, keys in ABLATIONS.items():
        ab = load_cfg(CONFIG_DIR / 'prophunter_ablations' / f'{name}.yaml')
        assert ab['method'] == 'prophunter' and ab['ablation'] == name
        assert ab['overrides'] == base['ablations'][name]
        assert set(ab['overrides']) == keys, name
        assert not (set(ab['overrides']) & set(space)), 'an ablation must not change a tuned hyperparameter'
    # the HPO space samples valid configurations (none in the D5 cell, which PropHunter refuses)
    from forecasting.training.hpo import sample_configs
    for c in sample_configs(space, hpo['n_trials'], hpo['seed']):
        PropHunter({**base['trainer'], **base['model'], **c})
    for c in sample_configs(space, 200, 1):
        assert (c['aggregator'], c['message_function']) != ('mean', 'mlp')


# ----------------------------------------------------------------------------- D5: dropped TGN cell
def test_mean_mlp_cell_is_refused_at_construction(data):
    """Author decision D5: aggregator=mean with message_function=mlp is not a PropHunter cell; the
    forecaster AND the bare module refuse it (trials, ablations, manual configs)."""
    from forecasting.models.prophunter import ALLOWED_CELLS, PropHunterNet, check_tgn_cell
    from forecasting.models.graph_inputs import featurizer_dims
    with pytest.raises(ValueError, match='D5'):
        PropHunter({**SMALL, 'aggregator': 'mean', 'message_function': 'mlp'})
    with pytest.raises(ValueError, match='D5'):
        PropHunter({**SMALL, 'message_function': 'mlp'})          # default aggregator is mean
    tr, _, _ = data
    m = untrained(tr)
    with pytest.raises(ValueError, match='D5'):
        PropHunterNet(featurizer_dims(m.featurizer), {**m.config, 'message_function': 'mlp'})
    for agg, msg in ALLOWED_CELLS:                                 # the three faithful cells build
        check_tgn_cell({'aggregator': agg, 'message_function': msg})
        untrained(tr, aggregator=agg, message_function=msg)
    # every ablation applied at any allowed selected cell stays allowed
    for name, ov in ablation_cfgs().items():
        assert not {'aggregator', 'message_function'} & set(ov), name


def test_remaining_cells_are_order_invariant():
    """In the three remaining cells the paper order (message function, then aggregation) and the
    official order (aggregation of raw messages, then message function) give the same aggregate,
    so PropHunter equals both TGN readings; mean + MLP (dropped, D5) is the only cell where they
    differ.  Several receivers, unequal message counts, MLP with nonzero biases."""
    torch.manual_seed(5)
    raw = torch.randn(9, 12)
    pos = torch.tensor([0, 1, 0, 2, 1, 0, 2, 2, 1])               # receiver slot of each message
    last = torch.tensor([5, 8, 7])                                # each receiver's last message
    funcs = {'identity': IdentityMessageFunction(), 'mlp': MLPMessageFunction(12, 5)}
    for agg in ('last', 'mean'):
        for name, f in funcs.items():
            paper = aggregate_messages(f(raw), pos, 3, last, agg)            # PropHunter (memory_step)
            official = f(aggregate_messages(raw, pos, 3, last, agg))         # tgn.py update_memory
            if (agg, name) == ('mean', 'mlp'):
                assert not torch.allclose(paper, official, atol=1e-4)
            else:
                torch.testing.assert_close(paper, official, rtol=1e-6, atol=1e-6)


def ablation_cfgs():
    return {n: load_cfg(CONFIG_DIR / 'prophunter_ablations' / f'{n}.yaml')['overrides'] for n in ABLATIONS}


def test_ablations_preserve_parameter_count(data):
    tr, _, _ = data
    n0 = sum(p.numel() for p in untrained(tr).module.parameters())
    for name, ov in ablation_cfgs().items():
        assert sum(p.numel() for p in untrained(tr, **ov).module.parameters()) == n0, name


def grads(m, ex):
    m.module.train()
    for mod in m.module.modules():
        if isinstance(mod, nn.Dropout) or isinstance(mod, nn.MultiheadAttention):
            mod.eval()
    m.module.zero_grad(set_to_none=True)
    arr = m.featurizer.transform(ex)
    out = m.forward_execution(m.module, ex, arr, torch.as_tensor(every(ex, 1)), torch.device('cpu'))
    out.sum().backward()
    return {k: (p.grad.abs().sum().item() if p.grad is not None else 0.0) for k, p in m.module.named_parameters()}


def test_ablation_switches_touch_only_intended_parameters(data):
    """Which parameter groups receive gradient under each model-side ablation."""
    tr, va, _ = data
    ex = va.executions[0]
    g0 = grads(untrained(tr), ex)
    groups = {'memory': ('memory_updater.', 'message_function.'), 'time': ('time_encoder.',),
              'attention': ('attention_models.',)}

    def active(g, pre):
        return sum(v for k, v in g.items() if k.startswith(pre)) > 0

    assert all(active(g0, p) for ps in groups.values() for p in ps if p != 'message_function.')
    cfgs = ablation_cfgs()
    g = grads(untrained(tr, **cfgs['no_memory']), ex)
    assert not active(g, 'memory_updater.') and active(g, 'attention_models.') and active(g, 'time_encoder.')
    g = grads(untrained(tr, **cfgs['no_time_encoding']), ex)
    assert not active(g, 'time_encoder.') and active(g, 'memory_updater.') and active(g, 'attention_models.')
    g = grads(untrained(tr, **cfgs['no_temporal_neighbourhood']), ex)
    assert not active(g, 'attention_models.') and active(g, 'memory_updater.') and active(g, 'time_encoder.')
    # untyped relations: only rows 0 (out) / 1 (in) of the relation table are used
    m = untrained(tr, **cfgs['no_relation_types'])
    grads(m, ex)
    rg = m.module.rel_emb.weight.grad.abs().sum(1)
    assert rg[:2].min() > 0 and rg[2:].max() == 0
    m = untrained(tr)
    grads(m, ex)
    assert (m.module.rel_emb.weight.grad.abs().sum(1) > 0).sum() > 2


def test_ablation_inputs(data):
    """Input-side ablations change exactly the intended inputs."""
    tr, va, _ = data
    ex = va.executions[0]
    cfgs = ablation_cfgs()
    T = len(ex.events) - 2
    # content: scores invariant to every event's content
    m = untrained(tr, **cfgs['no_content'])
    ex_c = ObservedExecution(ex.uid, tuple(dataclasses.replace(e, content=e.content[::-1])   # same length
                                           for e in ex.events), ex.context)
    np.testing.assert_array_equal(m.score_execution(ex, every(ex)), m.score_execution(ex_c, every(ex)))
    d = untrained(tr)
    assert not np.array_equal(d.score_execution(ex, every(ex)), d.score_execution(ex_c, every(ex)))
    # telemetry: scalar block zeroed, everything else unchanged
    a0 = d.featurizer.transform(ex)
    m = untrained(tr, **cfgs['no_telemetry'])
    a1 = m.featurizer.transform(ex)
    assert not a1.scalars.any() and a0.scalars.any()
    np.testing.assert_array_equal(a0.content, a1.content)
    np.testing.assert_array_equal(a0.time, a1.time)
    # time: scores invariant to every timestamp (time scalars, Delta t, phi)
    m = untrained(tr, **cfgs['no_temporal_information'])
    rng = np.random.RandomState(1)
    newt = np.cumsum(rng.uniform(0, 50, len(ex.events)))
    ex_t = ObservedExecution(ex.uid, tuple(dataclasses.replace(e, t_rel=float(x)) for e, x in zip(ex.events, newt)),
                             ex.context)
    np.testing.assert_array_equal(m.score_execution(ex, every(ex)), m.score_execution(ex_t, every(ex)))
    assert not np.array_equal(d.score_execution(ex, every(ex)), d.score_execution(ex_t, every(ex)))
    # dependency edges: plan = default plan minus depends_on entries (same order); with telemetry
    # zeroed as well (the featurizer counts dependencies), scores ignore depends_on entirely
    arr = d.featurizer.transform(ex)
    pd, pn = d.plan(ex, arr, [T]), untrained(tr, **cfgs['no_dependency_edges']).plan(ex, arr, [T])
    keep = pd.e_reldir // 2 != REL_ID['depends_on']
    assert (~keep).any() and not (pn.e_reldir // 2 == REL_ID['depends_on']).any()
    for f in ('e_owner', 'e_other', 'e_reldir', 'e_step'):
        np.testing.assert_array_equal(getattr(pd, f)[keep], getattr(pn, f))
    m = untrained(tr, **cfgs['no_dependency_edges'], telemetry_mode='zero')
    ex_d = ObservedExecution(ex.uid, tuple(dataclasses.replace(e, depends_on=tuple(range(max(0, e.idx - 3), e.idx)))
                                           for e in ex.events), ex.context)
    np.testing.assert_array_equal(m.score_execution(ex, every(ex)), m.score_execution(ex_d, every(ex)))
    # no memory: snapshots absent, scores invariant to the memory modules' parameters
    m = untrained(tr, **cfgs['no_memory'])
    s0 = m.score_execution(ex, every(ex))
    with torch.no_grad():
        for p in m.module.memory_updater.parameters():
            p.add_(1.0)
    np.testing.assert_array_equal(s0, m.score_execution(ex, every(ex)))
    assert state(m, ex, [5])[1]['snapshots'] is None


# ----------------------------------------------------------------------------- official TGN comparison
@pytest.fixture(scope='module')
def official():
    """Official TGN modules imported from the clone by explicit path, isolated in sys.modules
    (its top-level package names 'utils', 'model', 'modules' are generic)."""
    if not (OFFICIAL_TGN / 'model' / 'tgn.py').exists():
        pytest.skip(f'official TGN clone not found at {OFFICIAL_TGN}')
    try:
        rev = subprocess.run(['git', '-C', str(OFFICIAL_TGN), 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, timeout=30).stdout.strip()
    except Exception:  # pragma: no cover
        rev = ''
    if rev:
        assert rev == OFFICIAL_REV, f'official TGN clone at {rev}, expected {OFFICIAL_REV}'
    names = ('utils', 'model', 'modules')
    saved = {k: v for k, v in sys.modules.items() if k.split('.')[0] in names}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(OFFICIAL_TGN))
    try:
        mods = {n: importlib.import_module(n) for n in (
            'model.tgn', 'model.time_encoding', 'model.temporal_attention', 'modules.memory',
            'modules.memory_updater', 'modules.message_aggregator', 'modules.message_function', 'utils.utils')}
    finally:
        sys.path.remove(str(OFFICIAL_TGN))
        for k in [k for k in sys.modules if k.split('.')[0] in names]:
            del sys.modules[k]
        sys.modules.update(saved)
    return mods


def test_official_time_encoding(official):
    torch.manual_seed(0)
    mine = TimeEncode(12)
    off = official['model.time_encoding'].TimeEncode(12)
    torch.testing.assert_close(off.w.weight, mine.w.weight, atol=0, rtol=0)     # identical init
    with torch.no_grad():
        mine.w.weight.mul_(1.3).add_(0.01)
        mine.w.bias.normal_()
    off.load_state_dict(mine.state_dict())
    t = torch.rand(7, 5) * 1000
    torch.testing.assert_close(mine(t), off(t), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('mode', ['last', 'mean'])
def test_official_message_aggregation(official, mode):
    """Official aggregators over per-node message lists (sources stored first, then destinations)
    vs PropHunter's schedule (interaction_entries + message_schedule) + aggregate_messages."""
    agg_mod = official['modules.message_aggregator']
    off = (agg_mod.LastMessageAggregator if mode == 'last' else agg_mod.MeanMessageAggregator)('cpu')
    rng = np.random.RandomState(3)
    n_nodes, D = 7, 5
    src = rng.randint(0, n_nodes, 9)
    dst = (src + rng.randint(1, n_nodes, 9)) % n_nodes
    e = interaction_entries(src, dst, np.zeros(9, np.int64), np.zeros(9, np.int64), np.zeros(1), n_nodes)
    sched = message_schedule(e['owner'], e['step'], np.zeros(len(e['owner']), np.int64), e['mrank'], n_nodes, 1)
    msg_entry = torch.randn(len(e['owner']), D)          # message of every entry
    # official: dict node -> [(msg, t)], sources first (in order), then destinations
    store = {}
    for k in range(9):
        store.setdefault(src[k], []).append((msg_entry[2 * k], torch.tensor(1.0)))
    for k in range(9):
        store.setdefault(dst[k], []).append((msg_entry[2 * k + 1], torch.tensor(1.0)))
    ids, msgs, _ = off.aggregate(np.concatenate([src, dst]), store)
    mine = aggregate_messages(msg_entry[torch.as_tensor(sched.order)], torch.as_tensor(sched.m_pos),
                              len(sched.r_node), torch.as_tensor(sched.r_last), mode)
    assert list(ids) == list(sched.r_node)
    torch.testing.assert_close(mine, msgs, atol=1e-6, rtol=1e-6)


def test_official_mlp_message_function(official):
    off = official['modules.message_function'].MLPMessageFunction(20, 7)
    mine = MLPMessageFunction(20, 7)
    off.mlp.load_state_dict(mine.mlp.state_dict())          # official: self.mlp = self.layers = Sequential
    x = torch.randn(6, 20)
    torch.testing.assert_close(mine(x), off.compute_message(x), atol=1e-6, rtol=1e-6)
    assert official['modules.message_function'].IdentityMessageFunction().compute_message(x) is x
    assert IdentityMessageFunction()(x) is x


def test_official_gru_memory_update(official):
    """Official Memory + GRUMemoryUpdater.update_memory vs PropHunter memory_step (aggregation 'last',
    message = the precomputed message carried in the edge-feature slot)."""
    om = official['modules.memory']
    ou = official['modules.memory_updater']
    n, d, md = 6, 5, 4
    mem = om.Memory(n_nodes=n, memory_dimension=d, input_dimension=md, message_dimension=md)
    upd = ou.GRUMemoryUpdater(mem, md, d, 'cpu')
    gru = nn.GRUCell(md, d)
    upd.memory_updater.load_state_dict(gru.state_dict())
    S0 = torch.randn(n, d)
    mem.memory.data = S0.clone()
    ids = [1, 3, 4]
    msgs = torch.randn(3, md)
    upd.update_memory(ids, msgs, timestamps=torch.tensor([2.0, 2.0, 2.0]))

    class TakeEdge(nn.Module):
        def forward(self, raw):
            return raw[:, 2 * d:]

    S1 = memory_step(S0, torch.as_tensor(ids), torch.as_tensor([0, 0, 0]), msgs, torch.zeros(3, 0),
                     torch.as_tensor(ids), torch.arange(3), torch.arange(3), TakeEdge(), gru, 'last')
    torch.testing.assert_close(S1, mem.memory.data, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mem.last_update.data[ids], torch.tensor([2.0, 2.0, 2.0]))


def test_official_temporal_attention_layer(official):
    torch.manual_seed(1)
    B, K, d, de, dt = 6, 4, 8, 5, 6
    mine = TemporalAttentionLayer(d, d, de, dt, d, n_head=2, dropout=0.1).eval()
    off = official['model.temporal_attention'].TemporalAttentionLayer(
        n_node_features=d, n_neighbors_features=d, n_edge_features=de, time_dim=dt, output_dimension=d,
        n_head=2, dropout=0.1).eval()
    off.load_state_dict(mine.state_dict())
    src, src_t = torch.randn(B, d), torch.randn(B, 1, dt)
    nbr, nbr_t, ef = torch.randn(B, K, d), torch.randn(B, K, dt), torch.randn(B, K, de)
    mask = torch.zeros(B, K, dtype=torch.bool)
    mask[1, :2] = True
    mask[3] = True                       # node without neighbours
    mask[5, :3] = True
    with torch.no_grad():
        a, wa = mine(src, src_t, nbr, nbr_t, ef, mask)
        b, wb = off(src, src_t, nbr, nbr_t, ef, mask.clone())
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(wa, wb, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('agg', ['last', 'mean'])
def test_official_tgn_end_to_end_memory_and_embedding(official, agg):
    """Official TGN (identity message, GRU memory, update-at-start, 1-layer graph attention, most-
    recent neighbours) on a small synthetic interaction stream vs PropHunter's recurrence
    (interaction_entries, message_schedule, memory_recurrence) and embedding (TemporalNeighbourhood,
    temporal_embedding) on the same stream.  Official embeddings at batch b use the memory after
    batches <= b-1 and neighbours strictly before t_b, i.e. PropHunter's quantities at step b-1
    queried at time t_b (the one-batch lag that PropHunter removes for forecasting)."""
    torch.manual_seed(2)
    rng = np.random.RandomState(2)
    tgn_mod, uu = official['model.tgn'], official['utils.utils']
    n_real, d, de, K, n_batches = 7, 8, 6, 3, 8
    n_nodes = n_real + 1                                   # official: node 0 = padding
    src, dst, bidx, times = [], [], [], []
    tb = np.cumsum(rng.uniform(0.5, 3.0, n_batches))
    for b in range(n_batches):
        for _ in range(rng.randint(1, 4)):
            s = rng.randint(1, n_nodes)
            dd = rng.randint(1, n_nodes - 1)
            dd = dd + (dd >= s)
            src.append(s), dst.append(dd), bidx.append(b), times.append(tb[b])
    src, dst, bidx, times = map(np.asarray, (src, dst, bidx, times))
    n_e = len(src)
    eids = np.arange(1, n_e + 1)                           # official: edge 0 = padding
    node_feats = rng.randn(n_nodes, d).astype(np.float32)
    edge_feats = np.concatenate([np.zeros((1, de)), rng.randn(n_e, de)]).astype(np.float32)
    adj = [[] for _ in range(n_nodes)]
    for s, dd, ei, t in zip(src, dst, eids, times):
        adj[s].append((dd, ei, t))
        adj[dd].append((s, ei, t))
    off = tgn_mod.TGN(uu.NeighborFinder(adj, uniform=False), node_feats, edge_feats, 'cpu', n_layers=1, n_heads=2,
                      dropout=0.1, use_memory=True, memory_update_at_start=True, memory_dimension=d,
                      embedding_module_type='graph_attention', message_function='identity', aggregator_type=agg,
                      memory_updater_type='gru', n_neighbors=K).eval()
    # PropHunter components, weights copied into the official model
    time_enc = TimeEncode(d)
    gru = nn.GRUCell(2 * d + de + d, d)
    attn = TemporalAttentionLayer(d, d, de, d, d, n_head=2, dropout=0.1).eval()
    with torch.no_grad():
        time_enc.w.weight.mul_(torch.linspace(1, 50, d).unsqueeze(1))
    off.time_encoder.load_state_dict(time_enc.state_dict())
    off.memory_updater.memory_updater.load_state_dict(gru.state_dict())
    off.embedding_module.attention_models[0].load_state_dict(attn.state_dict())
    # PropHunter pipeline on the same stream
    e = interaction_entries(src, dst, np.zeros(n_e, np.int64), bidx, tb, n_nodes)
    sched = message_schedule(e['owner'], e['step'], np.zeros(len(e['owner']), np.int64), e['mrank'], n_nodes, n_batches)
    EF = torch.as_tensor(edge_feats[eids[np.arange(2 * n_e) // 2]])
    with torch.no_grad():
        PHI = time_enc(torch.as_tensor(e['dt'], dtype=torch.float32))
        snaps = memory_recurrence(sched, e['owner'], e['other'], EF, PHI, n_nodes, d, range(n_batches),
                                  IdentityMessageFunction(), gru, agg, True, torch.device('cpu'))
        final = memory_recurrence(sched, e['owner'], e['other'], EF, PHI, n_nodes, d, [n_batches - 1],
                                  IdentityMessageFunction(), gru, agg, False, torch.device('cpu'))[0]
    SN = torch.stack(snaps)
    V = torch.as_tensor(node_feats)
    nbhd = TemporalNeighbourhood(e['owner'], e['step'], n_nodes)
    e_time = torch.as_tensor(tb[e['step']], dtype=torch.float32)
    off.memory.__init_memory__()
    for b in range(n_batches):
        sel = bidx == b
        with torch.no_grad():
            mem_b, _ = off.get_updated_memory(list(range(n_nodes)), off.memory.messages)
        torch.testing.assert_close(SN[b], mem_b, atol=1e-5, rtol=1e-5)
        negs = rng.randint(1, n_nodes, sel.sum())
        with torch.no_grad():
            zs, zd, zn = off.compute_temporal_embeddings(src[sel], dst[sel], negs, times[sel], eids[sel], K)
            nodes = np.concatenate([src[sel], dst[sel], negs])
            B = len(nodes)
            Z = temporal_embedding(nn.ModuleList([attn]), time_enc, lambda sn, nd: SN[torch.as_tensor(sn), torch.as_tensor(nd)] + V[torch.as_tensor(nd)],
                                   lambda ent: EF[torch.as_tensor(ent)], nbhd, e['other'], e_time,
                                   np.full(B, b), nodes, np.full(B, b - 1), torch.full((B,), float(tb[b])), 1, K)
        torch.testing.assert_close(Z, torch.cat([zs, zd, zn]), atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        mem_end, last_end = off.get_updated_memory(list(range(n_nodes)), off.memory.messages)
    torch.testing.assert_close(final, mem_end, atol=1e-5, rtol=1e-5)
