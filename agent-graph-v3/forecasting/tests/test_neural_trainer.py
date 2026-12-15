"""Shared neural trainer: training loop, prefix contract, checkpoint/resume, save/load."""
import random

import numpy as np
import pytest
import torch
import torch.nn as nn

from forecasting.core.content import HashingContentEncoder
from forecasting.core.leakage import check_prefix_invariance
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.core.schema import ForecastDataset, PredictionInstance
from forecasting.features.event_features import SCALAR_NAMES, TIME_NAMES, EventFeaturizer
from forecasting.synthetic import privileged_variant, synthetic_corpus
from forecasting.training.neural import NeuralForecaster, TrainingInterrupted


class ToyPrefixMean(NeuralForecaster):
    """logit(t) = MLP(mean of event features over events 0..t) -- prefix-safe by construction."""
    name = 'toy'

    def build_module(self):
        f = self.featurizer
        d = len(SCALAR_NAMES) + len(TIME_NAMES) + f.content_dim + 8
        m = nn.ModuleDict({'etype': nn.Embedding(f.n_event_types, 8),
                           'mlp': nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 1))})
        return m

    def forward_execution(self, module, ex, a, cutoffs, device):
        x = torch.cat([torch.as_tensor(a.scalars, device=device), torch.as_tensor(a.time, device=device),
                       torch.as_tensor(a.content, device=device),
                       module['etype'](torch.as_tensor(a.etype, device=device))], -1)
        cs = torch.cumsum(x, 0) / torch.arange(1, len(x) + 1, device=device).unsqueeze(1)
        return module['mlp'](cs[cutoffs]).squeeze(-1)


def make_ds(traces, seed=0):
    rng = random.Random(seed)
    exs, inst = [], []
    for k, tr in enumerate(traces):
        uid = f'x{k:04d}'
        ex = observe_trace(tr, uid)
        m = eval_meta(tr, uid)
        y = int(m.condition == 'perturbed' and rng.random() < .7)
        T = len(ex.events) - 1
        ts = list(range(0, T))
        exs.append(ex)
        inst += [PredictionInstance(uid, t, y, False, 'alarm' if y else 'neg_complete', weight=1 / len(ts)) for t in ts]
    return ForecastDataset(exs, inst)


@pytest.fixture(scope='module')
def data():
    c = synthetic_corpus(n_fixtures_per_family=2, seed=11, topologies=('branch_and_verify', 'review_loop'))
    return make_ds(c[::2]), make_ds(c[1::2], seed=1), c


def test_fit_score_prefix_contract(data, tmp_path):
    tr, va, _ = data
    m = ToyPrefixMean({'epochs': 3, 'patience': 5, 'device': 'cpu', 'run_dir': str(tmp_path / 'r')},
                      HashingContentEncoder(16))
    rep = m.fit(tr.model_view(), va.model_view())
    assert len(rep['history']) == 3 and np.isfinite(rep['best_val_selection_metric'])
    ex = va.executions[0]
    check_prefix_invariance(m.score_execution, ex, list(range(0, len(ex.events) - 1, 2)), atol=1e-5)


def test_privileged_variant_same_scores(data):
    tr, va, c = data
    m = ToyPrefixMean({'epochs': 1, 'device': 'cpu'}, HashingContentEncoder(16))
    m.fit(tr, va)
    for t in c[:6]:
        a = m.score_execution(observe_trace(t, 'u'), [3, 7])
        b = m.score_execution(observe_trace(privileged_variant(t), 'u'), [3, 7])
        np.testing.assert_array_equal(a, b)


def test_save_load_roundtrip(data, tmp_path):
    tr, va, _ = data
    enc = HashingContentEncoder(16)
    m = ToyPrefixMean({'epochs': 1, 'device': 'cpu'}, enc)
    m.fit(tr, va)
    m.save(tmp_path / 'm')
    m2 = ToyPrefixMean.load(tmp_path / 'm', enc)
    ex = va.executions[1]
    np.testing.assert_allclose(m.score_execution(ex, [2, 5]), m2.score_execution(ex, [2, 5]))
    with pytest.raises(ValueError):
        ToyPrefixMean.load(tmp_path / 'm', HashingContentEncoder(32))   # encoder mismatch refused


@pytest.mark.parametrize('acc', [1, 2])
def test_mid_epoch_interrupt_and_resume_equals_uninterrupted(data, tmp_path, acc):
    """Stop inside an epoch (not at a boundary); the resumed run's LAST weights (not the restored
    best-validation weights) must equal the uninterrupted run's."""
    tr, va, _ = data
    enc = HashingContentEncoder(16)
    base = {'epochs': 4, 'patience': 99, 'device': 'cpu', 'seed': 3, 'batch_executions': 4, 'grad_accum': acc}
    full = ToyPrefixMean(dict(base, run_dir=str(tmp_path / 'full')), enc)
    full.fit(tr, va)

    class StopAfter(ToyPrefixMean):
        calls = 0

        def forward_execution(self, *a, **k):
            StopAfter.calls += 1
            if StopAfter.calls == 2 * len(tr.executions) + 9:     # inside epoch 2, a few batches in
                self.request_stop()
            return super().forward_execution(*a, **k)

    part = StopAfter(dict(base, run_dir=str(tmp_path / 'part')), enc)
    with pytest.raises(TrainingInterrupted):
        part.fit(tr, va)
    ck = torch.load(tmp_path / 'part' / 'ckpt_last.pt', weights_only=False)
    assert ck['in_epoch'] is not None and ck['next_batch'] > 0 and ck['next_batch'] % acc == 0
    res = ToyPrefixMean(dict(base, resume=True, run_dir=str(tmp_path / 'part')), enc)
    res.fit(tr, va)
    a = torch.load(tmp_path / 'full' / 'ckpt_last.pt', weights_only=False)
    b = torch.load(tmp_path / 'part' / 'ckpt_last.pt', weights_only=False)
    for k in a['model']:
        torch.testing.assert_close(a['model'][k], b['model'][k], atol=1e-6, rtol=0)
    assert [h['train_loss'] for h in a['history']] == pytest.approx([h['train_loss'] for h in b['history']], abs=1e-6)
    ex = va.executions[2]
    np.testing.assert_allclose(full.score_execution(ex, [1, 4, 9]), res.score_execution(ex, [1, 4, 9]), atol=1e-6)


def test_featurizer_fit_on_train_only(data):
    tr, va, _ = data
    f1 = EventFeaturizer(HashingContentEncoder(8)).fit(tr.executions)
    f2 = EventFeaturizer(HashingContentEncoder(8)).fit(tr.executions)
    assert f1.state() == f2.state()      # depends only on the training executions given


def test_ablation_modes_zero_inputs_keep_dims(data):
    tr, _, _ = data
    ex = tr.executions[0]
    full = EventFeaturizer(HashingContentEncoder(8)).fit(tr.executions).transform(ex)
    z = EventFeaturizer(HashingContentEncoder(8), content_mode='zero', telemetry_mode='zero',
                        time_mode='zero').fit(tr.executions).transform(ex)
    assert z.content.shape == full.content.shape and not z.content.any()
    assert z.scalars.shape == full.scalars.shape and not z.scalars.any()
    assert not z.time.any() and not z.t_rel.any()


def test_rng_state_restore_accepts_device_tensors():
    """Checkpoints load with map_location=<device>; RNG states arriving on CUDA must still restore (pilot job
    3775184 failed every GPU resume with 'RNG state must be a torch.ByteTensor')."""
    import torch
    from forecasting.training import neural as N

    class OnDevice:                       # stands for a CUDA ByteTensor: usable only after .cpu()
        def __init__(self, t):
            self.t = t

        def cpu(self):
            return self.t

    s = N._rng_state()
    a = torch.rand(3)
    s['torch'] = OnDevice(s['torch'])
    N._set_rng_state(s)
    assert torch.equal(torch.rand(3), a)


def test_oom_microbatch_fallback_gives_the_unsplit_gradient(data):
    """Approved N7 (2026-12-14): after an out-of-memory error the batch is re-run as micro-batches with the SAME
    1/|batch| scale, so the accumulated gradient equals the unsplit one (up to float summation order), and a
    partially accumulated gradient from the failed attempt is restored first."""
    tr, va, _ = data
    torch.manual_seed(0)
    m = ToyPrefixMean({'epochs': 1, 'device': 'cpu', 'dropout': 0.0}, HashingContentEncoder(dim=8))
    m.featurizer.fit(tr.executions)
    m.module = m.build_module()
    tg = m._group(tr)
    batch = sorted(tg)[:6]
    exs = [tr.by_uid[u].prefix(int(tg[u]['t'].max())) for u in batch]
    cuts = [torch.as_tensor(tg[u]['t']) for u in batch]
    arrays = lambda e: m.featurizer.transform(e)  # noqa: E731
    dev = torch.device('cpu')

    def grads():
        return [p.grad.detach().clone() for p in m.module.parameters()]
    m.module.zero_grad(set_to_none=True)
    full = m._batch_backward(batch, exs, cuts, tg, arrays, None, dev, float(len(batch)))
    g_full = grads()
    m.module.zero_grad(set_to_none=True)
    real = m._micro_loss
    calls = {'n': 0}

    def flaky(b, *a, **k):
        calls['n'] += 1
        if len(b) > 3:
            # simulate an OOM part-way through backward: some gradient already accumulated
            for p in m.module.parameters():
                p.grad = torch.ones_like(p) if p.grad is None else p.grad + 1.0
            raise torch.cuda.OutOfMemoryError('simulated')
        return real(b, *a, **k)
    m._micro_loss = flaky
    split = m._batch_backward(batch, exs, cuts, tg, arrays, None, dev, float(len(batch)))
    g_split = grads()
    assert m.oom_splits and m.oom_splits[0]['size'] == 6 and calls['n'] == 3
    assert abs(full - split) < 1e-6
    for a, b in zip(g_full, g_split):
        assert torch.allclose(a, b, atol=1e-6)


def test_validation_featurization_cache_is_exact(data, tmp_path):
    tr, va, _ = data
    m = ToyPrefixMean({'epochs': 2, 'patience': 5, 'device': 'cpu', 'seed': 3}, HashingContentEncoder(dim=8))
    m.fit(tr, va)
    m.module.eval()
    u = sorted(va.by_uid)[0]
    cs = va.cutoffs_by_uid()[u]
    a = m._score(va.by_uid[u], cs, torch.device('cpu'), cache=True)
    b = m._score(va.by_uid[u], cs, torch.device('cpu'), cache=True)        # served from the cache
    c = m._score(va.by_uid[u], cs, torch.device('cpu'))                    # recomputed
    assert np.array_equal(a, b) and np.array_equal(a, c)
