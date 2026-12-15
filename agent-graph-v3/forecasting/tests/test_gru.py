"""GRU event-sequence baseline (models/gru.py): same inputs as the graph models, no graph; prefix safety; batched
scoring equals per-execution scoring; ablations keep the parameter count; the dependency-information ablation zeroes
exactly the dependency-record scalars."""
import numpy as np
import pytest
import torch

from forecasting.core.content import HashingContentEncoder
from forecasting.core.leakage import check_prefix_invariance
from forecasting.features.event_features import DEPENDENCY_SCALARS, SCALAR_NAMES, EventFeaturizer
from forecasting.models.gru import GRUForecaster
from forecasting.synthetic import synthetic_corpus
from forecasting.tests.test_neural_trainer import make_ds

SMALL = {'hidden_dim': 16, 'input_dim': 16, 'epochs': 2, 'patience': 5, 'device': 'cpu', 'batch_executions': 4,
         'seed': 0, 'dropout': 0.0}


@pytest.fixture(scope='module')
def data():
    c = synthetic_corpus(n_fixtures_per_family=2, seed=5, topologies=('branch_and_verify', 'coordinator_workers'))
    return make_ds(c[::2]), make_ds(c[1::2], seed=1)


@pytest.fixture(scope='module')
def fitted(data):
    tr, va = data
    m = GRUForecaster(dict(SMALL, lockstep_batch=True), HashingContentEncoder(dim=8))
    rep = m.fit(tr, va)
    assert np.isfinite(rep['best_val_selection_metric'])
    return m


def test_prefix_invariance(fitted, data):
    _, va = data
    for ex in list(va.executions)[:4]:
        check_prefix_invariance(fitted.score_execution, ex, list(range(0, len(ex.events) - 1)), atol=1e-5)


def test_batched_equals_per_execution(fitted, data):
    tr, _ = data
    m = fitted
    m.module.eval()
    exs = list(tr.executions)[:5]
    arrays = [m.featurizer.transform(e) for e in exs]
    cuts = [torch.as_tensor(sorted({0, len(e.events) // 2, len(e.events) - 2})) for e in exs]
    with torch.no_grad():
        batched = m.forward_batch(m.module, exs, arrays, cuts, torch.device('cpu'))
        single = [m.forward_execution(m.module, e, a, c, torch.device('cpu')) for e, a, c in zip(exs, arrays, cuts)]
    for b, s in zip(batched, single):
        assert torch.allclose(b, s, atol=1e-5)


def test_ablations_keep_parameter_count(data):
    tr, va = data
    import yaml
    from forecasting.scripts import train as T
    y = yaml.safe_load((T.PKG / 'configs' / 'gru.yaml').read_text())
    n = None
    for name, ov in [('full', {})] + list(y['ablations'].items()):
        m = GRUForecaster(dict(SMALL, epochs=1, **ov), HashingContentEncoder(dim=8))
        m.fit(tr, va)
        n = n or m.n_parameters()
        assert m.n_parameters() == n, name


def test_dependency_mode_zeroes_exactly_the_dependency_scalars(data):
    tr, _ = data
    full = EventFeaturizer(HashingContentEncoder(dim=8)).fit(tr.executions)
    zero = EventFeaturizer(HashingContentEncoder(dim=8), dependency_mode='zero').fit(tr.executions)
    ex = max(tr.executions, key=lambda e: sum(len(x.depends_on) for x in e.events))
    a, b = full.transform(ex), zero.transform(ex)
    dep = [SCALAR_NAMES.index(n) for n in DEPENDENCY_SCALARS]
    other = [i for i in range(len(SCALAR_NAMES)) if i not in dep]
    assert np.all(b.scalars[:, dep] == 0) and np.any(a.scalars[:, dep] != 0)
    assert np.array_equal(a.scalars[:, other], b.scalars[:, other])
    assert np.array_equal(a.content, b.content) and np.array_equal(a.time, b.time)
    with pytest.raises(ValueError):
        EventFeaturizer(dependency_mode='half')


def test_save_load_roundtrip(fitted, data, tmp_path):
    _, va = data
    fitted.save(tmp_path / 'm')
    m2 = GRUForecaster.load(tmp_path / 'm', HashingContentEncoder(dim=8))
    ex = list(va.executions)[0]
    cs = list(range(len(ex.events) - 1))
    assert np.allclose(fitted.score_execution(ex, cs), m2.score_execution(ex, cs), atol=1e-6)
