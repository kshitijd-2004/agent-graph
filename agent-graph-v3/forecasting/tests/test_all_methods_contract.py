"""Cross-method fairness and leakage contract.

Every registered forecaster (structural heuristic, Independent Cascade-based, telemetry XGBoost,
XGBoost, R-GCN, DyGFormer, PropHunter, position control) is fitted on the SAME synthetic train /
validation datasets and scored on the SAME prediction instances, and must:
  * score exactly the requested (execution, cutoff) instances;
  * satisfy the prefix contract (truncation + adversarial future mutation);
  * be invariant to every privileged raw field (perturbation identity, condition, grades, ids);
  * be invariant to the opaque execution uid (identifiers are never features).
Content-aware configurations share one ContentEmbeddings object.
"""
import dataclasses

import numpy as np
import pytest

from forecasting.core.content import HashingContentEncoder
from forecasting.core.leakage import check_prefix_invariance
from forecasting.core.observe import observe_trace
from forecasting.scripts import train as T
from forecasting.synthetic import privileged_variant, synthetic_corpus
from forecasting.tests.test_dygformer import SMALL as DYG_SMALL
from forecasting.tests.test_neural_trainer import make_ds
from forecasting.tests.test_prophunter import SMALL as PH_SMALL
from forecasting.tests.test_rgcn import SMALL as RGCN_SMALL

FAST = {
    'structural': {},
    'independent_cascade': {'mc_samples': 200},
    'telemetry_xgb': {'max_rounds': 20, 'early_stopping_rounds': 5},
    'xgboost': {'max_rounds': 20, 'early_stopping_rounds': 5,
                'groups': ['structural', 'temporal', 'telemetry', 'roles', 'artifacts', 'content',
                           'dependency', 'context'], 'pca_dim': 4},
    'rgcn': dict(RGCN_SMALL, epochs=1),
    'dygformer': dict(DYG_SMALL, epochs=1),
    'prophunter': dict(PH_SMALL, epochs=1),
    'gru': {'hidden_dim': 16, 'input_dim': 16, 'epochs': 1, 'device': 'cpu', 'batch_executions': 4},
    'position_control': {'max_rounds': 10},
}
CONTENT = HashingContentEncoder(16)


@pytest.fixture(scope='module')
def data():
    c = synthetic_corpus(n_fixtures_per_family=1, seed=41, topologies=('branch_and_verify', 'coordinator_workers'))
    return make_ds(c[0::3]), make_ds(c[1::3], seed=1), make_ds(c[2::3], seed=2), c


@pytest.fixture(scope='module')
def fitted(data):
    tr, va, _, _ = data
    T.import_all_methods()
    out = {}
    for name, small in FAST.items():
        method, flat, _ = T.load_method_config(T.PKG / 'configs' / f'{name}.yaml')
        cfg = {k: v for k, v in flat.items() if k != 'hpo'}
        cfg.update(small)
        m = T.B.REGISTRY[method](cfg, CONTENT)
        m.fit(tr.model_view(), va.model_view())
        out[name] = m
    return out


@pytest.mark.parametrize('name', list(FAST))
def test_contract(name, fitted, data):
    m = fitted[name]
    _, _, te, corpus = data
    # same instances for every method
    sc = m.score(te)
    want = te.cutoffs_by_uid()
    assert set(sc) == set(want) and all(len(sc[u]) == len(want[u]) for u in want)
    assert all(np.all(np.isfinite(v)) and np.all((v >= 0) & (v <= 1)) for v in sc.values())
    # prefix contract
    for ex in te.executions[:3]:
        check_prefix_invariance(m.score_execution, ex, list(range(0, len(ex.events) - 1, 4)), atol=1e-5)
    # privileged fields and identifiers
    for tr_ in corpus[:4]:
        a = m.score_execution(observe_trace(tr_, 'uid-A'), [3, 8])
        b = m.score_execution(observe_trace(privileged_variant(tr_), 'uid-B'), [3, 8])
        np.testing.assert_allclose(a, b, atol=1e-6)
