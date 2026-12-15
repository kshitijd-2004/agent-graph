import numpy as np

from forecasting.core.leakage import check_prefix_invariance
from forecasting.core.observe import observe_trace
from forecasting.models.position_control import PositionControl
from forecasting.synthetic import privileged_variant, synthetic_corpus
from forecasting.tests.test_neural_trainer import make_ds


def test_position_control_contract(tmp_path):
    c = synthetic_corpus(n_fixtures_per_family=2, seed=5)
    tr, va = make_ds(c[::2]), make_ds(c[1::2], seed=1)
    m = PositionControl({'max_rounds': 20})
    rep = m.fit(tr.model_view(), va.model_view())
    assert rep['best_iteration'] >= 1
    ex = va.executions[0]
    check_prefix_invariance(m.score_execution, ex, list(range(0, len(ex.events) - 1, 3)))
    a = m.score_execution(observe_trace(c[3], 'u'), [2, 9])
    b = m.score_execution(observe_trace(privileged_variant(c[3]), 'u'), [2, 9])
    np.testing.assert_array_equal(a, b)
    m.save(tmp_path / 'pc')
    m2 = PositionControl.load(tmp_path / 'pc')
    np.testing.assert_allclose(m.score_execution(ex, [1, 5]), m2.score_execution(ex, [1, 5]))
