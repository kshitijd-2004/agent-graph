"""Training through PropHunter's lock-step ``forward_batch`` (configs/prophunter.yaml:
lockstep_batch: true) must give the same training trajectory as per-execution processing."""
import numpy as np
import torch

from forecasting.core.content import HashingContentEncoder
from forecasting.models.prophunter import PropHunter
from forecasting.synthetic import synthetic_corpus
from forecasting.tests.test_prophunter import SMALL, make_ds


def test_lockstep_training_matches_per_execution():
    c = synthetic_corpus(n_fixtures_per_family=1, seed=21, topologies=('branch_and_verify', 'coordinator_workers'))
    tr, va = make_ds(c[::2]), make_ds(c[1::2], seed=1)
    enc = HashingContentEncoder(16)
    runs = {}
    for lock in (False, True):
        m = PropHunter({**SMALL, 'epochs': 2, 'patience': 99, 'seed': 4, 'batch_executions': 4,
                        'lockstep_batch': lock, 'dropout': 0.0}, enc)
        rep = m.fit(tr, va)
        runs[lock] = (m, [h['train_loss'] for h in rep['history']])
    np.testing.assert_allclose(runs[False][1], runs[True][1], atol=1e-5)
    ex = va.executions[0]
    np.testing.assert_allclose(runs[False][0].score_execution(ex, [2, 6, 11]),
                               runs[True][0].score_execution(ex, [2, 6, 11]), atol=1e-5)
