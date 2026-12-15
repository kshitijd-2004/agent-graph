"""Search protocol (training/hpo.py): seeded random search with declarative exclusions (author
decision D5) and the per-class trial budgets of requirement 6 (2026-12-03)."""
import math
import random

import pytest
import yaml

from forecasting.models.prophunter import ALLOWED_CELLS, EXCLUDED_CELLS
from forecasting.scripts import train as T
from forecasting.training import hpo as H

CFG = T.PKG / 'configs'
NEURAL = ('prophunter', 'dygformer', 'rgcn', 'gru')
CLASSICAL = ('structural', 'independent_cascade', 'independent_cascade_content', 'independent_cascade_position',
             'independent_cascade_content_position', 'telemetry_xgb', 'telemetry_xgb_notime', 'xgboost',
             'xgboost_content')


def _yaml(name):
    return yaml.safe_load((CFG / f'{name}.yaml').read_text())


def _pre_exclusion_sampler(space, n_trials, seed):
    """sample_configs as it was before exclusions existed (reference for unchanged draws)."""
    rng = random.Random(seed)
    out = [dict(space['default'])] if space.get('default') else []
    keys = sorted(k for k in space if k != 'default')
    while len(out) < n_trials:
        c = {}
        for k in keys:
            v = space[k]
            if isinstance(v, list):
                c[k] = rng.choice(v)
            elif isinstance(v, dict) and 'log_uniform' in v:
                c[k] = math.exp(rng.uniform(math.log(v['log_uniform'][0]), math.log(v['log_uniform'][1])))
            elif isinstance(v, dict) and 'uniform' in v:
                c[k] = rng.uniform(*v['uniform'])
            elif isinstance(v, dict) and 'int' in v:
                c[k] = rng.randint(int(v['int'][0]), int(v['int'][1]))
            else:
                c[k] = v
        out.append(c)
    return out[:n_trials]


# ------------------------------------------------------------------ budgets (requirement 6)
def test_equal_budget_within_each_method_class():
    assert (H.NEURAL_N_TRIALS, H.CLASSICAL_N_TRIALS, H.DEFAULT_N_TRIALS) == (8, 20, 20)
    assert H.FINAL_TRAINING_SEEDS == (0, 1, 2, 3, 4)
    neural = {n: _yaml(n) for n in NEURAL}
    for n, y in neural.items():
        assert y['hpo']['n_trials'] == H.NEURAL_N_TRIALS, n                  # explicit in every config
        assert y['hpo']['max_epochs'] == y['trainer']['epochs'], n
        sp = y['hpo']['space']
        assert set(sp['default']) == set(H.space_dimensions(sp)), n          # trial 0 sets every dimension
    for key in ('max_epochs', 'seed'):
        assert len({y['hpo'][key] for y in neural.values()}) == 1, key
    assert len({y['trainer']['patience'] for y in neural.values()}) == 1      # same early-stopping rule
    for n in CLASSICAL:
        y = _yaml(n)
        assert y['hpo']['n_trials'] == H.CLASSICAL_N_TRIALS, n
    # every method config is covered (a new config must be assigned to a class)
    have = {p.stem for p in CFG.glob('*.yaml')} - {'data', 'position_control', 'position_control_trel'}
    assert have == set(NEURAL) | set(CLASSICAL)
    assert 'hpo' not in _yaml('position_control')                             # reference control: one fit
    assert 'hpo' not in _yaml('position_control_trel')


@pytest.mark.parametrize('name', NEURAL)
def test_train_cli_plans_the_config_budget(name):
    """scripts/train.py reads n_trials from the config: 8 trials, trial 0 = the default, every trial
    trained for hpo.max_epochs; PropHunter's plan never contains the D5 cell."""
    T.import_all_methods()
    method, flat, _ = T.load_method_config(CFG / f'{name}.yaml')
    plan = T.trial_configs(flat, None, T.is_neural(T.B.REGISTRY[method]))
    sp = flat['hpo']['space']
    assert len(plan) == H.NEURAL_N_TRIALS and [c['hpo_trial'] for c in plan] == list(range(H.NEURAL_N_TRIALS))
    assert all(plan[0][k] == v for k, v in sp['default'].items())
    assert all(c['epochs'] == flat['hpo']['max_epochs'] for c in plan)
    assert all(H.excluded_by(c, sp) is None for c in plan)


def test_draws_without_exclusions_are_unchanged():
    """Adding the exclusion mechanism changed no draw of a space without exclusions."""
    for n in NEURAL + CLASSICAL:
        sp = _yaml(n)['hpo']['space']
        if 'exclude' in sp:
            continue
        for seed in (0, 1, 7):
            assert H.sample_configs(sp, 25, seed) == _pre_exclusion_sampler(sp, 25, seed), (n, seed)


# ------------------------------------------------------------------ exclusions (D5)
def test_prophunter_space_excludes_exactly_the_d5_cell():
    sp = _yaml('prophunter')['hpo']['space']
    assert sp['exclude'] == [dict(c) for c in EXCLUDED_CELLS] == [{'aggregator': 'mean', 'message_function': 'mlp'}]
    assert 'exclude' not in H.space_dimensions(sp) and 'default' not in H.space_dimensions(sp)
    trials = H.sample_configs(sp, 400, 0)
    assert len(trials) == 400 and trials[0] == sp['default']
    cells = {(c['aggregator'], c['message_function']) for c in trials}
    assert cells == set(ALLOWED_CELLS)                                        # the three faithful cells only
    assert H.sample_configs(sp, 400, 0) == trials                             # deterministic
    # the non-excluded dimensions keep their full range
    assert {c['hidden_dim'] for c in trials} == set(sp['hidden_dim'])


def test_exclusion_redraws_from_the_seeded_stream():
    sp = {'default': {'a': 1, 'b': 'x'}, 'a': [1, 2], 'b': ['x', 'y'], 'lr': {'log_uniform': [1e-4, 1e-2]}}
    ex = dict(sp, exclude=[{'a': 2, 'b': 'y'}])
    free, kept = H.sample_configs(sp, 60, 3), H.sample_configs(ex, 60, 3)
    assert len(kept) == 60 and kept[0] == sp['default']
    assert not any(c['a'] == 2 and c['b'] == 'y' for c in kept)
    assert any(c['a'] == 2 and c['b'] == 'y' for c in free)                   # the rule is not vacuous
    k = next(i for i, c in enumerate(free) if c['a'] == 2 and c['b'] == 'y')
    assert kept[:k] == free[:k]                                               # identical until the first excluded draw
    # a fixed (scalar) dimension can be excluded too
    fx = {'a': [1, 2], 'c': 5, 'exclude': [{'a': 1, 'c': 5}]}
    assert {c['a'] for c in H.sample_configs(fx, 30, 0)} == {2}


@pytest.mark.parametrize('space, msg', [
    ({'default': {'a': 2, 'b': 'y'}, 'a': [1, 2], 'b': ['x', 'y'], 'exclude': [{'a': 2, 'b': 'y'}]}, 'default'),
    ({'a': [1, 2], 'b': ['x'], 'exclude': [{'b': 'x'}]}, 'empty'),
    ({'a': [1, 2], 'exclude': [{'a': 1}, {'a': 2}]}, 'empty'),
    ({'a': [1, 2], 'exclude': [{'zz': 1}]}, 'not a search dimension'),
    ({'a': [1, 2], 'exclude': [{'a': 3}]}, 'not one of the choices'),
    ({'a': [1, 2], 'lr': {'uniform': [0, 1]}, 'exclude': [{'lr': 0.5}]}, 'continuous'),
    ({'a': [1, 2], 'exclude': [{}]}, 'non-empty'),
    ({'a': [1, 2], 'exclude': {'a': 1}}, 'list'),
])
def test_invalid_exclusions_fail_loudly(space, msg):
    with pytest.raises(ValueError, match=msg):
        H.sample_configs(space, 4, 0)


def test_selection_metric_rejects_non_finite_scores():
    """A diverged trial (NaN / inf scores) gets -inf, never a finite rank (audit 2026-12-13, fairness F5)."""
    import math
    from forecasting.training.hpo import selection_metric
    assert selection_metric([1, 0, 1, 0], [float('nan')] * 4, list('abcd')) == -math.inf
    assert selection_metric([1, 0, 1, 0], [0.9, float('inf'), 0.8, 0.1], list('abcd')) == -math.inf
    assert math.isfinite(selection_metric([1, 0, 1, 0], [0.9, 0.2, 0.8, 0.1], list('abcd')))


def test_fp32_head_is_not_quantized_under_bf16_autocast():
    """Readout heads score in float32 under bf16 autocast (audit 2026-12-13, fairness F4)."""
    import torch
    from forecasting.models.graph_inputs import fp32_head
    torch.manual_seed(0)
    head = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
    x = torch.randn(4096, 8)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        y = fp32_head(head, x.to(torch.bfloat16)).squeeze(-1)
        q = head(x).squeeze(-1)
    assert y.dtype == torch.float32 and q.dtype == torch.bfloat16
    ref = head(x.to(torch.bfloat16).float()).squeeze(-1)
    assert torch.allclose(y, ref, atol=1e-6)
    assert len(torch.unique(y)) > 4 * len(torch.unique(q))
