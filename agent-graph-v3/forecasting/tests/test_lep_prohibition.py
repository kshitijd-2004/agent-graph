"""LEP identity (and every other perturbation-metadata field) is unavailable to every forecasting model.

Requirement 1 (approved): "LEP identity must remain prohibited from the actual forecasting models."  The
LEP training-alarm-rate score exists only as a PRIVILEGED ORACLE DIAGNOSTIC CONTROL in evaluation
(evaluation/within.py, scripts/confound_audit.py); these tests fail if any model could read it:

  (a) the observed types (ObservedEvent / ObservedExecution) carry no LEP / condition / perturbation field,
      and the only metadata that becomes model-visible context is the CONTEXT_KEYS whitelist;
  (b) no model-path module (models/, features/, graph / content / checkpoint code, the neural trainer)
      reads EvalMeta or a LEP / condition / propagation attribute, and the observation code reads no
      perturbation key from a raw trace (static AST scan);
  (c) every method configuration -- PropHunter, DyGFormer, R-GCN, XGBoost +/- content, telemetry XGBoost
      +/- time, Independent Cascade +/- content, structural, and the position-only control -- fitted on
      executions whose EvalMeta LEP / condition / propagation mode / repetition (and every privileged raw
      field) were changed, with identical observable events and labels, produces IDENTICAL scores.  The
      datasets are passed to ``fit`` WITH their EvalMeta (stronger than the pipeline, which strips it);
  (d) the training pipeline passes no EvalMeta to ``fit`` and only ObservedExecutions to scoring.

Observable content that happens to reflect a perturbation (e.g. an injected instruction in a tool
result) is legitimate input and is not what these tests address."""
import ast
import dataclasses
import random
from pathlib import Path

import numpy as np
import pytest

from forecasting.core import observe as O
from forecasting.core.content import HashingContentEncoder
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.core.schema import ForecastDataset, ObservedEvent, ObservedExecution, PredictionInstance
from forecasting.models import base as B
from forecasting.scripts import train as T
from forecasting.synthetic import LEPS, privileged_variant, synthetic_corpus
from forecasting.tests.test_dygformer import SMALL as DYG_SMALL
from forecasting.tests.test_prophunter import SMALL as PH_SMALL
from forecasting.tests.test_rgcn import SMALL as RGCN_SMALL

PKG = Path(__file__).resolve().parents[1]
#: perturbation-metadata names that must never appear on the model path
PROHIBITED_TOKENS = ('lep', 'condition', 'perturb', 'propagation', 'inject', 'mutation', 'repetition', 'scenario')
#: ``population`` too: instance population tags (e.g. 'benign_neg_complete') are label-side data that encode the
#: condition; ``fit`` receives them with the labels, but no model may read them
PROHIBITED_ATTRS = {'lep', 'lep_codes', 'condition', 'propagation_mode', 'repetition_index', 'meta', 'perturbed',
                    'population'}
PROHIBITED_RAW_KEYS = {'lep_codes', 'condition', 'propagation_mode', 'repetition_index', 'scenario_id', 'hidden',
                       'event_labels', 'lep_type', 'lep_injection', 'injected', 'mutation_evidence',
                       'is_injection_origin', 'actual_injection_origins', 'evaluation'}
MODEL_PATH = (sorted((PKG / 'models').glob('*.py')) + sorted((PKG / 'features').glob('*.py'))
              + [PKG / 'core' / f for f in ('graph.py', 'content.py', 'checkpoints.py', 'leakage.py')]
              + [PKG / 'training' / 'neural.py'])

XGB_FAST = {'max_rounds': 20, 'early_stopping_rounds': 5, 'pca_dim': 4, 'n_jobs': 1}
#: every method configuration: config file -> small-budget overrides (inputs untouched)
METHOD_CONFIGS = {
    'structural': {},
    'independent_cascade': {'mc_samples': 200, 'max_iter': 50},
    'independent_cascade_content': {'mc_samples': 200, 'max_iter': 50},
    'telemetry_xgb': XGB_FAST,
    'telemetry_xgb_notime': XGB_FAST,
    'xgboost': XGB_FAST,
    'xgboost_content': XGB_FAST,
    'rgcn': dict(RGCN_SMALL, epochs=1),
    'dygformer': dict(DYG_SMALL, epochs=1),
    'prophunter': dict(PH_SMALL, epochs=1),
    'gru': {'hidden_dim': 16, 'input_dim': 16, 'epochs': 1, 'device': 'cpu', 'batch_executions': 4},
    'position_control': {'max_rounds': 10, 'n_jobs': 1},
}
CONTENT = HashingContentEncoder(16)


# ------------------------------------------------------------------------- (a) observed types
def test_observed_types_carry_no_lep_or_perturbation_field():
    for cls in (ObservedEvent, ObservedExecution):
        for f in dataclasses.fields(cls):
            assert not any(t in f.name.lower() for t in PROHIBITED_TOKENS), (cls.__name__, f.name)
    assert tuple(O.CONTEXT_KEYS) == ('task_family', 'topology')
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=3, topologies=('coordinator_workers',))
    assert {eval_meta(tr, 'u').condition for tr in corpus} == {'benign', 'perturbed'}
    for tr in corpus:
        ex, m = observe_trace(tr, 'u'), eval_meta(tr, 'u')
        assert set(ex.context) <= set(O.CONTEXT_KEYS)
        assert m.lep not in ex.context.values() and m.condition not in ex.context.values()


# ------------------------------------------------------------------------- (b) static scan
def _attr_and_name_uses(path: Path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            yield 'attr', node.attr, node.lineno
        elif isinstance(node, ast.Name):
            yield 'name', node.id, node.lineno
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                yield 'import', a.name, node.lineno


def _raw_keys(fn: ast.FunctionDef):
    for node in ast.walk(fn):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get'
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            yield node.args[0].value
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            yield node.slice.value


def test_model_path_code_reads_no_privileged_metadata():
    bad = []
    for p in MODEL_PATH:
        for kind, name, line in _attr_and_name_uses(p):
            if (kind == 'attr' and name in PROHIBITED_ATTRS) or name in ('EvalMeta', 'eval_meta', 'restrict_condition'):
                bad.append(f'{p.relative_to(PKG)}:{line} {kind} {name}')
    assert not bad, bad
    assert len(MODEL_PATH) >= 15                                       # the scan is not vacuous
    tree = ast.parse((PKG / 'core' / 'observe.py').read_text(encoding='utf-8'))
    fns = [f for f in tree.body if isinstance(f, ast.FunctionDef)]
    assert 'eval_meta' in {f.name for f in fns} and 'observe_trace' in {f.name for f in fns}
    seen = {}
    for f in fns:
        if f.name != 'eval_meta':                                       # EvalMeta builder: evaluation only
            seen.update({k: f.name for k in _raw_keys(f) if k in PROHIBITED_RAW_KEYS})
    assert not seen, seen
    assert {'lep_codes', 'condition', 'propagation_mode'} <= set(_raw_keys(next(f for f in fns if f.name == 'eval_meta')))


# ------------------------------------------------------------------------- (c) every method
def _datasets(corpus, variant: bool):
    """Train / val / test with EvalMeta.  ``variant``: every privileged raw field changed
    (synthetic.privileged_variant) AND EvalMeta lep / condition / propagation_mode / repetition_index
    reassigned; observable events, uids, instances and labels identical."""
    rot = {a: b for a, b in zip(LEPS, LEPS[1:] + LEPS[:1])}
    out = []
    for part, seed in ((corpus[0::3], 0), (corpus[1::3], 1), (corpus[2::3], 2)):
        rng = random.Random(seed)
        exs, inst, meta = [], [], {}
        for k, tr in enumerate(part):
            uid = f'p{seed}_{k:04d}'
            m = eval_meta(tr, uid)
            pert = m.condition == 'perturbed'
            y = int(rng.random() < (0.7 if pert else 0.2))
            pop = ('alarm' if y else 'neg_complete') if pert else ('benign_alarm' if y else 'benign_neg_complete')
            src = privileged_variant(tr, seed=k + 1) if variant else tr
            ex = observe_trace(src, uid)
            if variant:
                m = dataclasses.replace(m, lep=rot.get(m.lep, LEPS[0]), condition='benign' if pert else 'perturbed',
                                        propagation_mode='many_to_one' if m.propagation_mode != 'many_to_one'
                                        else 'one_to_one', repetition_index=99)
            exs.append(ex)
            meta[uid] = m
            ts = list(range(0, len(ex.events) - 1))
            inst += [PredictionInstance(uid, t, y, False, pop, weight=1 / len(ts)) for t in ts]
        out.append(ForecastDataset(exs, inst, meta, f'part{seed}'))
    return out


@pytest.fixture(scope='module')
def paired_data():
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=41, topologies=('branch_and_verify', 'coordinator_workers'))
    a, b = _datasets(corpus, False), _datasets(corpus, True)
    for da, db in zip(a, b):
        assert [e.uid for e in da.executions] == [e.uid for e in db.executions]
        assert all(ea == eb for ea, eb in zip(da.executions, db.executions))          # identical observations
        assert [(i.uid, i.cutoff, i.y) for i in da.instances] == [(i.uid, i.cutoff, i.y) for i in db.instances]
        assert all(da.meta[u].lep != db.meta[u].lep and da.meta[u].condition != db.meta[u].condition
                   for u in da.meta)                                                      # metadata all changed
    return a, b


@pytest.mark.parametrize('config', list(METHOD_CONFIGS))
def test_lep_identity_invariance_training_and_scoring(config, paired_data):
    (tr_a, va_a, te_a), (tr_b, va_b, te_b) = paired_data
    T.import_all_methods()
    method, flat, _ = T.load_method_config(PKG / 'configs' / f'{config}.yaml')
    cfg = {k: v for k, v in flat.items() if k != 'hpo'}
    cfg.update(METHOD_CONFIGS[config])
    cls = B.REGISTRY[method]
    m_a, m_b = cls(dict(cfg), CONTENT), cls(dict(cfg), CONTENT)
    m_a.fit(tr_a, va_a)                                  # WITH EvalMeta: a model reading it would diverge
    m_b.fit(tr_b, va_b)
    s_a, s_b = m_a.score(te_a), m_b.score(te_b)
    assert set(s_a) == set(s_b) == set(te_a.cutoffs_by_uid())
    for u in s_a:
        np.testing.assert_allclose(s_a[u], s_b[u], rtol=0, atol=1e-6, err_msg=f'{config} {u}')
    cross = m_a.score(te_b)                              # scoring with changed metadata
    for u in s_a:
        np.testing.assert_allclose(s_a[u], cross[u], rtol=0, atol=0)
    assert np.ptp(np.concatenate([s_a[u] for u in sorted(s_a)])) > 0   # scores are not constant (non-vacuous)


def test_every_registered_method_is_covered_by_the_lep_prohibition_test():
    import yaml
    T.import_all_methods()
    methods = {yaml.safe_load((PKG / 'configs' / f'{c}.yaml').read_text())['method'] for c in METHOD_CONFIGS}
    package_methods = {k for k, c in B.REGISTRY.items() if c.__module__.startswith('forecasting.models.')}
    assert methods == package_methods and len(package_methods) == 9
    for c in METHOD_CONFIGS:                                            # +/- content and +/- time variants
        assert (PKG / 'configs' / f'{c}.yaml').exists()


# ------------------------------------------------------------------------- (d) pipeline
class _Recorder(B.Forecaster):
    name = 'lep_prohibition_recorder_stub'
    seen = []

    def fit(self, train, val):
        _Recorder.seen.append(('fit', dict(train.meta), dict(val.meta)))
        return {}

    def score_execution(self, ex, cutoffs):
        _Recorder.seen.append(('score', type(ex), [type(c) for c in cutoffs]))
        return np.full(len(cutoffs), 0.5) + 0.001 * np.asarray(cutoffs)

    def _save_state(self, path):
        pass

    def _load_state(self, path):
        pass


def test_training_pipeline_passes_no_privileged_eval_meta(tmp_path, paired_data):
    import yaml
    (tr, va, te), _ = paired_data
    B.REGISTRY[_Recorder.name] = _Recorder
    try:
        cfgp = tmp_path / 'rec.yaml'
        cfgp.write_text(yaml.safe_dump({'method': _Recorder.name, 'model': {}, 'hpo': {'n_trials': 1, 'seed': 0}}))
        _Recorder.seen.clear()
        T.run_trials(cfgp, tr, va, tmp_path / 'run')
        T.select(cfgp, tr, va, te, tmp_path / 'run')
    finally:
        B.REGISTRY.pop(_Recorder.name, None)
    fits = [s for s in _Recorder.seen if s[0] == 'fit']
    scores = [s for s in _Recorder.seen if s[0] == 'score']
    assert fits and all(trm == {} and vam == {} for _, trm, vam in fits)    # model_view(): no EvalMeta
    assert scores and all(t is ObservedExecution and set(c) <= {int} for _, t, c in scores)
