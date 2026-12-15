"""Train any registered forecaster under the shared HPO protocol (training/hpo.py).

    python -m forecasting.scripts.train --config forecasting/configs/<method>.yaml --run-dir DIR
        --split-manifest SPLITS.json [--data-config data.yaml] [--profile P] [--set k=v ...]
        [--cache-dir DIR] [--task m2|m3] [--population P] [--eval-population P]
        [--level event|handoff] [--boundary B] [--benign-policy B]
        [--content-config forecasting/configs/content/<x>.yaml] [--n-trials N] [--seed S]
        [--resume] [--trial-index K | --select] [--ablations all|a,b] [--refit-seeds 1,2,3,4]
        [--allow-partial] [--selection-population perturbed|all] [--fit-val selection|all]
        [--train-condition all|perturbed]

Modes
  (default)        run every HPO trial not yet finished (sequentially), then --select, then the
                   requested ablations.  Re-running with --resume continues where it stopped.
  --trial-index K  run only trial K (Slurm array task); writes DIR/trials/K/.
  --select         require all trials finished (or --allow-partial), pick the best by the
                   validation selection metric (ties -> lowest index), write DIR/selected/
                   {model/, val_pred.npz, test_pred.npz, runtime.json} and run ablations.

Protocol (identical for every learned method): seeded random search over the config's
``hpo.space`` with ``hpo.n_trials`` trials; each trial fit on TRAIN only (neural: early stopping on
VAL); selection by execution-balanced validation AUPRC on the SELECTION POPULATION (default
``perturbed``: perturbed validation executions only, matching the primary evaluation scope; with
``--fit-val selection``, the default, early stopping / Platt scaling use the same executions);
test predictions written once, for the selected trial (and for ablations, which are the selected
trial's config + overrides, refit on train, never re-tuned).  Heuristic methods without a search
space run a single trial.  Validation predictions cover every validation execution (per-scope
thresholds); M2 test predictions cover every determinate call (``evaluation.test_population``,
default ``all_determinate``) so the evaluation's incomplete-evidence sensitivities are scored.
``--train-condition perturbed`` drops benign executions from TRAINING (sensitivity: no dependence
on benign pseudo-target labels).  All three choices are recorded in the manifest and in the
prediction files' meta.

Interruption: SIGUSR1 / SIGTERM (Slurm time guard, slurm/common.sh) -> the running neural trainer
checkpoints at the next gradient-accumulation boundary; classical trials finish or are discarded;
the process exits with code 99 (resumable) and the job is requeued.  Every finished trial leaves
DIR/trials/K/result.json, so no finished work is repeated.

Content: content-aware configurations need --content-config; every content-aware method in a
comparison must be given the SAME file (the encoder id is recorded in the manifest and checked).
Login-node policy: run through Slurm (slurm/train.sbatch, slurm/hpo_array.sbatch).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.core.schema import ForecastDataset  # noqa: E402
from forecasting.models import base as B  # noqa: E402
from forecasting.training.hpo import DEFAULT_N_TRIALS, sample_configs  # noqa: E402

EXIT_INTERRUPTED = 99
PKG = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- registry
def import_all_methods() -> None:
    """Import every model module so that ``models.base.REGISTRY`` is complete."""
    from forecasting.models import (dygformer, gru, independent_cascade, position_control, prophunter,  # noqa: F401
                                    rgcn, structural, telemetry_xgb, xgboost_model)


def is_neural(cls) -> bool:
    from forecasting.training.neural import NeuralForecaster
    return issubclass(cls, NeuralForecaster)


# ----------------------------------------------------------------------------- configs
def load_method_config(path) -> Tuple[str, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """(method, flat config incl. 'hpo', ablations).  Accepts the main method files
    (``method``, ``model``, [``trainer``], ``hpo``, [``ablations``]) and ablation files
    (``base`` + ``ablation`` + ``overrides``: returned as the base config with a single ablation).
    Ablations of a method are collected from the main file's ``ablations`` block and from
    ``configs/<method>_ablations/*.yaml``."""
    import yaml
    path = Path(path)
    y = yaml.safe_load(path.read_text()) or {}
    if 'base' in y:
        method, flat, _ = load_method_config((path.parent / y['base']).resolve())
        return method, flat, {y['ablation']: dict(y.get('overrides') or {})}
    method = str(y['method'])
    flat: Dict[str, Any] = dict(y.get('trainer') or {})
    flat.update(y.get('model') or {})
    flat['hpo'] = dict(y.get('hpo') or {})
    abl = dict(y.get('ablations') or {})
    adir = path.parent / f'{method}_ablations'
    if adir.is_dir():
        for f in sorted(adir.glob('*.yaml')):
            a = yaml.safe_load(f.read_text()) or {}
            if 'ablation' in a:
                abl.setdefault(a['ablation'], dict(a.get('overrides') or {}))
    return method, flat, abl


def trial_configs(flat: Mapping[str, Any], n_trials: Optional[int], neural: bool) -> List[Dict[str, Any]]:
    hp = dict(flat.get('hpo') or {})
    space = hp.get('space') or {}
    n = int(n_trials if n_trials is not None else hp.get('n_trials', DEFAULT_N_TRIALS))
    if not space:
        n = 1                                   # nothing to search (e.g. position control)
    out = []
    for k, tr in enumerate(sample_configs(space, n, int(hp.get('seed', 0))) if space else [{}]):
        c = {key: v for key, v in flat.items() if key != 'hpo'}
        c.update(tr)
        if neural and hp.get('max_epochs'):
            c['epochs'] = int(hp['max_epochs'])
        c['hpo_trial'] = k
        out.append(c)
    return out


# ----------------------------------------------------------------------------- interruption
class _Stop:
    requested = False
    current = None          # model being fitted


def _on_signal(signum, frame):  # noqa: ARG001
    _Stop.requested = True
    m = _Stop.current
    if m is not None and hasattr(m, 'request_stop'):
        m.request_stop()


def install_signal_handlers() -> None:
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, _on_signal)


class Interrupted(RuntimeError):
    pass


# ----------------------------------------------------------------------------- utilities
def _json(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'{path.suffix}.{os.getpid()}.tmp')     # concurrent array tasks
    tmp.write_text(json.dumps(_json(obj), sort_keys=True, indent=1))
    tmp.replace(path)


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(PKG.rglob('*.py')):
        if '__pycache__' in p.parts or 'tests' in p.parts:
            continue
        h.update(str(p.relative_to(PKG)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def sha256_file(p) -> Optional[str]:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def git_head() -> Optional[str]:
    try:
        return subprocess.run(['git', '-C', str(PKG), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {'python': platform.python_version()}
    for m in ('numpy', 'torch', 'torch_geometric', 'xgboost', 'sklearn', 'scipy', 'transformers'):
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = None
    return out


def _predict(model, ds: ForecastDataset):
    from forecasting.evaluation.runtime import time_scoring
    scores, rt = time_scoring(model, ds)
    return scores, ds.cutoffs_by_uid(), rt


# ----------------------------------------------------------------------------- core
def selection_views(val: ForecastDataset, selection_population: str = 'perturbed',
                    fit_val: str = 'selection') -> Tuple[ForecastDataset, ForecastDataset, Dict[str, Any]]:
    """(validation data for the selection metric, validation data passed to ``fit``, record).

    Selection (and, with ``fit_val='selection'``, early stopping / Platt scaling inside ``fit``) uses
    only validation executions of the selection population (training/hpo.py::restrict_condition);
    validation PREDICTIONS are still written for every validation execution (per-scope thresholds)."""
    from forecasting.training.hpo import FIT_VAL_CHOICES, restrict_condition
    if fit_val not in FIT_VAL_CHOICES:
        raise ValueError(f'unknown fit_val {fit_val!r}; expected one of {FIT_VAL_CHOICES}')
    val_sel, eff = restrict_condition(val, selection_population)
    rec = {'selection_population': selection_population, 'selection_population_effective': eff,
           'fit_val_population': fit_val, 'n_val_selection_executions': len(val_sel.by_uid),
           'n_val_selection_instances': len(val_sel.instances)}
    return val_sel, (val_sel if fit_val == 'selection' else val), rec


def _requires_content(method_config: str) -> bool:
    """True when the method's main configuration consumes content embeddings (neural
    ``trainer.content_mode: embed``, or a classical config that declares ``requires_content``)."""
    import yaml
    c = yaml.safe_load(Path(method_config).read_text()) or {}
    tr = c.get('trainer') or {}
    model = c.get('model') or {}
    return bool(tr.get('content_mode') == 'embed' or c.get('requires_content') or model.get('requires_content')
                or (c.get('params') or {}).get('requires_content'))


def fit_one(cls, cfg: Dict[str, Any], d: Path, train: ForecastDataset, val: ForecastDataset, content,
            resume: bool, selection_population: str = 'perturbed', fit_val: str = 'selection',
            selector=None) -> Dict[str, Any]:
    """Fit one configuration into directory ``d`` (resumable); returns its result record.

    ``selector`` (training/selection.py): the primary-endpoint rows of the validation split; when given, early
    stopping / round selection and the trial's selection metric use it (approved N10 as modified, 2026-12-14) and
    the pooled execution-balanced AUPRC is recorded as a secondary metric."""
    from forecasting.training.hpo import selection_metric
    from forecasting.training.neural import TrainingInterrupted
    res_path = d / 'result.json'
    if res_path.exists():
        return json.loads(res_path.read_text())
    if _Stop.requested:
        raise Interrupted('stop requested before trial start')
    val_sel, val_fit, sel_rec = selection_views(val, selection_population, fit_val)
    cfg = dict(cfg)
    if is_neural(cls):
        cfg['run_dir'] = str(d / 'ckpt')
        cfg['resume'] = bool(resume)
    m = cls(cfg, content)
    m.selector = selector                              # opaque validation rows; never a model input
    _Stop.current = m
    t0 = time.time()
    try:
        rep = m.fit(train.model_view(), val_fit.model_view())
    except TrainingInterrupted as exc:
        raise Interrupted(str(exc)) from exc
    finally:
        _Stop.current = None
    if _Stop.requested and not is_neural(cls):
        raise Interrupted('stop requested during a non-interruptible trial; it will be re-run')
    ys, ss, us = [], [], []
    lab = {(i.uid, i.cutoff): i.y for i in val_sel.instances}
    for uid, cs in val_sel.cutoffs_by_uid().items():
        s = m.score_execution(val_sel.by_uid[uid], cs)
        ys += [lab[(uid, c)] for c in cs]
        ss += list(s)
        us += [uid] * len(cs)
    pooled = float(selection_metric(ys, ss, us)) if ys else float('nan')
    metric, fb = pooled, None
    if selector is not None:
        smap = {}
        for uid, cs in selector.cutoffs_by_uid().items():
            smap.update({(uid, c): float(v) for c, v in zip(cs, m.score_execution(val_sel.by_uid[uid], cs))})
        metric = float(selector.metric(smap, fallback=(ys, ss, us)))
        fb = selector.last_fallback
    m.save(d / 'model')
    rec = {'trial_dir': str(d), 'config': _json(cfg), 'val_selection_metric': metric,
           'selection_metric_name': selector.record['selection_metric'] if selector is not None else 'pooled_exec_balanced_auprc',
           'selection_endpoint_level': selector.record.get('chosen') if selector is not None else None,
           'selection_fallback': fb, 'val_pooled_auprc': pooled,
           'fit_report': _json(rep), 'fit_seconds': time.time() - t0,
           'uses_content': bool(getattr(m, 'uses_content', False)),
           'content_encoder_id': getattr(content, 'encoder_id', None), **sel_rec}
    write_json(res_path, rec)
    return rec


def selected_config(base_run_dir, method: str) -> Dict[str, Any]:
    """The configuration of the trial selected in another run directory (D15: refit sensitivities run at the
    selected configuration without re-tuning).  ``base_run_dir`` may contain ``{method}``."""
    b = Path(str(base_run_dir).format(method=method))
    man = json.loads((b / 'selected' / 'manifest.json').read_text())
    plan = json.loads((b / 'trials_plan.json').read_text())
    c = dict(plan['configs'][int(man['selected_trial'])])
    c.pop('run_dir', None)
    c['from_selected'] = {'run_dir': str(b), 'selected_trial': int(man['selected_trial']),
                          'split_manifest_sha256': man.get('split_manifest_sha256'),
                          'method_config_sha256': man.get('method_config_sha256')}
    return c


def run_trials(method_config, train, val, run_dir: Path, content=None, n_trials=None, resume=False,
               only: Optional[int] = None, seed: Optional[int] = None, selection_population: str = 'perturbed',
               fit_val: str = 'selection', selector=None, from_selected: Optional[str] = None) -> List[Dict[str, Any]]:
    import_all_methods()
    method, flat, _ = load_method_config(method_config)
    cls = B.REGISTRY[method]
    if from_selected:
        c = selected_config(from_selected, method)
        c['hpo_trial'] = 0
        trials = [c]                              # one trial: the selected configuration, never re-tuned
    else:
        trials = trial_configs(flat, n_trials, is_neural(cls))
    if only is not None and not 0 <= int(only) < len(trials):
        # An array task beyond the plan (e.g. an array sized for another n_trials) must fail visibly
        # instead of finishing as an empty, successful task.
        raise SystemExit(f'--trial-index {only} is outside the plan of {len(trials)} trials for {method} '
                         f'(hpo.n_trials in {method_config}); size the Slurm array from the config')
    if seed is not None:
        for c in trials:
            c['seed'] = int(seed)
    write_json(run_dir / 'trials_plan.json', {'method': method, 'n_trials': len(trials), 'configs': trials})
    out = []
    for k, c in enumerate(trials):
        if only is not None and k != only:
            continue
        out.append(fit_one(cls, c, run_dir / 'trials' / f'{k:03d}', train, val, content, resume,
                           selection_population, fit_val, selector))
    return out


def select(method_config, train, val, test, run_dir: Path, content=None, allow_partial=False,
           ablations: Sequence[str] = (), resume=False, extra_manifest: Optional[Mapping] = None,
           refit_seeds: Sequence[int] = (), selection_population: str = 'perturbed',
           fit_val: str = 'selection', selector=None, ablation_seed: Optional[int] = None) -> Dict[str, Any]:
    from forecasting.evaluation.predictions import save_predictions
    import_all_methods()
    method, flat, abl = load_method_config(method_config)
    cls = B.REGISTRY[method]
    plan = json.loads((run_dir / 'trials_plan.json').read_text())
    recs = []
    for k in range(plan['n_trials']):
        p = run_dir / 'trials' / f'{k:03d}' / 'result.json'
        if p.exists():
            recs.append((k, json.loads(p.read_text())))
        elif not allow_partial:
            raise SystemExit(f'trial {k} not finished ({p}); run it or pass --allow-partial')
    if not recs:
        raise SystemExit('no finished trials')
    enc_ids = {r['content_encoder_id'] for _, r in recs if r.get('uses_content')}
    if len(enc_ids) > 1:
        raise SystemExit(f'trials used different content encoders: {enc_ids}')
    _, _, sel_rec = selection_views(val, selection_population, fit_val)
    want = (sel_rec['selection_population_effective'], fit_val)
    got = {(r.get('selection_population_effective', 'unrecorded'), r.get('fit_val_population', 'unrecorded'))
           for _, r in recs}
    if got != {want}:
        raise SystemExit(f'trials were selected on {sorted(got)} (selection population, fit_val), this run asks for '
                         f'{want}; re-run the trials in a new run directory')
    want_m = (selector.record['selection_metric'], selector.record.get('chosen')) if selector is not None else \
        ('pooled_exec_balanced_auprc', None)
    got_m = {(r.get('selection_metric_name', 'pooled_exec_balanced_auprc'), r.get('selection_endpoint_level'))
             for _, r in recs}
    if got_m != {want_m}:
        raise SystemExit(f'trials were scored with {sorted(map(str, got_m))}, this run selects on {want_m}; '
                         're-run the trials in a new run directory')

    def key(kr):
        v = kr[1]['val_selection_metric']
        return (-math.inf if v is None or (isinstance(v, float) and math.isnan(v)) else v, -kr[0])
    k_best, best = max(recs, key=key)
    vals = [r.get('val_selection_metric') for _, r in recs]
    diverged = [v == -math.inf for v in vals]
    undefined = [v is None or v != v for v in vals]
    # -inf = non-finite scores (training diverged); NaN = undefined (no validation positives)
    if all(diverged) or (len(recs) > 1 and all(d or u for d, u in zip(diverged, undefined))):
        raise SystemExit(f'no trial can be selected (every trial diverged, or no finite validation selection '
                         f'metric among several trials): {[(k, r.get("val_selection_metric")) for k, r in recs]}')
    sel = run_dir / 'selected'
    model = cls.load(Path(best['trial_dir']) / 'model', content)
    meta = {'method': method, 'selected_trial': k_best, 'config': best['config'],
            'content_encoder_id': best.get('content_encoder_id'), 'uses_content': best.get('uses_content'),
            'selection_population': sel_rec['selection_population_effective'], 'fit_val_population': fit_val,
            'train_condition': (extra_manifest or {}).get('train_condition', 'all'),
            # what the predictions were made under, checked by scripts/evaluate.py (audit 2026-12-13, fairness F10)
            'task': (extra_manifest or {}).get('task'), 'label_policy': (extra_manifest or {}).get('label_policy'),
            'split_manifest_sha256': (extra_manifest or {}).get('split_manifest_sha256'),
            'config_name': Path(str(method_config)).stem,
            'selection_metric': want_m[0], 'selection_endpoint_level': want_m[1]}
    from forecasting.evaluation.runtime import runtime_record
    inf = {}
    for name, ds in (('val', val), ('test', test)):
        if ds is not None:
            sc, cuts, rt = _predict(model, ds)
            save_predictions(sel / f'{name}_pred.npz', sc, cuts, meta)
            inf[name] = rt
    fr = best.get('fit_report') or {}
    runtime = runtime_record(fr, inf.get('test') or inf.get('val'))      # format read by scripts/evaluate.py
    runtime.update({'fit_seconds_selected_trial': best.get('fit_seconds'),
                    'train_peak_gpu_mem_bytes': fr.get('peak_gpu_memory_bytes'),
                    'hpo_fit_seconds_all_trials': sum((r.get('fit_seconds') or 0.0) for _, r in recs),
                    'n_parameters': fr.get('n_parameters'), 'val_inference': inf.get('val')})
    write_json(sel / 'runtime.json', runtime)
    write_json(sel / 'trials_summary.json', [{'trial': k, 'val_selection_metric': r['val_selection_metric'],
                                              'val_pooled_auprc': r.get('val_pooled_auprc'),
                                              'params': {p: r['config'].get(p) for p in (plan['configs'][k])
                                                         if p in (flat.get('hpo') or {}).get('space', {})}}
                                             for k, r in recs])
    names = list(abl) if list(ablations) == ['all'] else [a for a in ablations if a]
    abl_out = {}
    for a in names:
        if a not in abl:
            raise SystemExit(f'unknown ablation {a!r}; known: {sorted(abl)}')
        c = dict(best['config'])
        c.pop('run_dir', None)
        c.update(abl[a])
        c['ablation'] = a
        if ablation_seed is not None:          # claim-bearing ablations: 3 training seeds (approved 2026-12-14, sec. 7)
            c['seed'] = int(ablation_seed)
        d = run_dir / 'ablations' / a
        r = fit_one(cls, c, d, train, val, content, resume, selection_population, fit_val, selector)
        m = cls.load(d / 'model', content)
        for name, ds in (('val', val), ('test', test)):
            if ds is not None:
                sc, cuts, rt = _predict(m, ds)
                save_predictions(d / f'{name}_pred.npz', sc, cuts, dict(meta, ablation=a, config=r['config'],
                                                                         seed=int(r['config'].get('seed', 0))))
        abl_out[a] = r['val_selection_metric']
    seed_out = {}
    for sd in refit_seeds:                      # selected configuration refit with other seeds
        c = dict(best['config'])
        c.pop('run_dir', None)
        c['seed'] = int(sd)
        d = run_dir / 'seeds' / f'seed{int(sd)}'
        r = fit_one(cls, c, d, train, val, content, resume, selection_population, fit_val, selector)
        m = cls.load(d / 'model', content)
        for name, ds in (('val', val), ('test', test)):
            if ds is not None:
                sc, cuts, _ = _predict(m, ds)
                save_predictions(d / f'{name}_pred.npz', sc, cuts, dict(meta, seed=int(sd), config=r['config']))
        seed_out[int(sd)] = r['val_selection_metric']
    manifest = {'method': method, 'method_config': str(method_config), 'refit_seeds': seed_out, 'method_config_sha256': sha256_file(method_config),
                'selected_trial': k_best, 'n_trials_finished': len(recs), 'n_trials_planned': plan['n_trials'],
                'val_selection_metric': best['val_selection_metric'], 'ablations': abl_out,
                'content_encoder_id': best.get('content_encoder_id'), 'code_sha256': code_hash(),
                'selection': sel_rec,
                'git_head': git_head(), 'versions': versions(), 'host': platform.node(),
                'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                **dict(extra_manifest or {})}
    from forecasting.core import observe as OB
    manifest['observation_flags'] = ((extra_manifest or {}).get('cache_manifest') or {}).get(
        'observation_flags', dict(OB.FLAGS))          # the cache's observational setting
    write_json(sel / 'manifest.json', manifest)
    return manifest


#: label-policy keys that define WHICH instances exist (cutoffs); predictions are evaluated only under the same
INSTANCE_POLICY_KEYS = ('onset_boundary', 'instance_end', 'onset_missing', 'level', 'population')


def data_binding(extra: Mapping[str, Any]) -> Dict[str, Any]:
    """What every trial, selection and refit in one run directory must share: the split manifest, the cache,
    the task, the label policy and the populations (audit 2026-12-13, splits F1)."""
    cm = extra.get('cache_manifest') or {}
    return {'split_manifest_sha256': extra['split_manifest_sha256'],
            'cache_manifest_sha256': hashlib.sha256(json.dumps(cm, sort_keys=True, default=str).encode()).hexdigest(),
            'task': extra['task'], 'label_policy': extra['label_policy'], 'train_condition': extra['train_condition'],
            'selection_population': extra['selection_population'], 'fit_val_population': extra['fit_val_population'],
            'eval_population': extra['eval_population'],
            'selection_metric': extra.get('selection_metric', 'pooled_exec_balanced_auprc'),
            'selection_endpoint': {k: (extra.get('selection_endpoint') or {}).get(k)
                                   for k in ('chosen', 'boundary', 'k_max', 'rows_digest')}}


def check_split_local_labels(cache_manifest: Mapping[str, Any], split_manifest: str) -> None:
    """Labels from a split-local calibration (labels/split_local_calibration.py) are valid only with the split
    manifest they were calibrated for; any other manifest would calibrate on its test units (audit
    2026-12-13, splits F2)."""
    calls = ((cache_manifest.get('inputs') or {}).get('labels.m2.calls_ledger') or {}).get('path')
    mp = Path(calls).parent / 'manifest.json' if calls else None
    if not mp or not mp.exists():
        return
    lm = json.loads(mp.read_text())
    if not str(lm.get('kind', '')).startswith('agentprop-split-local'):
        return
    want = lm.get('split_manifest_sha256')
    if want is None or want != sha256_file(split_manifest):
        raise SystemExit(f'the cache labels come from a split-local calibration for {lm.get("split_manifest")} '
                         f'(sha256 {want}); {split_manifest} is another manifest')


def check_binding(run_dir: Path, binding: Mapping[str, Any]) -> None:
    """Bind ``run_dir`` to ``binding`` on first use; refuse any later call with another binding (trials of
    a run directory are reused by --resume / --select, so a different manifest or cache would silently select
    models trained on other executions)."""
    p = run_dir / 'data_binding.json'
    want = json.loads(json.dumps(binding, sort_keys=True, default=str))
    if p.exists():
        have = json.loads(p.read_text())
        diff = sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))
        if diff:
            raise SystemExit(f'{run_dir} was trained with another split manifest / cache / label policy '
                             f'(differs in {diff}); use a new --run-dir')
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(p, want)


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='train a forecaster under the shared HPO protocol')
    ap.add_argument('--config', required=True, help='method config yaml (configs/<method>.yaml)')
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--data-config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--set', action='append', default=[], dest='overrides')
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--task', choices=('m2', 'm3'), default='m2')
    ap.add_argument('--population', default=None)
    ap.add_argument('--eval-population', default=None)
    ap.add_argument('--level', choices=('event', 'handoff'), default=None)
    ap.add_argument('--boundary', default=None)
    ap.add_argument('--benign-policy', default=None)
    ap.add_argument('--content-config', default=None)
    ap.add_argument('--n-trials', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None, help='training seed override (repeated-seed runs)')
    ap.add_argument('--resume', action='store_true')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--trial-index', type=int, default=None)
    g.add_argument('--select', action='store_true')
    ap.add_argument('--ablations', default='', help="'all' or comma-separated names (with --select / default mode)")
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--refit-seeds', default='', help='comma-separated seeds: refit the SELECTED configuration '
                    '(no re-tuning) and write seeds/seed<S>/{val,test}_pred.npz')
    ap.add_argument('--selection-population', choices=('perturbed', 'all'), default=None,
                    help='validation executions used for HPO selection (default: config evaluation.selection_population, '
                    "'perturbed' = the primary evaluation scope)")
    ap.add_argument('--fit-val', choices=('selection', 'all'), default=None,
                    help="validation executions passed to fit (early stopping, Platt): 'selection' (default) or 'all'")
    ap.add_argument('--from-selected', default=None,
                    help='run ONE trial: the configuration selected in this run directory (may contain {method}); '
                         'refit sensitivities at the selected configuration without re-tuning (D15)')
    ap.add_argument('--ablation-seed', type=int, default=None,
                    help='training seed of the requested ablations (default: the selected trial\'s seed)')
    ap.add_argument('--selection-metric', choices=('endpoint', 'pooled_auprc'), default=None,
                    help="model selection / early stopping statistic: 'endpoint' (default; the primary endpoint on "
                         "validation, evaluation/endpoint.py) or 'pooled_auprc' (the former metric; sensitivity)")
    ap.add_argument('--endpoint-level', default=None,
                    help='design-cell level of the selection endpoint (default: chosen from validation label counts)')
    ap.add_argument('--endpoint-boundary', default=None,
                    help="eligibility boundary of alarm rows (default evaluation.endpoint.boundary, 'evidence_free')")
    ap.add_argument('--train-condition', choices=('all', 'perturbed'), default=None,
                    help="training executions: 'all' (default) or 'perturbed' (sensitivity without benign pseudo-targets)")
    a = ap.parse_args(argv)

    from forecasting.data import config as C
    from forecasting.data.builder import cache_manifest, label_policy, load_cache, split_datasets
    install_signal_handlers()
    run_dir = Path(a.run_dir)
    cfg = C.load_config(a.data_config, a.profile, a.overrides)
    cache = a.cache_dir or C.get(cfg, 'cache.dir')
    man = json.loads(Path(a.split_manifest).read_text())
    pol = label_policy(cfg, population=a.population, level=a.level, onset_boundary=a.boundary,
                       benign_policy=a.benign_policy)
    if a.task == 'm3':
        pol['population'] = 'm3'
    recs = load_cache(cache, list(man['assignment']))
    cm = cache_manifest(cache)
    ev = C.get(cfg, 'evaluation') or {}
    sel_pop = a.selection_population or ev.get('selection_population', 'perturbed')
    fit_val = a.fit_val or ev.get('fit_val_population', 'selection')
    train_cond = a.train_condition or ev.get('train_condition', 'all')
    # test predictions cover every determinate M2 call, so the report's incomplete-evidence sensitivities
    # are scored (evaluation slices the scopes; docs/EVALUATION.md)
    test_pop = a.eval_population or (ev.get('test_population', 'all_determinate') if a.task == 'm2' else None)
    ds = split_datasets(recs, man, a.task, eval_population=test_pop, train_condition=train_cond,
                        benign_export_available=cm.get('benign_export_available', False), **pol)
    train, val, test = ds['train'][0], ds['val'][0], ds['test'][0]
    content = None
    if a.content_config:
        import yaml
        from forecasting.features.encoders import build_content
        content = build_content((yaml.safe_load(Path(a.content_config).read_text()) or {}).get('content'))
    elif _requires_content(a.config):
        raise SystemExit(f'{a.config} is content-aware (content_mode: embed / content-aware features) but no '
                         '--content-config was given; pass the shared content config (configs/content/), or use a '
                         'content-free configuration / the no_content ablation explicitly')
    extra = {'data_config': a.data_config, 'profile': a.profile, 'overrides': a.overrides, 'task': a.task,
             'label_policy': pol, 'eval_population': test_pop, 'test_prediction_population': test_pop,
             'selection_population': sel_pop, 'fit_val_population': fit_val, 'train_condition': train_cond,
             'split_manifest': a.split_manifest, 'split_manifest_sha256': sha256_file(a.split_manifest),
             'cache_dir': cache, 'cache_manifest': cm, 'content_config': a.content_config,
             'content_config_sha256': sha256_file(a.content_config) if a.content_config else None,
             'n_instances': {s: len(d[0].instances) for s, d in ds.items()},
             'dataset_census': {s: d[1] for s, d in ds.items()}}
    abl = ['all'] if a.ablations == 'all' else [x for x in a.ablations.split(',') if x]
    ep_cfg = ev.get('endpoint') or {}
    sel_metric = a.selection_metric or ep_cfg.get('selection_metric', 'endpoint')
    selector = None
    if sel_metric == 'endpoint' and a.task == 'm2':
        from forecasting.training.selection import build_selector
        selector = build_selector(val, ds['val'][1], level=a.endpoint_level or ep_cfg.get('level'),
                                  boundary=a.endpoint_boundary or ep_cfg.get('boundary', 'evidence_free'),
                                  k_max=int(ep_cfg.get('k_max', 4)))
        extra['selection_metric'] = selector.record['selection_metric']
        extra['selection_endpoint'] = selector.record
    else:
        extra['selection_metric'] = 'pooled_exec_balanced_auprc'
    check_split_local_labels(cm, a.split_manifest)
    check_binding(run_dir, data_binding(extra))
    try:
        if not a.select:
            run_trials(a.config, train, val, run_dir, content, a.n_trials, a.resume, a.trial_index, a.seed,
                       sel_pop, fit_val, selector, a.from_selected)
        if a.trial_index is None:
            seeds = [int(x) for x in a.refit_seeds.split(',') if x.strip()]
            s = select(a.config, train, val, test, run_dir, content, a.allow_partial, abl, a.resume, extra, seeds,
                       sel_pop, fit_val, selector, a.ablation_seed)
            print(json.dumps({k: s[k] for k in ('method', 'selected_trial', 'val_selection_metric', 'ablations')},
                             indent=1, default=str))
    except Interrupted as exc:
        print(f'[train] interrupted: {exc}; resumable (exit {EXIT_INTERRUPTED})', flush=True)
        return EXIT_INTERRUPTED
    return 0


if __name__ == '__main__':
    sys.exit(main())
