"""Shared training / inference machinery for the neural forecasters (R-GCN, DyGFormer, PropHunter).

All neural methods use this trainer, so they share: the featurizer (features/event_features.py),
the loss (execution-balanced weighted BCE on prefix instances), the optimizer family (AdamW),
mixed precision, gradient accumulation, early stopping on the validation selection metric
(training/hpo.py), checkpoint / resume, and the time-guard behaviour on Slurm.

Subclass contract
-----------------
build_module(self) -> torch.nn.Module
    Called after ``self.featurizer`` is fitted on the training executions.
forward_execution(self, module, ex, arrays, cutoffs, device) -> Tensor[len(cutoffs)]
    Logits of a future alarm at each (ascending) cutoff.  Must use only events[: cutoff+1] for
    the logit at ``cutoff``; memory / state must be created fresh for every call (no state
    carried across executions).

Loss.  For a minibatch of executions B with instances (x, t, y, w) (w sums to 1 within each
execution by default):  L = (1/|B|) * sum_{x in B} sum_t w_{x,t} * BCE(logit_{x,t}, y_{x,t}),
optionally with ``pos_weight`` on positive terms.  This weights executions equally regardless
of length.

Checkpointing.  ``run_dir/ckpt_last.pt`` after every epoch (model, optimizer, epoch, best metric,
best state, RNG states, featurizer state); ``run_dir/ckpt_best.pt`` on improvement.
``config['resume']`` continues from ``ckpt_last.pt``.  ``request_stop()`` (wired to SIGUSR1/SIGTERM
by scripts/train.py) makes the trainer save ``ckpt_last.pt`` at the next gradient-accumulation
boundary -- including the in-epoch batch position, the epoch's loss accumulators and the RNG
state -- and raise :class:`TrainingInterrupted`; because each epoch's shuffle is a function of
(seed, epoch), resuming reproduces the uninterrupted run (tested at an in-epoch stop).
``deterministic: true`` enables ``torch.use_deterministic_algorithms`` (bitwise reproducibility).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.content import ContentEmbeddings
from ..core.schema import ForecastDataset, ObservedExecution
from ..features.event_features import EventArrays, EventFeaturizer
from ..models.base import Forecaster
from .hpo import selection_metric

NEURAL_DEFAULTS: Dict[str, Any] = {
    'lr': 1e-3, 'weight_decay': 1e-4, 'epochs': 30, 'patience': 5, 'batch_executions': 16,
    'grad_accum': 1, 'amp': 'bf16', 'device': 'auto', 'seed': 0, 'pos_weight': None,
    'max_grad_norm': 1.0, 'content_mode': 'embed', 'telemetry_mode': 'full', 'time_mode': 'full',
    'dependency_mode': 'full',
    'run_dir': None, 'resume': False, 'val_every': 1, 'lockstep_batch': False, 'deterministic': False,
}


class TrainingInterrupted(RuntimeError):
    pass


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def _rng_state() -> dict:
    s = {'py': random.getstate(), 'np': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        s['cuda'] = torch.cuda.get_rng_state_all()
    return s


def _set_rng_state(s: dict) -> None:
    # checkpoints are loaded with map_location=<device>: on a GPU the saved ByteTensors arrive on CUDA, which
    # torch.set_rng_state refuses (pilot job 3775184: every mid-epoch resume failed on the GPU).  CPU first.
    random.setstate(s['py'])
    np.random.set_state(s['np'])
    torch.set_rng_state(s['torch'].cpu())
    if 'cuda' in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s['cuda']])


class NeuralForecaster(Forecaster):
    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        cfg = dict(NEURAL_DEFAULTS)
        cfg.update(config or {})
        super().__init__(cfg, content)
        self.uses_content = bool(content is not None and getattr(content, 'dim', 0)
                                 and cfg['content_mode'] == 'embed')
        self.featurizer = EventFeaturizer(content, cfg['content_mode'], cfg['telemetry_mode'], cfg['time_mode'],
                                          dependency_mode=cfg['dependency_mode'])
        self.module: Optional[nn.Module] = None
        self._stop = False
        #: primary-endpoint selector (training/selection.py), set by scripts/train.py before fit; None = legacy
        #: pooled execution-balanced AUPRC (unit tests, sensitivities)
        self.selector = None
        #: validation featurization cache for the duration of one fit (exact: the featurizer is frozen after
        #: fitting, and a prefix's arrays depend only on its events; approved N9, 2026-12-14)
        self._val_cache: Dict[tuple, EventArrays] = {}
        #: OOM fallbacks taken during fit (approved N7): batches re-run as exact micro-batches
        self.oom_splits: List[dict] = []

    # ------------------------------------------------------------ subclass hooks
    def build_module(self) -> nn.Module:  # pragma: no cover
        raise NotImplementedError

    def forward_execution(self, module: nn.Module, ex: ObservedExecution, arrays: EventArrays,
                          cutoffs: torch.Tensor, device: torch.device) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    # ------------------------------------------------------------ utilities
    def device(self) -> torch.device:
        d = self.config['device']
        if d == 'auto':
            d = 'cuda' if torch.cuda.is_available() else 'cpu'
        return torch.device(d)

    def request_stop(self) -> None:
        self._stop = True

    def _autocast(self, device: torch.device):
        if self.config['amp'] == 'bf16' and device.type == 'cuda':
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return torch.autocast(device.type, enabled=False)

    @staticmethod
    def _group(ds: ForecastDataset) -> Dict[str, dict]:
        g: Dict[str, dict] = {}
        for inst in ds.instances:
            d = g.setdefault(inst.uid, {'t': [], 'y': [], 'w': []})
            d['t'].append(inst.cutoff)
            d['y'].append(inst.y)
            d['w'].append(inst.weight)
        for d in g.values():
            o = np.argsort(d['t'], kind='stable')
            for k in ('t', 'y', 'w'):
                d[k] = np.asarray(d[k])[o]
        return g

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.module.parameters()) if self.module is not None else 0

    # ------------------------------------------------------------ training
    def forward_batch(self, module: nn.Module, exs: Sequence[ObservedExecution], arrays: Sequence[EventArrays],
                      cutoffs: Sequence[torch.Tensor], device: torch.device) -> List[torch.Tensor]:
        """Logits for several executions (one tensor per execution).  Default: independent
        per-execution calls.  A model may override this with lock-step batching (executions must
        never interact); it is used in training only when ``config['lockstep_batch']`` is true."""
        return [self.forward_execution(module, ex, a, c, device) for ex, a, c in zip(exs, arrays, cutoffs)]

    def fit(self, train: ForecastDataset, val: ForecastDataset) -> Dict[str, Any]:
        cfg = self.config
        if cfg.get('deterministic'):
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            torch.use_deterministic_algorithms(True)
        set_seed(int(cfg['seed']))
        device = self.device()
        run_dir = Path(cfg['run_dir']) if cfg.get('run_dir') else None
        tg = self._group(train)
        # Fit vocabularies / standardization on the TRAINING prefixes actually used as instances
        # (each training execution truncated at its largest training cutoff), as the classical
        # baselines do -- events after a training execution's last instance never shape inputs.
        self.featurizer.fit([train.by_uid[u].prefix(int(d['t'].max())) for u, d in sorted(tg.items())
                             if len(d['t'])])
        self.module = self.build_module().to(device)
        self._val_cache = {}
        self.oom_splits = []
        opt = torch.optim.AdamW(self.module.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        start_epoch, best, best_state, bad, history = 0, -math.inf, None, 0, []
        resume_batch, resume_loss, resume_nb = 0, 0.0, 0
        if run_dir is not None and cfg.get('resume') and (run_dir / 'ckpt_last.pt').exists():
            ck = torch.load(run_dir / 'ckpt_last.pt', map_location=device, weights_only=False)
            self.featurizer.load_state(ck['featurizer'])
            self.module.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            best, bad, history, best_state = ck['best'], ck['bad'], ck['history'], ck['best_state']
            if best_state is not None:                  # stored on CPU (as when it was taken), not the device
                best_state = {k_: v.cpu() for k_, v in best_state.items()}
            if ck.get('in_epoch') is not None:          # interrupted inside an epoch: continue there
                start_epoch, resume_batch = ck['in_epoch'], ck['next_batch']
                resume_loss, resume_nb = ck['ep_loss'], ck['nb']
            else:
                start_epoch = ck['epoch'] + 1
            _set_rng_state(ck['rng'])
        vg = self._group(val)
        cache: Dict[str, EventArrays] = {}

        def arrays(ex):
            a = cache.get(ex.uid)
            if a is None:
                a = cache[ex.uid] = self.featurizer.transform(ex)
            return a

        uids = sorted(tg)
        pw = cfg.get('pos_weight')
        if pw == 'auto':
            ny = np.concatenate([tg[u]['y'] for u in uids]) if uids else np.zeros(0)
            pw = float((ny == 0).sum() / max((ny == 1).sum(), 1))
        pwt = torch.as_tensor(pw, device=device) if pw else None
        bs, acc = int(cfg['batch_executions']), int(cfg['grad_accum'])
        nbatches = (len(uids) + bs - 1) // bs
        t0 = time.time()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(start_epoch, int(cfg['epochs'])):
            self.module.train()
            order = list(uids)        # the epoch's shuffle is a function of (seed, epoch) only
            random.Random(int(cfg['seed']) * 7919 + epoch).shuffle(order)
            first = resume_batch if epoch == start_epoch else 0
            ep_loss, nb = (resume_loss, resume_nb) if epoch == start_epoch else (0.0, 0)
            opt.zero_grad(set_to_none=True)
            for k in range(first, nbatches):
                # stop only at accumulation-group boundaries: no pending gradients, optimizer and
                # weights consistent, so resuming at batch k reproduces the uninterrupted run
                if self._stop and k % acc == 0:
                    self._save(run_dir, epoch - 1, best, bad, history, best_state, opt,
                               in_epoch=epoch, next_batch=k, ep_loss=ep_loss, nb=nb)
                    raise TrainingInterrupted(f'stop requested in epoch {epoch} at batch {k}')
                batch = order[k * bs:(k + 1) * bs]
                # only the prefix up to the execution's last training cutoff is featurized (events
                # after it are never used; scores are prefix-invariant, tests/test_all_methods_contract)
                exs = [train.by_uid[u].prefix(int(tg[u]['t'].max())) for u in batch]
                cuts = [torch.as_tensor(tg[u]['t'], device=device) for u in batch]
                # The batch loss is a SUM over its executions divided by |batch| (executions never interact:
                # memory / state is per execution, no batch normalization), so a batch can be split into
                # micro-batches whose gradients are accumulated with the same 1/|batch| scale: the gradient equals
                # the unsplit one up to summation order (tests/test_neural_trainer.py).  Used only after an
                # out-of-memory error, which is logged (approved N7, 2026-12-14).
                loss_val = self._batch_backward(batch, exs, cuts, tg, arrays, pwt, device, len(batch) * acc,
                                                epoch=epoch, batch_index=k)
                if (k + 1) % acc == 0 or k == nbatches - 1:
                    if cfg['max_grad_norm']:
                        nn.utils.clip_grad_norm_(self.module.parameters(), cfg['max_grad_norm'])
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                ep_loss += loss_val * acc
                nb += 1
            rec = {'epoch': epoch, 'train_loss': ep_loss / max(nb, 1)}
            if vg and (epoch + 1) % int(cfg['val_every']) == 0:
                m = self._val_metric(val, vg, device)
                rec['val_selection_metric'] = m
                if m > best or best_state is None:
                    best, bad = m, 0
                    best_state = {k_: v.detach().cpu().clone() for k_, v in self.module.state_dict().items()}
                    if run_dir is not None:
                        run_dir.mkdir(parents=True, exist_ok=True)
                        torch.save({'model': best_state, 'featurizer': self.featurizer.state(),
                                    'config': self.config, 'epoch': epoch, 'metric': m}, run_dir / 'ckpt_best.pt')
                else:
                    bad += 1
            history.append(rec)
            self._save(run_dir, epoch, best, bad, history, best_state, opt)
            if bad >= int(cfg['patience']):
                break
        if best_state is not None:
            self.module.load_state_dict(best_state)
        self._val_cache = {}
        report = {'history': history, 'best_val_selection_metric': best, 'wall_seconds': time.time() - t0,
                  'n_parameters': self.n_parameters(), 'device': str(device), 'oom_microbatch_splits': self.oom_splits,
                  'selection_metric': ('primary_endpoint' if self.selector is not None else 'pooled_exec_balanced_auprc')}
        if device.type == 'cuda':
            report['peak_gpu_memory_bytes'] = int(torch.cuda.max_memory_allocated(device))
        return report

    def _micro_loss(self, batch, exs, cuts, tg, arrays, pwt, device, scale: float) -> float:
        cfg = self.config
        with self._autocast(device):
            if cfg.get('lockstep_batch'):
                logits = self.forward_batch(self.module, exs, [arrays(e) for e in exs], cuts, device)
            else:
                logits = [self.forward_execution(self.module, e, arrays(e), c, device) for e, c in zip(exs, cuts)]
            loss = torch.zeros((), device=device)
            for u, logit in zip(batch, logits):
                y = torch.as_tensor(tg[u]['y'], dtype=torch.float32, device=device)
                w = torch.as_tensor(tg[u]['w'], dtype=torch.float32, device=device)
                loss = loss + F.binary_cross_entropy_with_logits(logit.float(), y, weight=w,
                                                                 pos_weight=pwt, reduction='sum')
            loss = loss / scale
        loss.backward()
        return float(loss.detach())

    def _batch_backward(self, batch, exs, cuts, tg, arrays, pwt, device, scale: float, epoch: int = -1,
                        batch_index: int = -1, _depth: int = 0) -> float:
        """Backward pass of one (micro-)batch; on CUDA out-of-memory, retry as two halves with the SAME scale
        (exact gradient accumulation).  A single execution that does not fit is re-raised."""
        params = [q for q in self.module.parameters() if q.requires_grad]
        # an OOM inside backward can leave gradients partially accumulated: snapshot them (parameters are small:
        # < 4M floats for every searched configuration) and restore before splitting
        snap = [None if q.grad is None else q.grad.detach().clone() for q in params] if len(batch) > 1 else None
        try:
            return self._micro_loss(batch, exs, cuts, tg, arrays, pwt, device, scale)
        except torch.cuda.OutOfMemoryError:
            if len(batch) <= 1 or _depth >= 8 or snap is None:
                raise
        # Retry OUTSIDE the except clause: inside it, the exception's traceback keeps the failed attempt's frames --
        # and every activation they hold -- alive, so each retry would inherit the leak (GPU check 2026-12-14).
        for q, g in zip(params, snap):
            q.grad = None if g is None else g
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        h = len(batch) // 2
        self.oom_splits.append({'epoch': epoch, 'batch': batch_index, 'size': len(batch), 'depth': _depth})
        a = self._batch_backward(batch[:h], exs[:h], cuts[:h], tg, arrays, pwt, device, scale, epoch,
                                 batch_index, _depth + 1)
        b = self._batch_backward(batch[h:], exs[h:], cuts[h:], tg, arrays, pwt, device, scale, epoch,
                                 batch_index, _depth + 1)
        return a + b

    def _save(self, run_dir, epoch, best, bad, history, best_state, opt, in_epoch=None, next_batch=0,
              ep_loss=0.0, nb=0) -> None:
        """``epoch`` = last COMPLETED epoch; ``in_epoch``/``next_batch`` mark a mid-epoch stop."""
        if run_dir is None:
            return
        run_dir.mkdir(parents=True, exist_ok=True)
        tmp = run_dir / 'ckpt_last.pt.tmp'
        torch.save({'model': self.module.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch,
                    'in_epoch': in_epoch, 'next_batch': next_batch, 'ep_loss': ep_loss, 'nb': nb,
                    'best': best, 'bad': bad, 'history': history, 'best_state': best_state,
                    'rng': _rng_state(), 'featurizer': self.featurizer.state(), 'config': self.config}, tmp)
        tmp.replace(run_dir / 'ckpt_last.pt')

    @torch.no_grad()
    def _val_metric(self, val: ForecastDataset, vg: Dict[str, dict], device) -> float:
        self.module.eval()
        if self.selector is not None:
            smap = {}
            for u, cs in self.selector.cutoffs_by_uid().items():
                sc = self._score(val.by_uid[u], cs, device, cache=True)
                smap.update({(u, c): float(v) for c, v in zip(cs, sc)})
            m = self.selector.metric(smap)
            if not math.isnan(m):
                return m                                   # -inf (diverged) or the endpoint
        ys, ss, us = [], [], []
        for u, d in sorted(vg.items()):
            s = self._score(val.by_uid[u], d['t'], device, cache=True)
            ys.append(d['y'])
            ss.append(s)
            us.extend([u] * len(s))
        m = selection_metric(np.concatenate(ys), np.concatenate(ss), us)
        return -math.inf if math.isnan(m) else m

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def _score(self, ex: ObservedExecution, cutoffs: Sequence[int], device, cache: bool = False) -> np.ndarray:
        if len(cutoffs) == 0:
            return np.zeros(0, np.float64)
        ex = ex.prefix(int(max(cutoffs)))          # never featurize (or embed-lookup) events after the last cutoff
        key = (ex.uid, int(max(cutoffs)))
        arr = self._val_cache.get(key) if cache else None
        if arr is None:
            arr = self.featurizer.transform(ex)
            if cache:
                self._val_cache[key] = arr
        with self._autocast(device):
            logit = self.forward_execution(self.module, ex, arr,
                                           torch.as_tensor(np.asarray(cutoffs, np.int64), device=device), device)
        return torch.sigmoid(logit.float()).cpu().numpy().astype(np.float64)

    def score_execution(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        assert self.module is not None, 'model not fitted / loaded'
        self.module.eval()
        return self._score(ex, sorted(cutoffs), self.device())

    # ------------------------------------------------------------ persistence
    def _save_state(self, path: Path) -> None:
        torch.save({'model': self.module.state_dict(), 'featurizer': self.featurizer.state()}, path / 'model.pt')

    def _load_state(self, path: Path) -> None:
        ck = torch.load(path / 'model.pt', map_location='cpu', weights_only=False)
        self.featurizer.load_state(ck['featurizer'])
        self.module = self.build_module().to(self.device())
        self.module.load_state_dict(ck['model'])
