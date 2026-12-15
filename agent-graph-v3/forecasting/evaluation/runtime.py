"""Recorded compute fields: per-event inference latency, peak GPU memory, training runtime.

``time_scoring(forecaster, ds)`` scores every execution of ``ds`` once (all its cutoffs in one
``score_execution`` call, the streaming use) and records
  inference_seconds        wall time of all score_execution calls
  n_events_processed       sum over executions of (max cutoff + 1): events a streaming monitor reads
  per_event_latency_ms     inference_seconds / n_events_processed * 1000
  per_instance_latency_ms  inference_seconds / #instances * 1000
  peak_gpu_mem_bytes       torch.cuda.max_memory_allocated() after a reset (None without CUDA)
Training runtime is taken from the forecaster's fit report (``train_seconds`` / ``wall_seconds``).
"""
from __future__ import annotations

import time
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from ..core.schema import ForecastDataset


def _cuda():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except Exception:  # pragma: no cover - environment dependent
        return None


def time_scoring(forecaster, ds: ForecastDataset) -> Tuple[Dict[str, np.ndarray], Dict[str, Optional[float]]]:
    torch = _cuda()
    if torch is not None:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    cut = ds.cutoffs_by_uid()
    scores: Dict[str, np.ndarray] = {}
    n_events = 0
    t0 = time.perf_counter()
    for uid, cs in cut.items():
        scores[uid] = np.asarray(forecaster.score_execution(ds.by_uid[uid], cs), np.float64)
        n_events += cs[-1] + 1
    if torch is not None:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n_inst = sum(len(v) for v in cut.values())
    rec = {'inference_seconds': dt, 'n_events_processed': n_events, 'n_instances': n_inst,
           'per_event_latency_ms': 1000 * dt / max(n_events, 1), 'per_instance_latency_ms': 1000 * dt / max(n_inst, 1),
           'peak_gpu_mem_bytes': int(torch.cuda.max_memory_allocated()) if torch is not None else None}
    return scores, rec


def runtime_record(fit_report: Optional[Mapping] = None, inference: Optional[Mapping] = None) -> Dict[str, object]:
    fit_report = dict(fit_report or {})
    out = {'train_seconds': fit_report.get('train_seconds', fit_report.get('wall_seconds'))}
    out.update(dict(inference or {}))
    return out
