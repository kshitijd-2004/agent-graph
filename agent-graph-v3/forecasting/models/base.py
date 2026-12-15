"""Common forecaster interface.

Every method -- heuristic, Independent Cascade, XGBoost, R-GCN, DyGFormer, PropHunter -- implements
:class:`Forecaster`.  The evaluation harness only ever calls :meth:`Forecaster.score_execution`,
whose contract is the leakage contract of the benchmark:

    score_execution(ex, cutoffs)[k]  is a function of  ex.events[: cutoffs[k] + 1]  and
    ex.context  ONLY (plus parameters fitted on training data).

``forecasting.core.leakage.check_prefix_invariance`` verifies this for any forecaster by
re-scoring truncated and future-mutated copies of the execution.

Training data reach a model only as ``ForecastDataset.model_view()`` (no ``EvalMeta``).
"""
from __future__ import annotations

import abc
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from ..core.content import ContentEmbeddings
from ..core.schema import ForecastDataset, ObservedExecution


class Forecaster(abc.ABC):
    #: registry name, e.g. 'structural', 'telemetry_xgb', 'independent_cascade', 'xgboost',
    #: 'rgcn', 'dygformer', 'prophunter'
    name: str = 'base'
    #: whether the configuration reads event content (content-aware) -- recorded in manifests
    uses_content: bool = False

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        self.config = dict(config)
        self.content = content

    # ---------------------------------------------------------------- training
    @abc.abstractmethod
    def fit(self, train: ForecastDataset, val: ForecastDataset) -> Dict[str, Any]:
        """Fit on ``train`` (model selection / early stopping on ``val`` only).  Returns a JSON-
        serializable fit report (epochs, best validation metric, wall time, ...)."""

    # ---------------------------------------------------------------- inference
    @abc.abstractmethod
    def score_execution(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        """Probability of a future alarm at each cutoff (ascending cutoffs).  Must depend only on
        ``ex.events[: cutoff + 1]`` and ``ex.context``."""

    def score(self, ds: ForecastDataset) -> Dict[str, np.ndarray]:
        cut = ds.cutoffs_by_uid()
        return {uid: np.asarray(self.score_execution(ds.by_uid[uid], cs), np.float64)
                for uid, cs in cut.items()}

    # ---------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / 'config.json').write_text(json.dumps(self.config, sort_keys=True, indent=1))
        self._save_state(path)

    @classmethod
    def load(cls, path: Path, content: Optional[ContentEmbeddings] = None) -> 'Forecaster':
        path = Path(path)
        obj = cls(json.loads((path / 'config.json').read_text()), content)
        obj._load_state(path)
        return obj

    def _save_state(self, path: Path) -> None:   # pragma: no cover - overridden
        raise NotImplementedError

    def _load_state(self, path: Path) -> None:   # pragma: no cover - overridden
        raise NotImplementedError


REGISTRY: Dict[str, type] = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls
