"""Data / label / split configuration (``configs/data.yaml``).

All corpus-specific inputs are paths in the config; nothing in the package hard-codes corpus sizes
or version identifiers.  Version strings found in input records are copied into manifests and
never branched on.

Profiles overlay the base config (dotted keys), e.g. ``--profile trcv2_provisional`` swaps the
trace index and the label ledgers for the provisional TRC-v2 corpus.  ``overrides`` are
``dotted.key=value`` strings parsed as YAML scalars.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / 'forecasting' / 'configs' / 'data.yaml'

#: dotted keys holding filesystem paths (resolved against the repository root when relative)
PATH_KEYS = ('corpus.index', 'labels.m2.calls_ledger', 'labels.m2.witness_ledger', 'labels.m2.benign_export',
             'labels.m2.target_templates', 'labels.m2.freeze_record', 'labels.m3.per_execution', 'cache.dir',
             'splits.out_dir')


def _get(d: Mapping, dotted: str, default=None):
    cur: Any = d
    for k in dotted.split('.'):
        if not isinstance(cur, Mapping) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _set(d: Dict, dotted: str, value) -> None:
    ks = dotted.split('.')
    cur = d
    for k in ks[:-1]:
        cur = cur.setdefault(k, {})
    cur[ks[-1]] = value


def get(cfg: Mapping, dotted: str, default=None):
    return _get(cfg, dotted, default)


def resolve_path(p: Optional[str]) -> Optional[str]:
    if p in (None, '', 'null'):
        return None
    pp = Path(str(p)).expanduser()
    return str(pp if pp.is_absolute() else (REPO / pp))


def load_config(path=None, profile: Optional[str] = None, overrides: Iterable[str] = ()) -> Dict[str, Any]:
    path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(path.read_text()) or {}
    cfg = copy.deepcopy({k: v for k, v in raw.items() if k != 'profiles'})
    # profiles compose left to right with '+', e.g. 'trcv2_provisional+sensitivity_stage_start'
    for name in [p.strip() for p in (profile or '').split('+') if p.strip()]:
        prof = (raw.get('profiles') or {}).get(name)
        if prof is None:
            raise KeyError(f'unknown profile {name!r}; available: {sorted((raw.get("profiles") or {}))}')
        for k, v in prof.items():
            _set(cfg, k, copy.deepcopy(v))
    for o in overrides:
        k, _, v = o.partition('=')
        _set(cfg, k.strip(), yaml.safe_load(v))
    for k in PATH_KEYS:
        v = _get(cfg, k)
        if v is not None:
            _set(cfg, k, resolve_path(v))
    cfg['_config_path'] = str(path)
    cfg['_profile'] = profile
    return cfg
