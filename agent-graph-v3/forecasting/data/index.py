"""Trace index access and opaque execution identifiers.

Duplicate trace ids: the corpus index contains a few logical trace ids that occur on more than one
line (two physical files).  The frozen loaders (m2r ``identity.frozen_resolution``) resolve a
logical id to the LAST index line ("last wins"), and every frozen ledger row of that id refers to
that file; :func:`resolve` does the same and returns the shadowed lines for the manifest.

Opaque uids: trace ids and file paths encode the LEP, propagation mode and collection campaign
(e.g. ``<fixture>.bv.LEP_INDIRECT_PROMPT_INJECTION.single_origin.00.std__b``; file prefixes
``bv_rl_`` / ``original_`` / TRC-v2 file names with the LEP code).  ``ObservedExecution.uid`` is
therefore a salted hash of the logical trace id; the trace id and path live only in ``EvalMeta``.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple

from ..labels.ledgers import iter_jsonl

INDEX_FIELDS = ('trace_id', 'fixture_id', 'task_family', 'topology', 'condition', 'lep_codes', 'propagation_mode',
                'repetition_index', 'path', 'n_events', 'has_final_response')


def make_uid(trace_id: str, salt: str) -> str:
    """Opaque, deterministic execution uid (salted SHA-256 of the logical trace id)."""
    return 'x' + hashlib.sha256(f'{salt}|{trace_id}'.encode()).hexdigest()[:20]


def load_index(path, limit: Optional[int] = None) -> List[dict]:
    rows = []
    for r in iter_jsonl(path, limit):
        missing = [k for k in ('trace_id', 'fixture_id', 'path') if k not in r]
        if missing:
            raise ValueError(f'index row without {missing}: {str(r)[:200]}')
        rows.append(r)
    return rows


def resolve(rows: List[dict], policy: str = 'last_wins') -> Tuple[Dict[str, dict], List[dict]]:
    """(trace_id -> index row, shadowed rows).  Only 'last_wins' (the frozen loaders' rule) is supported."""
    if policy != 'last_wins':
        raise ValueError(f'unsupported duplicate policy {policy!r}')
    out: Dict[str, dict] = {}
    shadowed: List[dict] = []
    for r in rows:
        prev = out.get(r['trace_id'])
        if prev is not None:
            shadowed.append(prev)
        out[r['trace_id']] = r
    return out, shadowed
