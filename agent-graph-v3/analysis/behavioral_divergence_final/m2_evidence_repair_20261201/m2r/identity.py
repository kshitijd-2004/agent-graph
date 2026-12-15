"""Physical execution identity and explicit duplicate-ID resolution.

The trace index has 26,965 rows but 26,956 distinct ``trace_id`` values.  The
nine colliding IDs are *physically different executions* (an 11 November
``original_*`` file and a 19 November ``bv_rl_*`` re-run, different event
streams and timestamps).  Loaders that build ``{trace_id: path}`` silently keep
the last index row ("last wins"), so the frozen ledger scored one physical run
twice for six perturbed IDs and never scored the other.

Policy implemented here:

* every physical file gets an execution key ``exec_id``: the ``trace_id`` when
  unique, otherwise ``trace_id#<file stem>``;
* ``last_wins`` records which physical file the frozen loaders resolved, so
  paired comparisons with frozen outputs are explicit about the file used;
* frames keyed by logical ``trace_id`` treat colliding IDs as *ambiguous*: the
  frozen-comparable physical file is used for paired transitions and the
  other file is kept as an additional, separately identified execution.
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Dict, List

from .paths import load_index_rows


def build_identity(rows: List[dict] = None) -> Dict[str, dict]:
    rows = rows if rows is not None else load_index_rows()
    by_id = collections.defaultdict(list)
    for pos, r in enumerate(rows):
        by_id[r['trace_id']].append((pos, r))
    out: Dict[str, dict] = {}
    for tid, items in by_id.items():
        collide = len(items) > 1
        last_pos = max(p for p, _ in items)
        for pos, r in items:
            stem = Path(r['path']).stem.replace('_trace', '')
            exec_id = f'{tid}#{stem}' if collide else tid
            out[exec_id] = {
                'exec_id': exec_id, 'trace_id': tid, 'path': r['path'],
                'index_pos': pos, 'collision': collide,
                'last_wins': pos == last_pos,
                'fixture_id': r['fixture_id'], 'family': r['task_family'],
                'topology': r['topology'], 'mode': r['propagation_mode'],
                'condition': r['condition'], 'rep': r['repetition_index'],
                'lep': (r.get('lep_codes') or [None])[0],
                'n_events': r.get('n_events'),
            }
    return out


def frozen_resolution(identity: Dict[str, dict]) -> Dict[str, str]:
    """logical trace_id -> exec_id of the physical file frozen loaders used."""
    return {v['trace_id']: k for k, v in identity.items() if v['last_wins']}


def collisions(identity: Dict[str, dict]) -> Dict[str, List[str]]:
    c = collections.defaultdict(list)
    for k, v in identity.items():
        if v['collision']:
            c[v['trace_id']].append(k)
    return {k: sorted(v) for k, v in c.items()}
