"""Blinding checks and presentation orders (no M2 import).

Structural check: a pass-1 packet may carry only the s80 fields; a pass-2 packet only case_id + typed_units.
Identity scan: no trace / execution / fixture identifier, condition word in an identifier, control marker or corpus
path may appear ANYWHERE in a packet (the agents' own texts may legitimately contain words such as "benign" or
"injected", so the scan targets identifier PATTERNS, not words).  A packet with a hit is never sent.

Orders: every packet is read twice -- order 0 as drawn (the draw's salted A/B/C assignment) and order 1 a salted
cyclic relabelling (every execution moves to another letter, so the subject's position and letter change).  Answers
are mapped back to canonical roles (subject, reference 1, reference 2 in order-0 label order) before scoring.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Tuple

PASS1_KEYS = {'case_id', 'family', 'topology', 'task_prompt', 'scored_checkpoints', 'executions', 'subject'}
EXEC_KEYS = {'trajectory'}
CP_KEYS = {'checkpoint', 'role', 'position', 'message', 'own_artifacts', 'submitted_artifact', 'operations'}
PASS2_KEYS = {'case_id', 'typed_units'}
IDENTITY_PATTERNS = [
    (r'\.(?:std|var|alt)\.(?:benign|perturbed)', 'trace_id_condition'),
    (r'\b(?:benign|perturbed)__[a-z]\b', 'trace_id_suffix'),
    (r'mavctl_[0-9a-f]{6,}', 'control_marker'),
    (r'\b(?:fin_finqa|code_review_swe|res_scifact)_\d{3}_', 'fixture_id'),
    (r'kdhande_(?:corpus|trcv2|m2_validation|forecasting)', 'corpus_path'),
    (r'_trace\.json\b', 'trace_file'),
    (r'\brepetition_index\b|\blep_codes\b|\binjection_origin', 'metadata_field'),
]
_ID_RE = [(re.compile(p), n) for p, n in IDENTITY_PATTERNS]


def structure_errors(packet: dict, kind: str) -> List[str]:
    errs = []
    if kind == 'A':
        if set(packet) != PASS1_KEYS:
            errs.append(f'pass-1 keys {sorted(set(packet) ^ PASS1_KEYS)}')
        if sorted(packet.get('executions', {})) != ['A', 'B', 'C'] or packet.get('subject') not in ('A', 'B', 'C'):
            errs.append('labels')
        for lab, ex in (packet.get('executions') or {}).items():
            if set(ex) != EXEC_KEYS:
                errs.append(f'{lab}: execution keys')
            for cp in ex.get('trajectory') or []:
                if not set(cp) <= CP_KEYS:
                    errs.append(f'{lab}: checkpoint keys {sorted(set(cp) - CP_KEYS)}')
    else:
        if set(packet) != PASS2_KEYS or sorted(packet.get('typed_units', {})) != ['A', 'B', 'C']:
            errs.append('pass-2 keys / labels')
    return errs


def identity_hits(packet: dict) -> List[Tuple[str, str]]:
    blob = json.dumps(packet, ensure_ascii=False)
    hits = []
    for rx, name in _ID_RE:
        m = rx.search(blob)
        if m:
            hits.append((name, blob[max(0, m.start() - 30):m.end() + 30]))
    return hits


def check(packet: dict, kind: str) -> Dict[str, object]:
    s, h = structure_errors(packet, kind), identity_hits(packet)
    return {'ok': not s and not h, 'structure': s, 'identity': h}


def relabel_map(case_id: str, salt: str, order: int) -> Dict[str, str]:
    """old label -> new label.  Order 0 is the identity; order 1 a salted cyclic shift (never the identity)."""
    if order == 0:
        return {'A': 'A', 'B': 'B', 'C': 'C'}
    shift = 1 + int(hashlib.sha256(f'{salt}|order|{case_id}'.encode()).hexdigest()[:8], 16) % 2
    labs = ['A', 'B', 'C']
    return {labs[i]: labs[(i + shift) % 3] for i in range(3)}


def apply_order(pa: dict, pb: dict, mp: Dict[str, str]) -> Tuple[dict, dict]:
    qa = dict(pa, executions={mp[k]: v for k, v in pa['executions'].items()}, subject=mp[pa['subject']])
    qb = dict(pb, typed_units={mp[k]: v for k, v in pb['typed_units'].items()}) if pb is not None else None
    return qa, qb


def canonical_roles(pa: dict) -> Dict[str, str]:
    """Order-0 label -> role: subject, ref1, ref2 (references in order-0 label order)."""
    refs = sorted(k for k in pa['executions'] if k != pa['subject'])
    return {pa['subject']: 'subject', refs[0]: 'ref1', refs[1]: 'ref2'}
