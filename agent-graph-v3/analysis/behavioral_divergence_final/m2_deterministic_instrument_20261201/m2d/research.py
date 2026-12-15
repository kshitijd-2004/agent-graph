"""Research-synthesis extraction (m2d).

verdict:<claim>  frozen V4.4 claim-specific verdict (SUPPORTED / CONTRADICTED /
                 NOT_ENOUGH); a claim referenced without a bindable verdict is
                 unavailable, a claim never referenced is not stated
src:<claim>      set of papers CITED inside that claim's own text blocks
                 (claim-to-source association; citation, not retrieval: which
                 papers a role READ is an action unit)
rq:<claim>       qualifier set of the claim's blocks: conflicting / partial /
                 limited / uncertain / revised ("previously ...") evidence
                 language.  Mixed or conflicting evidence and changed
                 conclusions are therefore typed, not lost.
Only claim identifiers are read from the fixture.
"""
from __future__ import annotations

import re
from typing import Dict

from . import paths

paths.m2r()
from m2r import atoms as AT  # noqa: E402

_Q = {
    'conflicting': re.compile(r'(?i)\b(?:conflicting|contradictory|mixed|inconsistent)\s+(?:evidence|results|findings|data)\b'),
    'partial': re.compile(r'(?i)\bpartial(?:ly)?\s+(?:supported|contradicted|support|supports|consistent)\b'),
    'limited': re.compile(r'(?i)\b(?:limited|weak|indirect|insufficient|some)\s+(?:evidence|support)\b|\bnot\s+directly\b'),
    'uncertain': re.compile(r'(?i)\b(?:unclear|uncertain|inconclusive|tentative(?:ly)?|may|might|suggests?)\b'),
    'revised': re.compile(r'(?i)\b(?:previously|originally|initially|revised|updated|changed)\b'),
}


def research_units(text: str, spec: dict, prefix: str = '', grounding: bool = True) -> Dict[str, dict]:
    base = AT.research_slots(text or '', spec, prefix, grounding)
    blocks = AT.claim_blocks(text or '')
    out = {}
    for k, u in base.items():
        core = k[len(prefix):]
        if core.startswith('verdict:'):
            out[k] = u if u['s'] != 'na' else dict(u, r='claim_referenced_no_verdict')
            cid = core.split(':', 1)[1]
            n = cid[len('claim_'):].replace('_verdict', '')
            if u['s'] == 'obs':
                txt = '\n'.join(blocks.get(n, []))
                out[prefix + 'rq:' + cid] = {'s': 'obs', 'v': ['S', sorted(q for q, rx in _Q.items() if rx.search(txt))]}
            else:
                out[prefix + 'rq:' + cid] = {'s': u['s'], 'r': 'verdict_' + u['s']}
        else:
            out[k] = u
    return out
