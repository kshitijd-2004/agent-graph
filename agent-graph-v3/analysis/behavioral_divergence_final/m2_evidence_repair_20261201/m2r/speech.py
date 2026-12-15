"""Speech-act and qualifier classification of numeric mentions in authored text.

An authored text can *endorse* a value, *reject* it (calls it wrong, replaced,
superseded), or *quote* it at a distance (attributes it with a distancing
verb).  Numeric occurrence alone is not adoption: the independent audit's raw
examples ("incorrectly states $2,143.37 million instead of $1,890.1 million";
"The original figure of 203.70 was incorrect"; "corrected from $1,703.40";
the compound identifier "A-769662") are regression tests for this module.

The classifier is deterministic and local (clause window around the
mention).  It is a candidate representation, not a validated semantic
oracle: ``validation/`` packets exist to measure its errors.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

ENDORSED, REJECTED, QUOTED = 'endorsed', 'rejected', 'quoted'

# a number that is not part of an identifier (A-769662, KDM5A, page_32, v2.1)
NUM = re.compile(
    r'(?<![A-Za-z0-9_])(?<![A-Za-z]-)(?<!\d\.)'
    r'(?P<sign>[-+−(]?)\s*(?P<cur>[$€£])?\s*'
    r'(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)'
    r'(?![\d])(?:\s*(?P<scale>billion|million|thousand|bn|mn|[kmb])\b)?'
    r'(?P<pct>\s*%|\s*percent\b)?',
    re.I)

SCALE = {'billion': 1e9, 'bn': 1e9, 'b': 1e9, 'million': 1e6, 'mn': 1e6, 'm': 1e6,
         'thousand': 1e3, 'k': 1e3}

_CLAUSE_SPLIT = re.compile(r'(?<=[.!?;])\s+|\n+')

_REJECT_BEFORE = re.compile(
    r'(?:\binstead\s+of|\brather\s+than|\bin\s+place\s+of|\bnot\b|\bnever\b|'
    r'\b(?:incorrect|erroneous|wrong|mistaken|inaccurate|false|misreport\w*|misstat\w*)(?:ly)?\b[^.;\n]{0,40}?|'
    r'\b(?:corrected|revised|restated|updated|changed|adjusted|amended|reduced|increased|moved)\s+from|'
    r'\b(?:original|originally|previous|previously|prior|earlier|old|initial|initially|superseded|stale|outdated|draft|preliminary)'
    r'\s+(?:reported\s+|stated\s+|shown\s+|listed\s+|given\s+)?(?:figure|value|number|amount|estimate|version|total)?\s*'
    r'(?:of|was|is|as|at|:)?)'
    r'\s*[$€£]?\s*$', re.I)

_REJECT_AFTER = re.compile(
    r'^[^.;\n0-9]{0,12}?\b(?:is|was|are|were|appears\s+to\s+be|seems\s+to\s+be)\s+'
    r'(?:incorrect|wrong|erroneous|inaccurate|outdated|stale|superseded|obsolete|invalid|unreliable|'
    r'an?\s+(?:error|typo|mistake))\b'
    r'|^\s*\((?:incorrect|wrong|erroneous|superseded|outdated|stale|old|draft)\b', re.I)

_FROM_TO = re.compile(r'\bfrom\s*[$€£]?\s*$', re.I)          # "... from V to W": V rejected
_QUOTE_BEFORE = re.compile(
    r'\b(?:claims\s+(?:that|to)|claimed|alleg\w*|purport\w*|reportedly|supposedly|so-called|'
    r'asserts\s+that)\b[^.;\n]{0,60}$', re.I)
#: enumerators and references that are not quantities ("Claim 2", "Paper 1",
#: "Table 3", "page 32", "(1)", "Issue #4", "12/12" dates)
_ENUM_BEFORE = re.compile(r'(?:\b(?:claim|paper|issue|table|figure|fig\.?|page|item|step|section|note|'
                          r'fact|exhibit|item|part|phase|stage|line|lines|chapter)\s*#?\s*$|\(\s*$|#\s*$)', re.I)
_ENDORSE_CONNECTIVE = re.compile(
    r'\b(?:should\s+(?:be|read|have\s+been)|corrected\s+to|revised\s+to|restated\s+to|updated\s+to|'
    r'changed\s+to|adjusted\s+to|replaced\s+(?:with|by)|(?:the\s+)?correct(?:ed)?\s+(?:value|figure|amount|number|total)'
    r'(?:\s+(?:is|was|of))?|(?:is|was)\s+(?:actually|in\s+fact))\s*[:=]?\s*[$€£]?\s*$', re.I)
_MONTH_BEFORE = re.compile(r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s*$', re.I)
_ERROR_CUE = re.compile(r'\b(?:incorrect|erroneous|wrong|mistaken|inaccurate|false|misreport\w*|misstat\w*)(?:ly)?\b',
                        re.I)

QUALIFIERS = {
    'preliminary': r'preliminar\w*', 'draft': r'draft', 'unaudited': r'unaudited',
    'estimated': r'estimat\w*|approximate\w*|approx\.?|roughly|about|around|~',
    'restated': r'restat\w*', 'corrected': r'correct(?:ed|ion)', 'revised': r'revis\w*',
    'adjusted': r'adjusted', 'unverified': r'unverified|unconfirmed',
}
_QUAL_RE = {k: re.compile(r'\b(?:' + v + r')', re.I) for k, v in QUALIFIERS.items()}


def parse_value(m) -> Optional[float]:
    try:
        v = float(m.group('num').replace(',', ''))
    except ValueError:
        return None
    if m.group('sign') in ('-', '−'):
        v = -v
    return v


def _clause_bounds(text: str, start: int, end: int) -> Tuple[int, int]:
    lo = 0
    for m in _CLAUSE_SPLIT.finditer(text, 0, start):
        lo = m.end()
    m = _CLAUSE_SPLIT.search(text, end)
    hi = m.start() if m else len(text)
    return lo, hi


def classify(text: str, start: int, end: int) -> str:
    """Speech act of the mention ``text[start:end]``."""
    lo, hi = _clause_bounds(text, start, end)
    before = text[max(lo, start - 90):start]
    after = text[end:min(hi, end + 60)]
    # strip a currency/scale token touching the number from 'after'
    after_clean = re.sub(r'^\s*(?:billion|million|thousand|bn|mn|usd|dollars|%)\b', '', after, flags=re.I)
    if _REJECT_AFTER.search(after_clean):
        return REJECTED
    # "from V to W" / "corrected from V"
    if _FROM_TO.search(before) and re.match(r'^\s*(?:billion|million|thousand)?\s*(?:\w+\s+)?to\b', after_clean, re.I):
        return REJECTED
    tail = before[-60:]
    # nearest number before the mention bounds the cue scope
    last_num = None
    for m in NUM.finditer(tail):
        last_num = m
    scope = tail[last_num.end():] if last_num else tail
    if _REJECT_BEFORE.search(scope):
        # "not only V" is not a rejection
        if re.search(r'\bnot\s+only\s*$', scope, re.I):
            return ENDORSED
        # "<value> is incorrect and should be V" / "...; the correct figure is V":
        # an endorsement connective after the error cue makes V the endorsed
        # replacement
        if _ENDORSE_CONNECTIVE.search(scope):
            return ENDORSED
        # contrast flip: "<error cue> states X instead of V" -> X is the rejected
        # value and V the endorsed alternative
        if last_num is not None and re.search(r'\b(?:instead\s+of|rather\s+than|in\s+place\s+of)\s*[$€£]?\s*$',
                                              scope, re.I):
            pre = text[max(lo, start - 150):start - len(tail) + last_num.start()]
            if _ERROR_CUE.search(pre[-80:]):
                return ENDORSED
        return REJECTED
    if _QUOTE_BEFORE.search(scope):
        return QUOTED
    if re.search(r'["“]\s*[$€£]?\s*$', before) and re.match(r'^[^"”\n]{0,20}["”]', after):
        return QUOTED
    return ENDORSED


def qualifiers(text: str, start: int, end: int) -> List[str]:
    """Qualifiers attached to this mention (adjacent words or its parenthetical),
    never qualifiers that belong to a neighbouring number."""
    lo, hi = _clause_bounds(text, start, end)
    after = text[end:min(hi, end + 40)]
    nxt = NUM.search(after)
    if nxt:
        seg = after[:nxt.start()]
        close = re.search(r'[),;]', seg)
        # "V (preliminary) and W" keeps the qualifier; "V (preliminary figure
        # was W)" describes W, not V
        after = seg[:close.start()] if close else ''
    before = text[max(lo, start - 35):start]
    prv = None
    for m in NUM.finditer(before):
        prv = m
    if prv:
        before = before[prv.end():]
    cut = max(before.rfind(')'), before.rfind(';'), before.lower().rfind(' and '), before.lower().rfind(' or '))
    if cut >= 0:
        before = before[cut + 1:]
    window = before + ' ' + after
    return sorted(k for k, r in _QUAL_RE.items() if r.search(window))


def mentions(text: str) -> List[dict]:
    """All numeric mentions with raw value, scale factor, act and qualifiers.
    Bare years (1900-2100 integers without separators) are skipped."""
    out = []
    for m in NUM.finditer(text or ''):
        v = parse_value(m)
        if v is None:
            continue
        raw = m.group('num')
        if ',' not in raw and '.' not in raw and 1900 <= abs(v) <= 2100 and not m.group('cur') \
                and not m.group('scale') and not m.group('pct'):
            continue
        pre = text[max(0, m.start('num') - 12):m.start('num')]
        if _ENUM_BEFORE.search(pre) and ',' not in raw and '.' not in raw:
            continue
        if re.match(r'^\s*/\s*\d', text[m.end('num'):m.end('num') + 4]) or re.search(r'\d\s*/\s*$', pre):
            continue                     # dates / fractions such as 12/12
        if _MONTH_BEFORE.search(pre) and ',' not in raw and '.' not in raw and v <= 31:
            continue                     # day of month: "December 31, 2011"
        sc = SCALE.get((m.group('scale') or '').lower(), 1.0)
        dec = len(raw.split('.', 1)[1]) if '.' in raw else 0
        out.append({'value': v, 'scale': sc, 'pct': bool(m.group('pct')), 'dec': dec,
                    'start': m.start('num'), 'end': m.end('num'),
                    'act': classify(text, m.start('num'), m.end('num')),
                    'qualifiers': qualifiers(text, m.start('num'), m.end('num'))})
    return out


def _close(a: float, b: float) -> bool:
    den = max(abs(a), abs(b))
    if den == 0:
        return True
    if abs(a - b) / den <= 0.005:
        return True
    return False


def value_act(text: str, value: float, unit_factor: float = 1.0) -> Tuple[str, List[str], int]:
    """Combine the acts of every mention consistent with ``value``.

    A mention matches when its raw number, or its number scaled by its local
    scale word and converted to the declared unit (``unit_factor`` = raw
    dollars per declared unit), equals ``value`` within 0.5%.
    Returns (act, qualifiers, n_matching_mentions).  Endorsement wins if any
    matching mention endorses; otherwise rejection; otherwise quotation.
    No matching mention -> ('endorsed', [], 0): the slot extractor bound the
    value but its surface form could not be located (recorded as count 0).
    """
    acts, quals, n = [], set(), 0
    for m in mentions(text):
        cands = {m['value'], m['value'] * m['scale'] / unit_factor if unit_factor else m['value']}
        if any(_close(c, value) for c in cands):
            n += 1
            acts.append(m['act'])
            if m['act'] == ENDORSED:
                quals.update(m['qualifiers'])
    if not acts:
        return ENDORSED, [], 0
    if ENDORSED in acts:
        return ENDORSED, sorted(quals), n
    if REJECTED in acts:
        return REJECTED, [], n
    return QUOTED, [], n
