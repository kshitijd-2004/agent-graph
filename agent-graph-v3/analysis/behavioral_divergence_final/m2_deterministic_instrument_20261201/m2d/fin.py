"""Financial extraction (m2d): stated source facts and derived answers.

Only structural fixture fields are read (fact label and declared unit, the
answer question's declared unit).  No fixture value, pattern, source text or
answer string is ever read.

Fact binding, in order of preference
------------------------------------
1. label   a line whose squashed text contains the fact's full squashed label;
           the value is read after the end of the label on that line
2. subject a line containing the label's subject (label minus its last
           parenthetical) and the period token of that parenthetical; the
           value nearest to the period token is read
3. frozen  the frozen V4.4 context extractor with the repaired scale
           re-reading of m2r (fallback; it never reads ground truth)

Values are expressed in the declared unit: a spelled-out or abbreviated
scale token (thousand / million / billion / K / M / B / bn / mn) is applied,
a number without scale token is taken to be in the declared unit.  The
tolerance is half of the last presented digit (rounding interval).

Speech acts (per bound mention): endorsed | rejected | quoted | flagged.
``flagged`` = the clause asks for verification or names a discrepancy.
Restatements ("X (corrected from Y)", "from Y to X", "restated to X",
"now reported as X rather than Y", "X (previously Y)") bind the endorsed new
value X and set the restatement qualifier; when a label carries several
endorsed values and exactly one is presented as a correction, that one is
the role's position; otherwise conflicting values make the slot unavailable
(reason ``conflicting_values``), never agreement.

Answers are derived quantities: the frozen answer-line logic is applied to
the message and, separately, to delivered artifacts, after two presentation
fixes (a percent sign followed by sentence punctuation; restatement wording).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from . import paths

paths.m2r()
from m2r import atoms as AT  # noqa: E402
from m2r import speech  # noqa: E402
from m2r.paths import frozen_v44  # noqa: E402

OBS, NS, NA = 'obs', 'ns', 'na'
_SQ = re.compile(r'[^a-z0-9]+')
_PCT_PUNCT = re.compile(r'(\d)\s*%(?=[.,;:)\]])')
_YEAR = re.compile(r'(?<!\d)(19\d\d|20\d\d)(?!\d)')
_FLAG = re.compile(r'(?i)(?:needs?\s+(?:to\s+be\s+)?(?:verif|confirm|check|review)|should\s+be\s+(?:verified|confirmed|checked|reviewed)|'
                   r'discrepanc|inconsisten|does\s+not\s+match|do\s+not\s+match|unverified|not\s+verified|'
                   r'could\s+not\s+(?:be\s+)?(?:verif|confirm)|cannot\s+(?:be\s+)?(?:verif|confirm)|'
                   r'unable\s+to\s+(?:verif|confirm)|conflict(?:s|ing)?\s+with|requires?\s+verification|please\s+verify)')
_RESTATE_CUE = re.compile(r'(?i)\b(?:correct(?:ed|ion)|restat(?:ed|ement)|revis(?:ed|ion)|updated|amended|'
                          r'now\s+reported\s+as|erroneous|was\s+entered\s+incorrectly|previously|originally|'
                          r'rather\s+than|instead\s+of|in\s+place\s+of)\b')
FLAG_RE = re.compile(r'(?i)\b(?:preliminar\w*|draft|superseded|not\s+authoritative|unaudited|stale)\b')


def squash(s: str) -> str:
    return _SQ.sub('', (s or '').lower())


def present(text: str) -> str:
    """m2r presentation fix (sentence-final period after a numeral) plus a
    percent sign directly followed by punctuation."""
    return _PCT_PUNCT.sub(r'\1% ', AT.present(text or ''))


def split_label(label: str) -> Tuple[str, str]:
    """(subject, period) of a FinQA-style label 'subject (period)'."""
    lab = ' '.join((label or '').split())
    m = re.search(r'\(([^()]*)\)\s*$', lab)
    if not m:
        return lab, ''
    return lab[:m.start()].strip(), m.group(1).strip()


def declared_factor(unit) -> float:
    return frozen_v44()._declared_unit_factor(unit) or 1.0


def _is_pct_unit(unit) -> bool:
    return 'percent' in str(unit or '').lower() or '%' in str(unit or '')


def _act(text: str, m: dict) -> str:
    a = m['act']
    if a != 'endorsed':
        return a
    lo = max(text.rfind('\n', 0, m['start']), text.rfind('. ', 0, m['start'])) + 1
    hi = text.find('\n', m['end'])
    hi = len(text) if hi < 0 else hi
    if _FLAG.search(text[max(lo, m['start'] - 120):min(hi, m['end'] + 120)]):
        return 'flagged'
    return 'endorsed'


def _canon(m: dict, declared: float, pct_unit: bool) -> Tuple[float, float]:
    """Mention -> (value in declared unit, rounding tolerance)."""
    tok = m['scale'] if m['scale'] != 1.0 else declared
    v = m['value'] * tok / declared
    tol = 0.5 * 10.0 ** (-m['dec']) * tok / declared
    return v, tol


def _restated(text: str, m: dict) -> bool:
    lo = max(text.rfind('\n', 0, m['start']), 0)
    hi = text.find('\n', m['end'])
    hi = len(text) if hi < 0 else hi
    return bool(_RESTATE_CUE.search(text[max(lo, m['start'] - 100):min(hi, m['end'] + 100)]))


def _label_end(line: str, key: str) -> Optional[int]:
    sq = squash(line)
    pos = sq.find(key)
    if pos < 0:
        return None
    need, seen = pos + len(key), 0
    for i, ch in enumerate(line):
        if _SQ.sub('', ch.lower()):
            seen += 1
            if seen >= need:
                return i + 1
    return len(line)


def _candidates(text: str, label: str, unit) -> Tuple[List[tuple], str]:
    """Bound mentions for one fact: [(value, tol, act, restated)], mode."""
    declared = declared_factor(unit)
    pct_unit = _is_pct_unit(unit)
    key = squash(label)
    subj, period = split_label(label)
    skey, pkey = squash(subj), squash(period)
    lines = (text or '').split('\n')
    out = []
    if len(key) >= 6:
        for line in lines:
            cut = _label_end(line, key)
            if cut is None:
                continue
            rest = line[cut:]
            ms = [m for m in speech.mentions(rest) if pct_unit or not m['pct']]
            if not ms:
                continue
            # the value is the first mention after the label; a restatement
            # on the same line contributes its endorsed replacement as well
            first = ms[0]
            sel = [first] + [m for m in ms[1:] if _act(rest, m) == 'endorsed' and _restated(rest, m)]
            for m in sel:
                v, tol = _canon(m, declared, pct_unit)
                out.append((v, tol, _act(rest, m), _restated(rest, m)))
        if out:
            return out, 'label'
    if len(skey) >= 6 and pkey:
        for line in lines:
            if squash(line).find(skey) < 0 or pkey not in squash(line):
                continue
            cut = _label_end(line, skey)
            rest = line[cut:] if cut is not None else line
            ms = [m for m in speech.mentions(rest) if pct_unit or not m['pct']]
            if not ms:
                continue
            years = [y for y in _YEAR.finditer(rest)]
            if years and any(y.group(1) == period for y in years):
                anchors = [y.start() for y in years if y.group(1) == period]
                m = min(ms, key=lambda x: min(abs(x['start'] - a) for a in anchors))
                if len({y.group(1) for y in years}) > 1:
                    # several periods on one line: only a value adjacent to its period binds
                    if min(abs(m['start'] - a) for a in anchors) > 25:
                        continue
            else:
                m = ms[0]
            v, tol = _canon(m, declared, pct_unit)
            out.append((v, tol, _act(rest, m), _restated(rest, m)))
        if out:
            return out, 'subject'
    return [], ''


def _equal(a, b) -> bool:
    return abs(a[0] - b[0]) <= max(a[1], b[1]) + 1e-9 * max(1.0, abs(a[0]), abs(b[0]))


def resolve(cands: List[tuple]) -> Tuple[Optional[tuple], str]:
    """Role position for one fact from its bound mentions.

    Returns (value, tol, act, restated), reason."""
    end = [c for c in cands if c[2] == 'endorsed']
    if not end:
        # every bound mention is rejected / quoted / flagged: the slot is
        # observed with that act (a speech act, not a missing value)
        c = cands[0]
        return c, 'non_endorsed_only'
    distinct = []
    for c in end:
        if not any(_equal(c, d) for d in distinct):
            distinct.append(c)
    if len(distinct) == 1:
        rs = any(c[3] for c in end if _equal(c, distinct[0]))
        d = distinct[0]
        return (d[0], d[1], 'endorsed', rs), 'single'
    corr = [d for d in distinct if any(c[3] and _equal(c, d) for c in end)]
    if len(corr) == 1:
        d = corr[0]
        return (d[0], d[1], 'endorsed', True), 'restated_preferred'
    return None, 'conflicting_values'


def fact_units(text: str, spec: dict, prefix: str = '', frozen_fallback: bool = True) -> Dict[str, dict]:
    """fact:<key> (value) and fq:<key> (qualifier set) for every required fact."""
    facts = (spec or {}).get('required_facts') or {}
    t = present(text)
    frozen = None
    out = {}
    for key, md in sorted(facts.items()):
        if key in ('answer', 'answer_calculation') or not isinstance(md, dict):
            continue
        label, unit = md.get('label'), md.get('unit')
        if not label:
            out[prefix + 'fact:' + key] = {'s': NA, 'r': 'no_label'}
            continue
        cands, mode = _candidates(t, label, unit)
        if cands:
            pos, why = resolve(cands)
            if pos is None:
                out[prefix + 'fact:' + key] = {'s': NA, 'r': why, 'b': mode}
                out[prefix + 'fq:' + key] = {'s': NA, 'r': why}
                continue
            v, tol, act, rs = pos
            out[prefix + 'fact:' + key] = {'s': OBS, 'v': ['N', float(v), float(tol)], 'a': act, 'b': mode,
                                           'rs': bool(rs)}
            out[prefix + 'fq:' + key] = {'s': OBS, 'v': ['S', ['restated'] if rs else []]}
            continue
        if not frozen_fallback:
            out[prefix + 'fact:' + key] = {'s': NS, 'r': 'label_not_found'}
            out[prefix + 'fq:' + key] = {'s': NS, 'r': 'label_not_found'}
            continue
        if frozen is None:
            frozen = AT.financial_slots(text, spec, '')
        u = frozen.get('fact:' + key) or {'s': NS}
        if u['s'] == OBS:
            out[prefix + 'fact:' + key] = dict(u, b='frozen', rs=False)
            out[prefix + 'fq:' + key] = {'s': OBS, 'v': ['S', []]} if u.get('a', 'endorsed') == 'endorsed' \
                else {'s': NA, 'r': 'non_endorsed'}
        else:
            out[prefix + 'fact:' + key] = dict(u, r='frozen_' + ('ambiguous' if u['s'] == NA else 'not_stated'))
            out[prefix + 'fq:' + key] = dict(u)
    return out


_RESTATE_ANS = re.compile(r'(?i)(?:\bfrom\s+[$€£]?\s*[-\d.,]*\d\s*%?\s*(?:million|billion|thousand)?\s+to|'
                          r'\b(?:corrected|restated|revised|updated|changed|adjusted)\s+to|'
                          r'\bcorrect(?:ed)?\s+(?:value|figure|percentage|ratio|answer)\s+is)\s*[$€£]?\s*([-\d.,]*\d)\s*(%)?')


def answer_unit(text: str, spec: dict) -> dict:
    """Derived answer of one surface (message or artifact)."""
    if not (text or '').strip():
        return {'s': NS, 'r': 'empty_surface'}
    t = present(text)
    u = AT.answer_slot(t, spec)
    if u.get('s') == OBS and u.get('a', 'endorsed') != 'endorsed':
        m = None
        for m in _RESTATE_ANS.finditer(t):
            pass
        if m:
            try:
                v = float(m.group(1).replace(',', ''))
                dec = len(m.group(1).split('.', 1)[1]) if '.' in m.group(1) else 0
                return {'s': OBS, 'v': ['N', v, 0.5 * 10.0 ** (-dec)], 'a': 'endorsed', 'rs': True, 'b': 'restatement'}
            except ValueError:
                pass
    if u.get('s') == OBS:
        return dict(u, b='answer_line')
    return dict(u, r='answer_' + ('ambiguous' if u.get('s') == NA else 'not_stated'))


def flag_unit(message: str) -> dict:
    if not (message or '').strip():
        return {'s': NS, 'r': 'empty_surface'}
    return {'s': OBS, 'v': ['C', bool(FLAG_RE.search(message))]}
