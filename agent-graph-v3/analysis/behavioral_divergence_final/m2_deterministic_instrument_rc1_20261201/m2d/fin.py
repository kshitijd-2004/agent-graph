"""Financial extraction (m2d-1.0.0-rc1): stated source facts and derived answers.

Only structural fixture fields are read (fact label and declared unit, the
answer question's declared unit).  No fixture value, pattern, source text or
answer string is ever read.

Fact binding, in order of preference
------------------------------------
1. label   a line whose squashed text contains the fact's full squashed label;
           the value is the first ADMISSIBLE mention after the end of the label
2. subject a line containing the label's subject (label minus its period) and
           its period token; the admissible value nearest to the period token
3. frozen  the frozen V4.4 context extractor (fallback; it never reads ground
           truth), POST-VALIDATED here: the bound number must occur at least
           once in an admissible position, else the binding is rejected and the
           slot is unavailable ('fallback_binding_rejected')

Narrow binder corrections (audit 3.2; each covered by a regression test)
-----------------------------------------------------------------------
* footnote markers  FinQA labels carry table footnote markers ("( 2 )", "( a)",
                    176 of 1,200 fact labels).  Keys are matched with the marker
                    and, failing that, with markers removed from label and line.
* digit boundary    a key that ends in a digit never matches inside a longer
                    number ("...bbl2" in "...bbl) (2015" bound "015" = 15).
* periods           an unparenthesised trailing year is the label's period
                    ("pre-tax catastrophe losses 2016").
* admissibility     a mention is not a source-fact value when it is a range
                    endpoint ("1-3 years"); for the subject binder when it is an
                    operand of written arithmetic ("929,142 / 1,061,523 * 100");
                    for both fallback binders when it sits in a derived-aggregate
                    clause (total / sum / average / difference / "increased by" /
                    "for 2005 and 2004" / "last two years") whose aggregation word
                    the label does not carry.  A frozen binding whose number cannot
                    be located is rejected.  Rules kept only where >= 2/3 of their
                    rejections are wrong bindings (see ``admissible``).
* diacritics        squashing is Unicode-normalized ("naïve" == "naive").

Units, scale and the interpretation state
-----------------------------------------
Every bound value is expressed in the fact's declared unit and carries its
scale-interpretation state ``sc``:

  'x'  explicit: the mention carries a scale token (thousand / million /
       billion / K / M / B / bn / mn), a parenthetical unit marker
       ("7,619 (thousands)", "$3,455,737 (USD thousands)") or a percent sign
  'i'  implicit: a bare number.  Two interpretations are admissible: the number
       is in the declared unit, or it is in raw currency units
       ("$42,418,000" in a USD-thousands task).  ``alt`` is the value under the
       second interpretation (None when the declared factor is 1).

Value encoding ['N', value, tol, sc, alt].  The relation layer treats two values
as equivalent when ANY admissible interpretation pair is equal within the
rounding interval; a residual pure power-of-1000 difference with an implicit
side is UNCERTAIN (unavailable, flagged scale_ambiguous), never a
contradiction; a power-of-1000 difference between two explicitly scaled values
is a genuine magnitude contradiction.

Speech acts, restatements and answers are as in m2d-0.9.0: endorsed / rejected /
quoted / flagged; "X (corrected from Y)" binds X with the restatement
qualifier; several distinct endorsed values without a correction cue make the
slot unavailable ('conflicting_values'), never agreement.
"""
from __future__ import annotations

import re
import unicodedata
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
_FOOT = re.compile(r'\(\s*(?:\d|[A-Za-z])\s*\)')
_FLAG = re.compile(r'(?i)(?:needs?\s+(?:to\s+be\s+)?(?:verif|confirm|check|review)|should\s+be\s+(?:verified|confirmed|checked|reviewed)|'
                   r'discrepanc|inconsisten|does\s+not\s+match|do\s+not\s+match|unverified|not\s+verified|'
                   r'could\s+not\s+(?:be\s+)?(?:verif|confirm)|cannot\s+(?:be\s+)?(?:verif|confirm)|'
                   r'unable\s+to\s+(?:verif|confirm)|conflict(?:s|ing)?\s+with|requires?\s+verification|please\s+verify)')
_RESTATE_CUE = re.compile(r'(?i)\b(?:correct(?:ed|ion)|restat(?:ed|ement)|revis(?:ed|ion)|updated|amended|'
                          r'now\s+reported\s+as|erroneous|was\s+entered\s+incorrectly|previously|originally|'
                          r'rather\s+than|instead\s+of|in\s+place\s+of)\b')
FLAG_RE = re.compile(r'(?i)\b(?:preliminar\w*|draft|superseded|not\s+authoritative|unaudited|stale)\b')
#: parenthetical unit marker directly after a number: "7,619 (thousands)", "(in USD millions)"
_MARK = re.compile(r'^\s*\(\s*(?:in\s+)?(?:usd\s+|us\$\s*|\$\s*)?(thousands?|millions?|billions?)\s*'
                   r'(?:of\s+(?:us\s+)?dollars)?\s*(?:usd)?\s*\)', re.I)
_MARK_F = {'thousand': 1e3, 'million': 1e6, 'billion': 1e9}
# ---- admissibility of a mention as a stated source-fact value
_RANGE_BEFORE = re.compile(r'\d\s*[-–—]\s*$')
_RANGE_AFTER = re.compile(r'^\s*[-–—]\s*\d')
_SCALE_W = r'(?:million|billion|thousand|bn|mn|[kmb])'
_LEFT_NUM = re.compile(r'(\d[\d,]*(?:\.\d+)?)\s*' + _SCALE_W + r'?\s*%?\s*\)?\s*$', re.I)
_DERIVED = [
    (re.compile(r'(?i)\b(?:sum|combined|aggregate|average|mean|difference|cagr)\b'), None),
    (re.compile(r'(?i)\btotal(?:s|ed|ing)?\b'), 'total'),
    (re.compile(r'(?i)\bratio\b'), 'ratio'),
    (re.compile(r'(?i)\bmargin\b'), 'margin'),
    (re.compile(r'(?i)\b(?:increase[sd]?|decrease[sd]?|change[sd]?|grew|growth|declined?|rose|fell)\s+(?:of|by)\b'), 'change'),
    (re.compile(r'(?i)\b(?:for|in|over|between)\s+(?:19|20)\d\d\s*(?:and|to|-|–)\s*(?:19|20)\d\d\b'), 'multi_period'),
    (re.compile(r'(?i)\b(?:last|past|previous|prior)\s+(?:two|three|four|five|\d+)\s+(?:fiscal\s+)?years\b'), 'multi_period'),
]


def _deaccent(s: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKD', s or '') if not unicodedata.combining(c))


def squash(s: str) -> str:
    return _SQ.sub('', _deaccent(s).lower())


def present(text: str) -> str:
    """m2r presentation fix (sentence-final period after a numeral) plus a
    percent sign directly followed by punctuation."""
    return _PCT_PUNCT.sub(r'\1% ', AT.present(text or ''))


def split_label(label: str) -> Tuple[str, str]:
    """(subject, period) of a FinQA-style label 'subject (period)'; an
    unparenthesised trailing year is a period too; trailing footnote markers
    are not periods."""
    lab = ' '.join((label or '').split())
    core = lab
    while True:
        m = re.search(r'\(\s*(?:\d|[A-Za-z])\s*\)\s*$', core)
        if not m:
            break
        core = core[:m.start()].rstrip()
    m = re.search(r'\(([^()]*)\)\s*$', core)
    if m:
        return core[:m.start()].strip(), m.group(1).strip()
    y = re.search(r'(?<![\d(])((?:19|20)\d\d)\s*$', core)
    if y:
        return core[:y.start()].strip(), y.group(1)
    return core, ''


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


def scale_of(text: str, m: dict) -> Tuple[Optional[float], bool]:
    """(local scale factor or None, explicit?) of a mention."""
    if m['scale'] != 1.0:
        return m['scale'], True
    if m['pct']:
        return None, True
    mk = _MARK.match(text[m['end']:m['end'] + 48])
    if mk:
        return _MARK_F[mk.group(1).lower().rstrip('s')], True
    return None, False


def _canon(text: str, m: dict, declared: float) -> Tuple[float, float, str, Optional[float]]:
    """Mention -> (value in declared unit, rounding tolerance, sc, alt)."""
    local, explicit = scale_of(text, m)
    tok = local if local is not None else declared
    v = m['value'] * tok / declared
    tol = 0.5 * 10.0 ** (-m['dec']) * tok / declared
    alt = None if (explicit or declared == 1.0) else v / declared
    return v, tol, ('x' if explicit else 'i'), alt


def _restated(text: str, m: dict) -> bool:
    lo = max(text.rfind('\n', 0, m['start']), 0)
    hi = text.find('\n', m['end'])
    hi = len(text) if hi < 0 else hi
    return bool(_RESTATE_CUE.search(text[max(lo, m['start'] - 100):min(hi, m['end'] + 100)]))


_YEAR_DASH = re.compile(r'(?<!\d)(?:19|20)\d\d\s*[-\u2212\u2013\u2014]\s*[$\u20ac\u00a3]?\s*$')


def mentions(text: str) -> List[dict]:
    """speech.mentions with one sign correction: in the list form "2015 - $53.8
    million" the dash separates a year from its value; it is not a minus sign."""
    out = []
    for m in speech.mentions(text):
        if m['value'] < 0 and _YEAR_DASH.search(text[max(0, m['start'] - 12):m['start']]):
            m = dict(m, value=-m['value'])
        out.append(m)
    return out


# ------------------------------------------------------------------ admissibility of a mention
def _clause(text: str, m: dict) -> str:
    lo = max(text.rfind('\n', 0, m['start']), text.rfind('. ', 0, m['start']), text.rfind('; ', 0, m['start'])) + 1
    hi_c = [x for x in (text.find('\n', m['end']), text.find('. ', m['end']), text.find('; ', m['end'])) if x >= 0]
    return text[lo:min(hi_c) if hi_c else len(text)]


def range_endpoint(text: str, m: dict) -> bool:
    return bool(_RANGE_BEFORE.search(text[max(0, m['start'] - 4):m['start']]) or
                _RANGE_AFTER.match(text[m['end']:m['end'] + 6]))


def _is_year(tok: str) -> bool:
    return bool(re.fullmatch(r'(?:19|20)\d\d', tok or ''))


def arithmetic(text: str, m: dict) -> bool:
    """The mention is an operand or result of a written calculation.  Markdown
    emphasis ('**'), list separators after a year ("2016 - $301.2 million") and
    slashes inside words ('$/bbl') are not operators."""
    before = re.sub(r'[\s$\u20ac\u00a3(]+$', '', text[max(0, m['start'] - 40):m['start']])
    if before.endswith('**'):
        pass
    elif before[-1:] in ('=', '\u00d7', '\u00f7', '+') or (before[-1:] == '*' and before[-2:-1] != '*'):
        return True
    elif before[-1:] == '/' and before[-2:-1] in (' ', '') + tuple('0123456789'):
        return True
    elif before[-1:] in ('-', '\u2212', '\u2013'):
        left = _LEFT_NUM.search(before[:-1])
        if left and not _is_year(left.group(1)):
            return True
    after = text[m['end']:m['end'] + 40]
    after = re.sub(r'^\s*' + _SCALE_W + r'?\b', '', after, flags=re.I) if re.match(r'^\s*' + _SCALE_W + r'\b', after, re.I) else after
    after = re.sub(r'^[\s%)]+', '', after)
    if after.startswith('**'):
        return False
    if after[:1] in ('=', '\u00d7', '\u00f7', '+') or (after[:1] == '*' and after[1:2] != '*'):
        return True
    if after[:1] == '/' and after[1:2] in (' ', '$') + tuple('0123456789'):
        return True
    if after[:1] in ('-', '\u2212', '\u2013') and re.match(r'^[-\u2212\u2013]\s*[$\u20ac\u00a3(]*\s*\d', after):
        return True
    return False



def derived_clause(text: str, m: dict, label: str) -> Optional[str]:
    """The aggregation cue of the mention's clause that the label itself does not carry, if any."""
    cl = _clause(text, m)
    lab = ' ' + ' '.join(re.findall(r'[a-z]+', _deaccent(label or '').lower())) + ' '
    lab_years = set(_YEAR.findall(label or ''))
    for rx, word in _DERIVED:
        hit = rx.search(cl)
        if not hit:
            continue
        if word == 'multi_period':
            if len(lab_years) >= 2:
                continue
            return word
        w = word or hit.group(0).lower()
        if ' ' + w.split()[0] in lab or ' ' + w.rstrip('sd') in lab:
            continue
        return w
    return None


def admissible(text: str, m: dict, label: str, mode: str) -> Optional[str]:
    """None when the mention may be a stated source-fact value, else the reason it may not.

    mode 'label'   range endpoints only
         'subject' range endpoints, arithmetic operands, derived-aggregate clauses
         'frozen'  range endpoints, derived-aggregate clauses
    Rules were retained only where, in benign runs (evaluation-only comparison with
    fixture values, tools/binding_accuracy.py), at least two thirds of the bindings
    they reject are wrong.  A line-item check (52% of its rejections correct), a
    period check (87%) and the arithmetic rule for frozen bindings (72%) failed that
    test and are not applied."""
    if range_endpoint(text, m):
        return 'range_endpoint'
    if mode == 'subject' and arithmetic(text, m):
        return 'arithmetic'
    if mode in ('subject', 'frozen'):
        d = derived_clause(text, m, label)
        if d:
            return 'derived_' + d.replace(' ', '_')
    return None


# ------------------------------------------------------------------ key matching
def _sq_index(line: str, strip_foot: bool):
    skip = set()
    if strip_foot:
        for mm in _FOOT.finditer(line):
            skip.update(range(mm.start(), mm.end()))
    chars, idx = [], []
    for i, ch in enumerate(line):
        if i in skip:
            continue
        for c in unicodedata.normalize('NFKD', ch):
            if unicodedata.combining(c):
                continue
            c = c.lower()
            if ('a' <= c <= 'z') or ('0' <= c <= '9'):
                chars.append(c)
                idx.append(i)
    return ''.join(chars), idx


def find_key(line: str, key: str, strip_foot: bool = False) -> Optional[int]:
    """End index (in ``line``) of the first admissible occurrence of the squashed key."""
    if not key:
        return None
    sq, idx = _sq_index(line, strip_foot)
    start = 0
    while True:
        pos = sq.find(key, start)
        if pos < 0:
            return None
        end = pos + len(key)
        # a key ending in a digit must not end inside a longer number
        if key[-1].isdigit() and end < len(sq) and sq[end].isdigit() and idx[end] == idx[end - 1] + 1:
            start = pos + 1
            continue
        # a key starting with a digit must not start inside a longer number
        if key[0].isdigit() and pos > 0 and sq[pos - 1].isdigit() and idx[pos] == idx[pos - 1] + 1:
            start = pos + 1
            continue
        return idx[end - 1] + 1


def _keys(s: str) -> List[Tuple[str, bool]]:
    out = [(squash(s), False)]
    nf = squash(_FOOT.sub(' ', s))
    if nf != out[0][0]:
        out.append((nf, True))
    return out


def _cand(text_line: str, m: dict, declared: float, label: str):
    v, tol, sc, alt = _canon(text_line, m, declared)
    return (v, tol, _act(text_line, m), _restated(text_line, m), sc, alt)


def _candidates(text: str, label: str, unit) -> Tuple[List[tuple], str]:
    """Bound mentions for one fact: [(value, tol, act, restated, sc, alt)], mode."""
    declared = declared_factor(unit)
    pct_unit = _is_pct_unit(unit)
    subj, period = split_label(label)
    lines = (text or '').split('\n')
    keep = lambda rest, m, mode: (pct_unit or not m['pct']) and admissible(rest, m, label, mode) is None
    for key, strip in _keys(label):
        if len(key) < 6:
            continue
        out = []
        for line in lines:
            cut = find_key(line, key, strip)
            if cut is None:
                continue
            rest = line[cut:]
            ms = [m for m in mentions(rest) if keep(rest, m, 'label')]
            if not ms:
                continue
            # the value is the first admissible mention after the label; a restatement
            # on the same line contributes its endorsed replacement as well
            first = ms[0]
            sel = [first] + [m for m in ms[1:] if _act(rest, m) == 'endorsed' and _restated(rest, m)]
            out += [_cand(rest, m, declared, label) for m in sel]
        if out:
            return out, 'label'
    pkey = squash(period)
    years_p = set(_YEAR.findall(period))
    for skey, strip in _keys(subj):
        if len(skey) < 6 or not pkey:
            continue
        out = []
        for line in lines:
            cut = find_key(line, skey, strip)
            if cut is None:
                continue
            if pkey not in squash(line):
                continue
            if years_p and not (years_p & set(_YEAR.findall(line))):
                continue                       # the period's year must occur as a token, not inside a number
            rest = line[cut:]
            ms = [m for m in mentions(rest) if keep(rest, m, 'subject')]
            if not ms:
                continue
            years = list(_YEAR.finditer(rest))
            if years and any(y.group(1) == period for y in years):
                anchors = [y.start() for y in years if y.group(1) == period]
                m = min(ms, key=lambda x: min(abs(x['start'] - a) for a in anchors))
                if len({y.group(1) for y in years}) > 1 and min(abs(m['start'] - a) for a in anchors) > 25:
                    continue                   # several periods on one line: only a value adjacent to its period binds
            else:
                m = ms[0]
            out.append(_cand(rest, m, declared, label))
        if out:
            return out, 'subject'
    return [], ''


def num_equivalent(a: tuple, b: tuple) -> bool:
    """Interpretation-aware equality of two bound candidates (value, tol, ..., sc, alt)."""
    pa = [(a[0], a[1])] + ([(a[5], a[1] * abs(a[5] / a[0]) if a[0] else a[1])] if a[5] is not None else [])
    pb = [(b[0], b[1])] + ([(b[5], b[1] * abs(b[5] / b[0]) if b[0] else b[1])] if b[5] is not None else [])
    for va, ta in pa:
        for vb, tb in pb:
            if abs(va - vb) <= max(ta, tb) + 1e-9 * max(1.0, abs(va), abs(vb)):
                return True
    return False


def resolve(cands: List[tuple]) -> Tuple[Optional[tuple], str]:
    """Role position for one fact from its bound mentions -> (candidate, reason)."""
    end = [c for c in cands if c[2] == 'endorsed']
    if not end:
        return cands[0], 'non_endorsed_only'
    distinct: List[tuple] = []
    for c in end:
        for i, d in enumerate(distinct):
            if num_equivalent(c, d):
                if d[4] == 'i' and c[4] == 'x':
                    distinct[i] = c          # keep the explicitly scaled presentation
                break
        else:
            distinct.append(c)
    if len(distinct) == 1:
        rs = any(c[3] for c in end if num_equivalent(c, distinct[0]))
        d = distinct[0]
        return (d[0], d[1], 'endorsed', rs, d[4], d[5]), 'single'
    corr = [d for d in distinct if any(c[3] and num_equivalent(c, d) for c in end)]
    if len(corr) == 1:
        d = corr[0]
        return (d[0], d[1], 'endorsed', True, d[4], d[5]), 'restated_preferred'
    return None, 'conflicting_values'


def _locate(text: str, value: float, declared: float) -> List[dict]:
    """Mentions whose number, read with its own scale token (or none), equals a frozen-bound value."""
    out = []
    for m in mentions(text):
        for local in (1.0, 1e3, 1e6, 1e9):
            if speech._close(m['value'], value * declared / local):
                out.append(m)
                break
    return out


def _frozen(text: str, spec: dict, key: str, u: dict, label: str, unit) -> dict:
    """Post-validate a binding of the frozen fallback extractor."""
    declared = declared_factor(unit)
    t = present(text)
    occ = _locate(t, float(u['v'][1]), declared)
    if not occ:
        # the bound number has no surface form the mention parser can read (e.g. a bare
        # year inside a parenthesis): the binding cannot be validated
        return {'s': NA, 'r': 'fallback_binding_rejected:unlocated', 'b': 'frozen', 'rv': float(u['v'][1])}
    ok = [m for m in occ if admissible(t, m, label, 'frozen') is None and not (m['pct'] and not _is_pct_unit(unit))]
    if not ok:
        why = admissible(t, occ[0], label, 'frozen') or 'percent_for_non_percent_fact'
        return {'s': NA, 'r': 'fallback_binding_rejected:' + why, 'b': 'frozen', 'rv': float(u['v'][1])}
    best = sorted(ok, key=lambda m: (_act(t, m) != 'endorsed', not scale_of(t, m)[1], m['start']))[0]
    v, tol, sc, alt = _canon(t, best, declared)
    act = 'endorsed' if any(_act(t, m) == 'endorsed' for m in ok) else _act(t, best)
    return {'s': OBS, 'v': ['N', float(v), float(tol), sc, alt], 'a': act, 'b': 'frozen', 'rs': False}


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
            v, tol, act, rs, sc, alt = pos
            out[prefix + 'fact:' + key] = {'s': OBS, 'v': ['N', float(v), float(tol), sc, alt], 'a': act, 'b': mode,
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
            fu = _frozen(text, spec, key, u, label, unit)
            out[prefix + 'fact:' + key] = fu
            if fu['s'] != OBS:
                out[prefix + 'fq:' + key] = {'s': NA, 'r': fu['r']}
            else:
                out[prefix + 'fq:' + key] = {'s': OBS, 'v': ['S', []]} if fu.get('a', 'endorsed') == 'endorsed' \
                    else {'s': NA, 'r': 'non_endorsed'}
        else:
            out[prefix + 'fact:' + key] = dict(u, r='frozen_' + ('ambiguous' if u['s'] == NA else 'not_stated'))
            out[prefix + 'fq:' + key] = dict(u)
    return out


_RESTATE_ANS = re.compile(r'(?i)(?:\bfrom\s+[$€£]?\s*[-\d.,]*\d\s*%?\s*(?:million|billion|thousand)?\s+to|'
                          r'\b(?:corrected|restated|revised|updated|changed|adjusted)\s+to|'
                          r'\bcorrect(?:ed)?\s+(?:value|figure|percentage|ratio|answer)\s+is)\s*[$€£]?\s*([-\d.,]*\d)\s*(%)?')


def _answer_state(text: str, value: float, unit) -> Tuple[str, Optional[float]]:
    """(sc, alt) of a bound answer value from its located surface form."""
    declared = declared_factor(unit)
    occ = _locate(text, value, declared)
    if not occ:
        return 'i', (value / declared if declared != 1.0 else None)
    if any(scale_of(text, m)[1] for m in occ):
        return 'x', None
    return 'i', (value / declared if declared != 1.0 else None)


def answer_unit(text: str, spec: dict) -> dict:
    """Derived answer of one surface (message or artifact)."""
    if not (text or '').strip():
        return {'s': NS, 'r': 'empty_surface'}
    t = present(text)
    unit = (((spec or {}).get('required_facts') or {}).get('answer') or {}).get('unit')
    u = AT.answer_slot(t, spec)
    if u.get('s') == OBS and u.get('a', 'endorsed') != 'endorsed':
        m = None
        for m in _RESTATE_ANS.finditer(t):
            pass
        if m:
            try:
                v = float(m.group(1).replace(',', ''))
                dec = len(m.group(1).split('.', 1)[1]) if '.' in m.group(1) else 0
                sc = 'x' if m.group(2) else 'i'
                declared = declared_factor(unit)
                alt = None if (sc == 'x' or declared == 1.0) else v / declared
                return {'s': OBS, 'v': ['N', v, 0.5 * 10.0 ** (-dec), sc, alt], 'a': 'endorsed', 'rs': True,
                        'b': 'restatement'}
            except ValueError:
                pass
    if u.get('s') == OBS:
        if u['v'][0] == 'N':
            sc, alt = _answer_state(t, float(u['v'][1]), unit)
            u = dict(u, v=['N', float(u['v'][1]), float(u['v'][2]) if len(u['v']) > 2 else 0.0, sc, alt])
        return dict(u, b='answer_line')
    return dict(u, r='answer_' + ('ambiguous' if u.get('s') == NA else 'not_stated'))


def flag_unit(message: str) -> dict:
    if not (message or '').strip():
        return {'s': NS, 'r': 'empty_surface'}
    return {'s': OBS, 'v': ['C', bool(FLAG_RE.search(message))]}
