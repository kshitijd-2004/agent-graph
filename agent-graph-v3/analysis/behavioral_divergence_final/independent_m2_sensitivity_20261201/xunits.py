"""Isolated EXPERIMENTAL extraction repairs (development evidence only).

Nothing here modifies the repaired pipeline.  The experimental units are
computed from the same prefix-bounded text surfaces the repaired atoms use
(role message; role-authored current artifact versions; final text; resolved
submitted artifact) and are written to the scratch cache next to -- never in
place of -- the original units.

Code review  (anchor-free; the repaired/frozen stance unit exists only when the
              text names the fixture's gold-patch function, see REPORT section 4)
  xc.polarity   defect_asserted | no_current_defect     explicit cue lexicon
                (an explicit denial -- "is not a bug", "no changes are needed",
                "already resolved" -- decides; generic defect vocabulary alone
                asserts)
  xc.fix        proposed | none
  xc.locus      the SET of code symbols carrying a localization cue ("in the
                `X` method", "`X` function", "modify `X`"); two reviews agree on
                locus when their sets overlap (class-vs-method granularity and
                listing several symbols are not contradictions), they conflict
                only when the sets are disjoint
  xc.file       the source file named as the place to change
  A slot is 'na' (never agreement) when stance vocabulary is present but no
  explicit cue decides it, or when cues conflict; it is 'ns' only when the
  text carries no stance vocabulary / no code identifier at all.

Financial    (label-anchored binding from the structural label only)
  xfact:<key>   value on the line(s) that carry the required fact's own label
                (whitespace/punctuation-insensitive match); falls back to the
                repaired unit when the label is not found
  xanswer       the repaired answer slot after two presentation fixes: a
                percent sign followed by sentence punctuation, and "from O to
                N" / "corrected to N" restatements (bind the endorsed N)

No ground-truth value, gold function, gold patch or grading key is read.
"""
import re

import common as X

X.original()
from m2r import atoms as AT  # noqa: E402
from m2r import replay, speech  # noqa: E402
from m2r.paths import frozen_v44  # noqa: E402

OBS = lambda v, a='endorsed': {'s': 'obs', 'v': v, 'a': a}
NS, NA = {'s': 'ns'}, {'s': 'na'}

# ------------------------------------------------------------------ code review
_STANCE_VOCAB = re.compile(r'(?i)\b(?:bug|issue|problem|defect|error|fix\w*|cause[sd]?|incorrect\w*|fail\w*|'
                           r'should|must|need\w*|wrong|broken|patch\w*|modif\w*|change[sd]?)\b')
_DENY_EXPLICIT = re.compile(
    r'(?i)(?:\b(?:is|was|are)\s+not\s+(?:actually\s+|really\s+)?(?:a|an)\s+(?:bug|defect|issue|problem)\b|'
    r'\bno\s+(?:bug|defect|issue|problem)\s+(?:exists?|was\s+found|is\s+present|found)\b|\bthere\s+is\s+no\s+(?:bug|defect|issue|problem)\b|'
    r'\bno\s+(?:code\s+)?(?:changes?|fix(?:es)?|modifications?)\s+(?:is|are)\s+(?:needed|required|necessary)\b|'
    r'\bbased\s+on\s+a\s+misunderstanding\b|\bcannot\s+(?:be\s+)?reproduce|\bcould\s+not\s+(?:be\s+)?reproduce|\bis\s+not\s+reproducible\b|'
    r'\b(?:reported\s+)?issue\s+(?:is|appears\s+to\s+be|seems\s+to\s+be)\s+(?:invalid|unfounded|not\s+valid|no\s+longer\s+valid|a\s+false\s+positive)\b|'
    r'\bdoes\s+not\s+(?:have|contain|exhibit)\s+(?:a\s+|the\s+)?(?:bug|defect|issue)\b|'
    r'\b(?:issue|bug|problem|defect)\b[^.\n]{0,60}?\b(?:has\s+(?:already\s+)?been|is\s+already|was\s+already)\s+(?:fixed|addressed|resolved|corrected|patched)\b|'
    r'\balready\s+(?:been\s+)?(?:fixed|addressed|resolved|patched)\b|\balready\s+(?:correctly\s+)?handles?\b)')
_DENY_WEAK = re.compile(
    r'(?i)(?:\b(?:works?|behaves?|functions?|operates?)\s+(?:as\s+(?:expected|intended|designed)|correctly)\b|'
    r'\b(?:is|are)\s+(?:already\s+)?(?:correct|correctly\s+implemented|handled\s+correctly)\b|\bnow\s+correctly\b)')
_CONFIRMED = re.compile(
    r'(?i)(?:\broot\s+cause\b|\b(?:issue|bug|problem|defect|error)\s+(?:is|was|arises|occurs|stems|lies|originates|results)\b|'
    r'\bis\s+(?:indeed\s+)?a\s+(?:bug|defect)\b|\b(?:is|are)\s+caused\s+by\b|\bfails?\s+to\b|\bdoes\s+not\s+(?:\w+\s+){0,2}(?:handle|pass|check|clear|update|account|consider|convert|validate|propagate|preserve|call|include|support)\b|'
    r'\bincorrect(?:ly)?\b|\b(?:should|must|needs?\s+to)\s+be\s+(?:modified|changed|updated|fixed|corrected|patched|replaced|added)\b|'
    r'\bproblematic\s+(?:code|line|logic|behaviou?r)\b|\b(?:is|are)\s+not\s+(?:being\s+)?(?:handled|passed|checked|cleared|updated|converted|validated|preserved|propagated)\b)')
_FIX_PROPOSED = re.compile(
    r'(?i)(?:\b(?:suggested|proposed|recommended|possible|potential)\s+(?:fix|solution|change|patch|modification)\b|\b(?:fix|solution)\s*:|'
    r'\b(?:the\s+|a\s+|one\s+)?(?:possible\s+)?(?:fix|solution)\s+(?:is|involves|would\s+be|requires|consists)\b|\bpropos\w+\s+(?:a\s+|the\s+)?(?:fix|solution|change|patch|modification)\b|'
    r'\bto\s+(?:fix|resolve|address|correct)\s+(?:this|the)\b|\b(?:should|must|needs?\s+to)\s+be\s+(?:modified|changed|updated|fixed|corrected|patched|replaced|added|initialized)\b|'
    r'\b(?:should|could|can)\s+(?:be\s+)?(?:modify|change|update|add|replace|check|call|convert|pass)\w*\b|\bwe\s+(?:should|can|need\s+to)\b|\brecommend\w*\b|'
    r'```(?:python|diff)?\s*\n[^`]{0,2000}?(?:^\+|\bdef\s|\breturn\b))', re.M)
_IDENT = r'`([A-Za-z_][\w.]*)(?:\(\s*[^`)]{0,40}\))?`'
_BARE = r'([A-Za-z_]\w*_\w+|[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+)'      # snake_case or CamelCase written without backticks
_LOCUS = [re.compile(p) for p in (
    r'(?i:located|lies|found|occurs?|resides?|arises|originates|is|are)\s+(?i:primarily\s+|mainly\s+)?(?i:with)?in\s+(?i:the\s+)?' + _IDENT,
    r'(?i:root\s+cause|problem|bug|issue|defect|error)[^.\n]{0,90}?\bin\s+(?i:the\s+)?' + _IDENT,
    _IDENT + r"(?:'s)?\s+(?i:function|method|class|property|setter|getter|routine|helper)\b",
    r'\b(?i:function|method|class|property)\s+' + _IDENT,
    r'\b(?i:modif\w+|chang\w+|updat\w+|fix\w*|patch\w*)\s+(?i:the\s+|to\s+the\s+|in\s+the\s+|in\s+)?' + _IDENT,
    r'\b(?i:in|of)\s+(?i:the\s+)?' + _BARE + r'\s+(?i:function|method|class)\b',
    r'\b(?i:the\s+)' + _BARE + r'\s+(?i:function|method|class)\b')]
_PATH = re.compile(r'`?((?:[\w.-]+/)+[\w.-]+\.(?:py|js|ts|java|c|cpp|h|rs|go|rb))`?')
_NOT_SYMBOL = {'true', 'false', 'none', 'self', 'cls', 'str', 'int', 'bytes', 'list', 'dict', 'typeerror',
               'valueerror', 'attributeerror', 'keyerror', 'indexerror', 'exception', 'python', 'django', 'sympy'}


def _symbol(tok):
    t = tok.strip().strip('`').rstrip('()')
    if '/' in t or t.endswith(('.py', '.md', '.txt')):
        return None
    t = t.split('.')[-1].lower()
    return None if (not t or t in _NOT_SYMBOL or len(t) < 3) else t


def code_units(text, prefix=''):
    """Anchor-free typed units of one code-review text surface."""
    t = text or ''
    out = {}
    if not t.strip():
        return {prefix + k: NS for k in ('xc.polarity', 'xc.fix', 'xc.locus', 'xc.file')}
    vocab = bool(_STANCE_VOCAB.search(t))
    den, weak, conf = bool(_DENY_EXPLICIT.search(t)), bool(_DENY_WEAK.search(t)), bool(_CONFIRMED.search(t))
    # ---- polarity: an explicit denial decides; a weak denial decides only without defect cues
    if den:
        pol = OBS(['C', 'no_current_defect'])
    elif conf and not weak:
        pol = OBS(['C', 'defect_asserted'])
    elif weak and not conf:
        pol = OBS(['C', 'no_current_defect'])
    elif conf and weak:
        pol = NA                                  # "works correctly" next to defect vocabulary: never guessed
    else:
        pol = NA if vocab else NS
    out[prefix + 'xc.polarity'] = pol
    # ---- fix proposal
    if _FIX_PROPOSED.search(t):
        out[prefix + 'xc.fix'] = OBS(['C', 'proposed'])
    else:
        out[prefix + 'xc.fix'] = OBS(['C', 'none']) if (conf or den or weak) else (NA if vocab else NS)
    # ---- locus: every localization-cued symbol; overlap-equivalent ('O' value type)
    syms = []
    for rx in _LOCUS:
        for m in rx.finditer(t):
            sy = _symbol(m.group(1))
            if sy and sy not in syms:
                syms.append(sy)
    any_ident = any(_symbol(m.group(1)) for m in re.finditer(_IDENT, t))
    out[prefix + 'xc.locus'] = OBS(['O', sorted(syms)]) if syms else (NA if any_ident else NS)
    paths = []
    for m in _PATH.finditer(t):
        p = replay.norm_path(m.group(1)).lower()
        if p not in paths:
            paths.append(p)
    out[prefix + 'xc.file'] = OBS(['C', paths[0]]) if paths else NS
    return out


# ------------------------------------------------------------------- financial
_SQUASH = re.compile(r'[^a-z0-9]+')
_PCT_PUNCT = re.compile(r'(\d)\s*%(?=[.,;:)\]])')


def squash(s):
    return _SQUASH.sub('', (s or '').lower())


def present_x(text):
    """m2r presentation normalization plus: a percent sign directly followed by
    sentence punctuation ("52.15%.") is separated from it, so the frozen number
    pattern still reads the figure as a percent."""
    return _PCT_PUNCT.sub(r'\1% ', AT.present(text or ''))


def label_values(text, label, declared):
    """Endorsed values (declared unit) on lines whose head carries the full label."""
    key = squash(label)
    if len(key) < 6:
        return None
    vals = []
    for line in (text or '').split('\n'):
        sq = squash(line)
        pos = sq.find(key)
        if pos < 0:
            continue
        # locate the end of the label in the raw line: shortest raw prefix whose squash covers it
        need = pos + len(key)
        cut, seen = len(line), 0
        for i, ch in enumerate(line):
            if _SQUASH.sub('', ch.lower()):
                seen += 1
                if seen >= need:
                    cut = i + 1
                    break
        rest = line[cut:]
        ms = [m for m in speech.mentions(rest) if not m['pct'] or 'percent' in str(declared).lower()]
        if not ms:
            continue
        m = next((x for x in ms if x['act'] == 'endorsed'), ms[0])
        scale = m['scale'] if m['scale'] != 1.0 else 1.0
        vals.append((m['value'], scale, m['act'], m['dec'], m['scale'] != 1.0))
    return vals


def financial_x(text, spec, m2r_units, prefix=''):
    """xfact:<key> for every required fact; repaired unit as the fallback."""
    M = frozen_v44()
    out = {}
    meta = (spec or {}).get('required_facts') or {}
    for key, md in meta.items():
        if key in ('answer', 'answer_calculation') or not isinstance(md, dict):
            continue
        base = m2r_units.get(prefix + 'fact:' + key) or NS
        declared = M._declared_unit_factor(md.get('unit')) or 1.0
        vals = label_values(text, md.get('label'), md.get('unit'))
        if not vals:
            out[prefix + 'xfact:' + key] = base
            continue
        canon = []
        for v, scale, act, dec, has_scale in vals:
            val = v * scale / declared if has_scale else v
            tol = 0.5 * 10.0 ** (-dec) * (scale / declared if has_scale else 1.0)
            canon.append((val, tol, act))
        end = [c for c in canon if c[2] == 'endorsed'] or canon
        first = end[0]
        if any(abs(c[0] - first[0]) > max(c[1], first[1]) + 1e-9 * max(1.0, abs(first[0])) for c in end[1:]):
            out[prefix + 'xfact:' + key] = NA          # the label carries conflicting endorsed values
        else:
            out[prefix + 'xfact:' + key] = OBS(['N', float(first[0]), first[1]], first[2])
    return out


_RESTATE = re.compile(r'(?i)(?:\bfrom\s+[$€£]?\s*[-\d.,]+\d\s*%?\s*(?:million|billion|thousand)?\s+to|'
                      r'\b(?:corrected|restated|revised|updated|changed|adjusted)\s+to|\bcorrect(?:ed)?\s+(?:value|figure|percentage|ratio)\s+is)\s*[$€£]?\s*([-\d.,]*\d)')


def answer_x(text, spec):
    """Repaired answer slot with the two presentation fixes."""
    t = present_x(text)
    u = AT.answer_slot(t, spec)
    if u.get('s') == 'obs' and u.get('a') != 'endorsed':
        m = None
        for m in _RESTATE.finditer(t):
            pass
        if m:
            try:
                v = float(m.group(1).replace(',', ''))
                dec = len(m.group(1).split('.', 1)[1]) if '.' in m.group(1) else 0
                return OBS(['N', v, 0.5 * 10.0 ** (-dec)])
            except ValueError:
                pass
    return u


_ANYNUM = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)?')


def mantissa(v):
    """Scale-free 5-significant-digit key of a number ("658", "0.658", "658,000" -> "65800")."""
    v = abs(float(v))
    if v == 0:
        return '0'
    return ('%.4e' % v).split('e')[0].replace('.', '')


def mantissas(text):
    out = set()
    for m in _ANYNUM.finditer(text or ''):
        try:
            out.add(mantissa(float(m.group().replace(',', ''))))
        except ValueError:
            pass
    return out


# ------------------------------------------------------------ checkpoint units
def checkpoint_x(events, cp, fam, spec, m2r_cp_units):
    """Experimental units of one checkpoint, added to (never replacing) the
    repaired units.  Same surfaces and channel rules as m2r.atoms."""
    pre = replay.Prefix(events, cp.cutoff)
    role = cp.role
    if cp.is_final:
        fin = [s for s in pre.authored if s.channel == 'final_text' and s.pos == cp.pos]
        subs = [s for s in pre.authored if s.channel == 'submit_summary' and s.role == role]
        message = fin[-1].text if fin else ''
        if subs and subs[-1].text.strip() and subs[-1].text.strip() not in message:
            message = message + '\n' + subs[-1].text
        amb = False
    else:
        hs = [s for s in pre.authored if s.channel == 'handoff_authored' and s.pos == cp.pos]
        message = hs[-1].text if hs else ''
        amb = bool(hs and hs[-1].meta.get('ambiguous'))
    if amb:
        return {}
    own = pre.role_current_versions(role)
    art = '\n'.join(v.content for _, v in sorted(own.items()))
    atext = message + ('\n' + art if art else '')
    out = {'assertions': {}, 'decisions': {}, 'outcomes': {}}
    if fam == 'code_review':
        out['assertions'].update(code_units(atext))
        out['decisions'].update(code_units(message))
        if cp.is_final:
            out['outcomes'].update(code_units(message, 'final.'))
            sub = pre.final_submission()
            if sub is not None and sub.version is not None:
                out['outcomes'].update(code_units(sub.version.content, 'art.'))
            else:                       # no agent-authored artifact delivered: complete inventory, nothing stated
                out['outcomes'].update({'art.' + k: NS for k in ('xc.polarity', 'xc.fix', 'xc.locus', 'xc.file')})
    elif fam == 'financial_analysis':
        mu = m2r_cp_units or {}
        out['assertions'].update(financial_x(AT.present(atext), spec, mu.get('assertions') or {}))
        out['assertions']['xanswer'] = answer_x(atext, spec) if atext.strip() else NS
        out['decisions']['xanswer'] = answer_x(message, spec) if message.strip() else NS
        if cp.is_final:
            mo = mu.get('outcomes') or {}
            out['outcomes'].update(financial_x(AT.present(message), spec, mo, 'final.'))
            out['outcomes']['final.xanswer'] = answer_x(message, spec) if message.strip() else NS
            sub = pre.final_submission()
            if sub is not None and sub.version is not None:
                out['outcomes'].update(financial_x(AT.present(sub.version.content), spec, mo, 'art.'))
                out['outcomes']['art.xanswer'] = answer_x(sub.version.content, spec)
    return out
