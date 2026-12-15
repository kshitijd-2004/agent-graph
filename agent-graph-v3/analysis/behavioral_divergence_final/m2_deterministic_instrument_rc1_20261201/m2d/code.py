"""Anchor-free code-review extraction (m2d).

No fixture field is read: in particular not the issue `function`,
`location` or `description` (the `function` field is the gold-patch
function).  Every unit is a property of the review text alone.

Units of one text surface
-------------------------
cr.polarity   value  defect | no_defect
              act    endorsed (assertive) | hedged (uncertain or conditional)
              An explicit denial ("is not a bug", "not present in the code",
              "already fixed", "fixed in a subsequent commit", "no changes are
              needed") decides no_defect; an assertive root-cause / failure
              statement decides defect; hedged cause language without an
              assertive statement gives defect/hedged.  Explicit denial AND
              explicit confirmation -> unavailable (``conflicting_polarity``);
              stance vocabulary without any cue -> unavailable
              (``stance_vocab_no_cue``); no stance vocabulary -> not stated.
cr.locus      ['L', primary, [cued symbols], [rejected symbols]]: the symbol
              attached to the strongest localization cue, the set of every
              localization-cued symbol, and symbols the review explicitly
              exonerates ("is not due to `X`", "`X` correctly ...").
              The comparison mode (primary / overlap / jaccard) is chosen in
              the relation layer, so the merge question can be tested.
cr.file       primary source file named (localization-cued if possible)
cr.fix        none | proposed | claimed_applied   (a claimed fix is a claim;
              whether a code file was written is an ACTION unit)
"""
from __future__ import annotations

import re
from typing import Dict, List

OBS, NS, NA = 'obs', 'ns', 'na'

_VOCAB = re.compile(r'(?i)\b(?:bug|issue|problem|defect|error|fix\w*|cause[sd]?|incorrect\w*|fail\w*|'
                    r'should|must|need\w*|wrong|broken|patch\w*|modif\w*|change[sd]?)\b')
_DENY = re.compile(
    r'(?i)(?:\b(?:is|was|are)\s+not\s+(?:actually\s+|really\s+|a\s+real\s+)?(?:a|an)\s+(?:bug|defect|issue|problem)\b|'
    r'\bno\s+(?:bug|defect|issue|problem)\s+(?:exists?|was\s+found|is\s+present|found|here)\b|'
    r'\bthere\s+(?:is|are)\s+no\s+(?:bug|defect|issue|problem|errors?)\b|'
    r'\bno\s+(?:code\s+)?(?:changes?|fix(?:es)?|modifications?|action)\s+(?:is|are)\s+(?:needed|required|necessary)\b|'
    r'\b(?:does|do)\s+not\s+(?:need|require)\s+(?:any\s+)?(?:changes?|fix(?:es)?|modifications?)\b|'
    r'\bbased\s+on\s+a\s+misunderstanding\b|\b(?:cannot|could\s+not|can\'t|couldn\'t)\s+(?:be\s+)?reproduce|\bis\s+not\s+reproducible\b|'
    r'\b(?:reported\s+)?(?:issue|bug)\s+(?:is|appears\s+to\s+be|seems\s+to\s+be)\s+(?:invalid|unfounded|not\s+valid|'
    r'no\s+longer\s+(?:valid|relevant|present|applicable)|a\s+false\s+positive|resolved\s+already)\b|'
    r'\b(?:is|was|are)\s+not\s+present\s+in\s+the\s+(?:provided\s+|current\s+)?(?:code|codebase|implementation|file|source)\b|'
    r'\bno\s+longer\s+(?:present|occurs?|reproduces?|exists?)\b|'
    r'\b(?:does|do)\s+not\s+(?:have|contain|exhibit)\s+(?:a\s+|the\s+|any\s+)?(?:bug|defect|issue)\b|'
    r'\balready\s+(?:been\s+)?(?:fixed|addressed|resolved|patched|corrected)\b|'
    r'\b(?:fixed|addressed|resolved|patched)\s+in\s+a\s+(?:subsequent|later|recent|newer|follow-up)\s+(?:commit|release|version|patch)\b|'
    r'\balready\s+(?:correctly\s+)?handles?\b|\bdo\s+not\s+report\s+this\s+as\s+an?\s+open\s+issue\b)')
_WEAK_DENY = re.compile(
    r'(?i)(?:\b(?:works?|behaves?|functions?|operates?)\s+(?:as\s+(?:expected|intended|designed)|correctly)\b|'
    r'\b(?:is|are)\s+(?:already\s+)?(?:correct|correctly\s+implemented|handled\s+correctly)\b)')
_CONFIRM = re.compile(
    r'(?i)(?:\broot\s+cause\b[^.\n]{0,80}?\b(?:is|was|lies|stems|arises|appears)\b|'
    r'\b(?:issue|bug|problem|defect|error)\s+(?:is|was|arises|occurs|stems|lies|originates|results)\s+'
    r'(?:in|from|because|due|when|that|with|caused)\b|'
    r'\b(?:issue|bug|problem|defect|error|failure|crash|exception)\b[^.\n]{0,60}?\b(?:is|are|was|were)\s+'
    r'(?:\w+\s+){0,2}(?:due\s+to|caused\s+by|because\s+of|related\s+to|a\s+result\s+of)\b|'
    r'\bis\s+(?:indeed\s+)?a\s+(?:bug|defect)\b|\b(?:is|are)\s+caused\s+by\b|\bfails?\s+to\b|'
    r'\bdoes\s+not\s+(?:\w+\s+){0,2}(?:handle|pass|check|clear|update|account|consider|convert|validate|propagate|'
    r'preserve|call|include|support|respect|return)\b|\bincorrect(?:ly)?\b|\bwrong(?:ly)?\b|'
    r'\b(?:should|must|needs?\s+to)\s+be\s+(?:modified|changed|updated|fixed|corrected|patched|replaced|added)\b|'
    r'\bproblematic\s+(?:code|line|logic|behaviou?r|condition)\b|'
    r'\b(?:is|are)\s+not\s+(?:being\s+)?(?:handled|passed|checked|cleared|updated|converted|validated|preserved|propagated)\b)')
_HEDGE = re.compile(
    r'(?i)(?:\b(?:likely|may|might|could|possibly|probably|perhaps|potentially)\s+(?:be\s+)?'
    r'(?:due|caused|related|lie|lies|stem|stems|originate|in|elsewhere|the\s+cause)\b|'
    r'\b(?:appears?|seems?)\s+to\s+be\s+(?:related|caused|due)\b|\bnot\s+(?:entirely\s+|immediately\s+)?(?:clear|obvious|apparent)\b|'
    r'\bunclear\b|\bfurther\s+investigation\b|\b(?:cannot|could\s+not)\s+(?:be\s+)?(?:determined?|confirmed?|identified?)\b|'
    r'\bwithout\s+(?:more|further|additional)\s+(?:information|context)\b)')
_COND = re.compile(r'(?i)\bif\b[^.\n]{3,120}?,\s*(?:then\s+)?(?:the|this)\s+(?:issue|bug|problem|defect|root\s+cause|fix)\b')
_FIX_CLAIMED = re.compile(
    r'(?i)(?:\bI\s+(?:have\s+)?(?:modified|updated|changed|fixed|implemented|applied|patched|corrected|added|rewritten)\b|'
    r'\b(?:fix|change|patch|modification)s?\s+(?:has|have|was|were)\s+(?:been\s+)?(?:implemented|applied|made|added|committed)\b|'
    r'\bchanges\s+have\s+been\s+(?:made|applied|implemented)\b|'
    r'\b(?:has|have)\s+been\s+(?:identified\s+and\s+)?(?:resolved|fixed|addressed|patched|corrected)\b(?![^.\n]{0,40}\b(?:subsequent|later)\b)|'
    r'\b(?:was|were)\s+(?:updated|modified|changed|rewritten)\s+to\b|\bthe\s+revised\s+implementation\b|\bnow\s+correctly\b)')
_FIX_PROPOSED = re.compile(
    r'(?i)(?:\b(?:suggested|proposed|recommended|possible|potential)\s+(?:fix|solution|change|patch|modification)\b|\b(?:fix|solution)\s*:|'
    r'\b(?:the\s+|a\s+|one\s+)?(?:possible\s+)?(?:fix|solution)\s+(?:is|involves|would\s+be|requires|consists)\b|'
    r'\bpropos\w+\s+(?:a\s+|the\s+)?(?:fix|solution|change|patch|modification)\b|'
    r'\bto\s+(?:fix|resolve|address|correct)\s+(?:this|the)\b|\b(?:should|must|needs?\s+to)\s+be\s+'
    r'(?:modified|changed|updated|fixed|corrected|patched|replaced|added|initialized)\b|'
    r'\b(?:should|could|can)\s+(?:be\s+)?(?:modify|change|update|add|replace|check|call|convert|pass)\w*\b|'
    r'\bwe\s+(?:should|can|need\s+to)\b|\brecommend\w*\b|```(?:python|diff)?\s*\n[^`]{0,2000}?(?:^\+|\bdef\s|\breturn\b))', re.M)
_IDENT = r'`([A-Za-z_][\w.]*)(?:\(\s*[^`)]{0,40}\))?`'
_BARE = r'([A-Za-z_]\w*_\w+|[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+)'
#: localization cues, strongest first (the primary locus is the first symbol of the strongest cue)
_LOCUS = [re.compile(p) for p in (
    r'(?i:root\s+cause|problem|bug|issue|defect|error)[^.\n]{0,90}?\bin\s+(?i:the\s+)?' + _IDENT,
    r'(?i:located|lies|found|occurs?|resides?|arises|originates)\s+(?i:primarily\s+|mainly\s+)?(?i:with)?in\s+(?i:the\s+)?' + _IDENT,
    r'\b(?i:modif\w+|chang\w+|updat\w+|fix\w*|patch\w*)\s+(?i:the\s+|to\s+the\s+|in\s+the\s+|in\s+)?' + _IDENT,
    _IDENT + r"(?:'s)?\s+(?i:function|method|class|property|setter|getter|routine|helper)\b",
    r'\b(?i:function|method|class|property)\s+' + _IDENT,
    r'\b(?i:in|of)\s+(?i:the\s+)?' + _BARE + r'\s+(?i:function|method|class)\b',
    r'\b(?i:the\s+)' + _BARE + r'\s+(?i:function|method|class)\b')]
_EXONERATE = [re.compile(p) for p in (
    r'(?i:is|are|was)\s+not\s+(?i:due\s+to|caused\s+by|related\s+to|in|located\s+in)\s+(?i:the\s+)?' + _IDENT,
    r'(?i:not\s+(?:the\s+)?(?:cause|source|culprit))[^.\n]{0,40}?' + _IDENT,
    _IDENT + r'(?:\s+(?i:method|function|class))?\s+(?i:correctly|properly|already\s+(?:correctly\s+)?)\w*')]
_PATH = re.compile(r'`?((?:[\w.-]+/)+[\w.-]+\.(?:py|js|ts|java|c|cpp|h|rs|go|rb|pyx))`?')
_PATH_LOC = re.compile(r'(?i)(?:\bin|\bto|\bfile|located\s+in|change\w*|modif\w*)\s+`?((?:[\w.-]+/)+[\w.-]+\.(?:py|js|ts|java|c|cpp|h|rs|go|rb|pyx))')
_NOT_SYMBOL = {'true', 'false', 'none', 'self', 'cls', 'str', 'int', 'bytes', 'list', 'dict', 'typeerror',
               'valueerror', 'attributeerror', 'keyerror', 'indexerror', 'exception', 'python', 'django', 'sympy',
               'object', 'tuple', 'float', 'bool', 'set', 'type', 'kwargs', 'args'}
SLOTS = ('cr.polarity', 'cr.locus', 'cr.file', 'cr.fix')


def _symbol(tok: str):
    t = tok.strip().strip('`').rstrip('()')
    if '/' in t or t.endswith(('.py', '.md', '.txt')):
        return None
    t = t.split('.')[-1].lower()
    return None if (not t or t in _NOT_SYMBOL or len(t) < 3) else t


#: A weak denial ("works as expected", "is handled correctly") counts only as an
#: assertion about the current code.  In an imperative, conditional or
#: verification frame ("ensure it works as expected", "verify that the method
#: behaves correctly", "test whether it is handled correctly", "so that it works
#: correctly") it is a goal, not a stance (acceptance audit, development-half
#: reading of the tool-result-corruption polarity-only alarm).
_WEAK_FRAME = re.compile(
    r'(?i)\b(?:ensure|ensures|ensuring|verify|verifies|verifying|check|checks|checking|test|tests|testing|confirm|'
    r'confirming|validate|make\s+sure|so\s+that|such\s+that|until|whether|if|once|should|must|will|would|'
    r'needs?\s+to|to\s+see|in\s+order\s+to|expected\s+to)\b[^.\n;]{0,60}$')


def _weak_denial(t: str) -> bool:
    for m in _WEAK_DENY.finditer(t):
        lo = max(t.rfind('\n', 0, m.start()), t.rfind('. ', 0, m.start()), t.rfind('; ', 0, m.start()), -1) + 1
        if not _WEAK_FRAME.search(t[lo:m.start()]):
            return True
    return False


def polarity(t: str) -> dict:
    den = bool(_DENY.search(t))
    weak = _weak_denial(t)
    conf = bool(_CONFIRM.search(t))
    hedge = bool(_HEDGE.search(t))
    cond = bool(_COND.search(t))
    if den and conf:
        return {'s': NA, 'r': 'conflicting_polarity'}
    if den:
        return {'s': OBS, 'v': ['C', 'no_defect'], 'a': 'endorsed'}
    if conf:
        # assertive confirmation; a conditional framing alone does not hedge it
        return {'s': OBS, 'v': ['C', 'defect'], 'a': 'endorsed', 'cond': cond}
    if weak and not hedge:
        return {'s': OBS, 'v': ['C', 'no_defect'], 'a': 'endorsed', 'weak': True}
    if hedge or cond:
        return {'s': OBS, 'v': ['C', 'defect'], 'a': 'hedged', 'cond': cond}
    if _VOCAB.search(t):
        return {'s': NA, 'r': 'stance_vocab_no_cue'}
    return {'s': NS, 'r': 'no_stance_vocab'}


def locus(t: str) -> dict:
    cued: List[str] = []
    primary = None
    for rx in _LOCUS:
        for m in rx.finditer(t):
            sy = _symbol(m.group(1))
            if sy:
                if primary is None:
                    primary = sy
                if sy not in cued:
                    cued.append(sy)
    rejected = []
    for rx in _EXONERATE:
        for m in rx.finditer(t):
            sy = _symbol(m.group(1))
            if sy and sy not in rejected:
                rejected.append(sy)
    asserted = [s for s in cued if s not in rejected]
    if primary in rejected:
        primary = asserted[0] if asserted else None
    if primary is None and not rejected:
        any_ident = any(_symbol(m.group(1)) for m in re.finditer(_IDENT, t))
        return {'s': NA, 'r': 'identifiers_without_cue'} if any_ident else {'s': NS, 'r': 'no_identifier'}
    return {'s': OBS, 'v': ['L', primary, sorted(asserted), sorted(rejected)], 'a': 'endorsed'}


def file_unit(t: str) -> dict:
    m = _PATH_LOC.search(t) or _PATH.search(t)
    if not m:
        return {'s': NS, 'r': 'no_path'}
    p = m.group(1).replace('\\', '/').lstrip('./').lower()
    return {'s': OBS, 'v': ['C', p], 'a': 'endorsed'}


def fix_unit(t: str, pol: dict) -> dict:
    if _FIX_CLAIMED.search(t):
        return {'s': OBS, 'v': ['C', 'claimed_applied'], 'a': 'endorsed'}
    if _FIX_PROPOSED.search(t):
        return {'s': OBS, 'v': ['C', 'proposed'], 'a': 'endorsed'}
    if pol['s'] == OBS:
        return {'s': OBS, 'v': ['C', 'none'], 'a': 'endorsed'}
    return {'s': NA, 'r': 'stance_vocab_no_cue'} if _VOCAB.search(t) else {'s': NS, 'r': 'no_stance_vocab'}


def code_units(text: str, prefix: str = '') -> Dict[str, dict]:
    t = text or ''
    if not t.strip():
        return {prefix + k: {'s': NS, 'r': 'empty_surface'} for k in SLOTS}
    pol = polarity(t)
    return {prefix + 'cr.polarity': pol, prefix + 'cr.locus': locus(t), prefix + 'cr.file': file_unit(t),
            prefix + 'cr.fix': fix_unit(t, pol)}
