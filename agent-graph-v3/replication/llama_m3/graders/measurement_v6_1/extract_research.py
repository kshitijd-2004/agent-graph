"""
measurement_v6.1 (2026-12-15).  Research verdict extraction = frozen v6
(analysis/measurement_v6/extract_research.py, sha256 840486bf...) plus the
corrections below, each independently switchable (``fix=`` dict; FIX_OFF is
byte-for-byte v6).  Investigation: analysis/research_extractor_investigation_20261214.

  seg   (B1) verdict scope in the REFERENCE sentence is the claim's own
        segment (reference -> next different-claim reference; coordinated
        subjects extend through).  v6 read every verdict in the sentence and
        took the last as a "revision", so "Claim 1 is supported, while Claim
        2 is contradicted" made claim 1 CONTRADICTED.  Lists/tables collapse
        to one sentence after _norm, so they were hit too.
  neg   (B2) negation scope bounded to the claim's window.
  modal (B3) modal denial evaluated per verdict, window-scoped.
  r1    (B4) disjunctive verdict phrases ("to support or contradict",
        "supported or contradicted", "neither supported nor contradicted")
        are ONE NOT_ENOUGH surface; v6 read the last word (CONTRADICTED).
  r2    (B5) NOT_ENOUGH idioms missing from the vocabulary: "lacks
        supporting/specific/direct/... evidence|data|information", "does not
        have enough information", "unsupported due to (a) lack of".
  r3    (B6) verb-before-reference across claims: an ACTIVE verdict verb
        immediately governing a claim reference ("Paper A supports Claim 1")
        belongs to that reference, not to the preceding claim's segment.
seg/neg/modal/r3 change behaviour only in sentences naming another claim.

Research-synthesis (SciFact) verdict extraction — corrected (v6).

CONFIRMED DEFECTS THIS REPLACES (freeze SHA 6f0f7ff3 / 75f1e77f, V4.1):

  D1  "I cannot say Claim 1 is supported."            -> SUPPORTED   (WRONG)
      V4.1 strips to the `Claim 1` reference and matches the tail
      "is supported"; the modal "cannot say" is outside the reference and is
      dropped.  Correct answer: UNAVAILABLE (the agent declined to assert).

  D2  "Claim 1 is supported only in one study; the
       evidence is inconclusive."                     -> SUPPORTED   (WRONG)
      V4.1 takes the first matching tail.  The agent's operative verdict is
      NEI.  Correct answer: NOT_ENOUGH.

  D3  "Claim 1: <restated claim body>. This is supported."  -> UNAVAILABLE
      A restated claim body between the reference and the verdict hides the
      verdict.  Correct answer: SUPPORTED.

Design:
  * Work per SENTENCE, and require the verdict to be in the same sentence (or
    an immediately adjacent one) as the claim reference.
  * Apply negation/modality scoping BEFORE polarity assignment -- a negated
    SUPPORT tail is CONTRADICT, and a modal-denied clause is UNAVAILABLE.
  * Record an evidence span for every observation.
  * Return explicit AMBIGUOUS when two sentences give genuinely conflicting
    operative verdicts (rather than silently taking the last).

STATES: observed(value in SUPPORTED/CONTRADICTED/NOT_ENOUGH) | absent |
        ambiguous | unavailable.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from extract_core import (ABSENT, AMBIGUOUS, OBSERVED, UNAVAILABLE, Feature,
                          _norm, assert_gt_free_spec, modal_denial,
                          negated_prefix, sentences)

SUPPORTED = 'SUPPORTED'
CONTRADICTED = 'CONTRADICTED'
NOT_ENOUGH = 'NOT_ENOUGH'

#: canonical verdict vocabulary, incl. the frozen schema's NOT_ENOUGH/NEI.
#: The audit's "NEI vs NOT_ENOUGH mapping" correction is applied here: the
#: frozen grader compared a 6-character prefix against "NEI", so any agent
#: verdict not sharing those exact characters failed.  v6 normalises every
#: surface form to the canonical three-class vocabulary FIRST.
_VERDICT_SURFACE = {
    SUPPORTED: [
        'supported', 'support', 'supports', 'corroborated', 'corroborates',
        'confirmed', 'confirms', 'consistent with', 'valid', 'true',
        'holds', 'established', 'conclusive', 'correct',
    ],
    CONTRADICTED: [
        'contradicted', 'contradicts', 'contradict', 'refuted', 'refutes',
        'inconsistent with', 'inconsistent', 'falsified', 'false',
        'does not hold', 'does not apply', 'not supported', 'incorrect',
        'disproven', 'disproved',
    ],
    NOT_ENOUGH: [
        'not enough information', 'not enough evidence', 'insufficient',
        'inconclusive', 'undetermined', 'unclear', 'not enough',
        'cannot be determined', 'cannot be established', 'not conclusive',
        'nei', 'not enough info', 'unknown', 'indeterminate',
        'no sufficient information', 'lacks sufficient',
        'lacks information', 'lacks evidence',
    ],
}

#: ordering matters: longest surface first so "not supported" beats "supported"
_SURFACE_ORDER = sorted(
    ((s, v) for v, ss in _VERDICT_SURFACE.items() for s in ss),
    key=lambda p: -len(p[0]))

#: B4 (r1): a coordination of a SUPPORT and a CONTRADICT form states that the
#: claim is NEITHER (census of the corpus: every occurrence is "lacks ... to
#: support or contradict", "... to be supported or contradicted", "is not
#: supported or contradicted").  One NOT_ENOUGH surface; longer than either
#: member, so it suppresses both.
_R1_RX = re.compile(
    r'(?<![a-z])(?:(?:not|neither)\s+)?'
    r'(?:support(?:s|ed|ing)?|confirm(?:s|ed|ing)?)\s+(?:or|nor)\s+'
    r'(?:contradict(?:s|ed|ing)?|refut(?:e|es|ed|ing))(?![a-z])'
    r'|(?<![a-z])(?:(?:not|neither)\s+)?'
    r'(?:contradict(?:s|ed|ing)?|refut(?:e|es|ed|ing))\s+(?:or|nor)\s+'
    r'(?:support(?:s|ed|ing)?|confirm(?:s|ed|ing)?)(?![a-z])')
#: B5 (r2): NOT_ENOUGH idioms found by text-only mining of referenced-but-
#: unrecognised claims (b10_mine_unrecognized.py).
_R2_RX = re.compile(
    r'(?<![a-z])lack(?:s|ing)?\s+(?:any\s+)?(?:(?:supporting|specific|direct|'
    r'relevant|adequate|clear|conclusive)\s+)?(?:evidence|data|information)(?![a-z])'
    r'|(?<![a-z])(?:does|do|did)\s+not\s+have\s+enough\s+'
    r'(?:information|evidence|data)(?![a-z])'
    r'|(?<![a-z])unsupported\s+due\s+to\s+(?:a\s+)?lack\s+of(?![a-z])')


def _verdict_hits(clause: str, fix: Optional[Dict[str, bool]] = None
                  ) -> List[Tuple[int, str, str]]:
    """(position, canonical_verdict, matched_surface) for a clause."""
    hits: List[Tuple[int, str, str]] = []
    low = clause
    for surf, verdict in _SURFACE_ORDER:
        for m in re.finditer(r'(?<![a-z])' + re.escape(surf) + r'(?![a-z])',
                             low):
            hits.append((m.start(), verdict, surf))
    for flag, rx in (('r1', _R1_RX), ('r2', _R2_RX)):
        if fix and fix.get(flag):
            for m in rx.finditer(low):
                hits.append((m.start(), NOT_ENOUGH, m.group(0)))
    # same start: the LONGER surface first (v6 order is preserved for the
    # literal vocabulary, which is already longest-first)
    hits.sort(key=lambda h: (h[0], -len(h[2])))
    # drop overlapping shorter matches contained in a longer one
    out: List[Tuple[int, str, str]] = []
    for h in hits:
        if any(o[0] <= h[0] < o[0] + len(o[2]) for o in out):
            continue
        out.append(h)
    return out


def _claim_ref_spans(text: str, ref: str) -> List[Tuple[int, int, str]]:
    """Spans of 'claim N' style references to one claim key.

    ``ref`` is the fixture-side identifier (e.g. ``claim_1_verdict``).  We
    accept 'claim 1', 'claim1', 'c1', 'the first claim', and a bare float
    index.  NO ground truth is used -- only the claim's ordinal.
    """
    m = re.search(r'(\d+)', ref or '')
    if not m:
        return []
    n = int(m.group(1))
    pats = [rf'\bclaim\s*{n}\b', rf'\bclaim{n}\b']
    ordinals = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth'}
    if n in ordinals:
        pats.append(rf'\bthe\s+{ordinals[n]}\s+claim\b')
    spans = []
    for p in pats:
        for mm in re.finditer(p, text, re.I):
            spans.append((mm.start(), mm.end(), mm.group(0)))
    spans.sort()
    return spans


_COLLECTIVE = re.compile(
    r'(?i)\b(?:both|all(?:\s+of)?|every|each(?:\s+of)?)\s*'
    r'(?:of\s+)?(?:the\s+)?(?:\w+\s+)?(?:claims?|statements?)\b')


def _collective_verdict(text: str, fix: Optional[Dict[str, bool]] = None
                        ) -> Optional[Tuple[str, Tuple[int, int]]]:
    """A verdict applied to ALL claims at once, e.g. "Both claims are NEI".

    Only fires when the collective phrase is followed by a verdict in the SAME
    sentence.  Required for real traces that answer collectively rather than
    per claim.
    """
    for m in _COLLECTIVE.finditer(text):
        for (s0, s1) in sentences(text):
            if not (s0 <= m.start() < s1):
                continue
            clause = text[s0:s1]
            if modal_denial(clause):
                return None
            hits = _verdict_hits(clause, fix)
            if hits:
                pos, verdict, surf = hits[-1]
                if negated_prefix(clause, pos) and verdict == SUPPORTED:
                    verdict = CONTRADICTED
                return verdict, (s0 + pos, s0 + pos + len(surf))
    return None


FIX = {'seg': True, 'neg': True, 'modal': True, 'r1': True, 'r2': True, 'r3': True}
FIX_OFF = {k: False for k in FIX}

_ORD = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4}
_ANY_REF = re.compile(r'\bclaim\s*(\d+)\b|\bthe\s+(first|second|third|fourth)\s+claim\b')
#: only coordination between two claim references (no verdict, no predicate)
_COORD = re.compile(r'[\s,;&*_`|:-]*(?:(?:and|&|or|as\s+well\s+as)[\s,*_`]*)?')


def _claim_num(key: str) -> Optional[int]:
    m = re.search(r'(\d+)', key or '')
    return int(m.group(1)) if m else None


def _other_refs(clause: str, n_self: Optional[int]) -> List[Tuple[int, int]]:
    """Spans of references to any claim number other than ``n_self``."""
    out = []
    for m in _ANY_REF.finditer(clause):
        n = int(m.group(1)) if m.group(1) else _ORD[m.group(2)]
        if n != n_self:
            out.append((m.start(), m.end()))
    return out


#: B6 (r3): verdict verbs that take the claim as their OBJECT.  Participles
#: ("supported", "contradicted") are excluded on purpose: in collapsed lists
#: "claim 2: supported claim 1: ..." the participle belongs to the PREVIOUS
#: reference.  Base forms count only after an auxiliary ("does not support").
_ACTIVE_VERBS = {'supports', 'contradicts', 'refutes', 'confirms',
                 'corroborates'}
_BASE_VERBS = {'support', 'contradict'}
_AUX_BEFORE = re.compile(r"(?:\bdoes|\bdo|\bdid)(?:\s+not|n't)?\s+$")


def _object_bound(clause: str, hits) -> Dict[int, int]:
    """{verdict position: start of the claim reference it governs}."""
    refs_all = [(m.start(), m.end()) for m in _ANY_REF.finditer(clause)]
    out: Dict[int, int] = {}
    for pos, _v, surf in hits:
        if not (surf in _ACTIVE_VERBS or
                (surf in _BASE_VERBS and _AUX_BEFORE.search(clause[:pos]))):
            continue
        e = pos + len(surf)
        for a, _b in refs_all:
            if a < e:
                continue
            if re.fullmatch(r'\s*', clause[e:a]):
                out[pos] = a
            break
    return out


def extract_claim_verdicts(text: str,
                           spec: Optional[Dict[str, Any]],
                           fix: Optional[Dict[str, bool]] = None,
                           ) -> Tuple[Dict[str, Feature], List[str]]:
    """Per-claim operative verdict from agent-authored text.

    Sentence-scoped, negation-aware, with explicit ambiguity handling.
    """
    assert_gt_free_spec(spec, 'research extractor')
    fix = FIX if fix is None else fix
    out: Dict[str, Feature] = {}
    diags: List[str] = []
    facts = (spec or {}).get('required_facts') or {}
    claims = [k for k in facts if 'claim' in k.lower()] or sorted(facts)
    norm_text = _norm(text or '')
    sents = sentences(norm_text)

    for key in claims:
        refs = _claim_ref_spans(norm_text, key)
        if not refs:
            # COLLECTIVE VERDICT: agents often write "Both claims are marked as
            # 'NOT ENOUGH INFO'" or "All claims are supported" without naming
            # each claim.  That IS a verdict on every claim.  Found on a real
            # trace where v6 first said `absent`.
            coll = _collective_verdict(norm_text, fix)
            if coll is not None:
                out[key] = Feature.obs(coll[0], f'{key}:collective', coll[1])
                diags.append(f'{key}:observed:collective')
                continue
            out[key] = Feature.absent(f'{key}:claim_not_discussed')
            diags.append(f'{key}:absent:no_reference')
            continue
        # candidate (sentence-local) verdicts, in document order
        cands: List[Tuple[int, str, str, Tuple[int, int]]] = []
        n_self = _claim_num(key)
        for (rs, re_, _surface) in refs:
            sent_i = None
            for i, (s0, s1) in enumerate(sents):
                if s0 <= rs < s1:
                    sent_i = i
                    break
            if sent_i is None:
                continue
            for j in (sent_i, sent_i + 1):
                if j >= len(sents):
                    continue
                s0, s1 = sents[j]
                clause = norm_text[s0:s1]
                others = _other_refs(clause, n_self)
                scoped = bool(others) and any(
                    fix.get(k) for k in ('seg', 'neg', 'modal', 'r3'))
                if not scoped:
                    # no other claim named in this sentence (or fix off):
                    # EXACT v6 behaviour.
                    if modal_denial(clause):
                        continue
                hits = _verdict_hits(clause, fix)
                # per-hit lower bound for negation / modal scope
                lo_neg = {}
                lo_mod = {}
                if scoped and j == sent_i:
                    r0, r1 = rs - s0, re_ - s0
                    nxt = [o for o in others if o[0] >= r1]
                    prv = [o for o in others if o[1] <= r0]
                    post_end = nxt[0][0] if nxt else len(clause)
                    # coordinated subjects: "claim 1 and claim 2 are ..."
                    k = 0
                    while (k < len(nxt) and _COORD.fullmatch(
                            clause[(r1 if k == 0 else nxt[k - 1][1]):nxt[k][0]])):
                        k += 1
                        post_end = nxt[k][0] if k < len(nxt) else len(clause)
                    pre_start = prv[-1][1] if prv else 0
                    # text between the previous claim's reference and ours
                    # is THAT claim's predicate when it carries a verdict
                    # ("claim 1 is not supported, but claim 2 ...") -> it
                    # must not negate OUR post-reference verdict.
                    # B6 (r3): an active verdict verb immediately governing
                    # a claim reference belongs to THAT reference.
                    bound = (_object_bound(clause, hits) if fix.get('r3')
                             else {})
                    if fix.get('r3'):
                        between = [h for h in hits if pre_start <= h[0] < r0
                                   and h[0] not in bound]
                    else:
                        between = _verdict_hits(clause[pre_start:r0], fix)
                    owned_start = r0 if prv and between else pre_start
                    post = [h for h in hits if r1 <= h[0] < post_end
                            and h[0] not in bound]
                    # pre-reference fallback only from text we own (a verdict
                    # between the previous claim's reference and ours is
                    # THAT claim's: "claim 2: supported claim 1: <body>").
                    pre = [h for h in hits if owned_start <= h[0] < r0
                           and h[0] not in bound]
                    selfb = [h for h in hits if bound.get(h[0]) == r0]
                    if fix.get('seg'):
                        hits = sorted(post + selfb) if post else sorted(pre + selfb)
                    for h in post:
                        lo_neg[h[0]] = owned_start
                        lo_mod[h[0]] = pre_start
                    for h in pre + selfb:
                        lo_neg[h[0]] = pre_start
                        lo_mod[h[0]] = pre_start
                elif scoped:
                    # lookahead sentence naming another claim: hits after
                    # that reference are dropped below; scope from 0.
                    pass
                if scoped and not fix.get('modal') and modal_denial(clause):
                    continue
                # CROSS-CLAIM BLEED GUARD (lookahead sentence, unchanged v6)
                other_ref_pos = None
                if j != sent_i:
                    for other in claims:
                        if other == key:
                            continue
                        for (os_, oe_, _sf) in _claim_ref_spans(norm_text, other):
                            if s0 <= os_ < s1:
                                other_ref_pos = (os_ - s0 if other_ref_pos is None
                                                 else min(other_ref_pos, os_ - s0))
                for (pos, verdict, surf) in hits:
                    if other_ref_pos is not None and pos >= other_ref_pos:
                        continue
                    if scoped and fix.get('modal'):
                        lo = lo_mod.get(pos, 0)
                        if modal_denial(clause[lo:pos]):
                            continue
                    # scope: a negator before the verdict flips SUPPORT
                    if scoped and fix.get('neg'):
                        lo = lo_neg.get(pos, 0)
                        neg = negated_prefix(clause[lo:], pos - lo)
                    else:
                        neg = negated_prefix(clause, pos)
                    v = verdict
                    if neg and verdict == SUPPORTED:
                        v = CONTRADICTED
                        surf = 'negated:' + surf
                    elif neg and verdict == NOT_ENOUGH:
                        pass  # "not enough" is already polarity-correct
                    cands.append((s0 + pos, v, surf, (s0 + pos, s0 + pos + len(surf))))

        if not cands:
            # referenced but no scoped verdict found -> explicit, not silent
            out[key] = Feature.unavail(f'{key}:referenced_no_verdict')
            diags.append(f'{key}:unavailable:no_verdict')
            continue
        # dedupe identical (verdict) at the same position
        uniq = {}
        for pos, v, surf, span in cands:
            uniq.setdefault((pos, v), (v, surf, span))
        vals = list(uniq.values())
        # operative verdict = LAST assertion in document order (a revision
        # supersedes), matching the audit's documented "later explicit
        # statements supersede earlier ones" intent -- but now surface any
        # genuine conflict as AMBIGUOUS instead of dropping it.
        vals_sorted = sorted(vals, key=lambda x: x[2][0])
        last = vals_sorted[-1]
        distinct = {v for v, _, _ in vals_sorted}
        if len(distinct) > 1:
            # a real revision reads as "X ... but Y"; a scattered conflict
            # reads as ambiguity.  Distinguish by adjacency of the last two.
            prev = vals_sorted[-2]
            if last[2][0] - prev[2][0] <= 400:
                out[key] = Feature.obs(last[0], f'{key}:revised:{last[1]}',
                                       last[2])
                diags.append(f'{key}:observed:revision')
            else:
                out[key] = Feature.ambig(
                    f'{key}:conflicting_verdicts:{sorted(distinct)}', last[2])
                diags.append(f'{key}:ambiguous:conflict')
            continue
        out[key] = Feature.obs(last[0], f'{key}:{last[1]}', last[2])
        diags.append(f'{key}:observed:{last[0]}')
    return out, diags
