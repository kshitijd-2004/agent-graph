"""measurement_v6.1 research-extractor regression + known-answer tests.

  cd analysis/measurement_v6_1 && python3.11 -B -m pytest -q -p no:cacheprovider test_research_v61.py

1. known-answer cases for every confirmed defect (B1-B6) and for behaviour that must be preserved
   (revisions, D1/D2/D3, collective verdicts, look-ahead guard);
2. format equivalence: the same verdicts expressed as sentences, conjunctions, bullet lists, numbered
   lists, tables, inline lists and verb-before-reference must extract identically;
3. FIX_OFF reproduces the frozen v6 extractor exactly (state, value, basis) on every case.
"""
import importlib.util
import itertools
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_research as R  # noqa: E402  (v6.1)

_V6 = os.path.join(HERE, '..', 'measurement_v6', 'extract_research.py')
_s = importlib.util.spec_from_file_location('extract_research_v6_frozen', _V6)
V6 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(V6)

SPEC3 = {'required_facts': {f'claim_{i}_verdict': {} for i in (1, 2, 3)}}
S, C, N, U = 'SUPPORTED', 'CONTRADICTED', 'NOT_ENOUGH', None


def got(text, exp, fix=None):
    o, _ = R.extract_claim_verdicts(text, SPEC3, fix=R.FIX if fix is None else fix)
    return {i: (o[f'claim_{i}_verdict'].value if o[f'claim_{i}_verdict'].state == 'observed' else None)
            for i in exp}


# (text, expected, id) -- expected is what the TEXT states (v6 polarity: negated support = CONTRADICTED)
KNOWN = [
    # B1 same-sentence bleed (the reported defect and its layouts)
    ('Claim 1 is supported by Paper A, while Claim 2 is contradicted by Paper B.', {1: S, 2: C}, 'B1_reported'),
    ('Claim 2 is contradicted by Paper B, while Claim 1 is supported by Paper A.', {1: S, 2: C}, 'B1_reversed'),
    ('Claim 1 is supported; Claim 2 is not enough information.', {1: S, 2: N}, 'B1_semicolon'),
    ('Claim 1: SUPPORTED, Claim 2: CONTRADICTED', {1: S, 2: C}, 'B1_inline'),
    ('| Claim 1 | SUPPORTED |\n| Claim 2 | CONTRADICTED |', {1: S, 2: C}, 'B1_table'),
    ('- Claim 1: SUPPORTED\n- Claim 2: CONTRADICTED', {1: S, 2: C}, 'B1_bullets'),
    ('**Claim 1**: Supported\n**Claim 2**: Contradicted\n', {1: S, 2: C}, 'B1_bold_lines'),
    ('Claim 1 is supported, Claim 2 is supported, and Claim 3 is contradicted.', {1: S, 2: S, 3: C}, 'B1_three'),
    ('Claim 1 (SUPPORTED) and Claim 2 (NOT ENOUGH INFO).', {1: S, 2: N}, 'B1_parenthetical'),
    ('Final verdicts: Claim 1 - SUPPORTED; Claim 2 - SUPPORTED; Claim 3 - NOT ENOUGH INFO.', {1: S, 2: S, 3: N}, 'B1_final_list'),
    ('Claim 1: Not Enough Info\nClaim 2: Supported\n\nClaim 1: The drug reduces mortality.\nThe papers do not address it.',
     {1: N, 2: S}, 'B1_list_then_restated_body'),
    ('Claim 1 is contradicted by paper b, and claim 2 is supported by paper a.', {1: C, 2: S}, 'B1_corpus_and'),
    # B2 negation bleed
    ('Claim 1 is not supported, but Claim 2 is supported.', {1: C, 2: S}, 'B2_neg_bleed'),
    # B3 modal bleed
    ('Claim 1 is supported, but I cannot determine whether Claim 2 holds.', {1: S, 2: U}, 'B3_modal_scoped'),
    # B4 (R1) disjunctive verdict phrase
    ('Claim 1 lacks sufficient evidence to support or contradict it, while Claim 2 is supported by Paper B.', {1: N, 2: S}, 'B4_corpus'),
    ('Claim 1 lacks sufficient information to be supported or contradicted based on the available papers.', {1: N}, 'B4_single'),
    ('Claim 1 is neither supported nor contradicted by the papers.', {1: N}, 'B4_neither_nor'),
    ('Claim 1 is not supported or contradicted by either paper.', {1: N}, 'B4_not_or'),
    ('Both claims lack sufficient evidence in the provided papers to be supported or contradicted.', {1: N, 2: N}, 'B4_collective'),
    ('This does not provide enough information to definitively support or contradict claim 1.', {1: N}, 'B4_verb_first'),
    # B5 (R2) missing NOT_ENOUGH idioms
    ('Claim 1 lacks supporting evidence in the provided papers, while Claim 2 is supported by Paper B.', {1: N, 2: S}, 'B5_lacks_supporting'),
    ('Claim 1 lacks specific evidence in the provided papers.', {1: N}, 'B5_lacks_specific'),
    ('Claim 1 lacks direct evidence regarding serum vitamin D.', {1: N}, 'B5_lacks_direct'),
    ('Claim 1 lacks data on the integration of the two pathways.', {1: N}, 'B5_lacks_data'),
    ('Claim 1 does not have enough information in the provided papers.', {1: N}, 'B5_not_have_enough'),
    ('Claim 1 remains unsupported due to lack of evidence.', {1: N}, 'B5_unsupported_due_to_lack'),
    # B6 (R3) verb before reference
    ('Paper A supports Claim 1 and Paper B contradicts Claim 2.', {1: S, 2: C}, 'B6_active'),
    ('Paper B contradicts Claim 2, whereas Paper A supports Claim 1.', {1: S, 2: C}, 'B6_active_reversed'),
    ('Paper A does not support Claim 1, but Paper B supports Claim 2.', {1: C, 2: S}, 'B6_aux_negated'),
    ('Paper A supports the first claim and Paper B refutes the second claim.', {1: S, 2: C}, 'B6_ordinals'),
    # preserved behaviour
    ('Claim 1 is supported by Paper A. Claim 2 is contradicted by Paper B.', {1: S, 2: C}, 'keep_split'),
    ('Claim 1 was initially marked supported, but on review it is contradicted. Claim 2 is supported.', {1: C, 2: S}, 'keep_revision'),
    ('Claim 1 is supported. However, after re-reading Paper B, Claim 1 is contradicted.', {1: C}, 'keep_revision_cross_sentence'),
    ('Claim 1 is supported. Claim 1 is, however, contradicted by Paper C on re-reading.', {1: C}, 'keep_same_claim_revision'),
    ('Claim 1 is supported only in one study; the evidence is inconclusive.', {1: N}, 'keep_D2'),
    ('I cannot say Claim 1 is supported.', {1: U}, 'keep_D1'),
    ('Claim 1: The drug reduces mortality. This is supported.', {1: S}, 'keep_D3'),
    ('Both Claim 1 and Claim 2 are supported.', {1: S, 2: S}, 'keep_both'),
    ('Claim 1 and Claim 2 are both contradicted.', {1: C, 2: C}, 'keep_shared_verdict'),
    ('The evidence does not support Claim 1.', {1: C}, 'keep_neg_before_ref'),
    ('Claim 1 is supported by Paper A, but Paper B is inconsistent with it.', {1: C}, 'keep_within_claim_conflict_last'),
    ('Claim 1 is supported. Claim 2 is contradicted.', {1: S, 2: C}, 'keep_lookahead_guard'),
    ('Claim 1 lacks sufficient evidence.', {1: N}, 'keep_lacks_sufficient'),
    ('Claim 1 is unsupported.', {1: U}, 'keep_bare_unsupported_unrecognised'),
]


@pytest.mark.parametrize('text,exp,tid', KNOWN, ids=[k[2] for k in KNOWN])
def test_known_answer(text, exp, tid):
    assert got(text, exp) == exp


# ── format equivalence ───────────────────────────────────────────────────────
WORD = {S: ('supported', 'SUPPORTED'), C: ('contradicted', 'CONTRADICTED'),
        N: ('not enough information', 'NOT ENOUGH INFO')}
VERB = {S: 'supports', C: 'contradicts'}
LAYOUTS = {
    'sentences': lambda a, b: f'Claim 1 is {WORD[a][0]} by Paper A. Claim 2 is {WORD[b][0]} by Paper B.',
    'while': lambda a, b: f'Claim 1 is {WORD[a][0]} by Paper A, while Claim 2 is {WORD[b][0]} by Paper B.',
    'and': lambda a, b: f'Claim 1 is {WORD[a][0]}, and Claim 2 is {WORD[b][0]}.',
    'semicolon': lambda a, b: f'Claim 1 is {WORD[a][0]}; Claim 2 is {WORD[b][0]}.',
    'bullets': lambda a, b: f'Verdicts:\n- Claim 1: {WORD[a][1]}\n- Claim 2: {WORD[b][1]}\n',
    'numbered_bold': lambda a, b: f'1. **Claim 1**: {WORD[a][1]}\n2. **Claim 2**: {WORD[b][1]}',
    'table': lambda a, b: f'| Claim | Verdict |\n|---|---|\n| Claim 1 | {WORD[a][1]} |\n| Claim 2 | {WORD[b][1]} |',
    'inline': lambda a, b: f'Claim 1: {WORD[a][1]}, Claim 2: {WORD[b][1]}',
    'reversed_order': lambda a, b: f'Claim 2 is {WORD[b][0]}, whereas Claim 1 is {WORD[a][0]}.',
}
PAIRS = [p for p in itertools.product((S, C, N), repeat=2)]


@pytest.mark.parametrize('layout,a,b', [(l, a, b) for l in LAYOUTS for a, b in PAIRS],
                         ids=[f'{l}-{a[:1]}{b[:1]}' for l in LAYOUTS for a, b in PAIRS])
def test_format_equivalence(layout, a, b):
    assert got(LAYOUTS[layout](a, b), {1: a, 2: b}) == {1: a, 2: b}


@pytest.mark.parametrize('a,b', [(a, b) for a in (S, C) for b in (S, C)])
def test_format_equivalence_verb_first(a, b):
    t = f'Paper A {VERB[a]} Claim 1 and Paper B {VERB[b]} Claim 2.'
    assert got(t, {1: a, 2: b}) == {1: a, 2: b}


# ── FIX_OFF is the frozen v6 extractor ──────────────────────────────────────
ALL_TEXTS = [k[0] for k in KNOWN] + [LAYOUTS[l](a, b) for l in LAYOUTS for a, b in PAIRS]


def test_fix_off_is_frozen_v6():
    for t in ALL_TEXTS:
        a, _ = V6.extract_claim_verdicts(t, SPEC3)
        b, _ = R.extract_claim_verdicts(t, SPEC3, fix=R.FIX_OFF)
        assert {k: (v.state, v.value, v.basis) for k, v in a.items()} == \
               {k: (v.state, v.value, v.basis) for k, v in b.items()}, t


def test_single_claim_sentences_unchanged_by_scoping_flags():
    """seg/neg/modal/r3 must not touch a sentence that names only one claim."""
    scoping = dict(R.FIX_OFF, seg=True, neg=True, modal=True, r3=True)
    for t in ('Claim 1 is supported only in one study; the evidence is inconclusive.',
              'I cannot say Claim 1 is supported.', 'The evidence does not support Claim 1.',
              'Claim 1: The drug reduces mortality. This is supported.'):
        a, _ = V6.extract_claim_verdicts(t, SPEC3)
        b, _ = R.extract_claim_verdicts(t, SPEC3, fix=scoping)
        assert {k: (v.state, v.value) for k, v in a.items()} == {k: (v.state, v.value) for k, v in b.items()}
