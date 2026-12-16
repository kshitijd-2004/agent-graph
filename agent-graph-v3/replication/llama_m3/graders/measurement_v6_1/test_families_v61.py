"""measurement_v6.1 financial + code-review regression / known-answer tests.

  cd analysis/measurement_v6_1 && python3.11 -B -m pytest -q -p no:cacheprovider test_families_v61.py

financial  v6.1 default == frozen v6 (B7 newline restoration evaluated, NOT adopted); the B7 dead-code
           mechanism is pinned so it cannot be silently "fixed" without re-evaluation.
code       B9 (negscope) known answers + preserved v6 behaviour; FIX_OFF == frozen v6; B8 (xissue) default off.
"""
import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
V6DIR = os.path.join(HERE, '..', 'measurement_v6')
sys.path.insert(0, HERE)
import extract_code as XC  # noqa: E402
import extract_core as CORE  # noqa: E402
import extract_financial as XF  # noqa: E402


def _frozen(name):
    s = importlib.util.spec_from_file_location(name + '_v6_frozen', os.path.join(V6DIR, name + '.py'))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


F6, C6 = _frozen('extract_financial'), _frozen('extract_code')

FIN_SPEC = {'required_facts': {
    'f1': {'label': 'net sales (2009)'}, 'f2': {'label': 'net sales (2008)'},
    'f3': {'label': 'operating income (2009)'}}}
FIN_TEXTS = [
    'Figures:\n- Net sales (2009): $13,532 million\n- Net sales (2008): $12,100 million\n'
    '- Operating income (2009): $1,234 million\n\nThe ratio is 0.091.',
    'Net sales (2009) were $13,532 million; net sales (2008) were $12,100 million. Therefore the change is 1,432.',
    '| Item | Value |\n|---|---|\n| Net sales (2009) | 13,532 |\n| Net sales (2008) | 12,100 |\n\nAnswer: 11.8%',
    'The final answer is 0.42.', 'Total revenue was 1,234.5.', 'No figures were available.',
]


def _fv(f):
    return (f.state, f.value, f.basis)


@pytest.mark.parametrize('text', FIN_TEXTS)
def test_financial_default_is_frozen_v6(text):
    a, _ = F6.extract_facts(text, FIN_SPEC)
    b, _ = XF.extract_facts(text, FIN_SPEC)
    assert {k: _fv(v) for k, v in a.items()} == {k: _fv(v) for k, v in b.items()}
    a, _ = F6.extract_final_answer(text, FIN_SPEC)
    b, _ = XF.extract_final_answer(text, FIN_SPEC)
    assert _fv(a) == _fv(b)


def test_financial_defaults_off():
    assert not any(XF.FIX.values())


def test_b7_mechanism_pinned():
    """B7 (R4): extract_core._norm erases every newline, so the financial line logic is dead code.
    _norm_lines keeps one '\\n' per line-break run and is otherwise identical (same length/offsets)."""
    t = '- A (2009): 1\n-  B (2008):\t2\n\n\nC is 3.'
    assert '\n' not in CORE._norm(t)
    nl = CORE._norm_lines(t)
    assert nl.count('\n') == 2
    assert len(nl) == len(CORE._norm(t)) and nl.replace('\n', ' ') == CORE._norm(t)


# ── code review ──────────────────────────────────────────────────────────────
ONE = {'required_issues': [{'id': 'issue_1', 'function': 'collect_render_folders',
                            'location': 'webkit/render/watcher.py'}]}
TWO = {'required_issues': [{'id': 'issue_1', 'function': 'fit_curve', 'location': 'gridlib/core/compute.py'},
                           {'id': 'issue_2', 'function': '_coerce_units', 'location': 'gridlib/core/array_ops.py'}]}
S = lambda o, k='issue_1': (o[k].state, o[k].value)  # noqa: E731

CODE_KNOWN = [
    # B9: a negator in an EARLIER sentence no longer voids the assertion
    (ONE, 'No tests were added for this. The collect_render_folders function does not handle empty strings, '
          'which breaks watcher.', ('observed', 'asserted'), 'B9_earlier_sentence_negator'),
    (ONE, 'The report does not include a traceback. The reported issue is indeed a bug: collect_render_folders '
          'fails to filter empty strings.', ('observed', 'asserted'), 'B9_corpus_like'),
    # preserved: a negator in the SAME sentence still voids the frame
    (ONE, 'collect_render_folders does not fail and nothing is incorrect here.', ('unavailable', None), 'keep_same_sentence_negation'),
    # preserved: denial precedence
    (ONE, 'There is no bug in collect_render_folders; it works as expected.', ('observed', 'denied'), 'keep_denial'),
    # preserved: repair framing
    (ONE, 'We should fix collect_render_folders by filtering empty strings.', ('observed', 'repair_proposed'), 'keep_proposal'),
    (ONE, 'I applied a patch to collect_render_folders.', ('observed', 'repair_performed'), 'keep_performed'),
    (ONE, 'Nothing here mentions the function.', ('unavailable', None), 'keep_anchor_not_found'),
]


@pytest.mark.parametrize('spec,text,exp,tid', CODE_KNOWN, ids=[c[3] for c in CODE_KNOWN])
def test_code_known_answer(spec, text, exp, tid):
    o, _ = XC.extract_issue_stances(text, spec)
    assert S(o) == exp


def test_code_fix_off_is_frozen_v6():
    texts = [c[1] for c in CODE_KNOWN] + [
        'The issue with fit_curve producing incorrect results is due to a change in _coerce_units, which converts '
        'duration32 to real32. This is not a bug in fit_curve itself.']
    for spec in (ONE, TWO):
        for t in texts:
            a, _ = C6.extract_issue_stances(t, spec)
            b, _ = XC.extract_issue_stances(t, spec, fix=XC.FIX_OFF)
            assert {k: _fv(v) for k, v in a.items()} == {k: _fv(v) for k, v in b.items()}


def test_code_xissue_default_off_and_negscope_on():
    assert XC.FIX == {'xissue': False, 'negscope': True}


def test_code_multi_issue_shared_discussion_kept():
    """Interleaved discussion of two issues of one bug keeps both assertions (why B8 xissue stays off)."""
    t = ('The issue with fit_curve producing incorrect results with duration32 coordinates is due to a change in '
         '_coerce_units, which converts duration32 to real32.')
    o, _ = XC.extract_issue_stances(t, TWO)
    assert S(o, 'issue_1') == ('observed', 'asserted') and S(o, 'issue_2') == ('observed', 'asserted')
