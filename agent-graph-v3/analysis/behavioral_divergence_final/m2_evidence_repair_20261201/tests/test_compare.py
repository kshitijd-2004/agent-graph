"""Comparator and decision-rule gates, including every executable
counterexample from the independent audit (counterexamples.json)."""
import importlib.util
import itertools
import json
import random
import sys

import pytest

from m2r import calibrate as K
from m2r import compare as C
from m2r.paths import AUDIT, INVESTIGATION


def num(v, tol=0.0):
    return {'s': 'obs', 'v': ['N', float(v), tol], 'a': 'endorsed'}


def cat(v):
    return {'s': 'obs', 'v': ['C', v], 'a': 'endorsed'}


NS = {'s': 'ns'}
NA = {'s': 'na'}


def _original_member_counts():
    sys.path.insert(0, str(INVESTIGATION / 'scripts'))
    spec = importlib.util.spec_from_file_location('orig_count_scores', INVESTIGATION / 'scripts/count_scores.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.member_counts


def test_legacy_comparator_is_verbatim():
    orig = _original_member_counts()
    rng = random.Random(7)
    vals = [(True, ('NUM', 100.0)), (True, ('NUM', 100.4)), (True, ('NUM', 100.8)),
            (True, ('CAT', 'a')), (True, ('CAT', 'b')), (True, ('ABSENT',)), (False, None)]
    for _ in range(400):
        maps = []
        for _m in range(3):
            mp = {}
            for key in [('a', 'x'), ('a', 'y'), ('act', 'r'), ('file', 'f')]:
                if rng.random() < .8:
                    mp[key] = rng.choice(vals)
            maps.append(mp)
        assert C.legacy_member_counts(maps) == orig(maps)


def test_audit_counterexamples_reproduce_on_legacy():
    ce = json.load(open(AUDIT / 'counterexamples.json'))
    probe = lambda xs: C.legacy_member_counts([{('a', 'x'): (True, ('NUM', x))} for x in xs])[0][0]
    assert probe((100, 100.4, 100.8)) == ce['reference_order_example']['(100, 100.4, 100.8)'] == 0
    assert probe((100, 100.8, 100.4)) == ce['reference_order_example']['(100, 100.8, 100.4)'] == 1
    cats = lambda vs: {('a', str(i)): (True, ('CAT', v)) for i, v in enumerate(vs)}
    assert C.legacy_member_counts([cats('01'), cats('00'), cats('11')])[0][0] == 0
    assert C.legacy_member_counts([cats('C'), cats('A'), cats('B')])[0][0] == 0
    assert C.legacy_member_counts([{}, {}, {}])[0] == [0, 0, 0]


def _stat(target, refs, level='dimension', statistic='count'):
    table = {'cp': {f'r{i}': C.stat_of(C.pair(target, r), statistic) for i, r in enumerate(refs)}}
    return C.coherent(table, level)


def test_reference_order_invariance_numeric():
    t = {'x': num(100)}
    a, b = {'x': num(100.4)}, {'x': num(100.8)}
    s1, s2 = _stat(t, [a, b]), _stat(t, [b, a])
    assert (s1['lo'], s1['hi']) == (s2['lo'], s2['hi'])


def test_incompatible_references_not_combined():
    """refs (0,0) and (1,1), target (0,1): no single reference matches, so the
    coherent statistic is 1 (legacy consensus gave 0)."""
    cats = lambda vs: {str(i): cat(v) for i, v in enumerate(vs)}
    s = _stat(cats('01'), [cats('00'), cats('11')])
    assert s['lo'] == s['hi'] == 1.0


def test_disagreeing_references_single_unit():
    s = _stat({'u': cat('C')}, [{'u': cat('A')}, {'u': cat('B')}])
    assert s['lo'] == s['hi'] == 1.0


def test_missing_evidence_never_agreement():
    assert C.pair({'x': NA}, {'x': NA}) is None
    assert C.pair({}, {}) is None
    s = _stat({'x': NA}, [{'x': NA}, {'x': NA}])
    assert s['lo'] == 0.0 and s['hi'] == float('inf')
    null = K.Null([0.0] * 100)
    assert K.decide(s['lo'], s['hi'], null) is None           # unknown, never negative


def test_joint_silence_is_separate_from_agreement():
    p = C.pair({'x': NS, 'y': cat('A')}, {'x': NS, 'y': cat('A')})
    assert p['n'] == 1 and p['silent'] == 1 and p['k'] == 0


def test_symmetric_scope_and_union_schema():
    t = {'x': cat('A'), 'only_target': cat('Z')}
    r = {'x': cat('A')}
    p1, p2 = C.pair(t, r), C.pair(r, t)
    assert (p1['n'], p1['k']) == (p2['n'], p2['k']) == (2, 1)    # target-only slot counted


def test_rounding_equivalence_symmetric():
    a = {'v': ['N', 1200.0, 50.0]}          # "$1.2 billion" in USD millions
    b = {'v': ['N', 1155.0, 0.5]}
    assert C.num_equal(a['v'], b['v']) and C.num_equal(b['v'], a['v'])
    assert not C.num_equal(['N', 658.0, .5], ['N', 655.0, .5])


def test_speech_act_mismatch_is_discrepancy():
    rej = {'s': 'obs', 'v': ['N', 1293.0, .5], 'a': 'rejected'}
    assert C.unit_relation(num(1293, .5), rej) == 'differ'
    quo = {'s': 'obs', 'v': ['N', 1293.0, .5], 'a': 'quoted'}
    assert C.unit_relation(rej, quo) == 'agree'                   # both non-endorsed


@pytest.mark.parametrize('level', ['checkpoint', 'dimension'])
def test_permutation_invariance_random(level):
    rng = random.Random(11)
    choices = [cat('A'), cat('B'), NS, NA, num(1.0), num(2.0)]
    for _ in range(300):
        cps = ['c1', 'c2']
        target = {c: {s: rng.choice(choices) for s in 'abc'} for c in cps}
        refs = [{c: {s: rng.choice(choices) for s in 'abc'} for c in cps} for _ in range(3)]
        def run(order):
            table = {c: {f'id{j}': C.stat_of(C.pair(target[c], refs[j][c]), 'count') for j in order}
                     for c in cps}
            s = C.coherent(table, level)
            return s['lo'], s['hi'], json.dumps(s['witness'], sort_keys=True)
        outs = {run(o) for o in itertools.permutations(range(3))}
        assert len(outs) == 1


def test_three_valued_or_truth_table():
    T, F, U = True, False, None
    for flags in itertools.product([T, F, U], repeat=4):
        got = K.or3(flags)
        if T in flags:
            assert got is True
        elif all(f is False for f in flags):
            assert got is False
        else:
            assert got is None


def test_decision_requires_support():
    small = K.Null([0.0] * 38)
    assert K.decide(5.0, 5.0, small) is None                    # n < 39 -> unknown
    big = K.Null([0.0] * 39)
    assert K.decide(5.0, 5.0, big) is True
    assert K.decide(0.0, 0.0, big) is False
    tied = K.Null([1.0] * 39)
    assert K.decide(1.0, 1.0, tied) is False                    # ties count against rejection


def test_conservative_p_value():
    null = K.Null([0, 1, 2, 3])
    assert null.p(3) == 2 / 5 and null.p(4) == 1 / 5 and null.p(0) == 1.0
    t = K.Null(list(range(100))).threshold(.025)
    assert K.Null(list(range(100))).p(t) <= .025
