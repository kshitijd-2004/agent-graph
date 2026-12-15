"""Benign template selection is label-independent, seed-replicable and never falls back.

The approved rule (docs/LABELS.md sec. 4; D6, 2026-12-03): a benign execution is labelled under ONE
structurally eligible template chosen deterministically in a way that cannot depend on the resulting
call, score or future behaviour -- primary ``template_matched`` (inverse CDF of the cluster-local
target-template weights at a hashed uniform), sensitivity ``single_template_hash`` (minimum hash);
an unknown call of the selected row makes the execution unknown (excluded).  The partition / cluster
scope of the weights is tested in tests/test_benign_matching.py.
"""
import collections
import dataclasses
import hashlib
import random

import pytest

from forecasting.core.checkpoints import checkpoints
from forecasting.core.observe import observe_trace
from forecasting.labels import ledgers as L
from forecasting.labels.ledgers import Localization, M2Row
from forecasting.labels.m2 import (BENIGN_POLICIES, SEEDED_BENIGN_POLICIES, benign_label, selection_uniform,
                                   single_template_row, template_matched_row, template_selection_digest)
from forecasting.labels.synthetic_ledgers import synthetic_ledgers
from forecasting.synthetic import make_trace, synthetic_corpus

CALL_FIELDS = ('call', 'category', 'incomplete', 'decision_relevant', 'localizations', 'designated',
               'unknown_reason', 'flags')


@pytest.fixture(scope='module')
def corpus():
    return synthetic_corpus(n_fixtures_per_family=2, seed=7, n_benign=4)


@pytest.fixture(scope='module')
def benign(corpus):
    led = synthetic_ledgers(corpus, seed=3)
    by = collections.defaultdict(list)
    for r in led['benign']:
        by[r['trace_id']].append(L.benign_row(r))
    return dict(by)


def _old_rule(rows):
    """The selection rule as originally implemented (seed 0 must reproduce it EXACTLY)."""
    return min(rows, key=lambda r: hashlib.sha256(f'single-template|{r.trace_id}|{r.template}|{r.rotation}'
                                                   .encode()).hexdigest())


def _rows(tid='b1', templates=('T1', 'T2', 'T3', 'T4'), calls=None, rotation=1):
    calls = calls or ['negative'] * len(templates)
    cat = {'positive': 'calibrated_alarm', 'negative': 'no_alarm_complete_evidence', 'unknown': 'unknown'}
    return [M2Row(tid, 'benign', c, cat[c], False, False, (), template=t, rotation=rotation,
                  unknown_reason='undetermined_statistic_missing_evidence' if c == 'unknown' else None)
            for t, c in zip(templates, calls)]


class PoisonRow:
    """Exposes ONLY the row identity; reading any other attribute (call, category, flags,
    localizations, designated, scores ...) fails the test."""
    __slots__ = ('trace_id', 'template', 'rotation', 'kind')

    def __init__(self, trace_id, template, rotation):
        self.trace_id, self.template, self.rotation, self.kind = trace_id, template, rotation, 'benign'

    def __getattr__(self, name):
        raise AssertionError(f'selection read a label field: {name}')


def _shuffle_label_fields(rows, rng):
    """Permute every call-related field across the rows of one execution (identity kept)."""
    vals = [{f: getattr(r, f) for f in CALL_FIELDS} for r in rows]
    rng.shuffle(vals)
    return [dataclasses.replace(r, **v) for r, v in zip(rows, vals)]


def _replace_label_fields(rows, rng):
    """Replace every call-related field by arbitrary consistent values."""
    out = []
    for r in rows:
        c = rng.choice(['positive', 'negative', 'unknown'])
        cat = {'positive': 'calibrated_alarm', 'unknown': 'unknown',
               'negative': rng.choice(['no_alarm_complete_evidence', 'no_alarm_incomplete_evidence'])}[c]
        out.append(dataclasses.replace(r, call=c, category=cat, incomplete=rng.random() < .5,
                                       decision_relevant=rng.random() < .5, designated=rng.random() < .5,
                                       localizations=(Localization('assertions', 'final'),) if c == 'positive' else (),
                                       unknown_reason=rng.choice([None, 'x', 'insufficient_stage1_support']),
                                       flags={'scale_ambiguity': rng.random() < .5, 'score': rng.random()}))
    return out


# ------------------------------------------------------------------------- seed 0 = original rule
def test_seed0_reproduces_original_hash_string_exactly(benign):
    assert template_selection_digest('tid', 'fam|topo|final|a', 2, 0) == \
        hashlib.sha256(b'single-template|tid|fam|topo|final|a|2').hexdigest()
    assert template_selection_digest('tid', None, None) == hashlib.sha256(b'single-template|tid|None|None').hexdigest()
    n_multi = 0
    for tid, rows in benign.items():
        assert single_template_row(rows) is _old_rule(rows)
        assert single_template_row(rows, 0) is _old_rule(rows)
        n_multi += len(rows) > 1
        ev = ()
        # the default label (no seed argument) is the seed-0 label
        if all(r.call != 'positive' for r in rows):
            assert benign_label(rows, ev, 'single_template_hash') == benign_label(rows, ev, 'single_template_hash',
                                                                                 selection_seed=0)
    assert n_multi > 5


def test_seeds_are_alternative_selections_and_roughly_uniform():
    rows = _rows(templates=('T1', 'T2', 'T3', 'T4'))
    picks = collections.Counter(single_template_row(rows, s).template for s in range(400))
    assert set(picks) == {'T1', 'T2', 'T3', 'T4'}
    assert all(60 <= v <= 140 for v in picks.values()), picks        # ~100 each (deterministic hash)
    assert template_selection_digest('b1', 'T1', 1, 1) != template_selection_digest('b1', 'T1', 1, 0)
    for bad in (-1, 1.5, True, '1', None):
        with pytest.raises(ValueError):
            single_template_row(rows, bad)
        with pytest.raises(ValueError):
            benign_label(rows, (), 'single_template_hash', selection_seed=bad)


def test_seeded_selection_differs_between_seeds_on_synthetic_ledgers(benign):
    multi = {t: r for t, r in benign.items() if len({x.template for x in r}) > 1}
    changed = sum(single_template_row(r, 0).template != single_template_row(r, 1).template for r in multi.values())
    assert 0 < changed < len(multi)


# ------------------------------------------------------------------------- label independence
@pytest.mark.parametrize('seed', [0, 1, 7])
def test_permuting_or_replacing_label_fields_never_changes_the_selected_template(benign, seed):
    rng = random.Random(seed)
    w = {r.template: rng.randint(0, 5) for rows in benign.values() for r in rows}
    for tid, rows in benign.items():
        t_hash = single_template_row(rows, seed).template
        t_match = template_matched_row(rows, w, seed).template
        for _ in range(5):
            for alt in (_shuffle_label_fields(rows, rng), _replace_label_fields(rows, rng)):
                order = list(alt)
                rng.shuffle(order)                                  # and any row order
                assert single_template_row(order, seed).template == t_hash
                assert template_matched_row(order, w, seed).template == t_match


def test_selection_never_reads_label_fields(benign):
    w = collections.Counter()
    for rows in benign.values():
        for r in rows:
            w[r.template] += 1
    for tid, rows in benign.items():
        poison = [PoisonRow(r.trace_id, r.template, r.rotation) for r in rows]
        for seed in (0, 3):
            assert single_template_row(poison, seed).template == single_template_row(rows, seed).template
            assert template_matched_row(poison, w, seed).template == template_matched_row(rows, w, seed).template


def test_unknown_rows_are_eligible_and_never_trigger_a_fallback():
    # find a template set whose hash-selected row we can make 'unknown' while all others alarm
    rows = _rows(templates=('A', 'B', 'C'))
    sel = single_template_row(rows).template
    calls = ['unknown' if t == sel else 'positive' for t in ('A', 'B', 'C')]
    rows = _rows(templates=('A', 'B', 'C'), calls=calls)
    rows = [dataclasses.replace(r, localizations=(Localization('assertions', 'final'),)) if r.call == 'positive' else r
            for r in rows]
    assert single_template_row(rows).call == 'unknown'          # unknown rows are among the candidates
    lab = benign_label(rows, (), 'single_template_hash')
    assert lab.status == 'unknown' and not lab.determinate and lab.n_rows == 1 and lab.n_unknown_rows == 1
    assert lab.reason == 'unknown_call:undetermined_statistic_missing_evidence'
    # the same for template_matched (uniform weights here)
    w = {'A': 1, 'B': 1, 'C': 1}
    selm = template_matched_row(rows, w).template
    rows2 = _rows(templates=('A', 'B', 'C'), calls=['unknown' if t == selm else 'negative' for t in ('A', 'B', 'C')])
    lab = benign_label(rows2, (), 'template_matched', template_weights=w)
    assert lab.status == 'unknown' and lab.n_rows == 1


def test_unknown_selection_frequency_equals_uniform_expectation():
    """Over many executions with 1 unknown of 4 templates, ~1/4 become unknown (no fallback)."""
    n_unknown = 0
    n = 2000
    for i in range(n):
        rows = _rows(tid=f'e{i}', calls=['unknown', 'negative', 'negative', 'negative'])
        n_unknown += benign_label(rows, (), 'single_template_hash').status == 'unknown'
    assert abs(n_unknown / n - 0.25) < 0.03


def test_hash_selection_label_on_real_trace_events():
    tr = make_trace('financial_analysis', 'review_loop', 'fin_finqa_001_co0_2005', 0, None, random.Random(3))
    ex = observe_trace(tr, 'u')
    k = [c.key for c in checkpoints(ex.events)][1]
    rows = _rows(templates=('T1', 'T2', 'T3'), calls=['positive', 'positive', 'positive'])
    rows = [dataclasses.replace(r, localizations=(Localization('assertions', k),)) for r in rows]
    for s in range(5):
        lab = benign_label(rows, ex.events, 'single_template_hash', selection_seed=s)
        assert lab.status == 'alarm' and lab.onset.key == k and lab.n_rows == 1


# ------------------------------------------------------------------------- template_matched
def test_template_matched_follows_target_frequencies():
    w = {'A': 3, 'B': 1, 'C': 0}
    picks = collections.Counter(template_matched_row(_rows(tid=f'x{i}', templates=('A', 'B', 'C')), w).template
                                for i in range(4000))
    assert picks['C'] == 0
    assert 0.70 < picks['A'] / 4000 < 0.80
    # renormalized over the execution's ELIGIBLE templates
    picks = collections.Counter(template_matched_row(_rows(tid=f'y{i}', templates=('B', 'C')), w).template
                                for i in range(200))
    assert picks == {'B': 200}
    # no eligible template with positive weight -> uniform (label-independent fallback)
    picks = collections.Counter(template_matched_row(_rows(tid=f'z{i}', templates=('C', 'D')), w).template
                                for i in range(2000))
    assert abs(picks['C'] / 2000 - 0.5) < 0.05
    # u depends on (trace id, seed) only, not on the template set
    assert selection_uniform('x1', 0) == selection_uniform('x1', 0) != selection_uniform('x1', 1)
    with pytest.raises(ValueError):
        benign_label(_rows(), (), 'template_matched')            # weights required


def test_policy_registry():
    assert set(SEEDED_BENIGN_POLICIES) <= set(BENIGN_POLICIES)
    assert 'template_matched' in BENIGN_POLICIES and 'single_template_hash' in SEEDED_BENIGN_POLICIES
