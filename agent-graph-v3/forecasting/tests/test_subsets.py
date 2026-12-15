"""Evaluation-only restrictions (evaluation/subsets.py) and the design-cell oracle diagnostic (author 2026-12-14)."""
import dataclasses

import numpy as np
import pytest

from forecasting.core.schema import ForecastDataset
from forecasting.evaluation import endpoint as EP
from forecasting.evaluation.subsets import restrict, restrict_all
from forecasting.labels.instances import m2_instances
from forecasting.tests.test_endpoint import _dataset


def _with_instances(seed=11):
    ds, labels = _dataset(seed=seed, evidence_after_first_handoff=True)
    insts = []
    for u, ex in ds.by_uid.items():
        insts += m2_instances(ex, labels[u], 'checkpoint_issue', 'final_issue')
    metas = {u: dataclasses.replace(m, company=f'co{i % 5}', repetition_index=i % 6, trace_id=f't{i}')
             for i, (u, m) in enumerate(sorted(ds.meta.items()))}
    return ForecastDataset(list(ds.executions), insts, metas), labels


def test_positive_only_restrictions_keep_negatives_and_subset_positives():
    ds, labels = _with_instances()
    for spec in ('evidence_free', 'stage_start', 'lead_events_ge:4', 'lead_checkpoints_ge:2'):
        out, rec = restrict(ds, labels, spec)
        assert {(i.uid, i.cutoff) for i in out.instances} <= {(i.uid, i.cutoff) for i in ds.instances}
        assert sum(i.y == 0 for i in out.instances) == sum(i.y == 0 for i in ds.instances)
        assert rec['positive_instances_removed'] == sum(i.y for i in ds.instances) - sum(i.y for i in out.instances)
        for u in out.by_uid:                                   # execution-balanced weights recomputed
            assert sum(i.weight for i in out.instances if i.uid == u) == pytest.approx(1.0)
    out, _ = restrict(ds, labels, 'evidence_free')
    for i in out.instances:
        if i.y == 1:
            assert i.cutoff < labels[i.uid].onset.boundary('evidence_free')


def test_metadata_restrictions():
    ds, labels = _with_instances(seed=12)
    out, rec = restrict(ds, labels, 'unseen_company', trval_companies={'co0', 'co1'})
    assert {ds.meta[u].company for u in out.by_uid} <= {'co2', 'co3', 'co4'} and 'note' in rec
    out, _ = restrict(ds, labels, 'exclude_heldout_benign')
    assert not any(m.condition == 'benign' and m.repetition_index >= 3 for m in out.meta.values())
    halves = {m.trace_id: ('E' if k % 2 else 'D') for k, m in enumerate(ds.meta.values())}
    out, _ = restrict(ds, labels, 'e_half', calls_half=halves)
    assert all(halves[m.trace_id] == 'E' and m.condition == 'perturbed' for m in out.meta.values())
    out, recs = restrict_all(ds, labels, ['exclude_heldout_benign', 'lead_events_ge:2'])
    assert len(recs) == 2
    with pytest.raises(ValueError):
        restrict(ds, labels, 'bogus')


def test_design_cell_oracle_is_one_half_on_the_endpoint_and_reports_within_lep():
    ds, labels = _dataset(seed=13)
    train = [(m, labels[u].status == 'alarm') for u, m in ds.meta.items() if m.condition == 'perturbed']
    fields = EP.level_fields('L2')
    o = EP.design_cell_oracle(train, fields, ds, labels)
    assert o['primary_endpoint_value'] == 0.5 and 0.0 <= o['pooled_auroc'] <= 1.0
    # the oracle is constant within a design cell: its endpoint value is exactly 1/2
    rows = EP.endpoint_rows(ds, labels, fields, 'L2')
    rate = {}
    for m, a in train:
        k = '|'.join(EP._cell_value(m, f) for f in fields)
        rate.setdefault(k, []).append(a)
    s = np.asarray([np.mean(rate['|'.join(EP._cell_value(ds.meta[u], f) for f in fields)]) for u in rows.uid])
    assert EP.pair_auroc(s, EP.within_cell_pairs(rows)) == 0.5
