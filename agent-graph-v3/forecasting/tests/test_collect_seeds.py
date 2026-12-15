"""Seed aggregation of headline metrics (scripts/collect_seeds.py; audit 2026-12-13, fairness F1)."""
import json

import pytest

from forecasting.scripts import collect_seeds as CS


def _report(p, name, auroc):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'headline_summary': {
        'columns': ['pooled_auroc'], 'row_roles': {name: 'evaluated forecasting method', 'position_control':
                                                   'position-only control (reference, not a competing method)'},
        'rows': {'position_control': {'pooled_auroc': {'estimate': 0.6}}, name: {'pooled_auroc': {'estimate': auroc}}}}}))


def test_seed_summary_and_seed_matched_differences(tmp_path):
    for m, vals in {'prophunter': [0.80, 0.70, 0.75], 'rgcn': [0.72, 0.74, 0.70]}.items():
        _report(tmp_path / m / 'report.json', m, vals[0])
        for k, v in enumerate(vals[1:], 1):
            _report(tmp_path / m / 'seeds' / f'seed{k}' / 'report.json', f'{m}/seed{k}', v)
    _report(tmp_path / 'xgboost' / 'report.json', 'xgboost', 0.65)          # no seeds: n = 1
    s = CS.collect(tmp_path)
    ph = s['methods']['prophunter']['columns']['pooled_auroc']
    assert ph['n'] == 3 and ph['mean'] == pytest.approx(0.75) and ph['min'] == 0.70 and ph['max'] == 0.80
    d = s['paired_vs_reference']['rgcn']['columns']['pooled_auroc']
    assert d['values'] == pytest.approx({'selected': -0.08, 'seed1': 0.04, 'seed2': -0.05})
    assert d['n_reference_ahead'] == 2 and d['mean'] == pytest.approx(-0.03)
    assert s['methods']['xgboost']['columns']['pooled_auroc']['n'] == 1
    assert s['paired_vs_reference']['xgboost']['seeds_matched'] == ['selected']
    assert '| rgcn | 3 |' in CS.render_markdown(s)
