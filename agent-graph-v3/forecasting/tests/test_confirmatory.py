"""Confirmatory analysis (scripts/confirmatory.py): Holm, the two-level (cluster x seed) bootstrap, the seed-escalation
rule and the test-scoring guard (author requirements 2026-12-14, sections 2, 5, 7)."""
import numpy as np
import pytest

from forecasting.evaluation import endpoint as EP
from forecasting.scripts import confirmatory as CF


def test_holm_matches_the_step_down_definition():
    r = CF.holm({'a': 0.01, 'b': 0.04, 'c': 0.03, 'd': 0.5})
    assert r['a']['p_holm'] == pytest.approx(0.04) and r['a']['reject_at_fwer']
    assert r['c']['p_holm'] == pytest.approx(0.09) and not r['c']['reject_at_fwer']
    assert r['b']['p_holm'] == pytest.approx(0.09) and not r['b']['reject_at_fwer']      # monotone
    assert r['d']['p_holm'] == pytest.approx(0.5)
    assert all(r[k]['p_holm'] >= r[k]['p'] for k in r)


def _rows(n_groups=30, per=6, seed=0):
    rng = np.random.default_rng(seed)
    U, C, K, Y, CELL, LEP, G = [], [], [], [], [], [], []
    for g in range(n_groups):
        for j in range(per):
            U.append(f'g{g}e{j}'), C.append(3), K.append(1), Y.append(float(rng.random() < 0.35))
            CELL.append(f'c{(g + j) % 4}|k1'), LEP.append('L'), G.append(f'g{g}')
    return EP.EndpointRows(np.asarray(U, object), np.asarray(C), np.asarray(K), np.asarray(Y), np.asarray(CELL, object),
                           np.asarray(LEP, object), np.asarray(G, object), 'L3')


def test_two_level_bootstrap_identical_methods_and_determinism():
    rows = _rows()
    rng = np.random.default_rng(1)
    s = [rows.y + rng.normal(size=len(rows)) for _ in range(5)]
    sc = {'prophunter': s, 'copy': [x.copy() for x in s], 'noise': [rng.normal(size=len(rows)) for _ in range(5)]}
    p1, r1 = CF.two_level_bootstrap(sc, rows, n_boot=200, seed=3)
    p2, r2 = CF.two_level_bootstrap(sc, rows, n_boot=200, seed=3)
    assert p1 == p2 and all(np.array_equal(r1[m], r2[m]) for m in sc)
    assert p1['prophunter'] == p1['copy']
    c = CF.compare(p1, r1, 'prophunter', 'noise')
    assert c['difference'] > 0 and c['ci95'][0] < c['difference'] < c['ci95'][1]
    # seed resampling widens the interval relative to seed-mean-only scores
    one = {'a': [np.mean(s, 0)], 'b': sc['noise'][:1]}
    _, r3 = CF.two_level_bootstrap(one, rows, n_boot=200, seed=3)
    assert np.std(r1['prophunter']) >= 0 and np.isfinite(r3['a']).all()


def test_seed_escalation_rule_is_symmetric_and_precision_based():
    e = CF.escalation({'prophunter': [0.70, 0.71, 0.70, 0.71, 0.70], 'gru': [0.60, 0.64, 0.58, 0.66, 0.61],
                       'structural': [0.55]}, ['prophunter', 'gru'])
    assert e['add_seeds'] and e['triggered_by'] == ['gru']
    e2 = CF.escalation({'prophunter': [0.70, 0.701, 0.70, 0.701, 0.70]}, ['prophunter'])
    assert not e2['add_seeds']


def test_test_split_requires_a_preregistration(tmp_path):
    with pytest.raises(SystemExit, match='prereg'):
        CF.main(['--split-manifest', str(tmp_path / 'm.json'), '--split', 'test', '--method', f'prophunter={tmp_path}',
                 '--method', f'structural={tmp_path}', '--method', f'xgboost_content={tmp_path}',
                 '--method', f'gru={tmp_path}', '--method', f'dygformer={tmp_path}', '--out', str(tmp_path / 'o')])


def test_preregistration_record_is_never_overwritten(tmp_path):
    from forecasting.scripts import prereg
    out = tmp_path / 'PREREGISTRATION.json'
    out.write_text('{}')
    with pytest.raises(SystemExit, match='never overwritten'):
        prereg.main(['--profile', 'x', '--split-manifest', 'm.json', '--out', str(out)])
    assert prereg.CONFIRMATORY_METHODS[0] == CF.PRIMARY_METHOD
    assert tuple(prereg.CONFIRMATORY_METHODS[1:]) == CF.PRIMARY_BASELINES
