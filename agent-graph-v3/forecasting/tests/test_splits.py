"""Clusters (restatement == originals), split isolation for every setting, reproducibility."""
import ast
import itertools
import json
from collections import defaultdict
from pathlib import Path

import pytest

from forecasting.core.schema import EvalMeta
from forecasting.splits.assign import (SPLITS, group_u, make_split, manifest_bytes, split_of_fixture, uids_of)
from forecasting.splits.clusters import (company_groups, grouping, m2d_company_cluster, related_document_clusters)
from forecasting.synthetic import FAMILIES, LEPS, TOPOLOGIES

REPO = Path(__file__).resolve().parents[2]
FINAL = REPO / 'analysis' / 'behavioral_divergence_final'
ORIGINALS = {
    'clusters': FINAL / 'm2_evidence_repair_20261201' / 'experiments' / 'frames.py',
    'related_document_clusters': FINAL / 'manuscript_m2_integration_20261202' / 'scripts' / 'common.py',
    'company_cluster': FINAL / 'm2_deterministic_instrument_rc1_20261201' / 'experiments' / 's20_frame.py',
}


def _extract(name):
    """The original function compiled from its source file WITHOUT importing the module (the
    modules import measurement packages with side effects)."""
    p = ORIGINALS[name]
    if not p.exists():
        pytest.skip(f'{p} not available')
    tree = ast.parse(p.read_text())
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    assert fn is not None, f'{name} not found in {p}'
    mod = ast.Module(body=[fn], type_ignores=[])
    import typing
    ns = {'Dict': typing.Dict, 'Iterable': typing.Iterable, 'List': typing.List}
    exec(compile(mod, str(p), 'exec'), ns)
    return ns[name]


def synthetic_fixtures(n=12):
    out = []
    for fam, (pat, _) in FAMILIES.items():
        out += [pat.format(i=i, c=i // 2) for i in range(n)]
    return out + ['code_review_conflicting', 'financial_clean', 'research_conflicting']


def real_fixtures():
    idx = REPO / 'analysis/measurement_validation/.cache/trace_index.jsonl'
    if not idx.exists():
        return []
    fx = set()
    with open(idx) as fh:
        for line in fh:
            fx.add(json.loads(line)['fixture_id'])
    return sorted(fx)


def metas(n=12, n_benign=3):
    out = []
    k = 0
    for fx in synthetic_fixtures(n):
        fam = ('financial_analysis' if fx.startswith('fin') else 'research_synthesis' if fx.startswith('res')
               else 'code_review')
        for topo in TOPOLOGIES:
            for r in range(n_benign):
                out.append(EvalMeta(f'u{k}', f'{fx}.{topo}.{r}.benign', fx, fam, topo, 'benign', None, 'single_origin', r))
                k += 1
            for lep in LEPS:
                out.append(EvalMeta(f'u{k}', f'{fx}.{topo}.{lep}', fx, fam, topo, 'perturbed', lep, 'single_origin', 0))
                k += 1
    return out


# ------------------------------------------------------------------------- clusters
@pytest.mark.parametrize('source', ['synthetic', 'real'])
def test_cluster_restatement_matches_originals(source):
    fx = synthetic_fixtures() if source == 'synthetic' else real_fixtures()
    if not fx:
        pytest.skip('real index unavailable')
    ours = related_document_clusters(fx)
    assert ours == _extract('clusters')(fx)
    assert ours == _extract('related_document_clusters')(fx)
    cc = _extract('company_cluster')
    assert all(m2d_company_cluster(f) == cc(f) for f in fx)


def test_synthetic_clusters_merge_shared_documents():
    cl = related_document_clusters(synthetic_fixtures())
    assert cl['fin_finqa_000_co0_2005'] == cl['fin_finqa_001_co0_2005'] != cl['fin_finqa_002_co1_2005']
    assert cl['res_scifact_000_0_90'] == cl['res_scifact_001_0_91']
    assert cl['code_review_swe_000_org_repo0_10'] != cl['code_review_swe_001_org_repo0_11']
    assert cl['code_review_conflicting'] == 'code_review_conflicting'


@pytest.mark.parametrize('source', ['synthetic', 'real'])
def test_company_groups_coarsen_clusters(source):
    fx = synthetic_fixtures() if source == 'synthetic' else real_fixtures()
    if not fx:
        pytest.skip('real index unavailable')
    cl, co = related_document_clusters(fx), company_groups(fx)
    by_cl = defaultdict(set)
    for f in fx:
        by_cl[cl[f]].add(co[f])
    assert all(len(v) == 1 for v in by_cl.values())          # every cluster inside one group
    if source == 'synthetic':
        assert co['code_review_swe_000_org_repo0_10'] == co['code_review_swe_001_org_repo0_11']


# ------------------------------------------------------------------------- isolation
CASES = ([('in_distribution', None, 'strict')] +
         [('heldout_family', f, 'strict') for f in ('financial_analysis', 'research_synthesis', 'code_review')] +
         [('heldout_topology', t, v) for t in TOPOLOGIES for v in ('strict', 'coverage')] +
         [('heldout_lep', l, v) for l in LEPS for v in ('strict', 'coverage')])
ATTR = {'heldout_family': 'task_family', 'heldout_topology': 'topology', 'heldout_lep': 'lep'}


@pytest.mark.parametrize('setting,held,variant', CASES)
@pytest.mark.parametrize('grouping_kind', ['cluster', 'company'])
def test_split_isolation(setting, held, variant, grouping_kind):
    ms = metas()
    by = {m.uid: m for m in ms}
    man = make_split(ms, setting, seed=3, held_out=held, variant=variant, grouping=grouping_kind)
    gmap = grouping(sorted({m.fixture_id for m in ms}), grouping_kind)
    asg = man['assignment']
    assert set(asg) | set(man['dropped']) == set(by) and not set(asg) & set(man['dropped'])
    split_groups = {s: {gmap[by[u].fixture_id] for u in uids_of(man, s)} for s in SPLITS}
    split_fix = {s: {by[u].fixture_id for u in uids_of(man, s)} for s in SPLITS}
    assert not split_groups['train'] & split_groups['val'] and not split_fix['train'] & split_fix['val']
    assert all(uids_of(man, s) for s in SPLITS)
    attr = ATTR.get(setting)
    if attr:
        for s in ('train', 'val'):                   # held-out value never reaches training or selection
            assert all(getattr(by[u], attr) != held for u in uids_of(man, s))
    coverage = setting in ('heldout_topology', 'heldout_lep') and variant == 'coverage'
    if not coverage:
        assert man['cluster_disjoint'] and not man['shared_groups']
        for a, b in itertools.combinations(SPLITS, 2):
            assert not split_groups[a] & split_groups[b]
            assert not split_fix[a] & split_fix[b]
        sof = split_of_fixture(man, by)                  # raises if a fixture is in two splits
        for u, s in asg.items():                         # benign executions follow their fixture
            assert sof[by[u].fixture_id] == s
            assert man['fixture_split'][by[u].fixture_id] == s
        if attr:
            for u in uids_of(man, 'test'):
                m = by[u]
                assert getattr(m, attr) == held or (attr == 'lep' and m.condition == 'benign')
            if setting == 'heldout_family':
                assert {u for u in by if by[u].task_family == held} == set(uids_of(man, 'test'))
    else:
        assert not man['cluster_disjoint'] and man['shared_groups']
        assert set(uids_of(man, 'test')) == {u for u, m in by.items() if getattr(m, attr) == held}
        assert all(by[u].condition == 'perturbed' or attr == 'topology' for u in uids_of(man, 'test'))
        assert not man['dropped']
    if setting == 'in_distribution':
        assert not man['dropped']


def test_strict_drops_are_explained():
    ms = metas()
    man = make_split(ms, 'heldout_lep', seed=0, held_out=LEPS[0])
    by = {m.uid: m for m in ms}
    for u, why in man['dropped'].items():
        s = man['group_split'][related_document_clusters(sorted({m.fixture_id for m in ms}))[by[u].fixture_id]]
        if why == 'heldout_value_in_train_or_val_group':
            assert by[u].lep == LEPS[0] and s in ('train', 'val')
        else:
            assert why == 'other_value_in_test_group' and by[u].lep not in (None, LEPS[0]) and s == 'test'


# ------------------------------------------------------------------------- reproducibility
@pytest.mark.parametrize('setting,held,variant', CASES[:1] + CASES[4:6] + CASES[10:12])
def test_same_seed_identical_manifest(setting, held, variant):
    ms = metas()
    a = manifest_bytes(make_split(ms, setting, seed=7, held_out=held, variant=variant))
    b = manifest_bytes(make_split(list(reversed(ms)), setting, seed=7, held_out=held, variant=variant))
    assert a == b
    c = manifest_bytes(make_split(ms, setting, seed=8, held_out=held, variant=variant))
    assert c != a


def test_group_draws_are_shared_across_settings_and_independent_of_corpus():
    ms = metas()
    a = make_split(ms, 'in_distribution', seed=1)
    b = make_split(ms, 'heldout_topology', seed=1, held_out='review_loop')
    assert a['group_split'] == b['group_split']              # same group -> same split region
    sub = [m for m in ms if m.fixture_id.startswith('fin')]
    c = make_split(sub, 'in_distribution', seed=1, fixture_universe=[m.fixture_id for m in ms])
    for g, s in c['group_split'].items():
        assert a['group_split'][g] == s
    assert group_u('g', 1) == group_u('g', 1) != group_u('g', 2)


def test_bad_arguments():
    ms = metas(2)
    with pytest.raises(ValueError):
        make_split(ms, 'heldout_lep', seed=0)
    with pytest.raises(ValueError):
        make_split(ms, 'in_distribution', seed=0, fractions=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        make_split(ms, 'random_split', seed=0)
    with pytest.raises(ValueError):
        make_split(ms, 'in_distribution', seed=0, fixture_universe=['other'])


# ------------------------------------------------------------------------- campaign settings
CAMPAIGNS = ('oct', 'nov', 'rerun')


def campaign_metas(n=12, n_benign=3):
    """Synthetic metas with campaigns that cut across fixtures (as on the corpus: a fixture's perturbed
    runs in one campaign, its benign runs regenerated in another) and a few unknown campaigns."""
    import dataclasses
    import hashlib
    out = []
    for m in metas(n, n_benign):
        h = int(hashlib.sha256(f'{m.fixture_id}|{m.topology}|{m.condition}|{m.lep}'.encode()).hexdigest(), 16)
        c = None if h % 37 == 0 else CAMPAIGNS[h % 3]
        out.append(dataclasses.replace(m, campaign=c, campaign_month={'oct': '2026-10', 'nov': '2026-11',
                                                                      'rerun': '2026-12'}.get(c)))
    return out


CAMPAIGN_CASES = ([('within_campaign', c, 'strict') for c in CAMPAIGNS] +
                  [('heldout_campaign', c, v) for c in CAMPAIGNS for v in ('strict', 'coverage')])


@pytest.mark.parametrize('setting,held,variant', CAMPAIGN_CASES)
@pytest.mark.parametrize('grouping_kind', ['cluster', 'company'])
def test_campaign_split_isolation(setting, held, variant, grouping_kind):
    ms = campaign_metas()
    by = {m.uid: m for m in ms}
    man = make_split(ms, setting, seed=5, held_out=held, variant=variant, grouping=grouping_kind)
    gmap = grouping(sorted({m.fixture_id for m in ms}), grouping_kind)
    asg = man['assignment']
    assert not set(asg) & set(man['dropped'])
    assert all(uids_of(man, s) for s in SPLITS)
    split_groups = {s: {gmap[by[u].fixture_id] for u in uids_of(man, s)} for s in SPLITS}
    split_fix = {s: {by[u].fixture_id for u in uids_of(man, s)} for s in SPLITS}
    assert not split_groups['train'] & split_groups['val'] and not split_fix['train'] & split_fix['val']
    assert all(by[u].campaign is not None for u in asg)              # unknown campaigns never assigned
    if setting == 'within_campaign':
        inside = {u for u, m in by.items() if m.campaign == held}
        assert set(asg) == inside and not man['dropped']              # every in-scope execution, nothing else
        sc = man['scope']
        assert sc['campaign'] == held and sc['n_in_scope'] == len(inside)
        assert sc['n_in_scope'] + sum(sc['n_out_of_scope'].values()) == len(ms)
        assert sc['n_out_of_scope'].get('campaign_unknown', 0) == sum(m.campaign is None for m in ms)
    else:
        assert set(asg) | set(man['dropped']) == set(by)
        assert {u for u, m in by.items() if m.campaign is None} <= {u for u, w in man['dropped'].items()
                                                                     if w == 'campaign_unknown'}
        for s in ('train', 'val'):                                    # held-out campaign never in training / selection
            assert all(by[u].campaign != held for u in uids_of(man, s))
        assert all(by[u].campaign == held for u in uids_of(man, 'test'))
    if setting == 'heldout_campaign' and variant == 'coverage':
        assert set(uids_of(man, 'test')) == {u for u, m in by.items() if m.campaign == held}
        assert not man['cluster_disjoint'] and man['shared_groups']   # fixtures run in several campaigns
    else:
        assert man['cluster_disjoint'] and not man['shared_groups']
        for a, b in itertools.combinations(SPLITS, 2):
            assert not split_groups[a] & split_groups[b] and not split_fix[a] & split_fix[b]
        sof = split_of_fixture(man, by)
        for u, s in asg.items():
            assert sof[by[u].fixture_id] == s == man['fixture_split'][by[u].fixture_id]


def test_campaign_strict_drops_are_explained():
    ms = campaign_metas()
    by = {m.uid: m for m in ms}
    man = make_split(ms, 'heldout_campaign', seed=0, held_out='nov')
    cl = related_document_clusters(sorted({m.fixture_id for m in ms}))
    for u, why in man['dropped'].items():
        s = man['group_split'][cl[by[u].fixture_id]]
        if why == 'campaign_unknown':
            assert by[u].campaign is None
        elif why == 'heldout_value_in_train_or_val_group':
            assert by[u].campaign == 'nov' and s in ('train', 'val')
        else:
            assert why == 'other_value_in_test_group' and by[u].campaign not in (None, 'nov') and s == 'test'


@pytest.mark.parametrize('setting,held,variant', CAMPAIGN_CASES[:1] + CAMPAIGN_CASES[3:5])
def test_campaign_manifest_reproducible(setting, held, variant):
    ms = campaign_metas()
    a = manifest_bytes(make_split(ms, setting, seed=7, held_out=held, variant=variant))
    assert a == manifest_bytes(make_split(list(reversed(ms)), setting, seed=7, held_out=held, variant=variant))
    assert a != manifest_bytes(make_split(ms, setting, seed=8, held_out=held, variant=variant))


def test_within_campaign_nested_in_in_distribution():
    ms = campaign_metas()
    ind = make_split(ms, 'in_distribution', seed=2)
    for c in CAMPAIGNS:
        w = make_split(ms, 'within_campaign', seed=2, held_out=c)
        for g, s in w['group_split'].items():                         # same group -> same split region
            assert ind['group_split'][g] == s
        for u, s in w['assignment'].items():
            assert ind['assignment'][u] == s


def test_campaign_settings_need_a_value():
    with pytest.raises(ValueError):
        make_split(campaign_metas(2), 'within_campaign', seed=0)
    with pytest.raises(ValueError):
        make_split(campaign_metas(2), 'heldout_campaign', seed=0)


def test_feasibility_counts_and_minima():
    from forecasting.splits.assign import feasibility, merge_minima
    ms = campaign_metas()
    man = make_split(ms, 'within_campaign', seed=1, held_out='oct')
    status = {m.uid: ('alarm' if i % 4 == 0 else 'negative') for i, m in enumerate(ms) if m.condition == 'perturbed'}
    f = feasibility(man, status, {'executions': 1, 'groups': 1, 'alarmed': 1, 'negatives': 1})
    assert f['feasible'] and f['labels_checked'] and not f['problems']
    for s in SPLITS:
        ps = f['per_split'][s]
        uids = uids_of(man, s)
        assert ps['executions'] == len(uids) == man['counts'][s]['executions']
        if s == 'test':                       # D-i (2026-12-14): test-split labels are never read
            assert 'alarmed' not in ps and 'negatives' not in ps
            continue
        assert ps['alarmed'] == sum(status.get(u) == 'alarm' for u in uids)
        assert ps['alarmed'] + ps['negatives'] + ps['unlabelled'] == ps['executions']
    assert f['test_labels_read'] is False
    g = feasibility(man, status, {'executions': 1, 'groups': 1, 'negatives': 1, 'alarmed': {'train': 1, 'val': 10 ** 6, 'test': 10 ** 6}})
    assert not g['feasible'] and len(g['problems']) == 1 and g['problems'][0].startswith('val: alarmed')
    # a test-split minimum on labels can never refuse a manifest (no test label is counted)
    t = feasibility(man, status, {'executions': 1, 'groups': 1, 'negatives': 1, 'alarmed': {'train': 1, 'val': 1, 'test': 10 ** 6}})
    assert t['feasible']
    h = feasibility(man, None)                                        # no labels: executions / groups only
    assert not h['labels_checked'] and 'alarmed' not in h['per_split']['train']
    assert merge_minima({'groups': 3})['groups'] == {s: 3 for s in SPLITS}
    with pytest.raises(ValueError):
        merge_minima({'bogus': 1})


def test_cluster_ticker_grouping_links_finqa_years_and_handwritten_pairs():
    from forecasting.splits.clusters import GROUPINGS, PRIMARY_GROUPING, grouping, related_document_clusters
    fx = ['fin_finqa_026_jkhy_2016', 'fin_finqa_144_jkhy_2017', 'fin_finqa_037_vlo_2011', 'code_review_easy',
          'code_review_conflicting', 'financial_clean', 'financial_version_conflict', 'research_conflicting',
          'code_review_swe_001_django_django_123', 'code_review_swe_002_django_django_456']
    g = grouping(fx, 'cluster_ticker')
    assert PRIMARY_GROUPING == 'cluster_ticker' and 'cluster_ticker' in GROUPINGS
    assert g['fin_finqa_026_jkhy_2016'] == g['fin_finqa_144_jkhy_2017'] != g['fin_finqa_037_vlo_2011']
    assert g['code_review_easy'] == g['code_review_conflicting']
    assert g['financial_clean'] == g['financial_version_conflict']
    assert len({g['research_conflicting'], g['code_review_easy'], g['financial_clean']}) == 3
    # SWE issues stay per issue (repository sharing is the company-grouping sensitivity)
    assert g['code_review_swe_001_django_django_123'] != g['code_review_swe_002_django_django_456']
    # every related-document cluster lies inside one group; company is coarser still
    cl = related_document_clusters(fx)
    co = grouping(fx, 'company')
    for a in fx:
        for b in fx:
            if cl[a] == cl[b]:
                assert g[a] == g[b]
            if g[a] == g[b]:
                assert co[a] == co[b]


def test_integrity_checks_groups_clusters_fixtures_and_benign():
    import dataclasses
    from forecasting.splits.assign import integrity
    ms = campaign_metas()
    ms = [dataclasses.replace(m, cluster=m.fixture_id) for m in ms]
    by = {m.uid: m for m in ms}
    man = make_split(ms, 'in_distribution', seed=0)
    rep = integrity(man, by)
    assert rep['ok'] and not rep['violations'] and rep['checked']['fixtures'] > 0
    assert set(man['fixture_group']) == {m.fixture_id for m in ms}
    # move one benign execution of a non-train fixture into train: a violation (cluster straddles, benign leak)
    u = next(m.uid for m in ms if m.condition == 'benign' and man['assignment'][m.uid] != 'train')
    bad = dict(man, assignment=dict(man['assignment'], **{u: 'train'}))
    rep2 = integrity(bad, by)
    assert not rep2['ok'] and any('benign training' in v for v in rep2['violations'])


# ------------------------------------------------------------------------- inspected-case exclusion (IC-1 / IC-2)
@pytest.mark.parametrize('setting,held,variant', CASES)
def test_exclude_from_test_removes_only_test_executions_of_listed_groups(setting, held, variant):
    ms = metas()
    by = {m.uid: m for m in ms}
    gmap = grouping(sorted({m.fixture_id for m in ms}), 'cluster')
    base = make_split(ms, setting, seed=3, held_out=held, variant=variant)
    test_groups = sorted({gmap[by[u].fixture_id] for u in uids_of(base, 'test')})
    tv_groups = sorted({gmap[by[u].fixture_id] for s in ('train', 'val') for u in uids_of(base, s)})
    pick = [next(f for f in sorted(gmap) if gmap[f] == g) for g in (test_groups[:2] + tv_groups[:1])]
    lst = [{'fixture': f, 'reason': 'inspected_case_study', 'date': '2026-12-14'} for f in pick]
    man = make_split(ms, setting, seed=3, held_out=held, variant=variant, exclude_from_test=lst)
    excluded = {gmap[f] for f in pick}
    assert not any(gmap[by[u].fixture_id] in excluded for u in uids_of(man, 'test'))
    for s in ('train', 'val'):                       # train / val untouched: nothing reassigned, nothing removed
        assert uids_of(man, s) == uids_of(base, s)
    moved = set(uids_of(base, 'test')) - set(uids_of(man, 'test'))
    assert moved and all(man['dropped'][u] == 'inspected_case_study' for u in moved)
    assert all(gmap[by[u].fixture_id] in excluded for u in moved)
    assert set(man['dropped']) == set(base['dropped']) | moved
    rec = man['excluded_from_test']
    assert rec['groups'] == sorted(excluded) and len(rec['list_sha256']) == 64
    assert man['group_split'] == base['group_split']          # group draws and salt unchanged
    assert man['counts']['test']['executions'] == base['counts']['test']['executions'] - len(moved)


def test_exclude_from_test_unknown_fixture_raises_and_empty_list_is_identity():
    ms = metas()
    with pytest.raises(ValueError):
        make_split(ms, 'in_distribution', seed=0, exclude_from_test=[{'fixture': 'no_such_fixture'}])
    assert manifest_bytes(make_split(ms, 'in_distribution', seed=0, exclude_from_test=[])) == \
        manifest_bytes(make_split(ms, 'in_distribution', seed=0))
