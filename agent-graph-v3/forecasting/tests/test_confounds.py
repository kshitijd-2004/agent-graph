"""Campaign / wiring strata (splits/strata.py), eval_meta strata, campaign split generation with
feasibility (scripts/make_splits.py) and the confound audit (scripts/confound_audit.py).
Synthetic traces in the real schema, plus a small read-only real-trace check (<= 12 traces)."""
import ast
import copy
import dataclasses
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from forecasting.core.observe import eval_meta, observe_events, observe_trace
from forecasting.labels.synthetic_ledgers import synthetic_ledgers, write_index, write_ledgers
from forecasting.scripts import confound_audit as CA
from forecasting.scripts import make_splits as MS
from forecasting.splits import strata as S
from forecasting.synthetic import make_trace, privileged_variant, synthetic_corpus

REPO = Path(__file__).resolve().parents[2]
M2D = REPO / 'analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201'


# ------------------------------------------------------------------------- hand-built stage lists
def raw_stages(spec, topology_roles=None):
    """Minimal raw events: per stage a topology_transition (depends_on = the handoff events of the
    named source roles' latest stages) and the stage's agent_handoff."""
    ev, last_handoff = [], {}
    for role, sources in spec:
        deps = [last_handoff[r] for r in sources]
        ev.append({'event_id': str(len(ev)), 'event_type': 'topology_transition', 'agent_role': role,
                   'agent_id': 'a_' + role, 'depends_on': deps, 'timestamp': f'2026-11-18T00:00:{len(ev):02d}+00:00',
                   'observable': {'transition_mode': 'orchestrator_controlled', 'prior_stage': ''}})
        ev.append({'event_id': str(len(ev)), 'event_type': 'agent_handoff', 'agent_role': role, 'agent_id': 'a_' + role,
                   'depends_on': [str(len(ev) - 1)], 'timestamp': f'2026-11-18T00:00:{len(ev):02d}+00:00',
                   'output_text': 'h', 'observable': {}})
        last_handoff[role] = str(len(ev) - 1)
    return ev


CW = ['coordinator', 'specialist_a', 'specialist_b', 'synthesizer']
FAN = [('coordinator', []), ('specialist_a', ['coordinator']), ('specialist_b', ['coordinator']),
       ('synthesizer', ['coordinator']), ('coordinator', ['specialist_a', 'specialist_b', 'synthesizer'])]
CHAIN = [('coordinator', []), ('specialist_a', ['coordinator']), ('specialist_b', ['specialist_a']),
         ('synthesizer', ['specialist_b']), ('coordinator', ['specialist_a', 'specialist_b', 'synthesizer'])]
WORKERS_FIRST = [('specialist_a', []), ('specialist_b', []), ('synthesizer', []),
                 ('coordinator', ['specialist_a', 'specialist_b', 'synthesizer'])]
MIXED = [('coordinator', []), ('specialist_a', ['coordinator']), ('specialist_b', ['coordinator']),
         ('synthesizer', ['specialist_b'])]
BV = [('researcher', []), ('analyst', []), ('verifier', ['analyst', 'researcher'])]
BV_BAD = [('researcher', []), ('analyst', ['researcher']), ('verifier', ['analyst'])]
RL = [('extractor', []), ('analyst', ['extractor']), ('extractor', ['analyst']), ('analyst', ['extractor'])]
RL_BAD = [('extractor', []), ('analyst', ['extractor']), ('extractor', ['extractor'])]


@pytest.mark.parametrize('spec,topology,label', [
    (FAN, 'coordinator_workers', 'cw_fanout'), (CHAIN, 'coordinator_workers', 'cw_chain'),
    (WORKERS_FIRST, 'coordinator_workers', 'cw_workers_first'), (MIXED, 'coordinator_workers', 'cw_other'),
    ([], 'coordinator_workers', 'cw_other'),
    (BV, 'branch_and_verify', 'bv_standard'), (BV_BAD, 'branch_and_verify', 'bv_other'),
    (BV[:2], 'branch_and_verify', 'bv_undetermined'),
    (RL, 'review_loop', 'rl_standard'), (RL_BAD, 'review_loop', 'rl_other'), (RL[:1], 'review_loop', 'rl_undetermined'),
    (RL, 'some_new_topology', 'other')])
def test_wiring_labels(spec, topology, label):
    raw = raw_stages(spec)
    assert S.wiring_signature(raw, topology) == label
    obs = observe_events(raw)                                        # the observed view gives the same label
    assert S.stages_from_observed(obs) == S.stages_from_raw(raw)
    assert S.wiring_signature(obs, topology) == label
    assert S.m2d_class_of(label) == (label[3:] if label.startswith('cw_') else 'fixed')


def test_synthetic_corpus_wiring_and_eval_meta():
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=4, n_benign=1)
    want = {'coordinator_workers': 'cw_fanout', 'branch_and_verify': 'bv_standard', 'review_loop': 'rl_standard'}
    for tr in corpus:
        m = eval_meta(tr, 'u')
        assert m.wiring == want[m.topology]
        assert S.wiring_signature(observe_trace(tr, 'u').events, m.topology) == m.wiring
        # synthetic traces carry no admission contract and start on 2026-11-19
        assert m.campaign == 'nov_preadmission' and m.campaign_month == '2026-11'


def test_strata_ignore_timestamps_and_privileged_fields_but_follow_dependencies():
    import random
    tr = make_trace('code_review', 'coordinator_workers', 'code_review_swe_000_org_repo0_10', 0, None, random.Random(1))
    base = eval_meta(tr, 'u')
    pv = eval_meta(privileged_variant(tr), 'u')
    assert (pv.wiring, pv.campaign) == (base.wiring, base.campaign)
    shifted = copy.deepcopy(tr)
    for e in shifted['events']:                                      # timestamps move -> campaign may change, wiring not
        e['timestamp'] = e['timestamp'].replace('2026-11-19', '2026-10-12')
    sm = eval_meta(shifted, 'u')
    assert sm.wiring == base.wiring and sm.campaign == 'oct_preadmission' and sm.campaign_month == '2026-10'
    chain = copy.deepcopy(tr)                                         # rewire specialist_b <- specialist_a, synthesizer <- specialist_b
    ev = chain['events']
    hand = {e['agent_role']: e['event_id'] for e in ev if e['event_type'] == 'agent_handoff'}
    for e in ev:
        if e['event_type'] == 'topology_transition' and e['agent_role'] == 'specialist_b':
            e['depends_on'] = [hand['specialist_a']]
        if e['event_type'] == 'topology_transition' and e['agent_role'] == 'synthesizer':
            e['depends_on'] = [hand['specialist_b']]
            break
    assert eval_meta(chain, 'u').wiring == 'cw_chain'


def test_campaign_info_windows_harness_month():
    def tr(ts, admitted=True):
        md = {'admission_contract': {'version': 'agentprop-admission-v1'}} if admitted else {}
        return {'metadata': md, 'events': [{'timestamp': None}, {'timestamp': ts}]}
    assert S.campaign_info(tr('2026-10-11T13:00:00+00:00'))['campaign'] == 'oct'
    assert S.campaign_info(tr('2026-10-05T13:00:00+00:00', False))['campaign'] == 'oct_preadmission'
    ci = S.campaign_info(tr('2026-11-30T10:00:00+00:00'))
    assert (ci['campaign'], ci['campaign_window'], ci['campaign_month']) == ('rerun', 'rerun', '2026-11')
    assert S.campaign_info(tr('2026-12-02T07:00:00+00:00'))['campaign'] == 'rerun'      # month would split the rerun
    assert S.campaign_info(tr('2026-11-20T23:59:59+00:00'))['campaign'] == 'nov'
    assert S.campaign_info(tr('2026-09-30T00:00:00+00:00'))['campaign'] is None
    none = S.campaign_info({'metadata': {}, 'events': []})
    assert none['campaign'] is None and none['campaign_month'] is None and none['harness'] == 'pre_admission'


def test_gap_segmentation_and_window_check():
    dates = ['2026-10-03', '2026-10-07', '2026-10-11', '2026-10-15', '2026-10-20', '2026-10-26', '2026-11-11',
             '2026-11-15', '2026-11-20', '2026-11-30', '2026-12-02']
    assert S.segment_dates(dates, 7) == [('2026-10-03', '2026-10-26'), ('2026-11-11', '2026-11-20'),
                                         ('2026-11-30', '2026-12-02')]
    ok = S.check_windows(dates)
    assert ok['agree'] and ok['segment_labels'] == ['oct', 'nov', 'rerun']
    bad = S.check_windows(dates + ['2026-10-30', '2026-11-03'])     # collection across the Oct/Nov boundary
    assert not bad['agree'] and any('spans windows' in p for p in bad['problems'])
    split = S.check_windows(['2026-10-03', '2026-10-25'])            # one window, two segments
    assert not split['agree'] and 'separate collection segments' in split['problems'][0]


# ------------------------------------------------------------------------- real traces (read-only)
def _m2d_wiring_functions():
    p = M2D / 'm2d' / 'wiring.py'
    if not p.exists():
        pytest.skip('m2d wiring module not available')
    tree = ast.parse(p.read_text())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('stages', 'cw_class')]
    ns = {'json': json, 're': re, '_HAND': re.compile(r'\[Handoff received from ([^\]]+)\]'), 'List': list, 'Dict': dict}
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(p), 'exec'), ns)
    return ns['stages'], ns['cw_class']


def _real_sample(k=12):
    idx = REPO / 'analysis/measurement_validation/.cache/trace_index.jsonl'
    if not idx.exists():
        pytest.skip('real index unavailable')
    rows = {}
    for line in open(idx):
        r = json.loads(line)
        rows[r['trace_id']] = r
    out = []
    for topo, n in (('coordinator_workers', k // 2), ('branch_and_verify', k // 4), ('review_loop', k // 4)):
        cand = sorted((r for r in rows.values() if r['topology'] == topo),
                      key=lambda r: hashlib.sha256(r['trace_id'].encode()).hexdigest())
        got = 0
        for r in cand:                                                # lazy: stat only until n files are found
            if got >= n:
                break
            if Path(r['path']).exists():
                out.append(r)
                got += 1
    if not out:
        pytest.skip('real trace files unavailable')
    return out


def test_real_wiring_matches_frozen_m2d_restatement():
    m2d_stages, m2d_cw = _m2d_wiring_functions()
    for r in _real_sample():
        tr = json.loads(Path(r['path']).read_text())
        ev = tr['events']
        theirs = [(s['role'], tuple(s['dep'])) for s in m2d_stages(ev)]
        assert S.stages_from_raw(ev) == theirs
        assert S.stages_from_observed(observe_trace(tr, 'u').events) == theirs
        m = eval_meta(tr, 'u')
        if m.topology == 'coordinator_workers':
            assert m.wiring == 'cw_' + m2d_cw(m2d_stages(ev))
        else:
            assert m.wiring in ('bv_standard', 'rl_standard')        # m2d: one wiring ('fixed') per schedule
        assert m.campaign in ('oct', 'oct_preadmission', 'nov', 'rerun')


# ------------------------------------------------------------------------- audit + campaign splits (synthetic)
@pytest.fixture(scope='module')
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp('conf')
    corpus = synthetic_corpus(n_fixtures_per_family=6, seed=7, n_benign=1)
    led = synthetic_ledgers(corpus, seed=3)
    idx = write_index(corpus, d / 'traces', d / 'index.jsonl')
    paths = write_ledgers(led, d / 'ledgers')
    cfg = {'corpus': {'name': 'synthetic', 'index': idx, 'duplicate_trace_ids': 'last_wins'},
           'labels': {'m2': {'calls_ledger': paths['calls_ledger'], 'witness_ledger': paths['witness_ledger'],
                             'benign_export': paths['benign_export'], 'freeze_record': None},
                      'm3': {'per_execution': paths['m3_per_execution']}},
           'policy': {'benign_policy': 'union_over_templates', 'onset_missing': 'exclude', 'population': 'primary',
                      'level': 'event'},
           'uid_salt': 'test-salt',
           'splits': {'out_dir': str(d / 'splits'), 'grouping': 'cluster_ticker', 'fractions': [0.5, 0.25, 0.25],
                      'salt': 's', 'seeds': [0]}}
    res = CA.run(cfg, d / 'audit', None, 0, None, None, str(d / 'strata.jsonl'), False, 3, 1.0, log=lambda *a: None)
    return {'dir': d, 'cfg': cfg, 'corpus': corpus, 'res': res}


def test_audit_outputs_and_strata_table(env):
    res, d = env['res'], env['dir']
    assert res['n_executions'] == len(env['corpus']) and res['benign_export_available']
    assert json.loads((d / 'audit' / 'confound_audit.json').read_text())['n_executions'] == len(env['corpus'])
    assert 'position-only reference' in (d / 'audit' / 'summary.txt').read_text()
    rows = [json.loads(x) for x in (d / 'strata.jsonl').read_text().splitlines()]
    assert len(rows) == len(env['corpus'])
    by_tid = {tr['trace_id']: eval_meta(tr, 'u') for tr in env['corpus']}
    for r in rows:
        m = by_tid[r['trace_id']]
        assert (r['campaign'], r['campaign_month'], r['wiring']) == (m.campaign, m.campaign_month, m.wiring)
        assert r['harness'] == 'pre_admission' and r['campaign_window'] == 'nov'
    full = res['a_strata']['full']['cells']
    assert sum(c['executions'] for c in full.values()) == len(env['corpus'])
    for c in full.values():
        assert c['m2_alarm'] <= c['m2_in_population'] <= c['executions']
    cond = res['a_strata']['marginals']['condition']['cells']
    assert cond['benign']['m3_in_population'] == 0                   # M3 has no benign labels
    pr = res['c_position_reference']['m2']
    assert not pr['combined_equals_perturbed_only']                  # synthetic benign export exists
    for pop in ('perturbed_only', 'combined'):
        for s, v in pr[pop].items():
            assert v['auroc_prefix'] is None or 0 <= v['auroc_prefix'] <= 1
        a, b = pr[pop]['-t'], pr[pop]['handoffs_so_far']
        assert a['n_instances'] == b['n_instances'] > 0


def test_benign_rows_excluded_without_export(env, tmp_path):
    cfg = copy.deepcopy(env['cfg'])
    cfg['labels']['m2']['benign_export'] = None
    res = CA.run(cfg, tmp_path / 'a', None, 0, None, None, None, False, 3, 1.0, log=lambda *a: None)
    cells = res['a_strata']['marginals']['condition']['cells']
    assert cells['benign']['m2_in_population'] == 0
    assert cells['benign']['m2_not_in_population'] == {'benign_export_unavailable': cells['benign']['executions']}
    assert res['c_position_reference']['m2']['combined_equals_perturbed_only'] and res['benign_note']


def test_instance_covariates_are_prefix_quantities(env):
    from forecasting.data.builder import make_dataset
    recs, _, _ = CA.records_from_traces(env['cfg'], *_resolved(env), log=lambda *a: None)
    ds, _ = make_dataset(recs, 'm2', benign_policy='union_over_templates')
    T = CA.inst_table(ds, 'final_issue')
    for k in range(0, len(T.y), 7):
        ex = ds.by_uid[T.uid[k]]
        t = int(T.t[k])
        assert T.handoffs[k] == sum(e.event_type == 'agent_handoff' for e in ex.events[:t + 1])
        assert T.trel[k] == ex.events[t].t_rel
        # the three position scores read nothing after t: identical on the truncated execution
        sub = dataclasses.replace(ds, executions=[ex.prefix(t)], instances=[i for i in ds.instances
                                                                           if i.uid == ex.uid and i.cutoff == t])
        sub.by_uid = {ex.uid: ex.prefix(t)}
        T1 = CA.inst_table(sub, 'final_issue')
        assert (T1.t[0], T1.handoffs[0], T1.trel[0]) == (T.t[k], T.handoffs[k], T.trel[k])


def _resolved(env):
    from forecasting.data.index import load_index, resolve
    res, _ = resolve(load_index(env['cfg']['corpus']['index']))
    return res, sorted(res)


def test_stratum_prior_uses_training_labels_only(env):
    T = CA.InstTable(np.array(['a', 'a', 'b', 'c', 'c', 'd'], object), np.array([0, 1, 0, 0, 1, 0]),
                     np.array([1, 1, 0, 1, 1, 0]), np.array([.5, .5, 1, .5, .5, 1]), np.zeros(6, int), np.zeros(6),
                     np.zeros(6), np.ones(6, bool))

    def meta(c):
        return S_meta(c)
    metas = {'a': meta('oct'), 'b': meta('oct'), 'c': meta('nov'), 'd': meta('nov')}
    asg = {'a': 'train', 'b': 'train', 'c': 'test', 'd': 'test'}
    out = CA.stratum_prior(T, metas, asg, smoothing=1.0)
    assert out['n_train_executions'] == 2 and out['train_alarm_rate'] == 0.5
    st = out['campaign']['train_strata']
    assert st == {'oct': {'n': 2, 'alarms': 1, 'rate': 0.5}}         # test executions never enter the prior
    flipped = CA.InstTable(T.uid, T.t, np.array([1, 1, 0, 0, 0, 1]), T.w, T.handoffs, T.trel, T.relpos, T.perturbed)
    assert CA.stratum_prior(flipped, metas, asg)['campaign']['train_strata'] == st
    assert out['campaign']['perturbed_only']['unseen_test_strata'] == ['nov']


def S_meta(campaign):
    from forecasting.core.schema import EvalMeta
    return EvalMeta('u', 't', 'f', 'fam', 'review_loop', 'perturbed', 'LEP_X', 'single_origin', 0, campaign=campaign,
                    campaign_month='2026-10', wiring='rl_standard')


def test_probe_runs_and_reports_by_stratum(env):
    recs, _, _ = CA.records_from_traces(env['cfg'], *_resolved(env), log=lambda *a: None)
    recs = [dataclasses.replace(r, meta=dataclasses.replace(r.meta, campaign=('oct' if i % 2 else 'nov')))
            for i, r in enumerate(recs)]
    asg = {r.ex.uid: ('train' if i % 3 else 'test') for i, r in enumerate(recs)}
    out = CA.probe(recs, asg, 4, 'final_issue', {'context_only': ('context',)}, log=lambda *a: None)
    r = out['context_only']['campaign']['oct']
    assert 0 <= r['overall']['auroc_exec'] <= 1
    assert set(r['by_condition']) <= {'perturbed', 'benign'} and r['by_topology'] and r['by_handoffs_so_far']
    assert r['executions']['test_pos'] + r['executions']['test_neg'] == sum(1 for v in asg.values() if v == 'test')


def test_strata_only_path_matches_full_path(env, tmp_path):
    p = tmp_path / 'light.jsonl'
    CA.run(env['cfg'], tmp_path / 'o', None, 0, None, None, str(p), True, 3, 1.0, log=lambda *a: None)
    light = {json.loads(x)['trace_id']: json.loads(x) for x in p.read_text().splitlines()}
    full = {json.loads(x)['trace_id']: json.loads(x) for x in (env['dir'] / 'strata.jsonl').read_text().splitlines()}
    assert light == full


def test_sample_selection_is_deterministic_and_proportional(env):
    res, _ = _resolved(env)
    a = CA.select_traces(res, 30, seed=1)
    assert a == CA.select_traces(dict(reversed(list(res.items()))), 30, seed=1) and len(a) == 30
    assert a != CA.select_traces(res, 30, seed=2)
    assert CA.select_traces(res, None) == sorted(res)


def _write_strata(env, path, campaigns=('oct', 'nov', 'rerun')):
    rows = [json.loads(x) for x in (env['dir'] / 'strata.jsonl').read_text().splitlines()]
    with open(path, 'w') as fh:
        for r in rows:
            h = int(hashlib.sha256(r['trace_id'].encode()).hexdigest(), 16)
            fh.write(json.dumps(dict(r, campaign=campaigns[h % len(campaigns)])) + '\n')
    return str(path)


def _split_cfg(env, tmp_path, **feas):
    cfg = copy.deepcopy(env['cfg'])
    cfg['splits'].update({'out_dir': str(tmp_path / 'sp'), 'feasibility': feas,
                          'settings': [{'setting': 'in_distribution'}, {'setting': 'within_campaign', 'held_out': '*'},
                                       {'setting': 'heldout_campaign', 'held_out': '*', 'variant': 'strict'}]})
    return cfg


def test_make_splits_campaign_settings_feasible(env, tmp_path):
    st = _write_strata(env, tmp_path / 'st.jsonl')
    cfg = _split_cfg(env, tmp_path, minima={'executions': 1, 'groups': 1, 'alarmed': 0, 'negatives': 0})
    files = MS.generate(cfg, cfg['splits']['out_dir'], strata_table=st, log=lambda *a: None)
    names = {Path(f).name for f in files}
    assert {f'within_campaign__{c}__seed0.json' for c in ('oct', 'nov', 'rerun')} <= names
    assert {f'heldout_campaign__{c}__strict__seed0.json' for c in ('oct', 'nov', 'rerun')} <= names
    man = json.loads(Path(cfg['splits']['out_dir'], 'heldout_campaign__nov__strict__seed0.json').read_text())
    assert man['feasibility']['feasible'] and man['feasibility']['labels_checked'] and man['cluster_disjoint']
    assert man['inputs']['strata_table_sha256'] and man['inputs']['campaign_field'] == 'campaign'
    again = MS.generate(cfg, tmp_path / 'sp2', strata_table=st, log=lambda *a: None)
    for f, g in zip(sorted(files), sorted(again)):
        assert Path(f).read_bytes() == Path(g).read_bytes()
    summ = json.loads(Path(cfg['splits']['out_dir'], '_feasibility_summary.json').read_text())
    assert len(summ) == len(files) and all(s['written'] for s in summ)


def test_make_splits_refuses_or_warns_on_infeasible(env, tmp_path):
    st = _write_strata(env, tmp_path / 'st.jsonl')
    big = {'executions': {'test': 10 ** 6}}
    cfg = _split_cfg(env, tmp_path, minima=big)                       # default on_infeasible: refuse
    out = Path(cfg['splits']['out_dir'])
    out.mkdir(parents=True)
    stale = out / 'within_campaign__oct__seed0.json'
    stale.write_text('{}')                                            # a stale manifest must not survive a refusal
    files = MS.generate(cfg, out, strata_table=st, log=lambda *a: None)
    assert {Path(f).name for f in files} == {'in_distribution__seed0.json'}   # not enforced for in_distribution
    assert not stale.exists() and (out / 'within_campaign__oct__seed0.infeasible.json').exists()
    rep = json.loads((out / 'within_campaign__oct__seed0.infeasible.json').read_text())
    assert not rep['feasibility']['feasible'] and 'assignment' not in rep
    ind = json.loads((out / 'in_distribution__seed0.json').read_text())
    assert not ind['feasibility']['feasible'] and not ind['feasibility']['enforced']
    cfg_w = _split_cfg(env, tmp_path / 'w', minima=big, on_infeasible='warn')
    files_w = MS.generate(cfg_w, cfg_w['splits']['out_dir'], strata_table=st, log=lambda *a: None)
    assert len(files_w) == 7
    assert not json.loads(Path(files_w[-1]).read_text())['feasibility']['feasible']


def test_make_splits_skips_campaign_settings_without_strata(env, tmp_path):
    cfg = _split_cfg(env, tmp_path)
    files = MS.generate(cfg, cfg['splits']['out_dir'], log=lambda *a: None)
    assert {Path(f).name for f in files} == {'in_distribution__seed0.json'}
    summ = json.loads(Path(cfg['splits']['out_dir'], '_feasibility_summary.json').read_text())
    assert sorted(s['setting'] for s in summ if s.get('skipped')) == ['heldout_campaign', 'within_campaign']
    with pytest.raises(ValueError):
        MS.generate(dict(cfg, splits=dict(cfg['splits'], campaign_field='bogus')), tmp_path / 'x',
                    strata_table=_write_strata(env, tmp_path / 's.jsonl'), log=lambda *a: None)


def test_login_guard(env, tmp_path, monkeypatch):
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    monkeypatch.delenv('FORECASTING_ALLOW_LOGIN_NODE', raising=False)
    monkeypatch.setattr(CA, 'LOGIN_MAX_TRACES', 5)
    with pytest.raises(SystemExit):
        CA.run(env['cfg'], tmp_path, None, 0, None, None, None, False, 3, 1.0, log=lambda *a: None)


def test_lep_and_condition_priors_are_privileged_oracle_diagnostics(env):
    """The LEP (and condition) training-alarm-rate scores read perturbation identity: they are reported
    only as PRIVILEGED ORACLE DIAGNOSTIC CONTROLS, never among the confound-reference priors, and the LEP
    oracle has within-LEP AUROC 0.5 by construction."""
    res, d = env['res'], env['dir']
    assert 'lep' not in CA.PRIOR_STRATA and 'condition' not in CA.PRIOR_STRATA
    sp, od = res['d_stratum_prior']['m2'], res['d_oracle_diagnostic']['m2']
    assert 'lep' not in sp and 'condition' not in sp
    assert set(CA.ORACLE_STRATA) <= set(od) and 'PRIVILEGED ORACLE DIAGNOSTIC' in od['role']
    for name in CA.ORACLE_STRATA:
        assert 'PRIVILEGED ORACLE DIAGNOSTIC CONTROL' in od[name]['role'] and od[name]['privileged_input']
    wl = od['lep']['perturbed_only'].get('within_lep_auroc_exec')
    assert wl is not None and abs(wl - 0.5) < 1e-12               # defined on the synthetic corpus
    assert 'PRIVILEGED ORACLE DIAGNOSTIC CONTROLS' in (d / 'audit' / 'summary.txt').read_text()


def test_audit_never_scores_the_test_split(env):
    """The audit's references are scored on validation; test executions are never scored (audit 2026-12-13)."""
    res = env['res']
    assert res['reference_scoring_split'].startswith('validation')
    n = res['split']['n_by_split']
    sp = res['d_stratum_prior']['m2']
    if 'n_test_executions' in sp:                       # the scored ('test'-role) split is the validation split
        assert sp['n_test_executions'] <= n.get('val', 0)
    assert res['c_position_reference']['scope'].startswith('train + validation')
