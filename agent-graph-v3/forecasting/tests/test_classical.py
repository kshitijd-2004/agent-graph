"""Classical baselines: structural heuristic, Independent Cascade-based forecaster, telemetry XGBoost,
XGBoost, and the incremental prefix feature extractor.

Synthetic data only (synthetic.synthetic_corpus + observe_trace); labels are simple synthetic
labels (perturbed AND random), built here because the label module is developed concurrently.
"""
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from forecasting.core.checkpoints import first_final_pos, handoff_cutoffs
from forecasting.core.content import HashingContentEncoder
from forecasting.core.graph import NODE_TYPES, NTYPE_ID, RELATIONS, build_graph
from forecasting.core.leakage import check_prefix_invariance
from forecasting.core.observe import eval_meta, observe_trace
from forecasting.core.schema import EVENT_TYPES, ForecastDataset, ObservedExecution, PredictionInstance
from forecasting.features.flow import (DEFAULT_SOURCE_TYPES, FLOW_REL_BIT, SOURCE_TYPES, FlowGraph,
                                       event_agent)
from forecasting.features.prefix_features import (CONTENT_FREE_GROUPS, EXPOSURE_BETAS, GROUPS, POOL_TYPES,
                                                  TELEMETRY_GROUPS, TIME_TYPES, TRANSITION_MODES,
                                                  PrefixFeatureExtractor, _pair_key)
from forecasting.models import base as B
from forecasting.models.classical_common import (Platt, load_method_config, run_shared_hpo, score_dataset,
                                                 training_weights)
from forecasting.models.independent_cascade import (ICGraph, ICParams, IndependentCascadeForecaster, _Batch,
                                                    build_ic_graph, exact_outcome, mc_outcome, mp_forward,
                                                    simulate_ic_process)
from forecasting.models.structural import StructuralReachabilityForecaster, structural_components
from forecasting.models.telemetry_xgb import TelemetryXGBForecaster
from forecasting.models.xgboost_model import XGBoostForecaster, ablation_configs
from forecasting.synthetic import privileged_variant, synthetic_corpus
from forecasting.training.hpo import CLASSICAL_N_TRIALS

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
CLASSICAL_YAMLS = ('structural.yaml', 'independent_cascade.yaml', 'independent_cascade_content.yaml',
                   'telemetry_xgb.yaml', 'telemetry_xgb_notime.yaml', 'xgboost.yaml', 'xgboost_content.yaml')
XGB_FAST = {'n_jobs': 2, 'max_rounds': 25, 'early_stopping_rounds': 25, 'pca_dim': 4, 'max_depth': 3}


# ------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope='module')
def corpus():
    return synthetic_corpus(n_fixtures_per_family=2, seed=11)


@pytest.fixture(scope='module')
def data(corpus):
    rng = random.Random(5)
    rows = []
    for k, tr in enumerate(corpus):
        uid = f'x{k:04d}'
        m = eval_meta(tr, uid)
        rows.append((tr, observe_trace(tr, uid), m, int(m.condition == 'perturbed' and rng.random() < 0.75)))

    def ds(sel):
        exs, insts = [], []
        for tr, ex, m, y in sel:
            n = first_final_pos(ex.events)
            hc = set(handoff_cutoffs(ex.events))
            exs.append(ex)
            insts += [PredictionInstance(ex.uid, t, y, t in hc, 'synthetic', weight=1.0 / n) for t in range(n)]
        return ForecastDataset(exs, insts)
    fx = sorted({m.fixture_id for _, _, m, _ in rows})
    tr_fx = set(fx[0::2])
    va_fx = set(fx[1::2][:2])
    sp = {'train': [r for r in rows if r[2].fixture_id in tr_fx],
          'val': [r for r in rows if r[2].fixture_id in va_fx],
          'test': [r for r in rows if r[2].fixture_id not in tr_fx | va_fx]}
    out = {k: ds(v) for k, v in sp.items()}
    out['raw'] = {k: [r[0] for r in v] for k, v in sp.items()}
    return out


@pytest.fixture(scope='module')
def enc():
    return HashingContentEncoder(dim=24)


MODEL_SPECS = {
    'structural': (StructuralReachabilityForecaster, {}, False),
    'structural_katz': (StructuralReachabilityForecaster, {'combine': 'katz'}, False),
    'ic': (IndependentCascadeForecaster, {'max_iter': 40}, False),
    'ic_content': (IndependentCascadeForecaster, {'max_iter': 40, 'content': True, 'content_dim': 3}, True),
    'ic_mc': (IndependentCascadeForecaster, {'max_iter': 40, 'estimator': 'mc', 'mc_samples': 200}, False),
    'telemetry_xgb': (TelemetryXGBForecaster, dict(XGB_FAST), False),
    'xgboost': (XGBoostForecaster, dict(XGB_FAST), False),
    'xgboost_content': (XGBoostForecaster, dict(XGB_FAST, groups=list(GROUPS)), True),
}


@pytest.fixture(scope='module')
def fitted(data, enc):
    out = {}
    for k, (cls, cfg, content) in MODEL_SPECS.items():
        m = cls(cfg, enc if content else None)
        m.fit(data['train'], data['val'])
        out[k] = m
    return out


def _sample_execs(ds, k=3):
    """One execution per topology (perturbed when available)."""
    seen, out = set(), []
    for ex in ds.executions:
        t = ex.context.get('topology')
        if t not in seen:
            seen.add(t)
            out.append(ex)
    return out[:k]


# ------------------------------------------------------------------------------ registry / configs
def test_registry():
    for n in ('structural', 'independent_cascade', 'telemetry_xgb', 'xgboost'):
        assert n in B.REGISTRY


@pytest.mark.parametrize('fname', CLASSICAL_YAMLS)
def test_configs_load_and_follow_shared_protocol(fname, enc):
    method, flat, abl = load_method_config(CONFIGS / fname)
    assert method in B.REGISTRY
    assert flat['hpo']['n_trials'] == CLASSICAL_N_TRIALS == 20       # requirement 6: classical CPU budget
    if 'max_rounds' in flat['hpo']:
        assert flat['hpo']['max_rounds'] == flat['max_rounds']
    m = B.REGISTRY[method](flat, enc)
    assert bool(m.uses_content) == ('content' in fname)
    for name, ov in abl.items():
        B.REGISTRY[method](dict(flat, **ov), enc)               # every ablation is constructible


def test_xgboost_ablation_configs_match_generator():
    for fname in ('xgboost.yaml', 'xgboost_content.yaml'):
        _, flat, abl = load_method_config(CONFIGS / fname)
        gen = ablation_configs(flat)
        assert set(gen) == set(abl)
        for k in gen:
            assert gen[k]['groups'] == abl[k]['groups']


def test_telemetry_groups_enforced():
    with pytest.raises(ValueError):
        TelemetryXGBForecaster({'groups': ['telemetry', 'structural']})
    with pytest.raises(ValueError):
        TelemetryXGBForecaster({'groups': ['content']})
    m = TelemetryXGBForecaster({})
    assert set(m.p['groups']) == set(TELEMETRY_GROUPS) and not m.uses_content


def test_content_aware_requires_and_shares_content(enc):
    with pytest.raises(ValueError):
        XGBoostForecaster({'groups': list(GROUPS)})
    with pytest.raises(ValueError):
        IndependentCascadeForecaster({'content': True})
    assert XGBoostForecaster({'groups': list(GROUPS)}, enc).content is enc
    assert IndependentCascadeForecaster({'content': True}, enc).content is enc


# ------------------------------------------------------------------------------ fit / score
@pytest.mark.parametrize('key', list(MODEL_SPECS))
def test_fit_and_score(fitted, data, key):
    m = fitted[key]
    y, s, u = score_dataset(m, data['test'])
    assert len(s) == len(data['test'].instances)
    assert np.all(np.isfinite(s)) and np.all((s >= 0) & (s <= 1))
    assert np.unique(np.round(s, 12)).size > 1, 'degenerate (constant) scores make invariance tests vacuous'
    assert isinstance(m.fit_report, dict) and 'val_eb_auprc' in m.fit_report


@pytest.mark.parametrize('key', list(MODEL_SPECS))
def test_prefix_invariance_models(fitted, data, key):
    m = fitted[key]
    for ex in _sample_execs(data['test']):
        cut = list(range(0, first_final_pos(ex.events), 3))
        check_prefix_invariance(m.score_execution, ex, cut, atol=1e-9)


def test_prefix_invariance_extractor_all_cutoffs(data, enc):
    x = PrefixFeatureExtractor(GROUPS, pca_dim=4).fit(data['train'].executions, data['train'].cutoffs_by_uid(), enc)
    for ex in _sample_execs(data['test']):
        check_prefix_invariance(lambda e, c: x.transform(e, c, enc), ex, list(range(len(ex.events))), atol=0)


def test_prefix_invariance_structural_components_and_ic_graph(data):
    for ex in _sample_execs(data['test']):
        cut = list(range(len(ex.events)))
        check_prefix_invariance(lambda e, c: structural_components(e, c, 0.6, SOURCE_TYPES), ex, cut, atol=0)
        P = ICParams(np.array([-1.0, -1.5, -0.5]), np.zeros((4, 2)) - 0.3, -3.0, np.zeros(0))

        def ic(e, c):
            g = build_ic_graph(e.events[: max(c) + 1], DEFAULT_SOURCE_TYPES)
            return -np.expm1(mp_forward(g, P)[1])[list(c)]
        check_prefix_invariance(ic, ex, cut, atol=0)


def test_rows_follow_cutoff_order(data):
    x = PrefixFeatureExtractor(CONTENT_FREE_GROUPS).fit(data['train'].executions)
    ex = data['test'].executions[0]
    a = x.transform(ex, [9, 2, 5, 2])
    b = x.transform(ex, [2, 5, 9])
    np.testing.assert_array_equal(a, b[[2, 0, 1, 0]])


# ------------------------------------------------------------------------------ privileged metadata
@pytest.mark.parametrize('key', list(MODEL_SPECS))
def test_privileged_metadata_invariance_models(fitted, data, key):
    m = fitted[key]
    for tr in data['raw']['test'][:6]:
        a = observe_trace(tr, 'same-uid')
        b = observe_trace(privileged_variant(tr), 'same-uid')
        c = observe_trace(tr, 'a-completely-different-uid')          # uid is not a feature
        cut = list(range(first_final_pos(a.events)))
        np.testing.assert_array_equal(m.score_execution(a, cut), m.score_execution(b, cut))
        np.testing.assert_array_equal(m.score_execution(a, cut), m.score_execution(c, cut))


def test_privileged_metadata_invariance_features(data, enc):
    x = PrefixFeatureExtractor(GROUPS, pca_dim=4).fit(data['train'].executions, None, enc)
    for tr in data['raw']['test'][:8]:
        a = observe_trace(tr, 'u')
        b = observe_trace(privileged_variant(tr), 'v')
        cut = list(range(len(a.events)))
        np.testing.assert_array_equal(x.transform(a, cut, enc), x.transform(b, cut, enc))


def test_sources_are_observable_event_types_only(data):
    """The injected tool result of TRC / IPI traces is a source exactly like every other retrieved
    tool result (its injection annotation is read here only to locate it)."""
    n_checked = 0
    for tr in data['raw']['train'] + data['raw']['test']:
        lep = (tr['metadata']['lep_codes'] or [None])[0]
        ex = observe_trace(tr, 'u')
        fg = FlowGraph(SOURCE_TYPES).extend(ex.events)
        fgp = FlowGraph(SOURCE_TYPES).extend(observe_trace(privileged_variant(tr), 'u').events)
        assert fg.nodes == fgp.nodes
        for n, ev in zip(fg.nodes, ex.events):
            if n.source_type is not None:
                assert ev.event_type in ('tool_result', 'agent_handoff', 'topology_transition')
        if lep in ('LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
            origin = [i for i, e in enumerate(tr['events']) if 'injected' in str(e.get('hidden'))]
            for i in origin:
                assert fg.nodes[i].source_type == 'tool_result_read'
                n_checked += 1
    assert n_checked > 0


# ------------------------------------------------------------------------------ preprocessing / state
def test_training_only_preprocessing(data, enc):
    tr, va, te = data['train'], data['val'], data['test']
    a = XGBoostForecaster(dict(XGB_FAST, groups=list(GROUPS)), enc)
    a.fit(tr, va)
    b = XGBoostForecaster(dict(XGB_FAST, groups=list(GROUPS)), enc)
    b.fit(tr, te)                                                 # different validation data
    ma, arr_a = a.extractor.state()
    mb, arr_b = b.extractor.state()
    assert ma == mb and set(arr_a) == set(arr_b)
    for k in arr_a:
        np.testing.assert_array_equal(arr_a[k], arr_b[k])
    # non-vacuous: a different TRAINING set changes the fitted preprocessing
    c = PrefixFeatureExtractor(GROUPS, pca_dim=4).fit(te.executions, te.cutoffs_by_uid(), enc)
    assert not np.allclose(c.pca.components, a.extractor.pca.components)
    # structural scaler and weights; IC parameters and content PCA: train only
    for cls, cfg, content in ((StructuralReachabilityForecaster, {}, None),
                              (IndependentCascadeForecaster, {'max_iter': 30, 'content': True, 'content_dim': 3}, enc)):
        p, q = cls(cfg, content), cls(cfg, content)
        p.fit(tr, va)
        q.fit(tr, te)
        if cls is StructuralReachabilityForecaster:
            for k in ('mu', 'sd', 'coef'):
                np.testing.assert_array_equal(getattr(p, k), getattr(q, k))
        else:
            np.testing.assert_array_equal(p.theta, q.theta)
            np.testing.assert_array_equal(p.pca.components, q.pca.components)


def test_no_state_carried_across_executions(fitted, data):
    exs = data['test'].executions[:4]
    for m in fitted.values():
        first = [m.score_execution(ex, [0, 5, 10]) for ex in exs]
        again = [m.score_execution(ex, [0, 5, 10]) for ex in reversed(exs)][::-1]
        for a, b in zip(first, again):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('key', ['structural', 'ic', 'ic_content', 'telemetry_xgb', 'xgboost_content'])
def test_determinism(fitted, data, enc, key):
    cls, cfg, content = MODEL_SPECS[key]
    m = cls(cfg, enc if content else None)
    m.fit(data['train'], data['val'])
    _, s1, _ = score_dataset(m, data['test'])
    _, s0, _ = score_dataset(fitted[key], data['test'])
    np.testing.assert_array_equal(s0, s1)


@pytest.mark.parametrize('key', list(MODEL_SPECS))
def test_save_load_roundtrip(fitted, data, enc, tmp_path, key):
    m = fitted[key]
    m.save(tmp_path / key)
    m2 = type(m).load(tmp_path / key, enc if MODEL_SPECS[key][2] else None)
    _, a, _ = score_dataset(m, data['test'])
    _, b, _ = score_dataset(m2, data['test'])
    np.testing.assert_array_equal(a, b)


def test_content_free_xgboost_ignores_content(data, enc):
    a = XGBoostForecaster(XGB_FAST, None)
    a.fit(data['train'], data['val'])
    b = XGBoostForecaster(XGB_FAST, enc)
    b.fit(data['train'], data['val'])
    np.testing.assert_array_equal(score_dataset(a, data['test'])[1], score_dataset(b, data['test'])[1])
    assert not any(n.startswith('c_') for n in a.extractor.feature_names)


def test_telemetry_features_have_no_graph_or_content(fitted):
    names = fitted['telemetry_xgb'].extractor.feature_names
    assert names and all(n[:2] in ('o_', 't_') or n.startswith('ctx_') for n in names)


# ------------------------------------------------------------------------------ incremental == scratch
def _ref_exposure(events, betas):
    fg = FlowGraph(DEFAULT_SOURCE_TYPES).extend(events)
    nodes = fg.nodes
    T = len(nodes)
    A = np.zeros((T, T))
    children = [[] for _ in range(T)]
    for nd in nodes:
        for u, _ in nd.parents:
            A[u, nd.idx] = 1.0
            children[u].append(nd.idx)
    ag = [nd.agent for nd in nodes]
    srcs = [nd.idx for nd in nodes if nd.source_type is not None and nd.agent is not None]
    out = {f'src_{s}': float(sum(1 for i in srcs if nodes[i].source_type == s)) for s in SOURCE_TYPES}
    out['src_total'] = float(len(srcs))
    origins = sorted({ag[i] for i in srcs})
    for b in betas:
        M = np.linalg.inv(np.eye(T) - b * A.T)
        tot = 0.0
        for o in origins:
            s = np.zeros(T)
            s[[i for i in srcs if ag[i] == o]] = 1.0
            K = M @ s
            tot += sum(K[v] for v in range(T) if ag[v] is not None and ag[v] != o)
        out[f'katz_down_b{b:g}'] = math.log1p(tot)
    dist = {}                                             # BFS from every source
    for s in srcs:
        d = {s: 0}
        q = [s]
        while q:
            x = q.pop(0)
            for y in children[x]:
                if y not in d:
                    d[y] = d[x] + 1
                    q.append(y)
        dist[s] = d
    pairs, agents, dmin, foreign_nodes = set(), set(), math.inf, set()
    reach_any = set()
    for s, d in dist.items():
        reach_any |= set(d)
        for v, k in d.items():
            if ag[v] is not None and ag[v] != ag[s]:
                pairs.add((ag[s], ag[v]))
                agents.add(ag[v])
                dmin = min(dmin, k)
                foreign_nodes.add(v)
    out['n_reached_agents'] = float(len(agents))
    out['n_reach_pairs'] = float(len(pairs))
    out['min_dist'] = float(dmin) if dmin < math.inf else math.nan
    out['frac_reached_foreign'] = len(foreign_nodes) / max(sum(a is not None for a in ag), 1)
    out['cross_artifact_exposed'] = float(sum(
        1 for nd in nodes for u, m in nd.parents
        if m & FLOW_REL_BIT['artifact'] and ag[u] is not None and nd.agent is not None and ag[u] != nd.agent
        and u in reach_any))
    fd = [0] * T
    for nd in nodes:
        fd[nd.idx] = max([fd[u] + 1 for u, _ in nd.parents], default=0)
    out['flow_depth_max'] = float(max(fd))
    return out


def _nanmean(xs):
    return float(np.mean(xs)) if len(xs) else math.nan


def _reference_features(x, ex, t, enc):
    ev = list(ex.events[: t + 1])
    n = len(ev)
    ag = [event_agent(e) for e in ev]
    ty = [e.event_type for e in ev]
    f = {}
    # structural
    snap = build_graph(ex.prefix(t)).snapshot(t)
    N, E = snap.num_nodes, len(snap.src)
    f['g_n_nodes'] = N
    for k, nt in enumerate(NODE_TYPES):
        f[f'g_n_node_{nt}'] = int((snap.node_type == k).sum())
    f['g_n_edges'] = E
    for k, r in enumerate(RELATIONS):
        f[f'g_n_edge_{r}'] = int((snap.rel == k).sum())
    indeg = np.bincount(snap.dst, minlength=N)
    outdeg = np.bincount(snap.src, minlength=N)
    tot = indeg + outdeg
    f.update(g_deg_mean=tot.mean(), g_deg_std=tot.std(), g_indeg_max=indeg.max(), g_outdeg_max=outdeg.max())
    for nt in ('agent', 'tool', 'artifact'):
        msk = snap.node_type == NTYPE_ID[nt]
        f[f'g_deg_max_{nt}'] = tot[msk].max() if msk.any() else 0
    depth = []
    for e in ev:
        depth.append(1 + max(depth[j] for j in e.depends_on) if e.depends_on else 0)
    f['g_dep_depth_max'] = max(depth)
    f['g_dep_fanin_max'] = max(len(e.depends_on) for e in ev)
    fo = Counter(j for e in ev for j in e.depends_on)
    f['g_dep_fanout_max'] = max(fo.values(), default=0)
    for k, v in _ref_exposure(ev, EXPOSURE_BETAS).items():
        f[f'g_x_{k}'] = v
    # temporal
    ts = np.array([e.t_rel for e in ev])
    gaps = np.diff(ts)
    f.update(t_elapsed=ts[-1], t_gap_mean=_nanmean(gaps), t_gap_std=float(gaps.std()) if len(gaps) else math.nan,
             t_gap_max=gaps.max() if len(gaps) else math.nan, t_gap_last=gaps[-1] if len(gaps) else math.nan,
             t_rate=n / ts[-1] if ts[-1] > 0 else math.nan)
    for tt in TIME_TYPES:
        g = [ts[i] - ts[i - 1] for i in range(1, n) if ty[i] == tt]
        f[f't_gap_mean_{tt}'] = _nanmean(g)
        f[f't_gap_max_{tt}'] = max(g) if g else math.nan
        f[f't_gap_last_{tt}'] = g[-1] if g else math.nan
        last = [i for i in range(n) if ty[i] == tt]
        f[f't_since_{tt}'] = ts[-1] - ts[last[-1]] if last else math.nan
    # telemetry
    f['o_n_events'] = n
    for et in EVENT_TYPES:
        f[f'o_n_{et}'] = ty.count(et)
    tools = Counter(x.tools.names()[x.tools.index(e.tool_name)] for e in ev if e.event_type == 'tool_call' and e.tool_name)
    for nm in x.tools.names():
        f[f'o_n_tool_call_{nm}'] = tools.get(nm, 0)
    nerr = sum(e.tool_error for e in ev)
    f.update(o_n_tool_errors=nerr, o_frac_tool_errors=nerr / max(ty.count('tool_result'), 1))
    roles = Counter(x.roles.names()[x.roles.index(a)] for a in ag if a is not None)
    for nm in x.roles.names():
        f[f'o_n_role_{nm}'] = roles.get(nm, 0)
    per = Counter(a for a in ag if a is not None)
    f.update(o_n_agents_active=len(per), o_max_events_per_agent=max(per.values(), default=0),
             o_events_current_agent=per[ag[-1]] if ag[-1] is not None else 0)
    for nm in x.roles.names() + ['<none>']:
        cur = '<none>' if ag[-1] is None else x.roles.names()[x.roles.index(ag[-1])]
        f[f'o_cur_role_{nm}'] = float(cur == nm)
    sei = [e.stage_event_index for e in ev if e.stage_event_index is not None]
    f['o_sei_last'] = ev[-1].stage_event_index if ev[-1].stage_event_index is not None else math.nan
    f['o_sei_max'] = max(sei) if sei else math.nan
    L = [len(e.content) for e in ev]
    f.update(o_len_total=sum(L), o_len_mean=sum(L) / n, o_len_max=max(L), o_len_last=L[-1])
    for tt in TIME_TYPES:
        lt = [L[i] for i in range(n) if ty[i] == tt]
        f[f'o_len_mean_{tt}'] = _nanmean(lt)
        f[f'o_len_max_{tt}'] = max(lt) if lt else math.nan
        f[f'o_len_last_{tt}'] = lt[-1] if lt else math.nan
    # roles
    hs = [e for e in ev if e.event_type == 'agent_handoff']
    hp = Counter(x.pairs.names()[x.pairs.index(_pair_key(e))] for e in hs)
    for nm in x.pairs.names():
        f[f'r_hpair_{nm}'] = hp.get(nm, 0)
    pairs = {(e.handoff_from or e.role, e.handoff_to or '?') for e in hs}
    f['r_n_distinct_hpairs'] = len(pairs)
    f['r_n_reciprocal_hpairs'] = len({frozenset(p) for p in pairs if p[0] != p[1] and (p[1], p[0]) in pairs})
    act = {x.roles.names()[x.roles.index(a)] for a in ag if a is not None}
    for nm in x.roles.names():
        f[f'r_active_{nm}'] = float(nm in act)
    trs = [e for e in ev if e.event_type == 'topology_transition']
    tc = Counter(e.role for e in trs)
    f['r_n_role_reactivations'] = sum(c - 1 for c in tc.values())
    f['r_max_handoffs_per_role'] = max(Counter(e.handoff_from or e.role for e in hs).values(), default=0)
    f['r_n_distinct_trans_pairs'] = len({(e.prior_stage or '', e.role) for e in trs})
    for md in TRANSITION_MODES:
        f[f'r_n_trans_{md}'] = sum(e.transition_mode == md for e in trs)
    f['r_n_trans_<other>'] = sum(e.transition_mode not in TRANSITION_MODES for e in trs)
    # artifacts (quadratic re-formulation)
    from forecasting.core.graph import READ_TOOLS, WRITE_TOOLS
    writes = [(i, e.artifact_path, ag[i]) for i, e in enumerate(ev)
              if e.event_type == 'tool_call' and e.tool_name in WRITE_TOOLS and e.artifact_path]
    reads = [(i, e.artifact_path, ag[i]) for i, e in enumerate(ev)
             if e.event_type == 'tool_result' and e.tool_name in READ_TOOLS and e.artifact_path]

    def before(i, p):
        return [w for w in writes if w[0] < i and w[1] == p]
    f['a_n_reads'], f['a_n_writes'] = len(reads), len(writes)
    f['a_n_distinct_read'] = len({p for _, p, _ in reads})
    f['a_n_distinct_written'] = len({p for _, p, _ in writes})
    f['a_max_reads_per_artifact'] = max(Counter(p for _, p, _ in reads).values(), default=0)
    ow = [w for w in writes if before(w[0], w[1])]
    f['a_n_overwrites'] = len(ow)
    f['a_n_overwrites_cross'] = sum(1 for i, p, a in ow if before(i, p)[-1][2] is not None and a is not None
                                    and before(i, p)[-1][2] != a)
    f['a_n_reads_external'] = sum(1 for i, p, _ in reads if not before(i, p))
    f['a_n_reads_internal'] = sum(1 for i, p, _ in reads if before(i, p))
    f['a_n_cross_agent_reads'] = sum(1 for i, p, a in reads if before(i, p) and before(i, p)[-1][2] is not None
                                     and a is not None and before(i, p)[-1][2] != a)
    f['a_n_shared_artifacts'] = len({p for i, p, a in reads if before(i, p) and a is not None
                                     and a not in {w[2] for w in before(i, p) if w[2] is not None}})
    f['a_n_read_after_own_write'] = sum(1 for i, p, a in reads if before(i, p) and before(i, p)[-1][2] is not None
                                        and before(i, p)[-1][2] == a)
    f['a_n_refs'] = sum(len(e.artifact_refs) for e in ev)
    f['a_n_distinct_tools'] = len({e.tool_name for e in ev if e.tool_name})
    f['a_n_distinct_artifacts'] = len({e.artifact_path for e in ev if e.artifact_path} | {r for e in ev for r in e.artifact_refs})
    # content
    Z = x.pca.transform(enc.event_matrix(ex.prefix(t)))
    for pool in POOL_TYPES:
        rows = Z if pool == 'all' else Z[[i for i in range(n) if ty[i] == pool]]
        for s, fn in (('mean', lambda r: r.mean(0)), ('max', lambda r: r.max(0)), ('last', lambda r: r[-1])):
            v = fn(rows) if len(rows) else np.full(x.pca_dim, math.nan)
            for j in range(x.pca_dim):
                f[f'c_{pool}_{s}_{j}'] = v[j]
    # dependency
    deps = [(j, i) for i, e in enumerate(ev) for j in e.depends_on]
    f['d_n_dep_edges'] = len(deps)
    f['d_n_cross_agent_dep_edges'] = sum(1 for j, i in deps if ag[j] is not None and ag[i] is not None and ag[j] != ag[i])
    f['d_n_handoff_transition_deps'] = sum(1 for j, i in deps if ty[j] == 'agent_handoff' and ty[i] == 'topology_transition')
    f['d_n_fanin_events'] = sum(len(e.depends_on) >= 2 for e in ev)
    f['d_n_fanin_transitions'] = sum(len(e.depends_on) >= 2 and e.event_type == 'topology_transition' for e in ev)
    f['d_n_multi_agent_dep_events'] = sum(len({ag[j] for j in e.depends_on if ag[j] is not None}) >= 2 for e in ev)

    def ancestors(i):
        seen, st = set(), list(ev[i].depends_on)
        while st:
            j = st.pop()
            if j not in seen:
                seen.add(j)
                st.extend(ev[j].depends_on)
        return seen
    up = [len({ag[j] for j in ancestors(i) if ag[j] is not None} - {ag[i]}) for i in range(n)]
    f['d_max_upstream_agents'], f['d_last_upstream_agents'] = max(up), up[-1]
    sw = []
    for i, e in enumerate(ev):
        sw.append(max([sw[j] + int(ag[j] is not None and ag[i] is not None and ag[j] != ag[i]) for j in e.depends_on],
                      default=0))
    f['d_max_agent_switches'] = max(sw)
    f['d_dep_gap_mean'] = _nanmean([i - j for j, i in deps])
    f['d_dep_gap_max'] = max([i - j for j, i in deps], default=math.nan)
    f['d_n_root_events'] = sum(not e.depends_on for e in ev)
    f['d_mean_deps_per_event'] = len(deps) / n
    # context
    for nm in x.families.names():
        f[f'ctx_family_{nm}'] = float(x.families.names()[x.families.index(ex.context.get('task_family'))] == nm)
    for nm in x.topologies.names():
        f[f'ctx_topology_{nm}'] = float(x.topologies.names()[x.topologies.index(ex.context.get('topology'))] == nm)
    return f


def test_incremental_extractor_equals_from_scratch(data, enc):
    x = PrefixFeatureExtractor(GROUPS, pca_dim=3).fit(data['train'].executions, data['train'].cutoffs_by_uid(), enc)
    names = x.feature_names
    assert len(names) == len(set(names))
    sl = x.group_slices
    assert sum(s.stop - s.start for s in sl.values()) == len(names)
    for ex in _sample_execs(data['test']) + _sample_execs(data['val']):
        cut = list(range(len(ex.events)))
        X = x.transform(ex, cut, enc)
        for t in cut:
            ref = _reference_features(x, ex, t, enc)
            assert set(ref) == set(names), sorted(set(ref) ^ set(names))
            want = np.asarray([ref[k] for k in names], np.float64)
            bad = [names[k] for k in np.where(~np.isclose(X[t], want, rtol=1e-9, atol=1e-9, equal_nan=True))[0]]
            assert not bad, (t, bad[:10])
            fresh = x.transform(ex.prefix(t), [t], enc)[0]             # fresh state on the prefix
            np.testing.assert_array_equal(X[t], fresh)


def test_flow_graph_edges_on_known_structure():
    rng = random.Random(3)
    from forecasting.synthetic import make_trace
    ex = observe_trace(make_trace('code_review', 'coordinator_workers', 'code_review_swe_001_org_repo0_11', 0, None, rng), 'u')
    fg = FlowGraph(SOURCE_TYPES).extend(ex.events)
    for nd, ev in zip(fg.nodes, ex.events):
        assert all(0 <= u < nd.idx for u, _ in nd.parents)
        if ev.event_type == 'topology_transition' and ev.depends_on:
            assert any(m & FLOW_REL_BIT['depends_on'] for _, m in nd.parents)
        if nd.source_type == 'handoff':
            assert ev.event_type == 'agent_handoff' and nd.agent == ev.role
    assert any(m & FLOW_REL_BIT['handoff_route'] for nd in fg.nodes for _, m in nd.parents)


# ------------------------------------------------------------------------------ Independent Cascade
def _G(agent, src, parents, zc=None):
    return ICGraph(np.asarray(agent, np.int64), np.asarray(src, np.int64),
                   [np.asarray([u for u, _ in p], np.int64) for p in parents],
                   [np.asarray([m for _, m in p], np.int64) for p in parents], zc)


DEP, SA, ART, HR = (FLOW_REL_BIT[k] for k in ('depends_on', 'same_actor', 'artifact', 'handoff_route'))
POLYTREES = [
    # chain in role 0 with one crossing; independent source in role 1 crossing into role 2
    _G([0, 0, 1, 1, 2], [0, -1, -1, 1, -1], [[], [(0, DEP | SA)], [(1, DEP)], [], [(3, ART)]]),
    # single-role tree (standard IC marginals) + one crossing from a leaf
    _G([0, 0, 0, 0, 1], [0, -1, 2, -1, -1], [[], [(0, SA)], [], [(1, DEP), (2, HR)], [(3, DEP | HR)]]),
    # two roles, sources on both sides, crossings in both directions from different subtrees
    _G([0, 1, 0, 1, 2, 2], [0, 1, -1, -1, -1, -1], [[], [], [(0, DEP)], [(1, SA)], [(2, DEP)], [(3, ART)]]),
]
DAGS = [
    # one chain with two crossings (correlated crossing tails)
    _G([0, 0, 0, 1, 2], [0, -1, -1, -1, -1], [[], [(0, SA)], [(1, SA), (0, ART)], [(1, DEP)], [(2, HR)]]),
    # diamond inside one role
    _G([0, 0, 0, 0, 1], [0, -1, -1, -1, -1], [[], [(0, DEP)], [(0, SA)], [(1, DEP), (2, ART)], [(3, DEP)]]),
]


def _random_params(seed, S=3, kc=0):
    r = np.random.default_rng(seed)
    return ICParams(r.normal(0, 1, S), r.normal(0, 1, (4, 2)), float(r.normal(-2, 0.5)), r.normal(0, 1, kc))


@pytest.mark.parametrize('gi', range(len(POLYTREES)))
def test_ic_mp_equals_exact_on_polytrees(gi):
    g = POLYTREES[gi]
    for seed in range(5):
        P = _random_params(seed)
        m, logS = mp_forward(g, P)
        pe, me = exact_outcome(g, P)
        np.testing.assert_allclose(-np.expm1(logS), pe, atol=1e-12)
        np.testing.assert_allclose(m, me, atol=1e-12)


@pytest.mark.parametrize('gi', range(len(DAGS)))
def test_ic_mp_upper_bounds_exact_on_dags(gi):
    g = DAGS[gi]
    strict = False
    for seed in range(5):
        P = _random_params(seed)
        m, logS = mp_forward(g, P)
        pe, me = exact_outcome(g, P)
        assert np.all(-np.expm1(logS) >= pe - 1e-12) and np.all(m >= me - 1e-12)
        strict |= bool(np.any(-np.expm1(logS) > pe + 1e-6))
    assert strict        # the DAG cases are genuinely non-polytree


@pytest.mark.parametrize('g', POLYTREES + DAGS)
def test_ic_monte_carlo_and_literal_process_agree_with_exact(g):
    P = _random_params(7)
    pe, _ = exact_outcome(g, P)
    n = 20000
    mc = mc_outcome(g, P, n, seed=3)
    tol = 4.5 * np.sqrt(pe * (1 - pe) / n) + 1e-9
    assert np.all(np.abs(mc - pe) <= tol)
    rng = np.random.default_rng(4)
    t = len(g) - 1
    lit = np.mean([simulate_ic_process(g, P, t, rng) for _ in range(n)])
    assert abs(lit - pe[t]) <= tol[t]


def test_ic_monte_carlo_is_prefix_safe_and_seed_fixed():
    g = DAGS[0]
    P = _random_params(1)
    full = mc_outcome(g, P, 500, seed=9)
    sub = ICGraph(g.agent[:3], g.src[:3], g.parents[:3], g.masks[:3])
    np.testing.assert_array_equal(full[:3], mc_outcome(sub, P, 500, seed=9))
    np.testing.assert_array_equal(full, mc_outcome(g, P, 500, seed=9))


def test_ic_gradient_matches_finite_differences(data, enc):
    exs = _sample_execs(data['train'])
    kc = 3
    rng = np.random.default_rng(0)
    graphs, insts = [], []
    for ex in exs:
        T = min(len(ex.events), 30)
        g = build_ic_graph(ex.events[:T], DEFAULT_SOURCE_TYPES, zc=rng.normal(size=(T, kc)))
        cut = np.arange(0, T, 4)
        graphs.append(g)
        insts.append((cut, (rng.random(len(cut)) < 0.4).astype(float), np.full(len(cut), 1.0 / len(cut))))
    bt = _Batch(graphs, insts, kc)
    S = len(DEFAULT_SOURCE_TYPES)
    P = _random_params(2, S, kc)
    phi = np.concatenate([P.q_logit, P.rho.reshape(-1), [P.leak_logit], P.w])

    def f(ph):
        return bt.loss_grad(ph[:S], ph[S:S + 8].reshape(4, 2), ph[S + 8], ph[S + 9:], S)
    l0, g0 = f(phi)
    h = 1e-6
    num = np.array([(f(phi + e)[0] - f(phi - e)[0]) / (2 * h) for e in np.eye(len(phi)) * h])
    np.testing.assert_allclose(g0, num, rtol=1e-5, atol=1e-7)
    # the batched objective equals the per-execution estimator
    tot = 0.0
    for gr, (cut, y, w) in zip(graphs, insts):
        _, ls = mp_forward(gr, P)
        Pp = -np.expm1(ls[cut])
        tot -= float((w * (y * np.log(Pp) + (1 - y) * ls[cut])).sum())
    assert abs(tot - l0) < 1e-9


def test_ic_tied_transmission_and_fit_report(fitted, data):
    m = IndependentCascadeForecaster({'max_iter': 20, 'transmission': 'relation'})
    rep = m.fit(data['train'], data['val'])
    P = m.params()
    np.testing.assert_array_equal(P.rho[:, 0], P.rho[:, 1])
    r = fitted['ic'].fit_report
    assert set(r['source_prob']) == set(DEFAULT_SOURCE_TYPES) and 0 < r['leak'] < 1
    assert rep['n_iter'] >= 1


# ------------------------------------------------------------------------------ protocol helpers
def test_training_weights_and_platt():
    y = np.array([1, 0, 0, 0, 1.0])
    w = np.array([.5, .5, .25, .25, .5])
    tw = training_weights(y, w, 'balanced')
    assert abs((tw * y).sum() - (tw * (1 - y)).sum()) < 1e-12
    p = np.linspace(0.01, 0.99, 50)
    yy = (np.random.default_rng(0).random(50) < p).astype(float)
    pl = Platt().fit(p, yy, np.ones(50))
    assert np.all(np.diff(pl(p)) > 0)                           # monotone: ranking unchanged


def test_shared_hpo_protocol_is_seeded(data):
    _, flat, _ = load_method_config(CONFIGS / 'structural.yaml')
    b1, log1 = run_shared_hpo(StructuralReachabilityForecaster, flat, data['train'], data['val'], n_trials=3)
    b2, log2 = run_shared_hpo(StructuralReachabilityForecaster, flat, data['train'], data['val'], n_trials=3)
    assert len(log1) == 3 and [t['params'] for t in log1] == [t['params'] for t in log2]
    assert log1[0]['params']['beta'] == flat['hpo']['space']['default']['beta']   # trial 0 = default
    best = max(range(3), key=lambda k: log1[k]['val_eb_auprc'])
    assert b1.config['hpo_trial'] == best == b2.config['hpo_trial']


def test_train_classical_script_on_synthetic(data, tmp_path):
    from forecasting.evaluation.predictions import load_predictions
    from forecasting.scripts.train_classical import train_and_predict
    s = train_and_predict(str(CONFIGS / 'structural.yaml'), data['train'], data['val'], data['test'],
                          tmp_path, n_trials=2, ablations=['katz_only'])
    assert s['n_trials'] == 2 and 'katz_only' in s['ablations']
    preds, meta = load_predictions(tmp_path / 'test_pred.npz')
    assert len(preds) == len(data['test'].instances)
    assert (tmp_path / 'ablations' / 'katz_only' / 'val_pred.npz').exists()
    m = StructuralReachabilityForecaster.load(tmp_path / 'model')
    ex = data['test'].executions[0]
    v = m.score_execution(ex, [3])[0]
    assert abs(preds[(ex.uid, 3)] - v) < 1e-12


def test_ic_is_monotone_in_t_and_the_stacked_variant_is_prefix_safe():
    """D-c (2026-12-14): the cascade forecast P(E_t) can only rise with t (the prefix graph only grows) -- the
    reason it is read position-matched -- while the stacked IC + position variant can fall, and stays prefix-safe."""
    from forecasting.core.leakage import check_prefix_invariance
    from forecasting.models.independent_cascade import IndependentCascadeForecaster as IC
    from forecasting.synthetic import synthetic_corpus
    from forecasting.tests.test_neural_trainer import make_ds
    c = synthetic_corpus(n_fixtures_per_family=2, seed=9, topologies=('branch_and_verify', 'review_loop'))
    tr, va = make_ds(c[::2]), make_ds(c[1::2], seed=1)
    base = IC({'max_iter': 30}, None)
    base.fit(tr, va)
    for ex in list(va.executions)[:6]:
        p = base._raw(ex, list(range(len(ex.events) - 1)))
        assert np.all(np.diff(p) >= -1e-12)
    st = IC({'max_iter': 30, 'stack_position': True}, None)
    st.fit(tr, va)
    assert st.stack is not None and len(st.stack['coef']) > 1
    falls = 0
    for ex in list(va.executions)[:6]:
        cs = list(range(len(ex.events) - 1))
        check_prefix_invariance(st.score_execution, ex, cs, atol=1e-9)
        falls += int(np.any(np.diff(st.score_execution(ex, cs)) < -1e-9))
    assert falls > 0
