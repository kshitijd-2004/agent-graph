"""(C) An Independent Cascade-based forecasting baseline.

Original model (Kempe, Kleinberg, Tardos, KDD 2003, doi 10.1145/956750.956769, Sec. 1): start
from an initial active set A_0; "when node v first becomes active in step t, it is given a single
chance to activate each currently inactive neighbor w; it succeeds with a probability p_{v,w}
... independently of the history thus far"; the process runs until no more activations are
possible.  Claim 2.3 (live-edge view): flip every edge's coin in advance; a node ends up active
iff it is reachable from A_0 by a path of live edges.  No official implementation exists.

Adaptation to forecasting a future M2 alarm from an observed prefix (every item is listed in
docs/BASELINES_CLASSICAL.md):

 1. Graph = the time-respecting event-level flow graph of the PREFIX (features/flow.py): nodes
    are events e_0..e_t, edges u->v (u<v) of relation r in {depends_on, same_actor, artifact,
    handoff_route}, created when v is observed.  Entity-mediated relations of core.graph are
    projected onto event->event edges so activation never flows backward in time.  Runtime /
    user events carry no agent role and take no part in the cascade.
 2. Parallel relations between the same pair are independent activation attempts (multigraph
    IC): p_uv = 1 - prod_{r in R(u,v)} (1 - p_{r,x}).
 3. Transmission probabilities are relation-specific and split by whether the edge stays within
    one agent role (x=within) or crosses roles (x=cross) ('relation_x_cross'), or shared
    ('relation').  They are LEARNED from training data (item 6), not hand-set.
 4. Seeds are random: every candidate source s (observable event type only; features/flow.py)
    is initially active independently with a learned source-type-specific probability
    q_type(s) (content-aware configuration: q(s) = sigma(theta_type + w . z(s)), z = train-fit
    PCA of the source's content embedding).  A "leak" (an always-present virtual source
    activating a downstream node with learned probability) makes the likelihood well-defined
    for prefixes without sources.
 5. Execution-level outcome: E_t = "some event node of an agent role OTHER than a seed's own
    role becomes active within the prefix" (the IC analogue of a downstream-eligible role).
    E_t is an event of the IC live-edge probability space.  Decomposition (exact): E_t occurs
    iff for some origin role A, the cascade seeded by A's active sources, spreading through A's
    own nodes, has a live edge into a node of another role; the events E_{A,t} for different A
    depend on disjoint coin sets, so  P(E_t) = 1 - (1-leak) prod_A (1 - P(E_{A,t})).
 6. Fitting: maximum likelihood of the training instances' labels, P(y_t = 1) = P(E_t), with
    execution-balanced weights and an L2 penalty on the logit parameters, by L-BFGS-B with
    exact analytic gradients (forward-mode differentiation of the estimator in item 7).
 7. Estimator of P(E_t) ('mp', used for fitting and default scoring): the independent-parents
    message-passing approximation
        m(v) = 1 - (1 - q(v)[v source]) prod_{u in pa_within(v)} (1 - m(u) p_uv)
        log(1 - P(E_t)) = log(1 - leak) + sum_{v<=t} sum_{u in pa_cross(v)} log(1 - m(u) p_uv)
    which is EXACT when the parents' activation events are independent (polytree-structured
    within-role subgraphs with independent crossing tails) and an UPPER bound otherwise (the
    terms are decreasing events of independent coins, so by the Harris-FKG inequality
    P(none) >= prod P(each)).  It is computed incrementally in O(#edges) and is prefix-safe.
    Alternatives: 'mc' -- Monte Carlo over live-edge graphs with a FIXED seed (identical for
    every execution; coins drawn in node order, hence prefix-safe); exact enumeration of live-
    edge graphs for tiny graphs (tests).  Tests check mp == exact on polytrees, mp >= exact
    on DAGs, and MC / a literal step-wise simulation of the IC process agree with exact.
 8. Optional Platt scaling of P(E_t) on validation.
Why mp rather than Monte Carlo for fitting: the likelihood must be optimized over ~10^5-10^6
prefix instances; mp gives a smooth, exactly differentiable objective in one pass per epoch,
while MC estimates of P(E_t) are noisy step functions of the parameters (non-differentiable
per sample) and cost O(samples) more.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..core.content import ContentEmbeddings
from ..core.schema import ForecastDataset, ObservedEvent, ObservedExecution
from ..features.flow import DEFAULT_SOURCE_TYPES, FLOW_RELATIONS, FlowGraph
from ..features.prefix_features import TrainPCA, fit_content_pca, training_prefixes
from ..training.hpo import execution_balanced_weights, selection_metric
from .base import Forecaster, register
from .classical_common import (Platt, fit_logistic, grouped_instances, logit, read_json, sigmoid,
                               training_weights, write_json)

R = len(FLOW_RELATIONS)
IC_DEFAULTS: Dict[str, Any] = {
    'source_types': list(DEFAULT_SOURCE_TYPES), 'relations': list(FLOW_RELATIONS),
    'transmission': 'relation_x_cross', 'estimator': 'mp', 'mc_samples': 2000, 'mc_seed': 0,
    'l2': 1e-2, 'class_balance': 'none', 'max_iter': 300, 'calibrate': 'platt',
    # APPROVED D-c (2026-12-14): stacked variant.  P(E_t) can only rise with t (the prefix graph only grows), while
    # the label is residual future risk; ``stack_position`` fits, on TRAINING instances with the cascade parameters
    # frozen, an L2 logistic regression on [logit P(E_t), enhanced position-control features] so the cascade signal
    # is read next to where the prefix ends.  Its increment over the position control is the cascade's own signal.
    'stack_position': False, 'stack_l2': 1e-3,
    'content': False, 'content_dim': 8, 'pca_max_rows': 50000, 'batch_executions': 64, 'seed': 0,
    'init_source_logit': -2.0, 'init_rel_logit': 0.0, 'init_leak_logit': -3.0, 'logit_bound': 12.0,
}


def softplus(x):
    return np.logaddexp(0.0, x)


# ------------------------------------------------------------------------------------ graph
@dataclass
class ICGraph:
    """Flow graph of one prefix in array form.

    agent    [T] int, role id (execution-local, order of first appearance), -1 = no agent role
    src      [T] int, index into the configured source types, -1 = not a source
    parents  per node: int array of parent positions (ascending)
    masks    per node: int array of relation bitmasks (bit r = FLOW_RELATIONS[r])
    zc       [T, kc] content features of source nodes (zeros elsewhere), or None"""
    agent: np.ndarray
    src: np.ndarray
    parents: List[np.ndarray]
    masks: List[np.ndarray]
    zc: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.agent)


def build_ic_graph(events: Sequence[ObservedEvent], source_types: Sequence[str],
                   relations: Sequence[str] = FLOW_RELATIONS, zc: Optional[np.ndarray] = None) -> ICGraph:
    fg = FlowGraph(source_types, relations)
    ids: Dict[str, int] = {}
    agent, src, par, msk = [], [], [], []
    for ev in events:
        n = fg.add(ev)
        if n.agent is not None and n.agent not in ids:
            ids[n.agent] = len(ids)
        agent.append(ids[n.agent] if n.agent is not None else -1)
        src.append(fg.source_types.index(n.source_type) if n.source_type is not None else -1)
        par.append(np.asarray([u for u, _ in n.parents], np.int64))
        msk.append(np.asarray([m for _, m in n.parents], np.int64))
    T = len(agent)
    if zc is not None:
        zc = np.where(np.asarray(src)[:, None] >= 0, np.asarray(zc, np.float64)[:T], 0.0)
    return ICGraph(np.asarray(agent, np.int64), np.asarray(src, np.int64), par, msk, zc)


@dataclass
class ICParams:
    """q_logit [S]; rho [R, 2] transmission logits (col 0 within-role, col 1 cross-role);
    leak_logit; w [kc] content weights."""
    q_logit: np.ndarray
    rho: np.ndarray
    leak_logit: float
    w: np.ndarray

    def source_prob(self, g: ICGraph, v: int) -> float:
        z = self.q_logit[g.src[v]]
        if g.zc is not None and len(self.w):
            z = z + float(g.zc[v] @ self.w)
        return float(sigmoid(z))

    @property
    def p(self) -> np.ndarray:
        return sigmoid(self.rho)

    @property
    def leak(self) -> float:
        return float(sigmoid(self.leak_logit))


def _bits(mask: int) -> List[int]:
    return [r for r in range(R) if (int(mask) >> r) & 1]


# ----------------------------------------------------------------- estimators of P(E_t)
def mp_forward(g: ICGraph, P: ICParams) -> Tuple[np.ndarray, np.ndarray]:
    """Message-passing estimator.  Returns (m, logS): m[v] = P(v active in the cascade of its own
    role's sources), logS[t] = log(1 - P(E_t)).  Exact on polytree-structured inputs."""
    T = len(g)
    sp = softplus(P.rho)                                       # -log(1 - p)
    tab = np.zeros((1 << R, 2))
    for mask in range(1 << R):
        for r in _bits(mask):
            tab[mask] -= sp[r]                                 # log(1 - p_uv) per (mask, col)
    m = np.zeros(T)
    logS = np.zeros(T)
    cur = -softplus(P.leak_logit)
    for v in range(T):
        av = g.agent[v]
        L = 0.0
        c = 0.0
        if av >= 0:
            if g.src[v] >= 0:
                z = P.q_logit[g.src[v]] + (float(g.zc[v] @ P.w) if g.zc is not None and len(P.w) else 0.0)
                L -= softplus(z)
            for u, mask in zip(g.parents[v], g.masks[v]):
                au = g.agent[u]
                if au < 0:
                    continue
                col = 0 if au == av else 1
                pi = -math.expm1(tab[mask, col])
                t = math.log1p(-min(m[u] * pi, 1 - 1e-15))
                if col == 0:
                    L += t
                else:
                    c += t
        m[v] = -math.expm1(L)
        cur += c
        logS[v] = cur
    return m, logS


def _propagate(g: ICGraph, P: ICParams, upto: int, coin: Callable[[float], np.ndarray], S: int):
    """Live-edge propagation for S coin assignments at once.  Coins are requested in a fixed
    node order (leak, then per node: source coin, then per parent and relation), so the
    assignment of the coins of nodes <= t never depends on later events.
    Returns (active [S, T'], crossed_by [S, T'])."""
    T = upto + 1
    p = P.p
    active = np.zeros((S, T), bool)
    crossed = coin(P.leak).copy()
    crossed_by = np.zeros((S, T), bool)
    for v in range(T):
        av = g.agent[v]
        if av >= 0:
            act = np.zeros(S, bool)
            if g.src[v] >= 0:
                act |= coin(P.source_prob(g, v))
            for u, mask in zip(g.parents[v], g.masks[v]):
                au = g.agent[u]
                if au < 0:
                    continue
                col = 0 if au == av else 1
                live = np.zeros(S, bool)
                for r in _bits(mask):
                    live |= coin(float(p[r, col]))
                hit = active[:, u] & live
                if col == 0:
                    act |= hit
                else:
                    crossed |= hit
            active[:, v] = act
        crossed_by[:, v] = crossed
    return active, crossed_by


def mc_outcome(g: ICGraph, P: ICParams, n_samples: int = 2000, seed: int = 0) -> np.ndarray:
    """Monte Carlo estimate of P(E_t) for every t (fixed seed, identical for every execution)."""
    if len(g) == 0:
        return np.zeros(0)
    rng = np.random.default_rng(seed)
    _, crossed_by = _propagate(g, P, len(g) - 1, lambda q: rng.random(n_samples) < q, n_samples)
    return crossed_by.mean(0)


def exact_outcome(g: ICGraph, P: ICParams, upto: Optional[int] = None,
                  max_coins: int = 22) -> Tuple[np.ndarray, np.ndarray]:
    """Exact (P(E_t) for t <= upto, own-role activation marginals) by enumerating every coin
    assignment of the live-edge representation.  Only for tiny graphs (tests)."""
    upto = len(g) - 1 if upto is None else upto
    counter = [0]

    def count(q):
        counter[0] += 1
        return np.zeros(1, bool)
    _propagate(g, P, upto, count, 1)
    n = counter[0]
    if n > max_coins:
        raise ValueError(f'{n} coins exceed max_coins={max_coins}')
    A = np.asarray(list(itertools.product([False, True], repeat=n)), bool).reshape(-1, n)
    wgt = np.ones(len(A))
    k = [0]

    def coin(q):
        col = A[:, k[0]]
        wgt[:] *= np.where(col, q, 1.0 - q)
        k[0] += 1
        return col
    active, crossed_by = _propagate(g, P, upto, coin, len(A))
    return wgt @ crossed_by, wgt @ active


def simulate_ic_process(g: ICGraph, P: ICParams, upto: int, rng: np.random.Generator) -> bool:
    """ONE run of the step-wise IC process of Kempe et al. (2003) for outcome E_upto -- an
    implementation independent of :func:`_propagate`, used to verify it.  The process is run per
    origin role A (seeds: A's sources, each active with its probability); a newly active node
    gets one chance per out-edge (and relation) to activate each inactive out-neighbour; reaching
    a node of another role realizes E.  Different roles use disjoint coins (item 5)."""
    if rng.random() < P.leak:
        return True
    T = upto + 1
    p = P.p
    children: List[List[Tuple[int, int]]] = [[] for _ in range(T)]
    for v in range(T):
        for u, mask in zip(g.parents[v], g.masks[v]):
            for r in _bits(mask):
                children[u].append((v, r))
    roles = sorted({int(a) for a in g.agent[:T] if a >= 0})
    for A in roles:
        active = set()
        newly = []
        for v in range(T):
            if g.agent[v] == A and g.src[v] >= 0 and rng.random() < P.source_prob(g, v):
                active.add(v)
                newly.append(v)
        while newly:
            nxt = []
            for x in newly:
                for y, r in children[x]:
                    ay = g.agent[y]
                    if ay < 0:
                        continue
                    if ay == A:
                        if y in active:
                            continue
                        if rng.random() < p[r, 0]:
                            active.add(y)
                            nxt.append(y)
                    elif rng.random() < p[r, 1]:
                        return True
            newly = nxt
    return False


# ------------------------------------------------------------------ batched training objective
class _Batch:
    """Padded arrays of several executions for the vectorized forward-mode objective."""

    def __init__(self, graphs: Sequence[ICGraph], insts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
                 kc: int):
        B = len(graphs)
        T = max(len(g) for g in graphs)
        Pm = max([1] + [len(p) for g in graphs for p in g.parents])
        self.B, self.T, self.P, self.kc = B, T, Pm, kc
        self.agent = np.full((B, T), -1, np.int64)
        self.src = np.full((B, T), -1, np.int64)
        self.zc = np.zeros((B, T, kc))
        self.par = np.full((B, T, Pm), T, np.int64)                 # T = dummy node (m = 0)
        self.bits = np.zeros((B, T, Pm, R))
        self.kind = np.zeros((B, T, Pm), np.int8)                   # 0 ignore, 1 within, 2 cross
        ib, it, iy, iw = [], [], [], []
        for b, (g, (cut, y, w)) in enumerate(zip(graphs, insts)):
            n = len(g)
            self.agent[b, :n] = g.agent
            self.src[b, :n] = g.src
            if kc and g.zc is not None:
                self.zc[b, :n] = g.zc
            for v in range(n):
                for k, (u, mask) in enumerate(zip(g.parents[v], g.masks[v])):
                    self.par[b, v, k] = u
                    for r in _bits(mask):
                        self.bits[b, v, k, r] = 1.0
                    av, au = g.agent[v], g.agent[u]
                    if av >= 0 and au >= 0:
                        self.kind[b, v, k] = 1 if au == av else 2
            ib.append(np.full(len(cut), b))
            it.append(cut)
            iy.append(y)
            iw.append(w)
        self.ib = np.concatenate(ib)
        self.it = np.concatenate(it)
        self.iy = np.concatenate(iy)
        self.iw = np.concatenate(iw)

    def loss_grad(self, q, rho, leak, w, S: int) -> Tuple[float, np.ndarray]:
        """Weighted NLL of the batch instances and its gradient w.r.t. the full parameter vector
        phi = [q (S) | rho (R x 2, row-major) | leak | w (kc)]."""
        B, T, Pm, kc = self.B, self.T, self.P, self.kc
        nphi = S + 2 * R + 1 + kc
        i_leak, i_w = S + 2 * R, S + 2 * R + 1
        sp = softplus(rho)
        pr = sigmoid(rho)
        m = np.zeros((B, T + 1))
        g = np.zeros((B, T + 1, nphi))
        logS = np.zeros((B, T))
        dlogS = np.zeros((B, T, nphi))
        cur = np.full(B, -softplus(leak))
        dcur = np.zeros((B, nphi))
        dcur[:, i_leak] = -sigmoid(leak)
        bidx = np.arange(B)[:, None]
        rows = np.arange(B)
        for t in range(T):
            k = self.kind[:, t]
            col = (k == 2).astype(np.int64)
            bits = self.bits[:, t]
            lp = -(bits * sp.T[col]).sum(-1)                         # log(1 - pi)  [B, P]
            om = np.exp(lp)
            pi = 1.0 - om
            dlp = -bits * pr.T[col]                                  # d lp / d rho[r, col]
            dpi = np.zeros((B, Pm, nphi))
            for c in (0, 1):
                sel = (col == c)[..., None]
                dpi[..., S + c: S + 2 * R: 2] = np.where(sel, -om[..., None] * dlp, dpi[..., S + c: S + 2 * R: 2])
            u = self.par[:, t]
            mu = m[bidx, u]
            gu = g[bidx, u]
            a = np.minimum(mu * pi, 1 - 1e-12)
            da = gu * pi[..., None] + mu[..., None] * dpi
            term = np.log1p(-a)
            dterm = -da / (1.0 - a)[..., None]
            within = (k == 1)
            cross = (k == 2)
            L = (term * within).sum(1)
            dL = (dterm * within[..., None]).sum(1)
            s_idx = self.src[:, t]
            has = s_idx >= 0
            if has.any():
                z = q[np.maximum(s_idx, 0)] + (self.zc[:, t] @ w if kc else 0.0)
                L = L - np.where(has, softplus(z), 0.0)
                ds = np.where(has, -sigmoid(z), 0.0)
                dL[rows[has], s_idx[has]] += ds[has]
                if kc:
                    dL[:, i_w:] += ds[:, None] * self.zc[:, t]
            mt = -np.expm1(L)
            m[:, t] = mt
            g[:, t] = -(1.0 - mt)[:, None] * dL
            cur = cur + (term * cross).sum(1)
            dcur = dcur + (dterm * cross[..., None]).sum(1)
            logS[:, t] = cur
            dlogS[:, t] = dcur
        ls = logS[self.ib, self.it]
        Pp = np.maximum(-np.expm1(ls), 1e-300)
        y, w_ = self.iy, self.iw
        loss = float(-(w_ * (y * np.log(Pp) + (1 - y) * ls)).sum())
        dl = w_ * (y * (1.0 - Pp) / Pp - (1 - y))
        grad = (dl[:, None] * dlogS[self.ib, self.it]).sum(0)
        return loss, grad


# ------------------------------------------------------------------------------------ model
@register
class IndependentCascadeForecaster(Forecaster):
    name = 'independent_cascade'

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        super().__init__(config, content)
        c = dict(IC_DEFAULTS)
        c.update(self.config)
        if c['transmission'] not in ('relation_x_cross', 'relation'):
            raise ValueError(f"unknown transmission {c['transmission']!r}")
        if c['estimator'] not in ('mp', 'mc'):
            raise ValueError(f"unknown estimator {c['estimator']!r}")
        self.p = c
        self.uses_content = bool(c['content'])
        if self.uses_content and content is None:
            raise ValueError('content-aware Independent Cascade configuration needs a ContentEmbeddings object')
        self.source_types = tuple(c['source_types'])
        self.S = len(self.source_types)
        self.kc = int(c['content_dim']) if self.uses_content else 0
        self.pca: Optional[TrainPCA] = None
        self.theta = self.theta0()
        self.platt = Platt()
        self.stack: Optional[dict] = None

    # ---------------------------------------------------------------- parameterization
    @property
    def n_rho(self) -> int:
        return 2 * R if self.p['transmission'] == 'relation_x_cross' else R

    def theta0(self) -> np.ndarray:
        c = self.p
        return np.concatenate([np.full(self.S, float(c['init_source_logit'])),
                               np.full(self.n_rho, float(c['init_rel_logit'])),
                               [float(c['init_leak_logit'])], np.zeros(self.kc)])

    def params(self, theta: Optional[np.ndarray] = None) -> ICParams:
        th = self.theta if theta is None else theta
        S = self.S
        r = th[S:S + self.n_rho]
        rho = r.reshape(R, 2) if self.n_rho == 2 * R else np.repeat(r[:, None], 2, 1)
        return ICParams(th[:S].copy(), rho.copy(), float(th[S + self.n_rho]), th[S + self.n_rho + 1:].copy())

    def _grad_theta(self, gphi: np.ndarray) -> np.ndarray:
        S = self.S
        grho = gphi[S:S + 2 * R].reshape(R, 2)
        gr = grho.reshape(-1) if self.n_rho == 2 * R else grho.sum(1)
        return np.concatenate([gphi[:S], gr, gphi[S + 2 * R:]])

    # ---------------------------------------------------------------- graphs
    def _zc(self, ex: ObservedExecution) -> Optional[np.ndarray]:
        if not self.uses_content:
            return None
        return self.pca.transform(self.content.event_matrix(ex))

    def graph(self, ex: ObservedExecution, upto: int) -> ICGraph:
        pre = ex.prefix(upto)
        return build_ic_graph(pre.events, self.source_types, self.p['relations'], self._zc(pre))

    def objective(self, theta: np.ndarray, batches: Sequence[_Batch], W: float) -> Tuple[float, np.ndarray]:
        P = self.params(theta)
        tot = 0.0
        gphi = np.zeros(self.S + 2 * R + 1 + self.kc)
        for b in batches:
            l, gr = b.loss_grad(P.q_logit, P.rho, P.leak_logit, P.w, self.S)
            tot += l
            gphi += gr
        th0 = self.theta0()
        lam = float(self.p['l2'])
        f = tot / W + 0.5 * lam * float((theta - th0) @ (theta - th0))
        return f, self._grad_theta(gphi) / W + lam * (theta - th0)

    # ---------------------------------------------------------------- fit
    def fit(self, train: ForecastDataset, val: ForecastDataset) -> Dict[str, Any]:
        t0 = time.time()
        train, val = train.model_view(), val.model_view()
        groups = grouped_instances(train)
        if self.uses_content:
            src_types = self.source_types

            def select(ex):
                fg = FlowGraph(src_types, self.p['relations']).extend(ex.events)
                return [n.source_type is not None for n in fg.nodes]
            self.pca = fit_content_pca(training_prefixes(train.executions, train.cutoffs_by_uid()),
                                       self.content, self.kc, int(self.p['pca_max_rows']), int(self.p['seed']),
                                       select=select)
        items = []
        for uid, cut, y, w in groups:
            items.append((self.graph(train.by_uid[uid], int(cut.max())), (cut, y, w)))
        ally = np.concatenate([it[1][1] for it in items]) if items else np.zeros(0)
        allw = np.concatenate([it[1][2] for it in items]) if items else np.zeros(0)
        wt = training_weights(ally, allw, self.p['class_balance'])
        off = 0
        fixed = []
        for g, (cut, y, w) in items:
            fixed.append((g, (cut, y, wt[off:off + len(cut)])))
            off += len(cut)
        fixed.sort(key=lambda it: len(it[0]))                     # length buckets: little padding
        bs = int(self.p['batch_executions'])
        batches = [_Batch([g for g, _ in fixed[i:i + bs]], [x for _, x in fixed[i:i + bs]], self.kc)
                   for i in range(0, len(fixed), bs)]
        W = max(float(wt.sum()), 1e-300)
        bnd = float(self.p['logit_bound'])
        res = minimize(self.objective, self.theta0(), args=(batches, W), jac=True, method='L-BFGS-B',
                       bounds=[(-bnd, bnd)] * len(self.theta0()), options={'maxiter': int(self.p['max_iter'])})
        self.theta = res.x.copy()
        self.stack = None
        if self.p['stack_position']:
            self._fit_stack(train, groups, wt)
        yv, sv, uv = self._scores(val, calibrated=False)
        if self.p['calibrate'] == 'platt':
            self.platt = Platt().fit(sv, yv, execution_balanced_weights(uv))
        s_cal = self.platt(sv) if len(sv) else sv
        P = self.params()
        report = {'method': self.name, 'converged': bool(res.success), 'n_iter': int(res.nit),
                  'train_objective': float(res.fun), 'estimator': self.p['estimator'],
                  'source_prob': {s: float(sigmoid(P.q_logit[i])) for i, s in enumerate(self.source_types)},
                  'transmission_prob': {f'{FLOW_RELATIONS[r]}/{x}': float(P.p[r, j]) for r in range(R)
                                        for j, x in enumerate(('within', 'cross'))},
                  'leak': P.leak, 'content_weights': P.w.tolist(), 'platt': self.platt.state(),
                  'val_eb_auprc': float(selection_metric(yv, s_cal, uv)) if len(yv) and yv.max() > 0 else float('nan'),
                  'n_train_executions': len(items), 'wall_time_s': time.time() - t0,
                  'uses_content': self.uses_content}
        self.fit_report = report
        return report

    # ---------------------------------------------------------------- stacked variant (D-c)
    def _pos(self, ex: ObservedExecution, cutoffs) -> np.ndarray:
        from .position_control import position_features
        st = self.stack
        return position_features(ex, cutoffs, st['families'], st['topologies'], st['roles'], 'enhanced', False)

    def _stack_X(self, ex: ObservedExecution, cutoffs, p_ic: np.ndarray) -> np.ndarray:
        X = np.concatenate([logit(p_ic)[:, None], self._pos(ex, cutoffs)], 1)
        return (X - self.stack['mu']) / self.stack['sd']

    def _fit_stack(self, train: ForecastDataset, groups, wt: np.ndarray) -> None:
        from ..core.schema import ROLE_SYSTEM, ROLE_USER
        self.stack = {'families': sorted({e.context.get('task_family', '') for e in train.executions}),
                      'topologies': sorted({e.context.get('topology', '') for e in train.executions}),
                      'roles': sorted({e.role for x in train.executions for e in x.events
                                       if e.role and e.role not in (ROLE_SYSTEM, ROLE_USER)})}
        Xs, ys = [], []
        for uid, cut, y, _ in groups:
            ex = train.by_uid[uid]
            p = self._raw_cascade(ex, cut)
            Xs.append(np.concatenate([logit(p)[:, None], self._pos(ex, cut)], 1))
            ys.append(y)
        X, y = np.concatenate(Xs), np.concatenate(ys)
        mu, sd = X.mean(0), X.std(0)
        self.stack.update(mu=mu, sd=np.where(sd > 1e-8, sd, 1.0))
        coef, b = fit_logistic((X - self.stack['mu']) / self.stack['sd'], y, wt, l2=float(self.p['stack_l2']))
        self.stack.update(coef=coef, b=b)

    def _scores(self, ds: ForecastDataset, calibrated: bool = True):
        ys, ss, us = [], [], []
        for uid, cut, y, _ in grouped_instances(ds):
            s = self._raw(ds.by_uid[uid], cut)
            ys.append(y)
            ss.append(self.platt(s) if calibrated else s)
            us.extend([uid] * len(cut))
        if not ys:
            return np.zeros(0), np.zeros(0), []
        return np.concatenate(ys), np.concatenate(ss), us

    # ---------------------------------------------------------------- inference
    def _raw(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        p = self._raw_cascade(ex, cutoffs)
        if getattr(self, 'stack', None) is None or len(p) == 0:
            return p
        st = self.stack
        return sigmoid(self._stack_X(ex, list(cutoffs), p) @ st['coef'] + st['b'])

    def _raw_cascade(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        cut = np.asarray(list(cutoffs), np.int64)
        if len(cut) == 0:
            return np.zeros(0)
        tmax = int(cut.max())
        if cut.min() < 0 or tmax >= len(ex.events):
            raise IndexError('cutoffs out of range')
        g = self.graph(ex, tmax)
        if self.p['estimator'] == 'mp':
            _, logS = mp_forward(g, self.params())
            P = -np.expm1(logS)
        else:
            P = mc_outcome(g, self.params(), int(self.p['mc_samples']), int(self.p['mc_seed']))
        return P[cut]

    def score_execution(self, ex: ObservedExecution, cutoffs: Sequence[int]) -> np.ndarray:
        return self.platt(self._raw(ex, cutoffs))

    # ---------------------------------------------------------------- persistence
    def _save_state(self, path: Path) -> None:
        st = getattr(self, 'stack', None)
        write_json(path / 'state.json', {'theta': self.theta, 'platt': self.platt.state(),
                                         'stack': None if st is None else {k: (v.tolist() if hasattr(v, 'tolist') else v)
                                                                           for k, v in st.items()}})
        if self.pca is not None:
            np.savez(path / 'pca.npz', **self.pca.state())

    def _load_state(self, path: Path) -> None:
        s = read_json(path / 'state.json')
        self.theta = np.asarray(s['theta'], np.float64)
        self.platt = Platt.from_state(s['platt'])
        st = s.get('stack')
        self.stack = None if st is None else {**st, **{k: np.asarray(st[k], np.float64) for k in ('mu', 'sd', 'coef')},
                                              'b': float(st['b'])}
        if (path / 'pca.npz').exists():
            with np.load(path / 'pca.npz') as z:
                self.pca = TrainPCA.from_state({k: z[k] for k in z.files})
