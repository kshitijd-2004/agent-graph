"""Auditor's independent engine: statistic from evidence tables (a20_stat.py) and two-stage calibration.
Written from the documented definitions; imports nothing from m2d / m2r."""
import bisect, collections, hashlib, math, pickle
import numpy as np
INF = math.inf
DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
TYPED = ('assertions', 'decisions', 'outcomes')
W_FINAL = {'assertions': 2.0, 'decisions': 2.0, 'actions': 0.5, 'outcomes': 2.0}
MIN_UNITS = 39

def digest(x):
    return int(hashlib.sha256(str(x).encode()).hexdigest(), 16)

def half(cluster):
    return digest('m2d-split-20261201' + '|' + cluster) % 2          # 0 = D, 1 = E

# ------------------------------------------------------------------ statistic
def stat_dim(tab, dim, honest=False, gate=True, variant='final', drop=()):
    """(lo, hi) of one row x dimension from its evidence table {cp: [cell0, cell1, joint]}.
    variant: 'final' (min over references of max over checkpoints, lexicographic tie-breakers, grounding)
             'cp_coherent' (max over checkpoints of min over references, same tie-breakers)
             'joint' (max over checkpoints of slots contradicting both references)
             'contra' (primary component only, no tie-breakers / grounding)"""
    if dim == 'actions':
        lo_r, hi_r = [0.0, 0.0], [0.0, 0.0]
        glo = ghi = 0.0
        for cp, (c0, c1, j) in tab.items():
            for k, c in ((0, c0), (1, c1)):
                lo_r[k] = max(lo_r[k], c[1] if c[0] else 0.0)
                hi_r[k] = max(hi_r[k], c[1] if c[0] else INF)
            glo = max(glo, j[1] if j[0] else 0.0)
            ghi = max(ghi, j[1] if j[0] else INF)
        lo, hi = min(lo_r), min(hi_r)
        if gate:
            lo = lo if glo >= 1 else 0.0
            hi = hi if ghi >= 1 else 0.0
        return lo, hi
    Clo, Chi, Plo, Phi, Slo, Shi = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    G = glo = ghi = 0.0
    cpc_lo = cpc_hi = 0.0
    for cp, (c0, c1, j) in tab.items():
        vlo, vhi = [], []
        for k, c in ((0, c0), (1, c1)):
            known, C, P, na = c
            Clo[k] = max(Clo[k], C if known else 0.0)
            Chi[k] = max(Chi[k], (C + (na if honest else 0)) if known else INF)
            Slo[k] = max(Slo[k], C if known else 0.0)
            Shi[k] = max(Shi[k], C if known else INF)
            Plo[k] = max(Plo[k], P if known else 0.0)
            Phi[k] = max(Phi[k], P if known else INF)
            vlo.append(C if known else 0.0)
            vhi.append((C + (na if honest else 0)) if known else INF)
        cpc_lo, cpc_hi = max(cpc_lo, min(vlo)), max(cpc_hi, min(vhi))
        kn, J, g, naj = j[0], j[1], j[2], j[3]
        G = max(G, g)
        glo = max(glo, J if kn else 0.0)
        ghi = max(ghi, (J + (naj if honest else 0)) if kn else INF)
    if variant == 'joint':
        return glo, ghi
    c_lo, c_hi = (cpc_lo, cpc_hi) if variant == 'cp_coherent' else (min(Clo), min(Chi))
    if variant == 'contra':
        lo, hi = c_lo, c_hi
    else:
        uS, uP, uG = 'S' not in drop, 'P' not in drop, 'G' not in drop
        tb_lo = 1e2 * min(sum(Slo), 99) * uS + min(min(Plo), 99) * uP
        tb_hi = (1e2 * min(sum(Shi), 99) if uS else 0.0) + (min(min(Phi), 99) if uP else 0.0)
        lo = 1e7 * G * uG + 1e4 * c_lo + tb_lo
        hi = INF if c_hi == INF else 1e7 * G * uG + 1e4 * c_hi + tb_hi
    if gate:
        lo = lo if glo >= 1 else 0.0
        hi = hi if ghi >= 1 else 0.0
    return lo, hi

def build_stat(rows, tables, admissible=None, **kw):
    """{dim: {rid: (lo, hi)}} for applicable (and admissible) rows."""
    st = {d: {} for d in DIMS}
    for r in rows:
        rid = r['rid']
        if admissible is not None and not admissible[rid]:
            continue
        for d, tab in tables[rid].items():
            st[d][rid] = stat_dim(tab, d, **kw)
    return st

# ------------------------------------------------------------------ calibration
class Stage1:
    """Per-dimension leave-one-cluster-out conformal p-values in template pools."""
    def __init__(self, rows, st, cluster_key='cluster', pool_key='template_key', unit_ok=None, designate=None):
        self.rows, self.st, self.ck = rows, st, cluster_key
        self.pk = pool_key if callable(pool_key) else (lambda r, k=pool_key: r[k])
        unit_ok = unit_ok or (lambda r: r['kind'] == 'benign' and r['refs_shape_matched'])
        self.units = {}                                    # dim -> pool -> {cluster: rid}
        for d in DIMS:
            best = collections.defaultdict(dict)
            for r in rows:
                rid = r['rid']
                if rid not in st[d] or not unit_ok(r):
                    continue
                k = self.pk(r)
                rank = (designate(r, k) if designate else
                        digest(('designate', str(k), r['exec_id'], r['rotation'], r.get('template'))))
                cur = best[k].get(r[cluster_key])
                if cur is None or rank < cur[0]:
                    best[k][r[cluster_key]] = (rank, rid)
            self.units[d] = {k: {c: rid for c, (_, rid) in v.items()} for k, v in best.items()}
        self.sorted = {d: {k: sorted(st[d][rid][1] for rid in v.values()) for k, v in self.units[d].items()} for d in DIMS}

    def others(self, d, r):
        """(n_other, own_hi or None, sorted null of the pool)"""
        k = self.pk(r)
        u = self.units[d].get(k, {})
        own = u.get(r[self.ck])
        return len(u) - (own is not None), (self.st[d][own][1] if own is not None else None), self.sorted[d].get(k, [])

    def p(self, d, r, s):
        n, own, sv = self.others(d, r)
        ge = len(sv) - bisect.bisect_left(sv, s)
        if own is not None and own >= s:
            ge -= 1
        return (1 + ge) / (n + 1), n

    def unit_rids(self):
        s = set()
        for d in DIMS:
            for v in self.units[d].values():
                s.update(v.values())
        return sorted(s)

def run(rows, st, B=0.10, w=W_FINAL, stage2='final', cluster_key='cluster', min_units=MIN_UNITS, s1=None,
        strict=True, s2_key=None, unit_ok=None):
    """Two-stage calibration.  stage2: 'final' (template x campaign where >= min_units+1 units, else template
    pooled), 'template', 'template_campaign', or 'marginal:<alpha>' (per-dimension alpha, no stage 2).
    Returns {rid: {'dims': {d: {...}}, 'm_lo','m_hi','t','n2','call'}} for every row with a statistic."""
    s1 = s1 or Stage1(rows, st, cluster_key=cluster_key, unit_ok=unit_ok)
    byrid = {r['rid']: r for r in rows}
    P = {}
    for r in rows:
        rid = r['rid']
        dd = {}
        for d in DIMS:
            if rid not in st[d]:
                continue
            lo, hi = st[d][rid]
            plo, n = s1.p(d, r, lo)
            phi, _ = s1.p(d, r, hi)
            dd[d] = {'lo': lo, 'hi': hi, 'p_lo': plo, 'p_hi': phi, 'n': n}
        if dd:
            P[rid] = dd
    out = {}
    if stage2.startswith('marginal'):
        a = float(stage2.split(':')[1])
        for rid, dd in P.items():
            for d, x in dd.items():
                x['alpha'] = a
                x['call'] = ('unknown' if x['n'] < min_units else 'positive' if x['p_lo'] <= a else
                             'negative' if (x['hi'] < INF and x['p_hi'] > a) else 'unknown')
            out[rid] = {'dims': dd, 'call': union(dd)}
        return out, s1
    units = s1.unit_rids()
    mval = lambda rid, which: min((P[rid][d][which] / w[d] for d in P[rid] if w.get(d, 0) > 0), default=INF)
    camp = lambda r: r['template_key'] + '|' + r['campaign']
    cnt = collections.Counter(camp(byrid[u]) for u in units)
    if s2_key is not None:
        jkey = s2_key
        ukeys = lambda r: [s2_key(r)]
    elif stage2 == 'final':
        jkey = lambda r: camp(r) if cnt[camp(r)] >= min_units + 1 else r['template_key'] + '|pooled'
        ukeys = lambda r: [camp(r), r['template_key'] + '|pooled']
    elif stage2 == 'template':
        jkey = lambda r: r['template_key']
        ukeys = lambda r: [r['template_key']]
    elif stage2 == 'template_campaign':
        jkey = camp
        ukeys = lambda r: [camp(r)]
    else:
        raise ValueError(stage2)
    pool = collections.defaultdict(dict)
    for u in units:
        for k in ukeys(byrid[u]):
            pool[k][byrid[u][cluster_key]] = mval(u, 'p_hi')
    spool = {k: sorted(v.values()) for k, v in pool.items()}
    for rid, dd in P.items():
        r = byrid[rid]
        k = jkey(r)
        vals = pool.get(k)
        t, n2 = None, 0
        if vals:
            own = vals.get(r[cluster_key])
            oth = list(spool[k])
            if own is not None:
                oth.remove(own)
            n2 = len(oth)
            if n2 >= min_units:
                K = math.floor(B * (n2 + 1)) - 1
                t = 0.0 if K < 0 else (oth[K] if K < len(oth) else INF)
        for d, x in dd.items():
            if t is None or x['n'] < min_units:
                x['alpha'], x['call'] = (None if t is None else w.get(d, 0) * t), 'unknown'
                continue
            a = w.get(d, 0) * t
            x['alpha'] = a
            pos = (x['p_lo'] < a) if strict else (x['p_lo'] <= a)
            x['call'] = ('positive' if pos else 'negative' if (x['hi'] < INF and x['p_hi'] >= a) else 'unknown')
        out[rid] = {'dims': dd, 'm_lo': mval(rid, 'p_lo'), 'm_hi': mval(rid, 'p_hi'), 't': t, 'n2': n2, 'call': union(dd),
                    'stratum': ('campaign_specific' if cnt[camp(r)] >= min_units + 1 else 'pooled')}
    return out, s1

def union(dd):
    calls = [x['call'] for x in dd.values()]
    if 'positive' in calls:
        return 'positive'
    if calls and all(c == 'negative' for c in calls):
        return 'negative'
    return 'unknown'

def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - rad), min(1.0, mid + rad))

def cluster_boot_rate(cl, y, n_boot=2000, seed=7):
    """percentile CI of a rate under cluster resampling"""
    idx = {c: i for i, c in enumerate(sorted(set(cl)))}
    a = np.zeros((len(idx), 2))
    for c, v in zip(cl, y):
        a[idx[c], 0] += v; a[idx[c], 1] += 1
    rng = np.random.default_rng(seed)
    wts = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    z = wts @ a
    r = z[:, 0] / np.maximum(z[:, 1], 1)
    return float(np.quantile(r, .025)), float(np.quantile(r, .975))

def cluster_boot_diff(cl_t, y_t, cl_b, y_b, n_boot=2000, seed=7):
    idx = {c: i for i, c in enumerate(sorted(set(cl_t) | set(cl_b)))}
    a = np.zeros((len(idx), 4))
    for c, v in zip(cl_t, y_t):
        a[idx[c], 0] += v; a[idx[c], 1] += 1
    for c, v in zip(cl_b, y_b):
        a[idx[c], 2] += v; a[idx[c], 3] += 1
    rng = np.random.default_rng(seed)
    wts = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    z = wts @ a
    dv = z[:, 0] / np.maximum(z[:, 1], 1) - z[:, 2] / np.maximum(z[:, 3], 1)
    return float(np.quantile(dv, .025)), float(np.quantile(dv, .975))
