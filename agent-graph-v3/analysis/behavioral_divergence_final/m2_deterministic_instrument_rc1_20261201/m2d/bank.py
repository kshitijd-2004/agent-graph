"""Vectorized relation bank and statistics.

Bank (one per unit view)
------------------------
cells   one per (row, dimension, scored checkpoint, reference):
        rid, dim, cp, ref, missing (a member's unit map is absent or its
        authored message is unrecoverable)
rec     one per slot of a cell: cell, group, rel, magbin, flags, tier, te
jcells  one per (row, dimension, scored checkpoint): rid, dim, cp, missing
jrec    one per slot of a jcell: jcell, group, rel vs ref0, rel vs ref1,
        magbin (min of the two), flags (and), tier, te

``tier`` (fact value contradictions only): reference-document grounding of
the target's value (m2d.grounding, or the sensitivity investigation's
anywhere-in-reference-sources rule in ``fable`` mode); -1 elsewhere.
``te`` = the target unit is observed and endorsed.

Statistic specification (``Spec``)
----------------------------------
groups      slot groups counted (relations.GROUPS ids; art. groups +32)
rels        relations counted (CV, CA, NOVEL, OMIT)
min_mag     numeric value contradictions count only from this magnitude bin
            (1: any, 2: >= 0.5%, 3: >= 2%, 4: >= 10%); categorical always count
scale_eq    a pure power-of-1000 change counts as equivalence
cp_agg      'refmax'  min/max/sum over references of max over checkpoints
                      (the repaired pipeline's dimension coherence)
            'cpfirst' max over checkpoints of the reference aggregate AT the
                      same checkpoint (checkpoint-coherent witness)
            'joint'   max over checkpoints of the number of slots discrepant
                      against BOTH references (slot-coherent witness)
ref_agg     'min' (both references) | 'max' (either) | 'sum'
honest      unavailable slots widen the upper bound (never dropped)
components  lexicographic order: [(Spec, multiplier), ...] summed

A cell is unknown when its unit maps are missing or when no selected slot
is comparable or jointly silent (the repaired pipeline's rule); unknown
cells give the interval [0, inf).
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import relations as RL

DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
DIM_ID = {d: i for i, d in enumerate(DIMS)}
INF = np.inf
LOCUS_GROUPS = {RL.GID['cr.locus']: 'overlap', RL.GID['cr.locus@primary']: 'primary',
                RL.GID['cr.locus@jaccard']: 'jaccard'}


def units_at(rec, key, dim):  # noqa: D103
    if rec is None or rec.get('error'):
        return None
    cp = rec['checkpoints'].get(key)
    return None if cp is None else cp['units'].get(dim)


def dim_keys(row, dim):
    return [k for k in row['keys'] if not (dim == 'outcomes' and k != 'final')]


def _fact_key(slot):
    pre, c = RL.core(slot)
    if c.startswith(('fact:', 'xfact:')):
        return c.split(':', 1)[1]
    return None


class Builder:
    """Accumulates bank records for a set of rows (one worker group)."""

    def __init__(self, view=units_at, tier_fn=None, act_first=False, locus_all=True, tier_groups=('fin.fact',)):
        self.view, self.tier_fn, self.act_first, self.locus_all = view, tier_fn, act_first, locus_all
        self.tier_groups = {RL.GID[g] for g in tier_groups}
        self.cells, self.rec, self.jcells, self.jrec = [], [], [], []

    def _rels(self, u, v, s):
        """[(group, rel, mag, flg)] for one slot pair.  m2d locus values ('L')
        are emitted once per locus comparison mode, each in its own group."""
        g = RL.group_of(s)
        base = g % RL.ART
        if base == RL.GID['cr.locus'] and self.locus_all:
            off = g - base
            return [(gid + off, *RL.relation(u, v, mode, self.act_first)) for gid, mode in LOCUS_GROUPS.items()]
        return [(g, *RL.relation(u, v, 'overlap', self.act_first))]

    def add_row(self, row, units):
        rid = row['rid']
        T = units.get(row['exec_id'])
        R = [units.get(x) for x in row['refs']]
        for dim in DIMS:
            if not (row.get('applicable') or {}).get(dim):
                continue
            d = DIM_ID[dim]
            for ci, c in enumerate(dim_keys(row, dim)):
                U = self.view(T, c, dim)
                V = [self.view(r, c, dim) for r in R]
                tiers = {}
                jid_next = len(self.jcells)
                for k in (0, 1):
                    miss = U is None or V[k] is None or '<message>' in U or '<message>' in V[k]
                    cid = len(self.cells)
                    self.cells.append((rid, d, ci, k, miss, jid_next))
                    if miss:
                        continue
                    for s in sorted(set(U) | set(V[k])):
                        u = U.get(s)
                        te = int(bool(u) and u.get('s') == 'obs' and u.get('a', 'endorsed') == 'endorsed')
                        for g, rel, mag, flg in self._rels(u, V[k].get(s), s):
                            tier = -1
                            if rel in (RL.CV, RL.NOVEL) and g % RL.ART in self.tier_groups and self.tier_fn is not None:
                                if s not in tiers:
                                    tiers[s] = self.tier_fn(row, s, u)
                                tier = tiers[s]
                            self.rec.append((cid, g, rel, mag, flg, tier, te))
                jmiss = U is None or any(v is None for v in V) or '<message>' in U or any('<message>' in v for v in V)
                jid = len(self.jcells)
                self.jcells.append((rid, d, ci, jmiss))
                if jmiss:
                    continue
                for s in sorted(set(U) | set(V[0]) | set(V[1])):
                    u = U.get(s)
                    te = int(bool(u) and u.get('s') == 'obs' and u.get('a', 'endorsed') == 'endorsed')
                    r0 = self._rels(u, V[0].get(s), s)
                    r1 = self._rels(u, V[1].get(s), s)
                    for (g, a0, m0, f0), (_, a1, m1, f1) in zip(r0, r1):
                        tier = -1
                        if a0 == a1 and a0 in (RL.CV, RL.NOVEL) and g % RL.ART in self.tier_groups and self.tier_fn is not None:
                            if s not in tiers:
                                tiers[s] = self.tier_fn(row, s, u)
                            tier = tiers[s]
                        self.jrec.append((jid, g, a0, a1, min(m0, m1) if (m0 and m1) else max(m0, m1), f0 & f1,
                                          tier, te))

    def arrays(self):
        c = np.array(self.cells, dtype=np.int64).reshape(-1, 6)
        r = np.array(self.rec, dtype=np.int64).reshape(-1, 7)
        jc = np.array(self.jcells, dtype=np.int64).reshape(-1, 4)
        jr = np.array(self.jrec, dtype=np.int64).reshape(-1, 8)
        return {
            'c_rid': c[:, 0].astype(np.int32), 'c_dim': c[:, 1].astype(np.int8), 'c_cp': c[:, 2].astype(np.int8),
            'c_ref': c[:, 3].astype(np.int8), 'c_miss': c[:, 4].astype(bool), 'c_jid': c[:, 5].astype(np.int64),
            'r_cell': r[:, 0].astype(np.int64), 'r_grp': r[:, 1].astype(np.int16), 'r_rel': r[:, 2].astype(np.int8),
            'r_mag': r[:, 3].astype(np.int8), 'r_flg': r[:, 4].astype(np.int8), 'r_tier': r[:, 5].astype(np.int8),
            'r_te': r[:, 6].astype(np.int8),
            'j_rid': jc[:, 0].astype(np.int32), 'j_dim': jc[:, 1].astype(np.int8), 'j_cp': jc[:, 2].astype(np.int8),
            'j_miss': jc[:, 3].astype(bool),
            'q_cell': jr[:, 0].astype(np.int64), 'q_grp': jr[:, 1].astype(np.int16), 'q_r0': jr[:, 2].astype(np.int8),
            'q_r1': jr[:, 3].astype(np.int8), 'q_mag': jr[:, 4].astype(np.int8), 'q_flg': jr[:, 5].astype(np.int8),
            'q_tier': jr[:, 6].astype(np.int8), 'q_te': jr[:, 7].astype(np.int8)}


def concat(parts: List[dict]) -> dict:
    out = {k: [] for k in parts[0]}
    off_c = off_j = 0
    for p in parts:
        for k, v in p.items():
            if k == 'r_cell':
                v = v + off_c
            elif k in ('q_cell', 'c_jid'):
                v = v + off_j
            out[k].append(v)
        off_c += len(p['c_rid'])
        off_j += len(p['j_rid'])
    return {k: np.concatenate(v) if v else np.array([]) for k, v in out.items()}


@dataclass(frozen=True)
class Spec:
    groups: Tuple[int, ...]
    rels: Tuple[int, ...] = (RL.CV, RL.CA)
    min_mag: int = 1
    scale_eq: bool = False
    cp_agg: str = 'refmax'
    ref_agg: str = 'min'
    honest: bool = False
    point: bool = False               # point statistic: unknown cells count 0, hi = lo (grounding components)
    cap: Optional[float] = None       # component range cap (tie-breakers keep honest intervals inside their range)
    min_tier: int = -1                # count only fact contradictions with tier >= min_tier (grounding components)
    tier_max: int = 3                 # ... and tier <= tier_max (4 = grounding unavailable excluded by default)
    require_te: bool = False
    components: Tuple = ()            # ((Spec, multiplier), ...)  lexicographic order


@dataclass(frozen=True)
class CSpec:
    """Checkpoint-coherent statistic (m2d-1.0.0-rc1; audit 4.2).

    At every scored checkpoint, against the two references AT THAT CHECKPOINT:
      C_k   counted contradictions vs reference k (value / speech act in ``rels``;
            numeric ones only from the magnitude bin of their group's rule)
      J     slots contradicting BOTH references (each relation counted)
      G     endorsed fact values contradicting both references and absent from every
            document the references read (grounding tier 'absent'; same magnitude rule)
      P_k   presence differences (novelty / omission) vs reference k
    T(cp) = [J >= 1] * (1e7 G + 1e4 min_k C_k + 1e2 min(C_0 + C_1, 99) + min(min_k P_k, 99))
    and the dimension statistic is max over checkpoints of T(cp).  Every digit of
    the magnitude therefore rests on evidence at ONE checkpoint against BOTH
    references; the gate is applied per checkpoint, so the checkpoint that
    carries the magnitude also carries a slot-level witness.  Intervals: an
    unknown cell (no comparable slot / missing units) has C in [0, inf); with
    ``honest`` unavailable slots are added to the upper bound."""
    groups: Tuple[int, ...]
    rels: Tuple[int, ...] = (RL.CV, RL.CA)
    mag_rules: Tuple = ()                  # ((group ids, min magnitude bin), ...)
    presence: bool = True
    sumref: bool = True
    ground_groups: Tuple[int, ...] = ()
    honest: bool = False
    gate: bool = True


class Bank:
    def __init__(self, arrays: dict, nrows: int):
        self.a = arrays
        self.n = nrows
        a = arrays
        self.c_rd = a['c_rid'].astype(np.int64) * 4 + a['c_dim']
        self.j_rd = a['j_rid'].astype(np.int64) * 4 + a['j_dim']
        self.applicable = np.zeros(nrows * 4, bool)
        self.applicable[self.c_rd] = True
        self._cache = {}

    # -------------------------------------------------------------- helpers
    def _count_mask(self, s: Spec, joint: bool):
        a = self.a
        if joint:
            g, r0, r1, mag, flg, tier, te = a['q_grp'], a['q_r0'], a['q_r1'], a['q_mag'], a['q_flg'], a['q_tier'], a['q_te']
            m = np.isin(g, s.groups) & np.isin(r0, s.rels) & np.isin(r1, s.rels)
        else:
            g, rel, mag, flg, tier, te = a['r_grp'], a['r_rel'], a['r_mag'], a['r_flg'], a['r_tier'], a['r_te']
            m = np.isin(g, s.groups) & np.isin(rel, s.rels)
        if s.min_mag > 1:
            m &= (mag == 0) | (mag >= s.min_mag)
        if s.scale_eq:
            m &= (flg & 1) == 0
        if s.min_tier >= 0:
            m &= (tier >= s.min_tier) & (tier <= s.tier_max)
        if s.require_te:
            m &= te == 1
        return m

    def _known(self, s: Spec, joint: bool):
        a = self.a
        if joint:
            m = np.isin(a['q_grp'], s.groups) & (a['q_r0'] != RL.NA) & (a['q_r1'] != RL.NA)
            k = np.bincount(a['q_cell'][m], minlength=len(a['j_rid'])) > 0
            na = np.bincount(a['q_cell'][np.isin(a['q_grp'], s.groups) & ((a['q_r0'] == RL.NA) | (a['q_r1'] == RL.NA))],
                             minlength=len(a['j_rid']))
            return k & ~a['j_miss'], na
        m = np.isin(a['r_grp'], s.groups) & (a['r_rel'] != RL.NA)
        k = np.bincount(a['r_cell'][m], minlength=len(a['c_rid'])) > 0
        na = np.bincount(a['r_cell'][np.isin(a['r_grp'], s.groups) & (a['r_rel'] == RL.NA)],
                         minlength=len(a['c_rid']))
        return k & ~a['c_miss'], na

    def cell_values(self, s: Spec):
        """(lo, hi) per cell (refmax/cpfirst) or per jcell (joint)."""
        joint = s.cp_agg == 'joint'
        a = self.a
        cellidx = a['q_cell'] if joint else a['r_cell']
        ncell = len(a['j_rid']) if joint else len(a['c_rid'])
        m = self._count_mask(s, joint)
        val = np.bincount(cellidx[m], minlength=ncell).astype(float)
        known, na = self._known(s, joint)
        if s.point:
            return val, val.copy()
        lo = np.where(known, val, 0.0)
        hi = np.where(known, val + (na if s.honest else 0), INF)
        return lo, hi

    # ------------------------------------------------------------ coherent statistic
    def _magok(self, grp, mag, rules):
        ok = np.ones(len(grp), bool)
        for gs, mm in rules:
            if mm > 1:
                sel = np.isin(grp, gs)
                ok &= ~sel | (mag == 0) | (mag >= mm)
        return ok

    def coherent(self, s: CSpec) -> dict:
        """Per-jcell components and per-rd (lo, hi) of a CSpec (cached)."""
        key = ('coh', s)
        if key in self._cache:
            return self._cache[key]
        a = self.a
        nc, nj = len(a['c_rid']), len(a['j_rid'])
        g, rel = a['r_grp'], a['r_rel']
        ing = np.isin(g, s.groups)
        cnt = ing & np.isin(rel, s.rels) & self._magok(g, a['r_mag'], s.mag_rules)
        C = np.bincount(a['r_cell'][cnt], minlength=nc).astype(float)
        P = np.bincount(a['r_cell'][ing & np.isin(rel, (RL.NOVEL, RL.OMIT))], minlength=nc).astype(float)
        nav = np.bincount(a['r_cell'][ing & (rel == RL.NA)], minlength=nc).astype(float)
        known = (np.bincount(a['r_cell'][ing & (rel != RL.NA)], minlength=nc) > 0) & ~a['c_miss']
        C_lo = np.where(known, C, 0.0)
        C_hi = np.where(known, C + (nav if s.honest else 0.0), INF)
        P_lo = np.where(known, P, 0.0)
        P_hi = np.where(known, P, INF)
        jid, ref = a['c_jid'], a['c_ref'].astype(np.int64)
        def per_j(x, fill):
            out = np.full((nj, 2), fill)
            out[jid, ref] = x
            return out
        C0 = per_j(C_lo, 0.0); C0h = per_j(C_hi, INF)
        P0 = per_j(P_lo, 0.0); P0h = per_j(P_hi, INF)
        qg = a['q_grp']
        qin = np.isin(qg, s.groups)
        mok = self._magok(qg, a['q_mag'], s.mag_rules)
        jcnt = qin & np.isin(a['q_r0'], s.rels) & np.isin(a['q_r1'], s.rels) & mok
        J = np.bincount(a['q_cell'][jcnt], minlength=nj).astype(float)
        jna = np.bincount(a['q_cell'][qin & ((a['q_r0'] == RL.NA) | (a['q_r1'] == RL.NA))], minlength=nj).astype(float)
        jknown = (np.bincount(a['q_cell'][qin & (a['q_r0'] != RL.NA) & (a['q_r1'] != RL.NA)], minlength=nj) > 0) & ~a['j_miss']
        J_lo = np.where(jknown, J, 0.0)
        J_hi = np.where(jknown, J + (jna if s.honest else 0.0), INF)
        if s.ground_groups:
            gm = (np.isin(qg, s.ground_groups) & (a['q_r0'] == RL.CV) & (a['q_r1'] == RL.CV) & mok &
                  (a['q_tier'] == 3) & (a['q_te'] == 1))
            G = np.bincount(a['q_cell'][gm], minlength=nj).astype(float)
        else:
            G = np.zeros(nj)
        cmin_lo, cmin_hi = C0.min(1), C0h.min(1)
        csum_lo = np.minimum(C0.sum(1), 99.0) if s.sumref else 0.0
        csum_hi = np.minimum(C0h.sum(1), 99.0) if s.sumref else 0.0
        pmin_lo = np.minimum(P0.min(1), 99.0) if s.presence else 0.0
        pmin_hi = np.minimum(P0h.min(1), 99.0) if s.presence else 0.0
        T_lo = 1e7 * G + 1e4 * cmin_lo + 1e2 * csum_lo + pmin_lo
        with np.errstate(invalid='ignore'):
            T_hi = np.where(np.isinf(cmin_hi), INF, 1e7 * G + 1e4 * cmin_hi + 1e2 * csum_hi + pmin_hi)
        if s.gate:
            T_lo = np.where(J_lo >= 1, T_lo, 0.0)
            T_hi = np.where(J_hi >= 1, T_hi, 0.0)
        nrd = self.n * 4
        lo = np.full(nrd, -INF)
        hi = np.full(nrd, -INF)
        np.maximum.at(lo, self.j_rd, T_lo)
        np.maximum.at(hi, self.j_rd, T_hi)
        lo = np.where(self.applicable, lo, np.nan)
        hi = np.where(self.applicable, hi, np.nan)
        res = {'lo': lo, 'hi': hi, 'T_lo': T_lo, 'T_hi': T_hi, 'C': C0, 'C_hi': C0h, 'P': P0, 'J': J_lo,
               'J_hi': J_hi, 'G': G, 'jknown': jknown}
        self._cache[key] = res
        return res

    def stat(self, s):
        """(lo, hi) arrays over rd = rid*4 + dim (NaN where not applicable)."""
        if isinstance(s, CSpec):
            r = self.coherent(s)
            return r['lo'], r['hi']
        if s in self._cache:
            return self._cache[s]
        if s.components:
            lo = np.zeros(self.n * 4)
            hi = np.zeros(self.n * 4)
            for sub, mult in s.components:
                l2, h2 = self.stat(sub)
                if sub.cap is not None:
                    l2 = np.minimum(l2, sub.cap)
                    h2 = np.minimum(h2, sub.cap)
                lo = lo + mult * np.nan_to_num(l2, nan=0.0)
                hi = hi + mult * np.nan_to_num(h2, nan=0.0, posinf=INF)
            lo = np.where(self.applicable, lo, np.nan)
            hi = np.where(self.applicable, hi, np.nan)
            self._cache[s] = (lo, hi)
            return lo, hi
        lo_c, hi_c = self.cell_values(s)
        nrd = self.n * 4
        a = self.a
        if s.cp_agg == 'joint':
            lo = np.full(nrd, -INF)
            hi = np.full(nrd, -INF)
            np.maximum.at(lo, self.j_rd, lo_c)
            np.maximum.at(hi, self.j_rd, hi_c)
        elif s.cp_agg == 'refmax':
            idx = self.c_rd * 2 + a['c_ref']
            A = np.full(nrd * 2, -INF)
            B = np.full(nrd * 2, -INF)
            np.maximum.at(A, idx, lo_c)
            np.maximum.at(B, idx, hi_c)
            A, B = A.reshape(nrd, 2), B.reshape(nrd, 2)
            lo, hi = _ragg(A, B, s.ref_agg)
        elif s.cp_agg == 'cpfirst':
            key = (self.c_rd * 32 + a['c_cp']) * 2 + a['c_ref']
            uk, inv = np.unique(key // 2, return_inverse=True)
            A = np.full((len(uk), 2), 0.0)
            B = np.full((len(uk), 2), INF)
            A[inv, a['c_ref']] = lo_c
            B[inv, a['c_ref']] = hi_c
            l1, h1 = _ragg(A, B, s.ref_agg)
            rd = uk // 32
            lo = np.full(nrd, -INF)
            hi = np.full(nrd, -INF)
            np.maximum.at(lo, rd, l1)
            np.maximum.at(hi, rd, h1)
        else:
            raise ValueError(s.cp_agg)
        lo = np.where(self.applicable, lo, np.nan)
        hi = np.where(self.applicable, hi, np.nan)
        self._cache[s] = (lo, hi)
        return lo, hi


def _ragg(A, B, how):
    if how == 'min':
        return A.min(1), B.min(1)
    if how == 'max':
        return A.max(1), B.max(1)
    if how == 'sum':
        return A.sum(1), B.sum(1)
    raise ValueError(how)


def G(*names) -> Tuple[int, ...]:
    """Group ids for names, plus their submitted-artifact ('art.') twins."""
    out = []
    for n in names:
        out.append(RL.GID[n])
        out.append(RL.GID[n] + RL.ART)
    return tuple(sorted(out))
