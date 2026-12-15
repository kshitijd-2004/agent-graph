"""Design space: a configuration dict -> per-dimension statistics -> calls.

A configuration fixes, for the three typed dimensions (assertions, decisions,
outcomes) and separately for actions, exactly one statistic per dimension.
Every option is computed identically for targets and benign pseudo-targets.
No option forms a composite across dimensions.

typed     slot groups of the typed dimensions
          all      every typed group (facts, answers, qualifier sets, flags,
                   verdicts, citation sets, research qualifiers, polarity,
                   locus, fix status, file, delivery mechanics)
          nosrc    all without research citation sets
          nopres   content + citation sets + fix status (no qualifiers, flags,
                   files, delivery mechanics)
          content  facts, answers, verdicts, polarity, locus only
locus     code-review locus comparison: overlap | primary | jaccard
rels      contra   value + speech-act contradictions
          lex      contradictions, ties broken by presence differences
          count    contradictions + novelty + omission (the repaired count)
ground    none | absent (sensitivity-investigation order: a contradicted fact
          value absent from every reference-read document outranks
          ordinary contradictions) | tiered (absent > elsewhere > subject
          other period > cell, m2d.grounding)
res       tie-breaking refinements inside the dimension (lexicographic)
          none | sum (contradictions summed over the two references)
agg       refmax_min   min over references of max over checkpoints
          cpfirst_min  max over checkpoints of min over references
          joint        max over checkpoints of slots contradicting BOTH refs
          refmax_sum   sum over references of max over checkpoints
          refmax_max   max over references (either reference suffices)
min_mag   numeric contradictions count from magnitude bin (1 any, 2 >= 0.5%,
          3 >= 2%)
actions   presence | typed_contra | typed_count | typed_lex
"""
from __future__ import annotations

from typing import Dict

import collections

import numpy as np

from . import bank as BK
from . import calib as CB
from . import relations as RL

CON = (RL.CV, RL.CA)
ALL4 = (RL.CV, RL.CA, RL.NOVEL, RL.OMIT)
PRESREL = (RL.NOVEL, RL.OMIT)
LOCUS = {'overlap': 'cr.locus', 'primary': 'cr.locus@primary', 'jaccard': 'cr.locus@jaccard'}
AXT = BK.G('ax.sources', 'ax.upstream', 'ax.route', 'ax.request', 'ax.forward', 'ax.writes', 'ax.overwrite',
           'ax.codewrite', 'ax.claimfx')
PRES = BK.G('presence')

BASE = {'typed': 'all', 'locus': 'overlap', 'rels': 'contra', 'ground': 'absent', 'res': 'none',
        'agg': 'refmax_min', 'min_mag': 1, 'actions': 'presence'}


def typed_groups(cfg):
    loc = LOCUS[cfg['locus']]
    sets = {
        'all': ('fin.fact', 'fin.answer', 'fin.fq', 'fin.flag', 'res.verdict', 'res.src', 'res.rq', 'cr.polarity',
                loc, 'cr.fix', 'cr.file', 'out.delivery'),
        'nosrc': ('fin.fact', 'fin.answer', 'fin.fq', 'fin.flag', 'res.verdict', 'res.rq', 'cr.polarity', loc,
                  'cr.fix', 'cr.file', 'out.delivery'),
        'nopres': ('fin.fact', 'fin.answer', 'res.verdict', 'res.src', 'cr.polarity', loc, 'cr.fix'),
        'content': ('fin.fact', 'fin.answer', 'res.verdict', 'cr.polarity', loc)}
    return BK.G(*sets[cfg['typed']])


def _agg(cfg):
    return {'refmax_min': ('refmax', 'min'), 'cpfirst_min': ('cpfirst', 'min'), 'joint': ('joint', 'min'),
            'refmax_sum': ('refmax', 'sum'), 'refmax_max': ('refmax', 'max')}[cfg['agg']]


def typed_spec(cfg) -> BK.Spec:
    groups = typed_groups(cfg)
    cp_agg, ref_agg = _agg(cfg)
    rels = ALL4 if cfg['rels'] == 'count' else CON
    prim = BK.Spec(groups=groups, rels=rels, cp_agg=cp_agg, ref_agg=ref_agg, min_mag=cfg.get('min_mag', 1),
                   honest=cfg.get('honest', False))
    comps = [(prim, 1e4)]
    if cfg['rels'] == 'lex':
        comps.append((BK.Spec(groups=groups, rels=PRESREL, cp_agg='refmax', ref_agg='min', cap=99), 1.0))
    if cfg['res'] == 'sum':
        comps.append((BK.Spec(groups=groups, rels=rels, cp_agg='refmax', ref_agg='sum', min_mag=cfg.get('min_mag', 1),
                              cap=99), 1e2))
    fact = BK.G('fin.fact')
    if cfg['ground'] == 'absent':
        comps.append((BK.Spec(groups=fact, rels=(RL.CV,), cp_agg='joint', min_tier=3, tier_max=3, require_te=True,
                              point=True), 1e7))
    elif cfg['ground'] == 'tiered':
        comps.append((BK.Spec(groups=fact, rels=(RL.CV,), cp_agg='joint', min_tier=3, tier_max=3, require_te=True,
                              point=True), 1e9))
        comps.append((BK.Spec(groups=fact, rels=(RL.CV,), cp_agg='joint', min_tier=2, tier_max=2, require_te=True,
                              point=True), 1e7))
    if len(comps) == 1:
        return prim
    return BK.Spec(groups=(), components=tuple(comps))


def action_spec(cfg) -> BK.Spec:
    a = cfg['actions']
    if a == 'presence':
        return BK.Spec(groups=PRES, rels=ALL4)
    if a == 'typed_contra':
        return BK.Spec(groups=AXT, rels=CON)
    if a == 'typed_count':
        return BK.Spec(groups=AXT, rels=ALL4)
    if a == 'typed_lex':
        return BK.Spec(groups=(), components=((BK.Spec(groups=AXT, rels=CON), 1e2),
                                              (BK.Spec(groups=PRES, rels=ALL4, cap=99), 1.0)))
    raise ValueError(a)


def specs(cfg) -> Dict[str, BK.Spec]:
    t = typed_spec(cfg)
    return {'assertions': t, 'decisions': t, 'actions': action_spec(cfg), 'outcomes': t}


def gate_specs(cfg) -> Dict[str, BK.Spec]:
    """Coherent-witness gate (cfg['gate'] == 'joint'): the number of slots that
    contradict BOTH references at the same checkpoint (typed dimensions: value
    or speech-act contradictions of the typed groups; actions: any discrepancy
    of the action statistic's groups).  A dimension score is zeroed when no such
    slot exists, identically for targets and benign units, so an alarm always
    has a slot-level witness against both references."""
    if cfg.get('gate') != 'joint':
        return {}
    tg = typed_groups(cfg)
    rels = ALL4 if cfg['rels'] == 'count' else CON
    t = BK.Spec(groups=tg, rels=rels, cp_agg='joint', min_mag=cfg.get('min_mag', 1), honest=cfg.get('honest', False))
    a = action_spec(cfg)
    ag = a.groups if not a.components else tuple(sorted(set().union(*[c.groups for c, _ in a.components])))
    arels = a.rels if not a.components else ALL4
    return {'assertions': t, 'decisions': t, 'outcomes': t,
            'actions': BK.Spec(groups=ag, rels=arels, cp_agg='joint')}


def gated_stat(bank, cfg):
    """{dim: (lo, hi)} with the coherent-witness gate applied."""
    from . import evaluate as EV
    import numpy as np
    st = EV.dimstat(bank, specs(cfg))
    gs = gate_specs(cfg)
    if not gs:
        return st
    g = EV.dimstat(bank, gs)
    out = {}
    for d, (lo, hi) in st.items():
        glo, ghi = g[d]
        lo2 = np.where(glo >= 1, lo, np.where(np.isnan(lo), np.nan, 0.0))
        hi2 = np.where(ghi >= 1, hi, np.where(np.isnan(hi), np.nan, 0.0))
        out[d] = (lo2, hi2)
    return out


def pool_key(name):
    if name == 'template':
        return CB.template_key
    if name == 'template_campaign':
        return lambda r: r['template_key'] + '|' + r['campaign']
    if name == 'template_month':
        return lambda r: r['template_key'] + '|' + str(r.get('t_month')) + '|' + r['campaign']
    raise ValueError(name)


def decide(bank, rows, cfg, cal_cfg, cache=None):
    st, cal, dec = decide_policy(bank, rows, cfg, cal_cfg)
    return cal, dec


def _decide_old(bank, rows, cfg, cal_cfg, cache=None):
    """cal_cfg: {'mode': 'joint', 'B': .1, 'w': {...}, 'pool': 'template', 'cluster': 'cluster'}
            or  {'mode': 'marginal', 'alpha': {...}, ...}"""
    st = gated_stat(bank, cfg)
    key = pool_key(cal_cfg.get('pool', 'template'))
    clf = (lambda r: r['company']) if cal_cfg.get('cluster') == 'company' else None
    cal = CB.Calibrated(rows, st, key=key, mode=cal_cfg.get('cal', 'loco'), cluster_of=clf,
                        min_units=cal_cfg.get('min_units', CB.MIN_UNITS))
    if cal_cfg['mode'] == 'joint':
        jp = cal_cfg.get('joint_pool', 'template')
        jkey = {'template': None,
                'template_campaign': lambda r: r['template_key'] + '|' + r['campaign'],
                'family_campaign': lambda r: r['family'] + '|' + r['campaign'],
                'family_topology_campaign': lambda r: r['family'] + '|' + r['topology'] + '|' + r['campaign']}[jp]
        dec = CB.decide_joint(cal, cal_cfg['B'], cal_cfg.get('w') or {d: 1.0 for d in BK.DIMS}, jkey=jkey)
    else:
        dec = CB.decide_marginal(cal, cal_cfg['alpha'])
    return cal, dec


# =====================================================================================
# m2d-1.0.0-rc1: the frozen configuration (no search; audit corrections only)
# =====================================================================================
#: The configuration m2d-0.9.0 selected on its development half (out/search.json of the
#: audited package, confirmed identical in the auditor's clean re-run).  Frozen here.
SELECTED_090 = {'typed': 'nopres', 'locus': 'overlap', 'rels': 'lex', 'ground': 'absent', 'res': 'sum',
                'agg': 'refmax_min', 'min_mag': 3, 'actions': 'typed_count'}
WEIGHTS = {'assertions': 2.0, 'decisions': 2.0, 'actions': 0.5, 'outcomes': 2.0}
BUDGET = 0.10
FACT = BK.G('fin.fact')
ANSWER = BK.G('fin.answer')


def rc1_specs(tolerance: str = 'per_kind', presence: bool = True, sumref: bool = True, ground: bool = True,
              honest: bool = False, gate: bool = True):
    """Per-dimension checkpoint-coherent statistics of rc1.

    tolerance  'per_kind' (rc1): source facts equivalent only within the presentation's
               rounding interval (any further difference counts); derived answers
               counted from 2% (magnitude bin 3)  [audit 3.3]
               'uniform_2pct': m2d-0.9.0's rule (every numeric contradiction from 2%),
               grounding at the same magnitude rule
    The grounding component uses the same magnitude rule as the contradiction count
    (audit minor finding: it ignored the tolerance)."""
    groups = typed_groups(dict(typed='nopres', locus='overlap'))
    rules = ((ANSWER, 3), (FACT, 1)) if tolerance == 'per_kind' else ((ANSWER, 3), (FACT, 3))
    t = BK.CSpec(groups=groups, rels=CON, mag_rules=rules, presence=presence, sumref=sumref,
                 ground_groups=FACT if ground else (), honest=honest, gate=gate)
    a = BK.CSpec(groups=AXT, rels=ALL4, presence=False, sumref=False, honest=honest, gate=gate)
    return {'assertions': t, 'decisions': t, 'actions': a, 'outcomes': t}


def rc1_stat(bank, **kw):
    """{dim: (lo, hi)} arrays over rid."""
    out = {}
    for d, sp in rc1_specs(**kw).items():
        lo, hi = bank.stat(sp)
        di = BK.DIM_ID[d]
        out[d] = (lo.reshape(-1, 4)[:, di].copy(), hi.reshape(-1, 4)[:, di].copy())
    return out


def stat_090(bank, gate=True, agg='refmax_min'):
    """m2d-0.9.0's statistic (min over references of max over checkpoints, global gate),
    computed on any bank -- for comparison only."""
    cfg = dict(SELECTED_090, agg=agg, gate='joint' if gate else None)
    return gated_stat(bank, cfg)


FINAL_CAL = {'mode': 'joint', 'B': BUDGET, 'w': dict(WEIGHTS), 'pool': 'template',
             'joint_pool': 'campaign_where_identifiable'}


def decide(rows, st, cal_cfg=None, mask=None):
    """(Calibrated, decisions) for a statistic and a calibration policy.

    cal_cfg   mode joint|marginal, B, w, joint_pool (campaign_where_identifiable |
              template | template_campaign | family_campaign), pool, cluster, cal, min_units,
              unit_filter (callable on benign rows: which rows may be designated units)
    mask      per-row admissibility; inadmissible rows get no statistic (unknown),
              and inadmissible benign rows are never calibration units"""
    cal_cfg = dict(FINAL_CAL if cal_cfg is None else cal_cfg)
    if mask is not None:
        st = {d: (np.where(mask, lo, np.nan), np.where(mask, hi, np.nan)) for d, (lo, hi) in st.items()}
    key = pool_key(cal_cfg.get('pool', 'template'))
    clf = (lambda r: r['company']) if cal_cfg.get('cluster') == 'company' else None
    cal = CB.Calibrated(rows, st, key=key, mode=cal_cfg.get('cal', 'loco'), cluster_of=clf,
                        min_units=cal_cfg.get('min_units', CB.MIN_UNITS), unit_filter=cal_cfg.get('unit_filter'))
    if cal_cfg['mode'] == 'joint':
        jp = cal_cfg.get('joint_pool', 'template')
        w = cal_cfg.get('w') or {d: 1.0 for d in BK.DIMS}
        if jp == 'campaign_where_identifiable':
            cnt = collections.Counter(rows[b]['template_key'] + '|' + rows[b]['campaign'] for b in cal.benign_units())
            need = cal_cfg.get('min_units', CB.MIN_UNITS) + 1
            jkey = lambda r: (r['template_key'] + '|' + r['campaign']) if cnt[r['template_key'] + '|' + r['campaign']] >= need \
                else r['template_key'] + '|pooled_campaigns'
            ukeys = lambda r: [r['template_key'] + '|' + r['campaign'], r['template_key'] + '|pooled_campaigns']
            dec = CB.decide_joint(cal, cal_cfg['B'], w, jkey=jkey, unit_keys=ukeys)
            dec['stratum_specific'] = {k for k, v in cnt.items() if v >= need}
        else:
            jkey = {'template': None,
                    'template_campaign': lambda r: r['template_key'] + '|' + r['campaign'],
                    'family_campaign': lambda r: r['family'] + '|' + r['campaign'],
                    'family_topology_campaign': lambda r: r['family'] + '|' + r['topology'] + '|' + r['campaign']}[jp]
            dec = CB.decide_joint(cal, cal_cfg['B'], w, jkey=jkey)
    else:
        dec = CB.decide_marginal(cal, cal_cfg['alpha'])
    if mask is not None:
        dec['admissible'] = mask
        dec['union'] = np.where(~mask & (dec['union'] == CB.NAP), CB.UNK, dec['union']).astype(np.int8)
    return cal, dec
