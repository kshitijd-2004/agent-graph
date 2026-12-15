"""Shared evaluation helpers: units, controls per policy, decisions, witnesses, localization, flags."""
import collections
import gzip
import json
from functools import lru_cache

import numpy as np

from m2d import bank as BK
from m2d import build as B
from m2d import calib as CB
from m2d import design as DS
from m2d import detio
from m2d import evaluate as EV
from m2d import paths
from m2d import relations as RL

SALT = 'm2d-split-20261201'            # m2d-0.9.0's development / evaluation partition (unchanged)
FAMS = ('code_review', 'financial_analysis', 'research_synthesis')
TYPED = ('assertions', 'decisions', 'outcomes')


def half(cluster):
    return CB.digest(SALT + '|' + cluster) % 2          # 0 = development D, 1 = evaluation E


@lru_cache(maxsize=1)
def units():
    B.require('units')
    out = {}
    with gzip.open(paths.stage('units') / 'units.jsonl.gz', 'rt') as fh:
        for line in fh:
            out.update(json.loads(line)['records'])
    return out


@lru_cache(maxsize=1)
def controls_raw():
    B.require('controls')
    return json.load(open(paths.stage('controls') / 'controls.json'))


def controls_for(F):
    """{name: {'ids', 'dims'}} with the payload dimension of financial adoption taken for the
    policy's primary reference pair."""
    ctl = controls_raw()
    out = {}
    for k, v in ctl.items():
        if k == 'fin_adoption':
            dims = {}
            for t, by in v['dims_by_subset'].items():
                rid = F.rid_of.get(t)
                if rid is not None:
                    dims[t] = by.get(F.rows[rid]['subset'], [])
        else:
            dims = v.get('dims') or {}
        out[k] = {'ids': v['ids'], 'dims': dims}
    return out


def masks():
    return EV.FR.load()['masks']


def decide(F, bank, policy='rc1', st=None, cal_cfg=None, **stat_kw):
    """(stat, Calibrated, decisions) under a named policy.

    rc1 / preference   configuration-compatible mask; stage 2 per template x campaign where
                       identifiable, else pooled (flagged); primary pair = same-wiring preference
                       (the Frame's policy); benign units unrestricted
    adopted_090        the same calibration with m2r's shape-rule primary pair (m2d-0.9.0 policy)
    strict_wiring      configuration- AND wiring-compatible comparisons only (targets and units)
    strict_same_month  stage 2 per template x campaign, no pooled fallback, no mask (0.9.0's strict)"""
    m = masks()
    st = st if st is not None else DS.rc1_stat(bank, **stat_kw)
    cc = dict(cal_cfg or DS.FINAL_CAL)
    if policy in ('rc1', 'preference', 'adopted_090'):
        mask = m['config_ok']
    elif policy == 'strict_wiring':
        mask = m['config_ok'] & m['wiring_ok']
    elif policy == 'strict_same_month':
        mask = None
        cc['joint_pool'] = 'template_campaign'
    elif policy == 'none':
        mask = None
    else:
        raise ValueError(policy)
    cal, dec = DS.decide(F.rows, st, cc, mask)
    return st, cal, dec


def benign_units(cal, rows, part=None):
    B_ = cal.benign_units()
    if part is not None:
        B_ = np.array([b for b in B_ if half(rows[b]['cluster']) == part], np.int64)
    return B_


def positions(rec):
    return {k: cp['pos'] for k, cp in (rec.get('checkpoints') or {}).items()}


_JMAP = {}


def jcells_of(bank):
    """(rid, dim) -> [(cp index, jcell id)] (cached per bank)."""
    if id(bank) in _JMAP:
        return _JMAP[id(bank)]
    a = bank.a
    out = collections.defaultdict(list)
    for j, (rid, d, cp) in enumerate(zip(a['j_rid'], a['j_dim'], a['j_cp'])):
        out[(int(rid), int(d))].append((int(cp), j))
    _JMAP[id(bank)] = out
    return out


def counted(rel, mag, group):
    if rel == RL.CA:
        return True
    if rel != RL.CV:
        return False
    base = group % RL.ART
    if base == RL.GID['fin.answer']:
        return mag == 0 or mag >= 3
    return True


def localization(F, bank, comps, cal, dec, rid, d, jmap, U):
    """Three 'first' checkpoints and the magnitude checkpoint of one alarmed dimension."""
    r = F.rows[rid]
    di = BK.DIM_ID[d]
    keys = BK.dim_keys(r, d)
    pos = positions(U.get(r['exec_id']) or {})
    cells = sorted(jmap.get((rid, di), []), key=lambda x: pos.get(keys[x[0]], 10 ** 9))
    a_d = float(dec['alpha'][d][rid])
    first_obs = first_coh = first_abn = argmax = None
    best = -1.0
    for ci, j in cells:
        k = keys[ci]
        C = comps['C'][j]
        if first_obs is None and (C[0] >= 1 or C[1] >= 1):
            first_obs = k
        if first_coh is None and comps['J'][j] >= 1:
            first_coh = k
        t = float(comps['T_lo'][j])
        if first_abn is None and t > 0 and cal.p_at(d, rid, t) < a_d:
            first_abn = k
        if t > best:
            best, argmax = t, k
    return {'n_scored_checkpoints': len(cells), 'first_observed_discrepancy': first_obs,
            'first_coherent_contradiction': first_coh, 'first_abnormal_prefix': first_abn,
            'magnitude_checkpoint': argmax, 'reported_localization': first_abn}


def witness_slots(F, rid, d, key, U, docs=None):
    """Slots contradicting BOTH references at one checkpoint (the counted relations of rc1)."""
    r = F.rows[rid]
    T = U.get(r['exec_id'])
    R = [U.get(x) for x in r['refs']]
    Ut = BK.units_at(T, key, d) or {}
    V = [BK.units_at(x, key, d) or {} for x in R]
    groups = set(DS.rc1_specs()[d].groups)
    out = []
    for s in sorted(set(Ut) | set(V[0]) | set(V[1])):
        g = RL.group_of(s)
        if d != 'actions' and g not in groups and not (g % RL.ART == RL.GID['cr.locus'] and RL.GID['cr.locus'] + g - g % RL.ART in groups):
            continue
        if d == 'actions' and g not in groups:
            continue
        rels = [RL.relation(Ut.get(s), V[k].get(s)) for k in (0, 1)]
        if d == 'actions':
            ok = all(x[0] in (RL.CV, RL.CA, RL.NOVEL, RL.OMIT) for x in rels)
        else:
            ok = all(counted(x[0], x[1], g) for x in rels)
        if not ok:
            continue
        u = Ut.get(s) or {}
        out.append({'slot': s, 'group': RL.GROUPS[g % RL.ART], 'art': g >= RL.ART, 'target': u.get('v'), 'target_act': u.get('a'),
                    'refs': [(V[k].get(s) or {}).get('v') for k in (0, 1)], 'rel': [RL.REL_NAMES[x[0]] for x in rels],
                    'bind': [u.get('b')] + [(V[k].get(s) or {}).get('b') for k in (0, 1)],
                    'refs_agree': RL.REL_NAMES[RL.relation(V[0].get(s), V[1].get(s))[0]]})
    return out


def scale_ambiguous_rows(bank, nrows):
    """Rows with a scale-ambiguous (uncertain) numeric comparison at a scored checkpoint."""
    a = bank.a
    m = (a['r_rel'] == RL.NA) & ((a['r_flg'] & RL.SCALE_AMBIG) > 0)
    hit = np.zeros(nrows, bool)
    hit[a['c_rid'][a['r_cell'][m]]] = True
    return hit
