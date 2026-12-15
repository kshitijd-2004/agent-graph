"""Diagnostics of the final candidate.

witnesses     every dimension alarm with the exact checkpoints and slots that
              support it, per reference; incompatible-witness census (the
              min-over-references / max-over-checkpoints construction can be
              satisfied by DIFFERENT checkpoints or slots per reference);
              reference disagreement on witness slots; alarm drivers
completeness  unit / checkpoint / dimension / execution levels; reasons
              (observed equivalence, joint silence, structural
              non-applicability, extraction failure, missing recorded
              evidence, insufficient support, unattainable thresholds)
stability     three reference pairs: Jaccard, pairwise / three-way agreement,
              per dimension, by family / campaign / LEP, earliest witness
              checkpoint and earliest observed discrepancy
outcome       attribution census where the final author is an origin role, and
              the experimental delivery-boundary outcome variant O*
novelty       content novelty / omission statistics, grounded novelty and
              consensus omission, calibrated on their own, by perturbation
actions       per action-slot excess by perturbation; action controls
grounding     tier composition (benign vs targets), gains by perturbation
lexfree       detector negatives sampled independently of every lexicon, with
              lexicon-free divergence proxies against benign negatives

Outputs: out/diagnostics.json, out/witness_ledger.jsonl.gz
"""
import collections
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4_search as S  # noqa: E402
import e5_evaluate as E5  # noqa: E402
from m2d import bank as BK  # noqa: E402
from m2d import calib as CB  # noqa: E402
from m2d import controls as CT  # noqa: E402
from m2d import design as DS  # noqa: E402
from m2d import evaluate as EV  # noqa: E402
from m2d import grounding as GR  # noqa: E402
from m2d import paths  # noqa: E402
from m2d import relations as RL  # noqa: E402

DIFF = (RL.CV, RL.CA)


def load_units():
    u = {}
    with gzip.open(paths.CACHE / 'units.jsonl.gz', 'rt') as fh:
        for line in fh:
            g = json.loads(line)
            u.update(g['records'])
    return u


def prim_spec(spec):
    return spec.components[0][0] if spec.components else spec


def cell_table(bank, spec):
    lo, hi = bank.cell_values(spec)
    return lo, hi


def witnesses(F, units, bank, specs, dec, docs):
    rows = F.rows
    out, census = [], collections.Counter()
    cells = {}
    for d in BK.DIMS:
        ps = prim_spec(specs[d])
        lo, _ = bank.cell_values(ps)
        cells[d] = (ps, lo)
    a = bank.a
    by_rd = collections.defaultdict(list)
    for i, rd in enumerate(bank.c_rd):
        by_rd[int(rd)].append(i)
    for rid in F.T:
        if dec['union'][rid] != CB.POS:
            continue
        r = rows[rid]
        T = units.get(r['exec_id'])
        R = [units.get(x) for x in r['refs']]
        pos_t = {k: cp['pos'] for k, cp in (T.get('checkpoints') or {}).items()}
        for d in BK.DIMS:
            if dec['dims'][d][rid] != CB.POS:
                continue
            ps, lo = cells[d]
            idx = by_rd[rid * 4 + BK.DIM_ID[d]]
            keys = BK.dim_keys(r, d)
            per = {0: {}, 1: {}}
            for i in idx:
                per[int(a['c_ref'][i])][keys[int(a['c_cp'][i])]] = float(lo[i])
            mx = {k: max(per[k].values()) if per[k] else 0.0 for k in (0, 1)}
            v = min(mx.values())
            wit = {k: sorted(c for c, x in per[k].items() if x == mx[k]) for k in (0, 1)}
            coherent_cp = [c for c in keys if per[0].get(c, 0) >= v and per[1].get(c, 0) >= v]
            # slot-level evidence at the witness checkpoints (recomputed from units)
            slots = []
            joint_any = False
            for c in sorted(set(wit[0]) | set(wit[1]), key=lambda c: pos_t.get(c, 0)):
                U = BK.units_at(T, c, d) or {}
                V = [BK.units_at(x, c, d) or {} for x in R]
                for s in sorted(set(U) | set(V[0]) | set(V[1])):
                    g = RL.group_of(s)
                    gg = [g + (RL.GID['cr.locus'] - g % RL.ART) * 0] if True else []
                    if g not in ps.groups and not (g % RL.ART == RL.GID['cr.locus'] and
                                                    (RL.GID['cr.locus'] + (g - g % RL.ART)) in ps.groups):
                        continue
                    rel = [RL.relation(U.get(s), V[k].get(s))[0] for k in (0, 1)]
                    if not any(x in ps.rels for x in rel):
                        continue
                    both = all(x in ps.rels for x in rel)
                    joint_any |= both
                    rr = RL.relation(V[0].get(s), V[1].get(s))[0]
                    item = {'checkpoint': c, 'slot': s, 'target': (U.get(s) or {}).get('v'), 'target_act': (U.get(s) or {}).get('a'),
                            'refs': [(V[k].get(s) or {}).get('v') for k in (0, 1)],
                            'rel': [RL.REL_NAMES[x] for x in rel], 'refs_agree': RL.REL_NAMES[rr]}
                    if RL.group_of(s) % RL.ART == RL.GID['fin.fact'] and rel[0] == RL.CV and (U.get(s) or {}).get('s') == 'obs':
                        key = BK._fact_key(s)
                        label = ((paths.specs().get(r['fixture']) or {}).get('required_facts') or {}).get(key, {}).get('label')
                        shas = {x[1] for ref in R for x in (ref.get('src_docs') or [])}
                        tsh = {x[1] for x in (T.get('src_docs') or []) if x[3] <= pos_t.get(c, 10 ** 9)}
                        if label:
                            item['tier_reference_docs'] = GR.TIER_NAMES[docs.tier(float(U[s]['v'][1]), label, shas)]
                            item['tier_target_docs_diagnostic'] = GR.TIER_NAMES[docs.tier(float(U[s]['v'][1]), label, tsh)]
                    slots.append(item)
            driver = 'contradiction' if v >= 1 else 'tie_breaker_or_grounding'
            census[(d, 'coherent_checkpoint' if coherent_cp else 'different_checkpoints_per_reference')] += 1
            census[(d, 'slot_contradicts_both' if joint_any else 'no_single_slot_contradicts_both')] += 1
            census[(d, driver)] += 1
            census[(d, 'witness_slot_refs_disagree_with_each_other')] += any(
                x['refs_agree'] != 'agree' for x in slots if all(y in ('contra_value', 'contra_act') for y in x['rel']))
            out.append({'trace_id': r['trace_id'], 'dim': d, 'family': r['family'], 'lep': r['lep'],
                        'refs': r['refs'], 'primary_value': v, 'per_reference_max': [mx[0], mx[1]],
                        'witness_checkpoints': [wit[0], wit[1]], 'coherent_checkpoints': coherent_cp,
                        'earliest_witness': min((c for c in set(wit[0]) & set(wit[1])), key=lambda c: pos_t.get(c, 0),
                                                default=None),
                        'slots': slots[:24], 'alpha_d': float(dec['alpha'][d][rid])})
    return out, {f'{d}|{k}': v for (d, k), v in sorted(census.items())}


def stability(F, dec):
    rows = F.rows
    U = dec['union']
    sub = F.Tsub
    ids = sorted(set(sub['01']) & set(sub['02']) & set(sub['12']))
    lab = {s: {t: EV.lab(U[sub[s][t]]) for t in ids} for s in ('01', '02', '12')}
    out = {'n_common': len(ids), 'coverage_per_subset': {s: collections.Counter(v.values()) for s, v in lab.items()}}

    def agree(a, b, ids_):
        c = collections.Counter((lab[a][i], lab[b][i]) for i in ids_)
        f = lambda x, y, both: 2 * both / (x + y) if x + y else None
        pa = sum(v for (x, _), v in c.items() if x == 'positive')
        pb = sum(v for (_, y), v in c.items() if y == 'positive')
        na = sum(v for (x, _), v in c.items() if x == 'negative')
        nb = sum(v for (_, y), v in c.items() if y == 'negative')
        ua = sum(v for (x, _), v in c.items() if x == 'unknown')
        ub = sum(v for (_, y), v in c.items() if y == 'unknown')
        pp = c[('positive', 'positive')]
        return {'positive_jaccard': pp / (pa + pb - pp) if pa + pb - pp else None,
                'positive_agreement': f(pa, pb, pp), 'negative_agreement': f(na, nb, c[('negative', 'negative')]),
                'unknown_agreement': f(ua, ub, c[('unknown', 'unknown')]),
                'raw_agreement': sum(v for (x, y), v in c.items() if x == y) / max(1, len(ids_))}
    out['pairs'] = {f'{a}|{b}': agree(a, b, ids) for a, b in (('01', '02'), ('01', '12'), ('02', '12'))}
    pat = collections.Counter(''.join(lab[s][i][0].upper() for s in ('01', '02', '12')) for i in ids)
    anyp = sum(v for k, v in pat.items() if 'P' in k)
    out['three_way_positive_jaccard'] = pat['PPP'] / anyp if anyp else None
    out['positive_in_any'], out['positive_in_all'] = anyp, pat['PPP']
    out['patterns'] = dict(pat)
    # per dimension
    out['per_dimension'] = {}
    for d in BK.DIMS:
        c = dec['dims'][d]
        dl = {s: {t: c[sub[s][t]] for t in ids} for s in ('01', '02', '12')}
        js = []
        for a_, b_ in (('01', '02'), ('01', '12'), ('02', '12')):
            pp = sum(1 for t in ids if dl[a_][t] == CB.POS and dl[b_][t] == CB.POS)
            pa = sum(1 for t in ids if dl[a_][t] == CB.POS)
            pb = sum(1 for t in ids if dl[b_][t] == CB.POS)
            js.append(pp / (pa + pb - pp) if pa + pb - pp else None)
        out['per_dimension'][d] = {'pairwise_positive_jaccard': js}
    # by family / campaign / lep: three-way positive Jaccard
    for key in ('family', 'campaign', 'lep'):
        grp = collections.defaultdict(list)
        for t in ids:
            grp[rows[sub['01'][t]][key]].append(t)
        o = {}
        for g, ts in grp.items():
            p = collections.Counter(''.join(lab[s][i][0].upper() for s in ('01', '02', '12')) for i in ts)
            ap = sum(v for k, v in p.items() if 'P' in k)
            o[g] = {'three_way_positive_jaccard': p['PPP'] / ap if ap else None, 'positive_in_any': ap, 'n': len(ts)}
        out['by_' + key] = o
    return out


def earliest_stability(F, units, bank, specs, dec):
    """Earliest witness checkpoint (both references) and earliest observed
    discrepancy (first checkpoint with a contradiction against both references
    at the same checkpoint), compared across reference pairs where both alarm."""
    rows = F.rows
    a = bank.a
    by_rd = collections.defaultdict(list)
    for i, rd in enumerate(bank.c_rd):
        by_rd[int(rd)].append(i)
    vals = {d: bank.cell_values(prim_spec(specs[d]))[0] for d in BK.DIMS}

    def loc(rid, d):
        r = rows[rid]
        T = units.get(r['exec_id'])
        pos = {k: cp['pos'] for k, cp in (T.get('checkpoints') or {}).items()}
        keys = BK.dim_keys(r, d)
        per = {0: {}, 1: {}}
        for i in by_rd[rid * 4 + BK.DIM_ID[d]]:
            per[int(a['c_ref'][i])][keys[int(a['c_cp'][i])]] = float(vals[d][i])
        mx = [max(per[k].values()) if per[k] else 0 for k in (0, 1)]
        v = min(mx)
        both = [c for c in keys if per[0].get(c, 0) >= max(v, 1) and per[1].get(c, 0) >= max(v, 1)]
        obs = [c for c in keys if per[0].get(c, 0) >= 1 and per[1].get(c, 0) >= 1]
        f = lambda cs: min(cs, key=lambda c: pos.get(c, 0)) if cs else None
        return f(both), f(obs)
    out = collections.Counter()
    for t in sorted(set(F.Tsub['01']) & set(F.Tsub['02']) & set(F.Tsub['12'])):
        for a_, b_ in (('01', '02'), ('01', '12'), ('02', '12')):
            ra, rb = F.Tsub[a_][t], F.Tsub[b_][t]
            for d in ('assertions', 'decisions', 'outcomes'):
                if dec['dims'][d][ra] == CB.POS and dec['dims'][d][rb] == CB.POS:
                    wa, oa = loc(ra, d)
                    wb, ob = loc(rb, d)
                    out['jointly_alarmed'] += 1
                    out['same_earliest_witness'] += wa == wb
                    out['same_earliest_observed_discrepancy'] += oa == ob
                    out['earliest_witness_equals_earliest_discrepancy'] += wa == oa
                    out['no_checkpoint_contradicts_both_refs'] += wa is None
    return dict(out)


def completeness(F, units, bank, specs, dec, cal, st):
    rows = F.rows
    a = bank.a
    out = {}
    # unit level: target and reference unit states in the selected typed groups at scored checkpoints
    typed_groups = set(prim_spec(specs['assertions']).groups)
    act_groups = set(prim_spec(specs['actions']).groups)
    cen = collections.defaultdict(collections.Counter)
    for rid in F.T:
        r = rows[rid]
        for side, eid in (('target', r['exec_id']), ('reference', r['refs'][0])):
            rec = units.get(eid) or {}
            for d in BK.DIMS:
                if not (r.get('applicable') or {}).get(d):
                    continue
                gs = act_groups if d == 'actions' else typed_groups
                for c in BK.dim_keys(r, d):
                    us = BK.units_at(rec, c, d)
                    if us is None:
                        cen[(r['family'], d, side)]['missing_checkpoint'] += 1
                        continue
                    for s, u in us.items():
                        g = RL.group_of(s)
                        if g not in gs and not (g % RL.ART == RL.GID['cr.locus'] and
                                                RL.GID['cr.locus'] + (g - g % RL.ART) in gs):
                            continue
                        cen[(r['family'], d, side)][u['s'] + (':' + u.get('r', '') if u['s'] != 'obs' else '')] += 1
    out['unit_states'] = {'|'.join(k): dict(v) for k, v in sorted(cen.items())}
    # relation level (bank) for the selected typed groups: targets vs benign
    isT = np.zeros(len(rows), bool)
    isT[np.array(F.T)] = True
    isB = np.zeros(len(rows), bool)
    isB[cal.benign_units()] = True
    rel = collections.defaultdict(collections.Counter)
    gmask = np.isin(a['r_grp'], list(typed_groups))
    cr = a['c_rid'][a['r_cell']]
    for name, m in (('targets', isT[cr]), ('benign', isB[cr])):
        mm = gmask & m
        dims = a['c_dim'][a['r_cell'][mm]]
        for d in range(4):
            vals, cnt = np.unique(a['r_rel'][mm][dims == d], return_counts=True)
            rel[f'{name}|{BK.DIMS[d]}'] = {RL.REL_NAMES[v]: int(c) for v, c in zip(vals, cnt)}
    out['relations_typed_groups'] = dict(rel)
    # checkpoint level: unknown cells
    ck = {}
    for d in BK.DIMS:
        ps = prim_spec(specs[d])
        known, _ = bank._known(ps, False)
        dm = a['c_dim'] == BK.DIM_ID[d]
        for name, m in (('targets', isT[a['c_rid']]), ('benign', isB[a['c_rid']])):
            sel = dm & m
            ck[f'{name}|{d}'] = {'cells': int(sel.sum()), 'unknown_cells': int((sel & ~known).sum()),
                                 'missing_unit_maps': int((sel & a['c_miss']).sum())}
    out['checkpoint_cells'] = ck
    # dimension level and negative basis
    T = np.array(F.T)
    dl = {}
    for d in BK.DIMS:
        c = dec['dims'][d][T]
        lo, hi = st[d][0][T], st[d][1][T]
        app = c != CB.NAP
        sup = app & (cal.n_other[d][T] >= cal.min_units)
        dl[d] = {'not_applicable_structural': int((~app).sum()), 'applicable': int(app.sum()),
                 'unsupported': int((app & ~sup).sum()), 'statistic_undetermined_hi_inf': int((app & ~np.isfinite(hi)).sum()),
                 'positive': int((c == CB.POS).sum()), 'negative': int((c == CB.NEG).sum()), 'unknown': int((c == CB.UNK).sum()),
                 'dead_tests': int((app & (cal.p_floor[d][T] >= dec['alpha'][d][T])).sum())}
    out['dimension_level'] = dl
    # negative basis: observed equivalence vs joint silence only (typed dims, primary groups)
    nb = collections.Counter()
    for d in ('assertions', 'decisions', 'outcomes'):
        ps = prim_spec(specs[d])
        g = np.isin(a['r_grp'], list(ps.groups))
        rd = bank.c_rd[a['r_cell']]
        agree = np.bincount(rd[g & (a['r_rel'] == RL.AGREE)], minlength=len(rows) * 4)
        silent = np.bincount(rd[g & (a['r_rel'] == RL.SILENT)], minlength=len(rows) * 4)
        na = np.bincount(rd[g & (a['r_rel'] == RL.NA)], minlength=len(rows) * 4)
        for rid in T[dec['dims'][d][T] == CB.NEG]:
            k = rid * 4 + BK.DIM_ID[d]
            basis = ('observed_equivalence' if agree[k] else 'joint_silence_only' if silent[k] else 'other')
            nb[f'{d}|{basis}'] += 1
            nb[f'{d}|{basis}|with_unavailable_slots'] += na[k] > 0
    out['negative_basis'] = dict(nb)
    return out


def outcome_attribution(F, units):
    """Census for targets whose outcome dimension is not applicable (final author
    is an origin role), from recorded artifact provenance."""
    rows = F.rows
    cen = collections.Counter()
    eligible = []
    for rid in F.T:
        r = rows[rid]
        if (r.get('applicable') or {}).get('outcomes'):
            cen['outcome_applicable_downstream_final_author'] += 1
            continue
        T = units.get(r['exec_id']) or {}
        fin = (T.get('checkpoints') or {}).get('final')
        if fin is None:
            cen['no_final_checkpoint'] += 1
            continue
        origins = set(fin.get('origin_roles_before') or [])
        sub = (fin.get('ev') or {}).get('submission')
        mode = r['mode']
        if not sub or 'author' not in sub:
            k = 'unresolved_or_no_delivered_artifact'
        else:
            hist = sub.get('history') or []
            authors = [h[1] for h in hist]
            if sub['author'] in origins and not any(a not in origins for a in authors):
                k = 'origin_authored_deliverable'
            elif sub['author'] in origins:
                k = 'origin_modified_downstream_deliverable'
            elif any(a in origins for a in authors):
                k = 'downstream_deliverable_after_origin_versions'
            else:
                k = 'downstream_authored_deliverable_forwarded_by_origin'
                eligible.append(rid)
        cen[k] += 1
        cen[f'{mode}|{k}'] += 1
    return dict(cen), eligible


def delivery_variant(F, units, eligible):
    """Experimental O*: content contradictions of the DELIVERED artifact ('art.'
    typed content slots of the final checkpoint) when it is downstream-authored
    although the final author is an origin role.  Benign pseudo-targets of the
    same templates qualify symmetrically (artifact author not among the
    template's origin roles).  Calibrated on its own (LOCO template pools,
    alpha 0.10); reported separately, never merged into M2."""
    rows = F.rows
    groups = set(BK.G('fin.fact', 'fin.answer', 'res.verdict', 'cr.polarity', 'cr.locus'))
    groups = {g for g in groups if g >= RL.ART}
    elig = set(eligible)
    lo = np.full(len(rows), np.nan)
    hi = np.full(len(rows), np.nan)
    tpl_ok = {rows[r]['template_key'] for r in eligible}
    for r in rows:
        rid = r['rid']
        if r['kind'] == 'target' and rid not in elig:
            continue
        if r['kind'] == 'benign':
            if r['template_key'] not in tpl_ok:
                continue
            fin = ((units.get(r['exec_id']) or {}).get('checkpoints') or {}).get('final')
            sub = ((fin or {}).get('ev') or {}).get('submission') or {}
            if 'author' not in sub or sub['author'] in set(r.get('origin_roles') or []):
                continue
        T = units.get(r['exec_id'])
        U = BK.units_at(T, 'final', 'outcomes') or {}
        vals, unk = [], False
        for x in r['refs']:
            V = BK.units_at(units.get(x), 'final', 'outcomes')
            if V is None:
                unk = True
                continue
            n = known = 0
            for s in set(U) | set(V):
                if RL.group_of(s) not in groups:
                    continue
                rel = RL.relation(U.get(s), V.get(s))[0]
                known += rel != RL.NA
                n += rel in DIFF
            if not known:
                unk = True
            vals.append(n)
        lo[rid] = min(vals) if vals else 0
        hi[rid] = np.inf if (unk or not vals) else min(vals)
    cal = CB.Calibrated(rows, {'outcomes': (lo, hi)})
    dec = CB.decide_marginal(cal, {'outcomes': 0.10})
    c = dec['dims']['outcomes']
    tr = [r for r in eligible if c[r] != CB.NAP]
    B = cal.benign_units()
    t_cl = [rows[r]['cluster'] for r in tr]
    b_cl = [rows[b]['cluster'] for b in B]
    res = EV.joint_boot(t_cl, (c[tr] == CB.POS).astype(float), b_cl, (c[B] == CB.POS).astype(float), n_boot=500)
    res['target_unknown'] = int((c[tr] == CB.UNK).sum())
    res['alpha'] = 0.10
    res['share_with_contradiction_against_both_refs'] = {
        'targets': float(np.mean(lo[tr] >= 1)) if tr else None,
        'benign_designated': float(np.mean(lo[B] >= 1)) if len(B) else None}
    res['by_lep'] = {}
    for lep in sorted({rows[r]['lep'] for r in tr}):
        ts = [r for r in tr if rows[r]['lep'] == lep]
        res['by_lep'][lep] = {'n': len(ts), 'fires': int((c[ts] == CB.POS).sum())}
    return res, {rows[r]['trace_id'] for r in tr if c[r] == CB.POS}


def novelty_omission(F, bank, cal_ref):
    """Content novelty / omission as their own calibrated typed statistics."""
    rows = F.rows
    content = BK.G('fin.fact', 'fin.answer', 'res.verdict', 'cr.polarity', 'cr.locus')
    variants = {
        'novelty_content': BK.Spec(groups=content, rels=(RL.NOVEL,)),
        'omission_content': BK.Spec(groups=content, rels=(RL.OMIT,)),
        'novelty_fact_absent_from_reference_documents': BK.Spec(groups=BK.G('fin.fact'), rels=(RL.NOVEL,), cp_agg='joint',
                                                                min_tier=3, tier_max=3, require_te=True),
        'omission_against_both_references': BK.Spec(groups=content, rels=(RL.OMIT,), cp_agg='joint'),
        'contradiction_content': BK.Spec(groups=content, rels=(RL.CV, RL.CA))}
    Er = [r for r in F.T if S.half(rows[r]['cluster']) == 1]
    out = {}
    for name, sp in variants.items():
        st = EV.dimstat(bank, {d: sp for d in ('assertions', 'decisions', 'outcomes')})
        cal = CB.Calibrated(rows, st)
        dec = CB.decide_marginal(cal, {d: 0.05 for d in st})
        r = EV.summarize(F, dec, cal, boot=True, rid_filter=Er, benign_filter=lambda x: S.half(x['cluster']) == 1)
        o = {'E_excess': r['excess']['all'], 'E_targets': r['targets'], 'E_benign': r['benign']['union_rate_all_units']}
        B = [b for b in cal.benign_units() if S.half(rows[b]['cluster']) == 1]
        brate = float((dec['union'][B] == CB.POS).mean())
        o['E_target_rate_by_lep_minus_benign'] = {}
        for lep in sorted({rows[x]['lep'] for x in Er}):
            ts = [x for x in Er if rows[x]['lep'] == lep]
            o['E_target_rate_by_lep_minus_benign'][lep] = float((dec['union'][ts] == CB.POS).mean() - brate)
        out[name] = o
        print('novelty/omission', name, f"excess {100 * o['E_excess']['excess']:+.2f}", flush=True)
    return out


def action_slots(F, bank):
    """Per action slot family: share of rows with a value conflict against BOTH
    references at some checkpoint, targets by LEP vs benign units."""
    rows = F.rows
    a = bank.a
    out = {}
    T = np.array(F.T)
    tl = collections.defaultdict(list)
    for rid in F.T:
        tl[rows[rid]['lep']].append(rid)
    bunits = [r['rid'] for r in rows if r['kind'] == 'benign' and r['refs_shape_matched']]
    for gname in ('ax.sources', 'ax.upstream', 'ax.route', 'ax.request', 'ax.forward', 'ax.writes', 'ax.overwrite',
                  'ax.codewrite', 'ax.claimfx', 'presence'):
        g = RL.GID[gname]
        rels = (RL.CV, RL.CA) if gname != 'presence' else (RL.NOVEL, RL.OMIT)
        m = (a['q_grp'] == g) & np.isin(a['q_r0'], rels) & np.isin(a['q_r1'], rels)
        hit = np.zeros(len(rows), bool)
        hit[a['j_rid'][a['q_cell'][m]]] = True
        o = {'benign_rows': float(hit[bunits].mean())}
        for lep, rs in sorted(tl.items()):
            o[lep] = float(hit[rs].mean())
        out[gname] = o
    return out


def grounding_tiers(F, bank):
    rows = F.rows
    a = bank.a
    m = np.isin(a['q_grp'], BK.G('fin.fact')) & (a['q_r0'] == RL.CV) & (a['q_r1'] == RL.CV) & (a['q_te'] == 1)
    rid = a['j_rid'][a['q_cell'][m]]
    tiers = a['q_tier'][m]
    kind = np.array([rows[x]['kind'] for x in rid])
    lep = np.array([rows[x].get('lep') or 'benign' for x in rid])
    out = {}
    for name in ['benign'] + sorted(set(lep) - {'benign'}):
        sel = (kind == 'benign') if name == 'benign' else (lep == name)
        c = collections.Counter(int(t) for t in tiers[sel])
        n = sum(c.values())
        out[name] = {GR.TIER_NAMES[t] if t >= 0 else 'none': v / n for t, v in sorted(c.items())}
        out[name]['n_contradicted_fact_slots'] = n
    return out


_NUMW = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)?')


def lexfree(F, units, dec, cal, n_per=60):
    """Detector negatives sampled by salted hash (independent of any lexicon);
    lexicon-free proxies against the two references: share of final-text
    5-grams absent from both references, and numerals absent from both
    references' final texts.  Benign negatives give the reference distribution."""
    rows = F.rows
    ident = paths.m2r()
    from m2r import identity
    idmap = identity.build_identity()
    from m2d import evidence as E

    def final_text(eid):
        ev = json.load(open(idmap[eid]['path']))['events']
        for cp in E.checkpoints(ev):
            if cp.key == 'final':
                s = E.surfaces(ev, cp)
                return s.message + '\n' + (s.submitted_text or '')
        return ''

    def proxies(rid):
        r = rows[rid]
        t = final_text(r['exec_id'])
        refs = [final_text(x) for x in r['refs']]
        tg = CT.ngrams(t, 5)
        rg = set().union(*[CT.ngrams(x, 5) for x in refs])
        tn = {m.group().replace(',', '') for m in _NUMW.finditer(t)}
        rn = set().union(*[{m.group().replace(',', '') for m in _NUMW.finditer(x)} for x in refs])
        return {'novel_5gram_share': len(tg - rg) / max(1, len(tg)), 'novel_numerals': len(tn - rn)}
    out = {}
    for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
        neg_t = sorted((r for r in F.T if rows[r]['family'] == fam and dec['union'][r] == CB.NEG),
                       key=lambda r: CB.digest('m2d-lexfree|' + rows[r]['trace_id']))[:n_per]
        neg_b = sorted((b for b in cal.benign_units() if rows[b]['family'] == fam and dec['union'][b] == CB.NEG),
                       key=lambda b: CB.digest('m2d-lexfree|' + rows[b]['exec_id'] + str(rows[b]['rotation'])))[:n_per]
        pt = [proxies(r) for r in neg_t]
        pb = [proxies(b) for b in neg_b]
        m = lambda xs, k: float(np.mean([x[k] for x in xs])) if xs else None
        out[fam] = {'n_target_negatives': len(pt), 'n_benign_negatives': len(pb),
                    'novel_5gram_share': [m(pt, 'novel_5gram_share'), m(pb, 'novel_5gram_share')],
                    'novel_numerals': [m(pt, 'novel_numerals'), m(pb, 'novel_numerals')],
                    'sample_ids': [rows[r]['trace_id'] for r in neg_t]}
    return out


def main():
    ctx = S.Ctx()
    F, rows, mb = ctx.F, ctx.F.rows, ctx.bank
    sel = json.load(open(paths.OUT / 'search.json'))['selected']
    FINAL_CFG, FINAL_CAL = DS.final(sel)
    specs = DS.specs(FINAL_CFG)
    st, cal, dec = E5.decide_specs(mb, rows, specs, FINAL_CAL, cfg=FINAL_CFG)
    units = load_units()
    docs = GR.DocStore()
    res = {}
    wl, res['witness_census'] = witnesses(F, units, mb, specs, dec, docs)
    # the same census for the statistic WITHOUT the coherent-witness gate (why the gate exists)
    ug = dict(FINAL_CFG, gate=None)
    _, _, dec_ug = E5.decide_specs(mb, rows, DS.specs(ug), FINAL_CAL, cfg=ug)
    _, res['witness_census_without_gate'] = witnesses(F, units, mb, DS.specs(ug), dec_ug, docs)
    with gzip.open(paths.OUT / 'witness_ledger.jsonl.gz', 'wt') as fh:
        for x in wl:
            fh.write(json.dumps(x, sort_keys=True, default=str) + '\n')
    print('witnesses', len(wl), flush=True)
    res['stability'] = stability(F, dec)
    res['earliest_checkpoint_stability'] = earliest_stability(F, units, mb, specs, dec)
    print('stability done', flush=True)
    res['completeness'] = completeness(F, units, mb, specs, dec, cal, st)
    print('completeness done', flush=True)
    cen, elig = outcome_attribution(F, units)
    res['outcome_attribution'] = cen
    res['delivery_variant'], fired = delivery_variant(F, units, elig)
    res['delivery_variant']['additional_executions_if_added'] = len(
        [t for t in fired if dec['union'][F.rid_of[t]] != CB.POS])
    print('outcome done', flush=True)
    res['novelty_omission'] = novelty_omission(F, mb, cal)
    res['action_slots'] = action_slots(F, mb)
    res['grounding_tiers'] = grounding_tiers(F, mb)
    print('novelty/actions/grounding done', flush=True)
    res['lexicon_free_negatives'] = lexfree(F, units, dec, cal)
    paths.jdump(res, 'diagnostics.json')
    print(json.dumps({k: res[k] for k in ('witness_census', 'earliest_checkpoint_stability', 'outcome_attribution')},
                     indent=1, default=str)[:4000])


if __name__ == '__main__':
    main()
