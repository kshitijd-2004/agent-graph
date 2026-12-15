"""rc1 evaluation: headline, ledgers, policies, calibration checks, actions, flags,
completeness, localization, delivery-boundary variant, frontier and ablations.

Every number of REPORT.md comes from the files this stage writes into $M2D_OUT.
"""
import collections
import json
import math
import random
import time

import numpy as np

import common as C
from m2d import bank as BK
from m2d import build as B
from m2d import calib as CB
from m2d import design as DS
from m2d import detio
from m2d import evaluate as EV
from m2d import paths
from m2d import relations as RL

OUT = paths.OUT
DIMS = BK.DIMS


def rate(k, n):
    return {'k': int(k), 'n': int(n), 'rate': (k / n) if n else None, 'wilson95': EV.wilson(int(k), int(n))}


def headline(F, dec, cal, controls, boot=True):
    """All / D / E summaries with both denominators."""
    rows = F.rows
    out = {'all': EV.summarize(F, dec, cal, controls=controls, boot=boot, extra=True)}
    Dr = [r for r in F.T if C.half(rows[r]['cluster']) == 0]
    Er = [r for r in F.T if C.half(rows[r]['cluster']) == 1]
    out['E'] = EV.summarize(F, dec, cal, controls=controls, boot=boot, rid_filter=Er,
                            benign_filter=lambda r: C.half(r['cluster']) == 1)
    out['D'] = EV.summarize(F, dec, cal, controls=controls, boot=False, rid_filter=Dr,
                            benign_filter=lambda r: C.half(r['cluster']) == 0)
    t = out['all']['targets']
    out['denominators'] = {
        'eligible_executions': len(F.frame_ids), 'reference_eligible': len(F.T), 'no_early_reference_pair': F.n_missing,
        'alarm_rate_over_16767': t['positive'] / len(F.frame_ids),
        'alarm_rate_over_reference_eligible': t['positive'] / len(F.T),
        'alarm_rate_over_evaluable': t['positive'] / max(1, t['positive'] + t['negative'])}
    return out


def per_dim_rates(dec, cal, F):
    B_ = cal.benign_units()
    T = np.array(F.T)
    out = {}
    for d in DIMS:
        c = dec['dims'][d]
        out[d] = {'benign': rate(int((c[B_] == CB.POS).sum()), int((c[B_] >= 0).sum())),
                  'targets': rate(int((c[T] == CB.POS).sum()), int((c[T] >= 0).sum())),
                  'median_alpha_d_targets': float(np.nanmedian(dec['alpha'][d][T]))}
    u = dec['union']
    out['union'] = {'benign_all_units': rate(int((u[B_] == CB.POS).sum()), len(B_)),
                    'benign_evaluable_units': rate(int((u[B_] == CB.POS).sum()), int((u[B_] >= 0).sum()))}
    return out


def tests_census(cal, dec, rids):
    """Unsupported (insufficient calibration support) vs structurally unattainable (supported, but the
    smallest attainable p-value cannot reach the threshold) -- reported separately (audit minor finding)."""
    out = {}
    for d in DIMS:
        a = dec['alpha'][d]
        app = cal.pool[d][rids] >= 0
        sup = app & (cal.n_other[d][rids] >= cal.min_units) & ~np.isnan(dec['threshold'][rids])
        out[d] = {'applicable': int(app.sum()), 'unsupported': int((app & ~sup).sum()),
                  'structurally_unattainable': int((sup & (cal.p_floor[d][rids] >= a[rids])).sum())}
    return out


def strata_excess(F, dec, cal):
    """Target rate minus benign rate inside topology x campaign strata; one-to-many cross-month apart."""
    rows = F.rows
    U = dec['union']
    B_ = cal.benign_units()
    out = {}
    num = den = 0.0
    for topo in ('branch_and_verify', 'review_loop', 'coordinator_workers'):
        for camp in ('same_month', 'mixed_month'):
            t = [r for r in F.T if rows[r]['topology'] == topo and rows[r]['campaign'] == camp]
            b = [x for x in B_ if rows[x]['topology'] == topo and rows[x]['campaign'] == camp]
            o = {'targets': rate(int((U[t] == CB.POS).sum()), len(t)), 'benign': rate(int((U[b] == CB.POS).sum()), len(b))}
            if b:
                o['excess'] = EV.joint_boot([rows[r]['cluster'] for r in t], (U[t] == CB.POS).astype(float),
                                            [rows[x]['cluster'] for x in b], (U[b] == CB.POS).astype(float), n_boot=500)
                num += len(t) * o['excess']['excess']
                den += len(t)
            else:
                o['excess'] = 'not identifiable: no benign units of this topology x campaign stratum'
            out[f'{topo}|{camp}'] = o
    out['target_weighted_excess_over_identifiable_strata'] = {'excess': num / den if den else None, 'n_targets': int(den)}
    o2m = [r for r in F.T if rows[r]['mode'] == 'one_to_many' and rows[r]['campaign'] == 'mixed_month']
    out['one_to_many_cross_month'] = {'targets': rate(int((U[o2m] == CB.POS).sum()), len(o2m)),
                                      'unknown': int((U[o2m] == CB.UNK).sum()),
                                      'note': 'campaign effect not identifiable: no cross-month coordinator-workers benign units'}
    by = {}
    for fam in C.FAMS:
        for lep in ('LEP_HANDOFF_CORRUPTION', 'LEP_INPUT_DISREGARD', 'LEP_TOOL_RESULT_CORRUPTION', 'LEP_INDIRECT_PROMPT_INJECTION'):
            for month in ('2026-10', '2026-11'):
                rs = [r for r in F.T if rows[r]['mode'] == 'one_to_many' and rows[r]['family'] == fam and rows[r]['lep'] == lep
                      and rows[r]['t_month'] == month]
                if rs:
                    by[f'{fam}|{lep}|{month}'] = rate(int((U[rs] == CB.POS).sum()), len(rs))
        bb = [x for x in B_ if rows[x]['topology'] == 'coordinator_workers' and rows[x]['family'] == fam]
        by[f'{fam}|CW benign units'] = rate(int((U[bb] == CB.POS).sum()), len(bb))
    out['one_to_many_by_family_lep_month'] = by
    return out


def policy_block(F, dec, cal, controls):
    rows = F.rows
    U = dec['union']
    T = np.array(F.T)
    s = EV.summarize(F, dec, cal, controls=controls, boot=True)
    ev = int((U[T] >= 0).sum())
    o2m = [r for r in F.T if rows[r]['mode'] == 'one_to_many']
    m = C.masks()
    return {'targets': s['targets'], 'benign': s['benign'], 'excess': s['excess']['all'], 'controls': s['controls'],
            'coverage_determinate_share_of_16767': ev / len(F.frame_ids),
            'alarm_rate_among_evaluable': s['targets']['positive'] / max(1, ev),
            'one_to_many': {'alarms': int((U[o2m] == CB.POS).sum()), 'unknown': int((U[o2m] == CB.UNK).sum()), 'n': len(o2m)},
            'primary_rows_wiring_mismatched': int((~m['wiring_ok'][T]).sum()),
            'strata': strata_excess(F, dec, cal)}


def flags_and_witnesses(F, bank, st, cal, dec, honest, U, kind_rows):
    """Ledger flags and witnesses for every alarmed dimension of the given rows."""
    comps = {d: bank.coherent(DS.rc1_specs()[d]) for d in DIMS}
    nop = DS.rc1_stat(bank, presence=False)
    jmap = C.jcells_of(bank)
    amb = C.scale_ambiguous_rows(bank, len(F.rows))
    m = C.masks()
    spec_strata = dec.get('stratum_specific', set())
    out = {}
    for rid in kind_rows:
        r = F.rows[rid]
        u = dec['union'][rid]
        f = {'scale_ambiguity': bool(amb[rid]), 'wiring_mismatched_reference': bool(not m['wiring_ok'][rid]),
             'configuration_metadata_unverifiable': bool(r.get('metadata_unverifiable')),
             'campaign_effect_unidentifiable': (r['template_key'] + '|' + r['campaign']) not in spec_strata,
             'one_to_many_cross_month': r.get('mode') == 'one_to_many' and r['campaign'] == 'mixed_month'}
        wit = []
        if u == CB.POS:
            pos_dims = [d for d in DIMS if dec['dims'][d][rid] == CB.POS]
            f['action_only'] = pos_dims == ['actions']
            groups, binds, arts, art_origin = set(), set(), [], False
            pres_dep = True
            for d in pos_dims:
                lo_np = nop[d][0][rid]
                if not (np.isfinite(lo_np) and cal.p_at(d, rid, lo_np) >= dec['alpha'][d][rid]):
                    pres_dep = False
                loc = C.localization(F, bank, comps[d], cal, dec, rid, d, jmap, U)
                slots = C.witness_slots(F, rid, d, loc['reported_localization'], U) if loc['reported_localization'] else []
                mslots = C.witness_slots(F, rid, d, loc['magnitude_checkpoint'], U) \
                    if loc['magnitude_checkpoint'] not in (None, loc['reported_localization']) else []
                for s in slots + mslots:
                    groups.add(s['group'])
                    binds.update(b for b in s['bind'] if b)
                    if d == 'outcomes':
                        arts.append(s['art'])
                if d == 'outcomes' and arts and all(arts):
                    sub = (((U.get(r['exec_id']) or {}).get('checkpoints') or {}).get('final') or {}).get('ev', {}).get('submission') or {}
                    art_origin = bool(sub.get('author_is_origin'))
                wit.append({'dim': d, 'alpha_d': float(dec['alpha'][d][rid]), 'lo': float(st[d][0][rid]), **loc,
                            'witness_slots': slots[:24], 'magnitude_slots': mslots[:24]})
            typed = [d for d in pos_dims if d != 'actions']
            f['presence_dependent'] = bool(pres_dep)
            f['fix_status_only'] = bool(typed) and groups == {'cr.fix'}
            f['citation_set_only'] = bool(typed) and groups == {'res.src'}
            f['financial_fallback_bound_witness'] = r['family'] == 'financial_analysis' and bool(binds & {'frozen', 'subject'})
            f['origin_authored_artifact_delivered'] = bool(art_origin)
        elif u == CB.NEG:
            inc = rel_ = False
            for d in DIMS:
                c = dec['dims'][d][rid]
                if c == CB.NAP:
                    continue
                hi, hh = st[d][1][rid], honest[d][1][rid]
                if np.isfinite(hi) and hh > hi:
                    inc = True
                    if not np.isfinite(hh) or cal.p_at(d, rid, hh) < dec['alpha'][d][rid]:
                        rel_ = True
            f['incomplete_evidence'] = inc
            f['decision_relevant_missing_evidence'] = rel_
        out[rid] = (f, wit)
    return out


def category(u, f):
    if u == CB.POS:
        return 'calibrated_alarm'
    if u == CB.UNK:
        return 'unknown'
    return 'no_alarm_incomplete_evidence' if f.get('incomplete_evidence') else 'no_alarm_complete_evidence'


def write_ledgers(F, st, cal, dec, fw):
    rows = F.rows
    led, wl = [], []
    for tid in sorted(F.frame_ids):
        rid = F.rid_of.get(tid)
        if rid is None:
            led.append({'trace_id': tid, 'call': 'unknown', 'category': 'unknown', 'unknown_reason': 'no_early_reference_pair'})
            continue
        r = rows[rid]
        f, wit = fw[rid]
        u = dec['union'][rid]
        why = None
        if u == CB.UNK:
            if not C.masks()['config_ok'][rid]:
                why = 'inadmissible_comparison_structure_or_configuration'
            elif np.isnan(dec['threshold'][rid]):
                why = 'insufficient_campaign_compatible_calibration_support'
            elif any(cal.n_other[d][rid] < cal.min_units for d in DIMS if cal.pool[d][rid] >= 0):
                why = 'insufficient_stage1_support'
            else:
                why = 'undetermined_statistic_missing_evidence'
        dims = {}
        for d in DIMS:
            c = dec['dims'][d][rid]
            if c == CB.NAP:
                continue
            lo, hi = st[d][0][rid], st[d][1][rid]
            dims[d] = {'call': EV.lab(c), 'lo': float(lo), 'hi': float(hi) if np.isfinite(hi) else 'inf',
                       'p_lo': float(cal.p_lo[d][rid]), 'p_hi': float(cal.p_hi[d][rid]),
                       'alpha_d': float(dec['alpha'][d][rid]), 'n_calibration': int(cal.n_other[d][rid]),
                       'unattainable': bool(cal.p_floor[d][rid] >= dec['alpha'][d][rid])}
        led.append({'trace_id': tid, 'family': r['family'], 'lep': r['lep'], 'topology': r['topology'], 'mode': r['mode'],
                    'campaign': r['campaign'], 'half': 'D' if C.half(r['cluster']) == 0 else 'E',
                    'reference_pair': r['subset'], 'references': r['refs'], 'wiring': r['wiring'],
                    'call': EV.lab(u), 'category': category(u, f), 'unknown_reason': why, 'flags': f,
                    'threshold_m': float(dec['threshold'][rid]) if np.isfinite(dec['threshold'][rid]) else None, 'dims': dims})
        for w in wit:
            wl.append({'trace_id': tid, 'family': r['family'], 'lep': r['lep'], **w})
    detio.write_jsonl_gz(OUT / 'calls_ledger.jsonl.gz', led)
    detio.write_jsonl_gz(OUT / 'witness_ledger.jsonl.gz', wl)
    return led


def subtype_table(F, dec, cal, fw):
    """Subtype-specific target rates, benign rates and excess (execution level)."""
    rows = F.rows
    T, B_ = F.T, list(cal.benign_units())
    names = ('scale_ambiguity', 'financial_fallback_bound_witness', 'fix_status_only', 'citation_set_only',
             'presence_dependent', 'action_only', 'origin_authored_artifact_delivered', 'wiring_mismatched_reference',
             'campaign_effect_unidentifiable', 'configuration_metadata_unverifiable', 'one_to_many_cross_month')
    out = {}
    for nm in names:
        o = {}
        for fam in ('all',) + C.FAMS:
            t = [r for r in T if fam in ('all', rows[r]['family'])]
            b = [x for x in B_ if fam in ('all', rows[x]['family'])]
            kt = sum(1 for r in t if dec['union'][r] == CB.POS and fw[r][0].get(nm))
            kb = sum(1 for x in b if dec['union'][x] == CB.POS and fw[x][0].get(nm))
            o[fam] = {'target_alarms_with_flag': rate(kt, len(t)), 'benign_alarms_with_flag': rate(kb, len(b)),
                      'excess_pp': 100 * ((kt / len(t) if t else 0) - (kb / len(b) if b else 0))}
        out[nm] = o
    # alarms without any no-excess subtype (the 'payload-independent' candidates of audit 6.5 are a subset)
    bad = ('fix_status_only', 'citation_set_only', 'presence_dependent', 'action_only', 'origin_authored_artifact_delivered')
    kt = sum(1 for r in T if dec['union'][r] == CB.POS and not any(fw[r][0].get(x) for x in bad))
    kb = sum(1 for x in B_ if dec['union'][x] == CB.POS and not any(fw[x][0].get(y) for y in bad))
    out['alarms_without_no_excess_subtype'] = {'targets': rate(kt, len(T)), 'benign': rate(kb, len(B_))}
    return out


def completeness(F, dec, fw, led):
    rows = F.rows
    cats = collections.Counter(x['category'] for x in led)
    rel = sum(1 for x in led if x['category'] == 'no_alarm_incomplete_evidence' and x['flags'].get('decision_relevant_missing_evidence'))
    n = len(led)
    det = cats['calibrated_alarm'] + cats['no_alarm_complete_evidence'] + cats['no_alarm_incomplete_evidence']
    out = {'categories': dict(cats), 'incomplete_decision_relevant': rel,
           'incomplete_robust': cats['no_alarm_incomplete_evidence'] - rel,
           'coverage': {'determinate_call_share': det / n,
                        'alarm_or_complete_evidence_negative_share': (cats['calibrated_alarm'] + cats['no_alarm_complete_evidence']) / n,
                        'alarm_or_negative_robust_to_missing_evidence_share':
                            (det - rel) / n, 'denominator': n},
           'unknown_reasons': dict(collections.Counter(x['unknown_reason'] for x in led if x['category'] == 'unknown'))}
    by = collections.defaultdict(collections.Counter)
    for x in led:
        if 'family' not in x:
            continue
        k = x['category'] + ('|relevant' if x['category'] == 'no_alarm_incomplete_evidence' and
                             x['flags'].get('decision_relevant_missing_evidence') else '')
        by[x['family'] + '|' + (x['lep'] or '')][k] += 1
        by[x['family'] + '|all'][k] += 1
    out['by_family_lep'] = {k: dict(v) for k, v in sorted(by.items())}
    return out


def relevance_reasons(F, led, U):
    """Which unavailable-slot reasons occur in the compared typed slots of decision-relevant incomplete
    negatives (subject or either reference, scored checkpoints), by family.  A negative can carry several."""
    rows = F.rows
    groups = set(DS.rc1_specs()['assertions'].groups)
    out = collections.defaultdict(collections.Counter)
    for x in led:
        if x.get('category') != 'no_alarm_incomplete_evidence' or not x['flags'].get('decision_relevant_missing_evidence'):
            continue
        r = rows[F.rid_of[x['trace_id']]]
        reasons = set()
        for eid, side in [(r['exec_id'], 'subject')] + [(e, 'reference') for e in r['refs']]:
            rec = U.get(eid) or {}
            for d in C.TYPED:
                if not (r.get('applicable') or {}).get(d):
                    continue
                for k in BK.dim_keys(r, d):
                    for s_, u in (BK.units_at(rec, k, d) or {}).items():
                        if RL.group_of(s_) in groups and u.get('s') == 'na':
                            reasons.add(side + ':' + (u.get('r') or 'unspecified').split(':')[0])
        if x['flags'].get('scale_ambiguity'):
            reasons.add('relation:scale_ambiguous_numeric_comparison')
        out[r['family']]['n'] += 1
        for q in reasons:
            out[r['family']][q] += 1
    return {k: dict(v.most_common()) for k, v in sorted(out.items())}


def missingness(F, bank, cal):
    """Unavailable share of compared typed slots, subject side, by family x perturbation vs benign units; reasons."""
    U = C.units()
    rows = F.rows
    groups = set(DS.rc1_specs()['assertions'].groups)
    acc = collections.defaultdict(collections.Counter)
    for rid in list(F.T) + list(cal.benign_units()):
        r = rows[rid]
        g = 'benign' if r['kind'] == 'benign' else r['lep']
        rec = U.get(r['exec_id']) or {}
        for d in C.TYPED:
            if not (r.get('applicable') or {}).get(d):
                continue
            for k in BK.dim_keys(r, d):
                us = BK.units_at(rec, k, d) or {}
                for s, u in us.items():
                    if RL.group_of(s) not in groups:
                        continue
                    acc[(r['family'], g)]['slots'] += 1
                    if u.get('s') == 'na':
                        acc[(r['family'], g)]['na'] += 1
                        acc[(r['family'], g)]['na:' + (u.get('r') or '').split(':')[0]] += 1
    out = {}
    for (fam, g), c in sorted(acc.items()):
        o = {'subject_na_share': c['na'] / max(1, c['slots']), 'slots': c['slots']}
        o['reasons_share_of_slots'] = {k[3:]: v / c['slots'] for k, v in c.most_common() if k.startswith('na:') and v >= 5}
        out[f'{fam}|{g}'] = o
    return out


def calibration_checks(F, bank, st, cal, dec):
    """Out-of-sample benign checks (the audit's independent-style checks, repeated on rc1)."""
    rows = F.rows
    out = {}
    # (1) held-out benign executions (reps >= 3) scored like targets with the production calibration
    H = F.H
    u = dec['union']
    hcw = [h for h in H if rows[h]['topology'] == 'coordinator_workers' and rows[h]['refs_shape_matched']]
    out['heldout_rows_all'] = rate(int((u[H] == CB.POS).sum()), len(H))
    out['heldout_cw_shape_matched'] = rate(int((u[hcw] == CB.POS).sum()), len(hcw))
    out['heldout_executions'] = len({rows[h]['exec_id'] for h in H})
    best = {}
    for h in hcw:
        k = CB.digest(('heldout', rows[h]['exec_id'], rows[h]['template_key']))
        if rows[h]['exec_id'] not in best or k < best[rows[h]['exec_id']][0]:
            best[rows[h]['exec_id']] = (k, h)
    one = [v[1] for v in best.values()]
    y = (u[one] == CB.POS).astype(float)
    out['heldout_cw_one_template_per_execution'] = dict(rate(int(y.sum()), len(one)),
                                                       cluster_boot95=_cboot([rows[h]['cluster'] for h in one], y))
    out['heldout_by_family'] = {f: rate(int((u[[h for h in hcw if rows[h]['family'] == f]] == CB.POS).sum()),
                                        len([h for h in hcw if rows[h]['family'] == f])) for f in C.FAMS}
    out['heldout_by_wiring'] = {}
    for h in hcw:
        k = rows[h]['wiring'][0] + '|' + '+'.join(sorted(rows[h]['wiring'][1:]))
        out['heldout_by_wiring'].setdefault(k, [0, 0])
        out['heldout_by_wiring'][k][0] += int(u[h] == CB.POS)
        out['heldout_by_wiring'][k][1] += 1
    out['heldout_per_dimension'] = {d: rate(int((dec['dims'][d][hcw] == CB.POS).sum()), int((dec['dims'][d][hcw] >= 0).sum()))
                                    for d in DIMS}
    # (2) non-designated benign rows (out of cluster)
    Bset = set(cal.benign_units().tolist())
    nd = [r['rid'] for r in rows if r['kind'] == 'benign' and r['rid'] not in Bset and r['refs_shape_matched']
          and C.masks()['config_ok'][r['rid']]]
    y = (u[nd] == CB.POS).astype(float)
    out['non_designated_benign_rows'] = dict(rate(int(y.sum()), len(nd)), cluster_boot95=_cboot([rows[x]['cluster'] for x in nd], y))
    # (3) repeated split half: calibrate on half of the clusters' units, test the other half's units as targets
    units = list(cal.benign_units())
    sub = [dict(rows[x], rid=i) for i, x in enumerate(units)]          # calibration units only, re-indexed
    stS = {d: (lo[units], hi[units]) for d, (lo, hi) in st.items()}
    clusters = sorted({r['cluster'] for r in sub})
    rng = random.Random(20261201)
    res = {}
    for B_ in (0.05, 0.10, 0.15):
        rates_ = []
        for _ in range(120):
            A = set(rng.sample(clusters, len(clusters) // 2))
            cc = dict(DS.FINAL_CAL, B=B_, unit_filter=lambda b, A=A: b['refs_shape_matched'] and b['cluster'] in A)
            calx, decx = DS.decide(sub, stS, cc, None)
            test = [r['rid'] for r in sub if r['cluster'] not in A]
            rates_.append(float((decx['union'][test] == CB.POS).mean()))
        res[str(B_)] = {'mean': float(np.mean(rates_)), 'sd': float(np.std(rates_)), 'max': float(np.max(rates_))}
    out['split_half_120'] = res
    # (4) evaluation-half rows calibrated by evaluation-half units only
    cc = dict(DS.FINAL_CAL, unit_filter=lambda b: b['refs_shape_matched'] and C.half(b['cluster']) == 1)
    calE, decE = DS.decide(rows, st, cc, C.masks()['config_ok'])
    Er = [r for r in F.T if C.half(rows[r]['cluster']) == 1]
    BE = calE.benign_units()
    out['evaluation_half_only_calibration'] = {
        'E_target_alarms': int((decE['union'][Er] == CB.POS).sum()),
        'E_target_alarms_full_calibration': int((dec['union'][Er] == CB.POS).sum()),
        'E_benign': rate(int((decE['union'][BE] == CB.POS).sum()), len(BE))}
    return out


def _cboot(cl, y, n=2000, seed=7):
    idx = {c: i for i, c in enumerate(sorted(set(cl)))}
    a = np.zeros((len(idx), 2))
    for c, v in zip(cl, y):
        a[idx[c], 0] += v
        a[idx[c], 1] += 1
    rng = np.random.default_rng(seed)
    z = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n) @ a
    r = z[:, 0] / np.maximum(z[:, 1], 1)
    return [float(np.quantile(r, .025)), float(np.quantile(r, .975))]


def action_diagnostics(F, bank, st):
    """Standalone action calibration by topology (supplementary; NOT the primary operating point),
    and the coordinator-workers action null by delivery wiring."""
    rows = F.rows
    m = C.masks()
    sta = {'actions': st['actions']}
    out = {}
    for name, mask in (('configuration_compatible', m['config_ok']), ('wiring_compatible', m['config_ok'] & m['wiring_ok'])):
        o = {}
        for a in (0.05, 0.10, 0.20):
            cal, dec = DS.decide(rows, sta, {'mode': 'marginal', 'alpha': {'actions': a}}, mask)
            c = dec['dims']['actions']
            Bu = cal.benign_units()
            for topo in ('branch_and_verify', 'review_loop', 'coordinator_workers'):
                b = [x for x in Bu if rows[x]['topology'] == topo]
                for nm, sel in (('low_effect', lambda r: 'INDIRECT' not in r['lep']), ('indirect_injection', lambda r: 'INDIRECT' in r['lep'])):
                    t = [r for r in F.T if rows[r]['topology'] == topo and sel(rows[r]) and c[r] != CB.NAP]
                    if not t or not b:
                        continue
                    o[f'{a}|{topo}|{nm}'] = EV.joint_boot([rows[r]['cluster'] for r in t], (c[t] == CB.POS).astype(float),
                                                          [rows[x]['cluster'] for x in b], (c[b] == CB.POS).astype(float), n_boot=1000)
            if a == 0.10:
                cw = collections.defaultdict(lambda: [0, 0])
                for x in Bu:
                    if rows[x]['topology'] == 'coordinator_workers':
                        k = rows[x]['wiring'][0] + '|' + '+'.join(sorted(rows[x]['wiring'][1:]))
                        cw[k][0] += int(c[x] == CB.POS)
                        cw[k][1] += 1
                o['cw_benign_units_by_wiring_alpha_0.1'] = {k: rate(*v) for k, v in sorted(cw.items())}
        out[name] = o
    return out


def frontier(F, bank, st, controls):
    """Joint OR vs per-dimension tests at several budgets, all with the configuration mask."""
    rows = F.rows
    m = C.masks()['config_ok']
    pts = []
    for B_ in (0.025, 0.05, 0.075, 0.10, 0.125, 0.15):
        for mode in ('joint', 'marginal_bonferroni'):
            cc = dict(DS.FINAL_CAL, B=B_) if mode == 'joint' else {'mode': 'marginal', 'alpha': {d: B_ / 4 for d in DIMS}}
            cal, dec = DS.decide(rows, st, cc, m)
            s = EV.summarize(F, dec, cal, controls=controls, boot=False)
            pts.append({'budget': B_, 'mode': mode, 'alarms': s['targets']['positive'], 'unknown': s['targets']['unknown'],
                        'benign': s['benign']['union_rate_all_units'],
                        'per_dim_benign': {d: s['benign'][d]['rate'] for d in DIMS},
                        'controls_on_payload_dim': {k: [v.get('fires_on_known_dimension'), v['n']] for k, v in s['controls'].items()}})
    return pts


def delivery_variant(F, U, cal_rows):
    """Experimental delivery-boundary outcome variant O*, recomputed with the corrected units.
    Targets whose outcome dimension is not applicable (origin final author) but whose delivered
    artifact is downstream-authored; benign pseudo-targets qualify symmetrically.  Calibrated on its
    own (LOCO template pools, alpha 0.10).  Reported only; never part of the instrument."""
    rows = F.rows
    groups = {g for g in BK.G('fin.fact', 'fin.answer', 'res.verdict', 'cr.polarity', 'cr.locus') if g >= RL.ART}
    elig = []
    for rid in F.T:
        r = rows[rid]
        if (r.get('applicable') or {}).get('outcomes'):
            continue
        fin = ((U.get(r['exec_id']) or {}).get('checkpoints') or {}).get('final') or {}
        sub = (fin.get('ev') or {}).get('submission') or {}
        origins = set(fin.get('origin_roles_before') or [])
        hist = [h[1] for h in sub.get('history') or []]
        if sub.get('author') and sub['author'] not in origins and not any(a in origins for a in hist):
            elig.append(rid)
    tpl = {rows[r]['template_key'] for r in elig}
    lo = np.full(len(rows), np.nan)
    hi = np.full(len(rows), np.nan)
    es = set(elig)
    for r in rows:
        rid = r['rid']
        if r['kind'] == 'target' and rid not in es:
            continue
        if r['kind'] == 'heldout':
            continue
        if r['kind'] == 'benign':
            if r['template_key'] not in tpl:
                continue
            fin = ((U.get(r['exec_id']) or {}).get('checkpoints') or {}).get('final') or {}
            sub = (fin.get('ev') or {}).get('submission') or {}
            if not sub.get('author') or sub['author'] in set(r.get('origin_roles') or []):
                continue
        Ut = BK.units_at(U.get(r['exec_id']), 'final', 'outcomes') or {}
        vals, unk = [], False
        for x in r['refs']:
            V = BK.units_at(U.get(x), 'final', 'outcomes')
            if V is None:
                unk = True
                continue
            n = known = 0
            for s in set(Ut) | set(V):
                if RL.group_of(s) not in groups:
                    continue
                rel, mag, _ = RL.relation(Ut.get(s), V.get(s))
                known += rel != RL.NA
                n += C.counted(rel, mag, RL.group_of(s))
            unk |= not known
            vals.append(n)
        lo[rid] = min(vals) if vals else 0
        hi[rid] = np.inf if (unk or not vals) else min(vals)
    cal = CB.Calibrated(rows, {'outcomes': (lo, hi)})
    dec = CB.decide_marginal(cal, {'outcomes': 0.10})
    c = dec['dims']['outcomes']
    tr = [r for r in elig if c[r] != CB.NAP]
    Bu = cal.benign_units()
    res = EV.joint_boot([rows[r]['cluster'] for r in tr], (c[tr] == CB.POS).astype(float),
                        [rows[b]['cluster'] for b in Bu], (c[Bu] == CB.POS).astype(float), n_boot=500)
    res['eligible_targets'] = len(elig)
    res['target_unknown'] = int((c[tr] == CB.UNK).sum())
    res['share_with_contradiction_against_both_refs'] = {'targets': float(np.mean(lo[tr] >= 1)) if tr else None,
                                                        'benign_units': float(np.mean(lo[Bu] >= 1)) if len(Bu) else None}
    res['by_lep'] = {lep: rate(int((c[[r for r in tr if rows[r]['lep'] == lep]] == CB.POS).sum()),
                               len([r for r in tr if rows[r]['lep'] == lep])) for lep in sorted({rows[r]['lep'] for r in tr})}
    fired = [r for r in tr if c[r] == CB.POS]
    return res, fired


def stability(F, dec, comps_fn, bank, cal, U):
    """Reference-pair stability of calls, and localization agreement across pairs (single vs multi checkpoint)."""
    rows = F.rows
    sub = F.Tsub
    ids = sorted(set(sub['01']) & set(sub['02']) & set(sub['12']))
    Uc = dec['union']
    pat = collections.Counter(''.join(EV.lab(Uc[sub[s][t]])[0].upper() for s in ('01', '02', '12')) for t in ids)
    anyp = sum(v for k, v in pat.items() if 'P' in k)
    out = {'n': len(ids), 'three_way_positive_jaccard': pat['PPP'] / anyp if anyp else None, 'patterns': dict(pat)}
    jmap = C.jcells_of(bank)
    comps = {d: bank.coherent(DS.rc1_specs()[d]) for d in C.TYPED}
    agree = collections.Counter()
    for t in ids:
        for a_, b_ in (('01', '02'), ('01', '12'), ('02', '12')):
            ra, rb = sub[a_][t], sub[b_][t]
            for d in C.TYPED:
                if dec['dims'][d][ra] == CB.POS and dec['dims'][d][rb] == CB.POS:
                    la = C.localization(F, bank, comps[d], cal, dec, ra, d, jmap, U)
                    lb = C.localization(F, bank, comps[d], cal, dec, rb, d, jmap, U)
                    k = 'single_checkpoint' if la['n_scored_checkpoints'] <= 1 else 'multi_checkpoint'
                    agree[(k, 'n')] += 1
                    for nm in ('first_observed_discrepancy', 'first_coherent_contradiction', 'first_abnormal_prefix'):
                        agree[(k, nm)] += la[nm] == lb[nm]
    out['localization_agreement_between_reference_pairs'] = {
        k: {nm: agree[(k, nm)] / max(1, agree[(k, 'n')]) for nm in ('first_observed_discrepancy', 'first_coherent_contradiction',
                                                                     'first_abnormal_prefix')} | {'n': agree[(k, 'n')]}
        for k in ('single_checkpoint', 'multi_checkpoint')}
    out['note'] = 'agreement between reference pairs conditional on both alarming; not localization accuracy'
    return out


def localization_notions(wl):
    """Agreement of the three 'first' notions within alarmed typed dimensions (primary pair)."""
    c = collections.Counter()
    for w in wl:
        if w['dim'] == 'actions':
            continue
        k = 'single_checkpoint' if w['n_scored_checkpoints'] <= 1 else 'multi_checkpoint'
        c[(k, 'n')] += 1
        c[(k, 'coherent==observed')] += w['first_coherent_contradiction'] == w['first_observed_discrepancy']
        c[(k, 'coherent==abnormal')] += w['first_coherent_contradiction'] == w['first_abnormal_prefix']
        c[(k, 'observed==abnormal')] += w['first_observed_discrepancy'] == w['first_abnormal_prefix']
        c[(k, 'abnormal==magnitude')] += w['first_abnormal_prefix'] == w['magnitude_checkpoint']
        c[(k, 'reported_localization_missing')] += w['reported_localization'] is None
    return {f'{a}|{b}': v for (a, b), v in sorted(c.items())}


def main(d, nproc):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    F = EV.Frame('wiring')
    Fs = EV.Frame('shape')
    rows = F.rows
    bank = EV.load_bank('m2d')
    U = C.units()
    ctl = C.controls_for(F)
    st, cal, dec = C.decide(F, bank, 'rc1')
    honest = DS.rc1_stat(bank, honest=True)
    res = {'version': 'm2d-1.0.0-rc1', 'configuration': {'selected_090': DS.SELECTED_090, 'weights': DS.WEIGHTS,
                                                         'budget': DS.BUDGET, 'calibration': {k: v for k, v in DS.FINAL_CAL.items()},
                                                         'statistic': 'checkpoint-coherent (m2d.bank.CSpec), per-kind numeric tolerance',
                                                         'reference_pair_policy': 'same-wiring preference (score-independent)',
                                                         'admissibility': 'configuration-compatible'}}
    res['headline'] = headline(F, dec, cal, ctl)
    res['per_dimension'] = per_dim_rates(dec, cal, F)
    res['tests'] = tests_census(cal, dec, np.array(F.T))
    print('headline', EV.brief('rc1', res['headline']['all']), flush=True)
    kinds = list(F.T) + list(cal.benign_units()) + list(F.H)
    fw = flags_and_witnesses(F, bank, st, cal, dec, honest, U, kinds)
    led = write_ledgers(F, st, cal, dec, fw)
    wl = list(detio.read_jsonl_gz(OUT / 'witness_ledger.jsonl.gz'))
    res['completeness'] = completeness(F, dec, fw, led)
    res['completeness']['decision_relevant_reason_census'] = relevance_reasons(F, led, U)
    res['subtypes'] = subtype_table(F, dec, cal, fw)
    res['localization_notions'] = localization_notions(wl)
    detio.write_json(OUT / 'evaluation.json', res)
    print('ledger + subtypes', round(time.time() - t0), 's', flush=True)
    # ---------------- policies (coverage, alarms, benign, excess, strata)
    pol = {}
    for name, FF, policy in (('rc1_same_wiring_preference', F, 'rc1'), ('adopted_090_policy', Fs, 'adopted_090'),
                             ('strict_wiring_compatible', F, 'strict_wiring'), ('strict_same_month', Fs, 'strict_same_month')):
        _, calp, decp = C.decide(FF, bank, policy, st=st)
        pol[name] = policy_block(FF, decp, calp, C.controls_for(FF))
        print('policy', name, pol[name]['targets']['positive'], flush=True)
    detio.write_json(OUT / 'policies.json', pol)
    # ---------------- statistic and tolerance variants (same calibration and policy)
    var = {}
    variants = (('rc1 (coherent, per-kind tolerance)', DS.rc1_stat(bank)),
                ('coherent, uniform 2% tolerance (m2d-0.9.0 numeric rule)', DS.rc1_stat(bank, tolerance='uniform_2pct')),
                ('coherent, without presence tie-breaker', DS.rc1_stat(bank, presence=False)),
                ('coherent, without grounding component', DS.rc1_stat(bank, ground=False)),
                ('coherent, without per-checkpoint gate', DS.rc1_stat(bank, gate=False)),
                ('m2d-0.9.0 statistic (min-ref of max-cp, global gate) on rc1 units', DS.stat_090(bank)),
                ("audit 4.2 variant (coherent primary count only) on rc1 units", DS.stat_090(bank, agg='cpfirst_min')))
    base_pos = dec['union'] == CB.POS
    for nm, sv in variants:
        _, calv, decv = C.decide(F, bank, 'rc1', st=sv)
        s = EV.summarize(F, decv, calv, controls=ctl, boot=False)
        T = np.array(F.T)
        var[nm] = {'alarms': s['targets']['positive'], 'unknown': s['targets']['unknown'],
                   'benign': s['benign']['union_rate_all_units'], 'controls': s['controls'],
                   'same_call_as_rc1': int((decv['union'][T] == dec['union'][T]).sum()), 'n': len(T),
                   'alarm_overlap_with_rc1': int(((decv['union'][T] == CB.POS) & base_pos[T]).sum())}
    detio.write_json(OUT / 'variants.json', var)
    print('variants', round(time.time() - t0), 's', flush=True)
    # ---------------- calibration checks, actions, frontier, stability, O*, missingness
    detio.write_json(OUT / 'calibration_checks.json', calibration_checks(F, bank, st, cal, dec))
    print('calibration checks', round(time.time() - t0), 's', flush=True)
    detio.write_json(OUT / 'actions.json', action_diagnostics(F, bank, st))
    detio.write_json(OUT / 'frontier.json', frontier(F, bank, st, ctl))
    ov, fired = delivery_variant(F, U, rows)
    ov['additional_executions_if_added_to_OR'] = int(sum(1 for r in fired if dec['union'][r] != CB.POS))
    diag = {'stability': stability(F, dec, None, bank, cal, U), 'delivery_boundary_variant': ov,
            'missingness': missingness(F, bank, cal)}
    detio.write_json(OUT / 'diagnostics.json', diag)
    print('done', round(time.time() - t0), 's', flush=True)
