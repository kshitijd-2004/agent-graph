"""Main evaluation: baselines, the final candidate, the sensitivity frontier,
controlled ablations, calibration diagnostics and the execution-level ledger.

The final candidate is the configuration e4_search.py selected on the
development half, calibrated jointly (OR) at B = 0.10 with stage-2 pools per
family x campaign (campaign compatibility; stage-1 p-values stay per
template).  Everything is reported on the evaluation half E (selection never
saw it), on D, and on the whole frame.

Outputs: out/evaluation.json, out/frontier.json, out/ablations.json,
         out/calls_ledger.jsonl.gz
"""
import collections
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4_search as S  # noqa: E402
from m2d import bank as BK  # noqa: E402
from m2d import calib as CB  # noqa: E402
from m2d import design as DS  # noqa: E402
from m2d import evaluate as EV  # noqa: E402
from m2d import paths  # noqa: E402
from m2d import relations as RL  # noqa: E402

CON, ALL4 = DS.CON, DS.ALL4
BUDGETS = (0.025, 0.05, 0.075, 0.10, 0.125, 0.15)
ALPHAS = (0.01, 0.025, 0.03, 0.04, 0.05, 0.075, 0.10)


def repro_groups(name):
    m2r = BK.G('fin.fact', 'fin.answer', 'fin.fq', 'fin.flag', 'res.verdict', 'res.src', 'cr.stance', 'out.delivery',
               'presence')
    x = lambda gs, drop=(), add=(): tuple(sorted(set(gs) - set(BK.G(*drop)) | set(BK.G(*add))))
    r5 = x(x(m2r, ('fin.fact', 'fin.answer'), ('x.fact', 'x.answer')), ('cr.stance',),
           ('x.polarity', 'x.locus', 'x.fix', 'x.file'))
    return {'F': m2r, 'R5': r5}[name]


def repro_specs(name):
    if name == 'F':
        g = repro_groups('F')
        return {d: BK.Spec(groups=g, rels=ALL4) for d in BK.DIMS}
    g = repro_groups('R5')
    sp = {d: (BK.Spec(groups=g, rels=ALL4) if d == 'actions' else BK.Spec(groups=g, rels=CON)) for d in BK.DIMS}
    if name == 'R5g':
        ground = BK.Spec(groups=BK.G('x.fact'), rels=(RL.CV,), cp_agg='joint', min_tier=3, tier_max=3, require_te=True,
                         point=True)
        for d in ('assertions', 'decisions', 'outcomes'):
            sp[d] = BK.Spec(groups=(), components=((sp[d], 1.0), (ground, 1000.0)))
    return sp


def decide_specs(bank, rows, specs, cal_cfg, cfg=None):
    st = DS.gated_stat(bank, cfg) if cfg is not None else EV.dimstat(bank, specs)
    if cal_cfg.get('admissibility') or cal_cfg.get('joint_pool') == 'campaign_where_identifiable':
        return DS.decide_policy(bank, rows, cfg, cal_cfg, st=st)
    return _decide_specs_plain(bank, rows, st, cal_cfg)


def _decide_specs_plain(bank, rows, st, cal_cfg):
    key = DS.pool_key(cal_cfg.get('pool', 'template'))
    clf = (lambda r: r['company']) if cal_cfg.get('cluster') == 'company' else None
    cal = CB.Calibrated(rows, st, key=key, mode=cal_cfg.get('cal', 'loco'), cluster_of=clf,
                        min_units=cal_cfg.get('min_units', CB.MIN_UNITS))
    if cal_cfg['mode'] == 'joint':
        jp = cal_cfg.get('joint_pool', 'template')
        jkey = {'template': None, 'family_campaign': lambda r: r['family'] + '|' + r['campaign'],
                'template_campaign': lambda r: r['template_key'] + '|' + r['campaign'],
                'family_topology_campaign': lambda r: r['family'] + '|' + r['topology'] + '|' + r['campaign']}[jp]
        dec = CB.decide_joint(cal, cal_cfg['B'], cal_cfg.get('w') or {d: 1.0 for d in BK.DIMS}, jkey=jkey)
    else:
        dec = CB.decide_marginal(cal, cal_cfg['alpha'])
    return st, cal, dec


def dead_tests(cal, dec, rids):
    out = {}
    for d in BK.DIMS:
        if d not in cal.pool:
            continue
        a = dec['alpha'][d]
        pf = cal.p_floor[d]
        app = cal.pool[d][rids] >= 0
        sup = app & (cal.n_other[d][rids] >= cal.min_units)
        if 'threshold' in dec:
            sup &= ~np.isnan(dec['threshold'][rids])
            dead = sup & (pf[rids] >= a[rids])
        else:
            dead = sup & (pf[rids] > a[rids])
        out[d] = {'applicable': int(app.sum()), 'unsupported': int((app & ~sup).sum()), 'dead': int(dead.sum())}
    return out


def per_dim_excess(F, dec, cal, rids):
    rows = F.rows
    B = cal.benign_units()
    out = {}
    for d in BK.DIMS:
        if d not in dec['dims']:
            continue
        c = dec['dims'][d]
        t = [r for r in rids if c[r] >= 0]
        b = [x for x in B if c[x] >= 0]
        out[d] = EV.joint_boot([rows[r]['cluster'] for r in t], (c[t] == CB.POS).astype(float),
                               [rows[x]['cluster'] for x in b], (c[b] == CB.POS).astype(float), n_boot=500)
    return out


def campaign_table(F, dec, cal, rids):
    rows = F.rows
    U = dec['union']
    B = cal.benign_units()
    out = {}
    for camp in ('same_month', 'mixed_month'):
        t = [r for r in rids if rows[r]['campaign'] == camp]
        b = [x for x in B if rows[x]['campaign'] == camp]
        out[camp] = EV.joint_boot([rows[r]['cluster'] for r in t], (U[t] == CB.POS).astype(float),
                                  [rows[x]['cluster'] for x in b], (U[b] == CB.POS).astype(float), n_boot=500)
        out[camp]['target_unknown'] = int((U[t] == CB.UNK).sum())
    k1, n1 = out['mixed_month']['benign_pos'], out['mixed_month']['n_benign']
    k0, n0 = out['same_month']['benign_pos'], out['same_month']['n_benign']
    out['benign_mixed_vs_same_fisher_p'] = fisher(k1, n1 - k1, k0, n0 - k0)
    return out


def fisher(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]] (log-space hypergeometric)."""
    from math import lgamma, exp
    n = a + b + c + d
    r1, c1 = a + b, a + c
    lf = lambda x: lgamma(x + 1)
    def lp(x):
        return lf(r1) + lf(n - r1) + lf(c1) + lf(n - c1) - lf(n) - lf(x) - lf(r1 - x) - lf(c1 - x) - lf(n - r1 - c1 + x)
    obs = lp(a)
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    return float(min(1.0, sum(exp(lp(x)) for x in range(lo, hi + 1) if lp(x) <= obs + 1e-9)))


def template_table(F, dec, cal):
    rows = F.rows
    U = dec['union']
    per = collections.defaultdict(lambda: [0, 0, 0])
    for b in cal.benign_units():
        k = rows[b]['template_key']
        per[k][0] += U[b] == CB.POS
        per[k][1] += 1
        per[k][2] += U[b] == CB.UNK
    tab = {k: {'k': int(a), 'n': int(n), 'unknown': int(u), 'rate': a / n, 'wilson95': EV.wilson(int(a), int(n))}
           for k, (a, n, u) in sorted(per.items())}
    rates = [v['rate'] for v in tab.values() if v['n'] >= 50]
    # homogeneity: chi-square dispersion of template union rates (templates with n >= 50)
    ks = np.array([v['k'] for v in tab.values() if v['n'] >= 50], float)
    ns = np.array([v['n'] for v in tab.values() if v['n'] >= 50], float)
    p = ks.sum() / ns.sum()
    chi2 = float((((ks - ns * p) ** 2) / (ns * p * (1 - p))).sum()) if len(ks) and 0 < p < 1 else None
    return {'per_template': tab, 'n_templates_n50': len(rates), 'max_rate_n50': max(rates) if rates else None,
            'min_rate_n50': min(rates) if rates else None, 'pooled_rate_n50': float(p) if len(ks) else None,
            'chi2_dispersion': chi2, 'df': len(ks) - 1}


def full(F, controls, dec, cal, name, extra=True):
    rows = F.rows
    out = {'all': EV.summarize(F, dec, cal, controls=controls, boot=True, extra=extra)}
    Dr = [r for r in F.T if S.half(rows[r]['cluster']) == 0]
    Er = [r for r in F.T if S.half(rows[r]['cluster']) == 1]
    out['E'] = EV.summarize(F, dec, cal, controls=controls, boot=True, rid_filter=Er,
                            benign_filter=lambda r: S.half(r['cluster']) == 1)
    out['D'] = EV.summarize(F, dec, cal, controls=controls, boot=False, rid_filter=Dr,
                            benign_filter=lambda r: S.half(r['cluster']) == 0)
    T = np.array(F.T)
    out['dead_tests'] = dead_tests(cal, dec, T)
    out['excess_by_dimension'] = per_dim_excess(F, dec, cal, T)
    out['campaign'] = campaign_table(F, dec, cal, T)
    out['templates'] = template_table(F, dec, cal)
    print(EV.brief(name, out['all']), flush=True)
    print(EV.brief('   E', out['E']), flush=True)
    return out


def main():
    t0 = time.time()
    ctx = S.Ctx()
    F, rows = ctx.F, ctx.F.rows
    controls = ctx.controls
    sel = json.load(open(paths.OUT / 'search.json'))['selected']
    FINAL_CFG, FINAL_CAL = DS.final(sel)
    res = {'final': {'cfg': FINAL_CFG, 'cal': FINAL_CAL, 'selection': 'e4_search.py on the development half; '
                     'coherent-witness gate (semantic rule, parameter-free); stage-2 template x campaign pools '
                     '(certified only where same-template same-campaign benign support exists; benign data only)'}}
    rb = EV.load_bank('repro')
    mb = ctx.bank
    designs = {}
    # ------------------------------------------------ baselines (native calibration)
    a25 = {d: 0.025 for d in BK.DIMS}
    for nm, sp, cc in (('F (repaired, R0)', repro_specs('F'), {'mode': 'marginal', 'alpha': a25, 'cal': 'crossfit'}),
                       ('R5', repro_specs('R5'), {'mode': 'marginal', 'alpha': a25}),
                       ('R5g', repro_specs('R5g'), {'mode': 'marginal', 'alpha': a25}),
                       ('R5g statistic, joint OR B=0.10', repro_specs('R5g'),
                        {'mode': 'joint', 'B': 0.10, 'w': {d: 1.0 for d in BK.DIMS}}),
                       ('R5g statistic, joint OR B=0.10, family x campaign', repro_specs('R5g'),
                        {'mode': 'joint', 'B': 0.10, 'w': {d: 1.0 for d in BK.DIMS}, 'joint_pool': 'family_campaign'})):
        st, cal, dec = decide_specs(rb, rows, sp, cc)
        designs[nm] = full(F, controls, dec, cal, nm, extra=False)
        designs[nm]['cal'] = cc
    # ------------------------------------------------ m2d designs
    for nm, cfg, cc in (('m2d units, R5g-equivalent statistic, alpha .025', DS.BASE, {'mode': 'marginal', 'alpha': a25}),
                        ('m2d units, R5g-equivalent statistic, joint B=0.10', DS.BASE,
                         {'mode': 'joint', 'B': 0.10, 'w': {d: 1.0 for d in BK.DIMS}, 'joint_pool': 'family_campaign'}),
                        ('FINAL statistic, marginal alpha .025 per dimension', FINAL_CFG, {'mode': 'marginal', 'alpha': a25}),
                        ('FINAL statistic, joint B=0.10, template stage-2 (pooled campaigns, no admissibility check)',
                         FINAL_CFG, dict(sel['cal'], joint_pool='template')),
                        ('FINAL statistic, strict same-month (template x campaign stage-2)', FINAL_CFG,
                         dict(sel['cal'], joint_pool='template_campaign')),
                        ('FINAL statistic, joint B=0.10, family x campaign stage-2', FINAL_CFG,
                         dict(sel['cal'], joint_pool='family_campaign')),
                        ('FINAL without coherent-witness gate', sel['cfg'], FINAL_CAL),
                        ('FINAL', FINAL_CFG, FINAL_CAL)):
        st, cal, dec = decide_specs(mb, rows, DS.specs(cfg), cc, cfg=cfg)
        designs[nm] = full(F, controls, dec, cal, nm, extra=(nm == 'FINAL'))
        designs[nm]['cal'] = cc
        designs[nm]['cfg'] = cfg
        if nm == 'FINAL':
            final = (st, cal, dec)
        if nm.startswith('FINAL statistic, joint B=0.10, template stage-2'):
            pooled = dec
    # frozen V4.4 M2-O4 (arm A of the repaired pipeline's paired frame): target calls only
    A = {}
    for line in gzip.open(paths.FABLE_SCR / 'orig_out' / 'calls.jsonl.gz', 'rt'):
        r = json.loads(line)
        A[r['trace_id']] = r['A']['u']
    v44 = {'positive': sum(v is True for v in A.values()), 'n': len(A),
           'controls': {k: {'n': len([t for t in c['ids'] if t in A]),
                            'fires': sum(A.get(t) is True for t in c['ids'])} for k, c in controls.items()},
           'note': 'frozen V4.4 M2-O4 calls (arm A, regenerated); its own execution-level benign control was 8.30% '
                   '(b2b) / 9.38% (cross-fixture) in a different frame; no benign units of this frame'}
    designs['frozen V4.4 M2-O4'] = v44
    res['designs'] = designs
    paths.jdump(res, 'evaluation.json')
    print('evaluation written', round(time.time() - t0), 's', flush=True)

    # ------------------------------------------------ calls ledger (FINAL)
    st, cal, dec = final
    honest = DS.gated_stat(mb, dict(FINAL_CFG, honest=True))
    adm, verified = DS.admissibility_mask() if FINAL_CAL.get('admissibility') else (None, None)
    cntb = collections.Counter(rows[b]['template_key'] + '|' + rows[b]['campaign'] for b in cal.benign_units())
    s2_specific = {k for k, v in cntb.items() if v >= cal.min_units + 1}
    led = []
    for tid in sorted(F.frame_ids):
        rid = F.rid_of.get(tid)
        if rid is None:
            led.append({'trace_id': tid, 'call': 'unknown', 'category': 'unknown', 'reason': 'no_early_reference_pair'})
            continue
        r = rows[rid]
        dims = {}
        incomplete = relevant = False
        for d in BK.DIMS:
            c = dec['dims'].get(d)
            if c is None or c[rid] == CB.NAP:
                continue
            lo, hi = st[d][0][rid], st[d][1][rid]
            hh = honest[d][1][rid]
            inc = bool(hh > hi) if np.isfinite(hi) else False
            incomplete |= inc
            a = dec['alpha'][d][rid]
            # would the honest (missing-as-possible-discrepancy) upper bound alarm?
            if inc and c[rid] == CB.NEG:
                relevant |= True if not np.isfinite(hh) else bool(cal.p_at(d, rid, hh) < a)
            dims[d] = {'call': EV.lab(c[rid]), 'lo': float(lo), 'hi': float(hi) if np.isfinite(hi) else 'inf',
                       'hi_honest': float(hh) if np.isfinite(hh) else 'inf', 'p_lo': float(cal.p_lo[d][rid]),
                       'p_hi': float(cal.p_hi[d][rid]), 'alpha_d': float(a), 'n_calibration': int(cal.n_other[d][rid]),
                       'dead_test': bool(cal.p_floor[d][rid] >= a)}
        u = dec['union'][rid]
        cat = ('calibrated_alarm' if u == CB.POS else 'unknown' if u == CB.UNK else
               'no_alarm_incomplete_evidence' if incomplete else 'no_alarm_complete_evidence')
        why = None
        if u == CB.UNK and 'admissible' in dec and not dec['admissible'][rid]:
            why = 'inadmissible_comparison_structure_or_configuration'
        elif u == CB.UNK:
            if np.isnan(dec['threshold'][rid]):
                why = 'insufficient_campaign_compatible_calibration_support'
            elif any(cal.n_other[d][rid] < cal.min_units for d in dims if d in cal.n_other):
                why = 'insufficient_stage1_support'
            else:
                why = 'undetermined_statistic_missing_evidence'
        led.append({'trace_id': tid, 'family': r['family'], 'lep': r['lep'], 'topology': r['topology'],
                    'mode': r['mode'], 'campaign': r['campaign'], 'half': 'D' if S.half(r['cluster']) == 0 else 'E',
                    'call': EV.lab(u), 'category': cat, 'unknown_reason': why,
                    'uncertified_pooled_template_call': EV.lab(pooled['union'][rid]) if u == CB.UNK else None,
                    'calibration_stratum': ('campaign_specific' if r['template_key'] + '|' + r['campaign'] in s2_specific
                                            else 'pooled_campaigns_effect_not_identifiable'),
                    'metadata_unverifiable': bool(not verified[rid]) if verified is not None else None,
                    'incomplete_decision_relevant': bool(relevant) if cat ==
                    'no_alarm_incomplete_evidence' else None, 'threshold_m': float(dec['threshold'][rid])
                    if np.isfinite(dec['threshold'][rid]) else None, 'dims': dims})
    with gzip.open(paths.OUT / 'calls_ledger.jsonl.gz', 'wt') as fh:
        for x in led:
            fh.write(json.dumps(x, sort_keys=True) + '\n')
    cats = collections.Counter(x['category'] for x in led)
    print('ledger', dict(cats), collections.Counter(x.get('reason') or x.get('unknown_reason') for x in led
                                                     if x['category'] == 'unknown'), flush=True)

    # ------------------------------------------------ frontier
    fr = []
    Er = [r for r in F.T if S.half(rows[r]['cluster']) == 1]
    def point(label, cfg_or_specs, bank, cc):
        is_cfg = isinstance(cfg_or_specs, dict) and 'typed' in cfg_or_specs
        sp = DS.specs(cfg_or_specs) if is_cfg else cfg_or_specs
        st, cal, dec = decide_specs(bank, rows, sp, cc, cfg=cfg_or_specs if is_cfg else None)
        a = EV.summarize(F, dec, cal, controls=controls, boot=False)
        e = EV.summarize(F, dec, cal, controls=controls, boot=False, rid_filter=Er,
                         benign_filter=lambda r: S.half(r['cluster']) == 1)
        T = np.array(F.T)
        dt = dead_tests(cal, dec, T)
        ctl = lambda s: {k: (v.get('fires_on_known_dimension', v['fires']), v['n']) for k, v in s['controls'].items()}
        fr.append({'label': label, 'cal': cc, 'benign_all_units': a['benign']['union_rate_all_units'],
                   'benign_evaluable_units': a['benign']['union_rate_evaluable_units'],
                   'benign_E': e['benign']['union_rate_all_units'],
                   'target_rate': a['targets']['positive'] / a['targets']['n'], 'positives': a['targets']['positive'],
                   'unknown': a['targets']['unknown'], 'target_rate_E': e['targets']['positive'] / e['targets']['n'],
                   'per_dim_benign': {d: a['benign'][d]['rate'] for d in BK.DIMS},
                   'controls_all': ctl(a), 'controls_E': ctl(e),
                   'dead_tests': {d: v['dead'] for d, v in dt.items()}})
        print(f"frontier {label[:40]:<40} {json.dumps(cc)[:80]:<80} benign {100 * fr[-1]['benign_all_units']:.2f}% "
              f"pos {fr[-1]['positives']}", flush=True)
    stats = {'FINAL statistic': (FINAL_CFG, mb), 'R5g-equivalent statistic (m2d units)': (dict(DS.BASE), mb),
             'R5g (sensitivity investigation)': (repro_specs('R5g'), rb), 'F count statistic': (repro_specs('F'), rb)}
    for label, (cfg, bank) in stats.items():
        for B in BUDGETS:
            point(label, cfg, bank, {'mode': 'joint', 'B': B, 'w': {d: 1.0 for d in BK.DIMS}, 'joint_pool': 'template'})
            if label == 'FINAL statistic':
                point(label, cfg, bank, dict(FINAL_CAL, B=B))
            point(label, cfg, bank, {'mode': 'marginal', 'alpha': {d: B / 4 for d in BK.DIMS}})
        for a in ALPHAS:
            point(label, cfg, bank, {'mode': 'marginal', 'alpha': {d: a for d in BK.DIMS}})
    paths.jdump({'points': fr, 'budgets': BUDGETS, 'alphas': ALPHAS}, 'frontier.json')

    # ------------------------------------------------ ablations (one factor at a time from FINAL)
    ab = []
    for fac, opts in S.OPTIONS.items():
        for v in opts:
            cfg = dict(FINAL_CFG, **{fac: v})
            st, cal, dec = decide_specs(mb, rows, DS.specs(cfg), FINAL_CAL, cfg=cfg)
            e = EV.summarize(F, dec, cal, controls=controls, boot=True, rid_filter=Er,
                             benign_filter=lambda r: S.half(r['cluster']) == 1)
            a = EV.summarize(F, dec, cal, controls=controls, boot=False)
            ab.append({'factor': fac, 'value': v, 'is_final': v == FINAL_CFG[fac], 'E': e, 'all_targets': a['targets'],
                       'all_benign': a['benign'], 'all_controls': a['controls']})
            print('ablation', fac, v, EV.brief('', e)[:160], flush=True)
    for v in (None,):
        cfg = dict(FINAL_CFG, gate=v)
        st, cal, dec = decide_specs(mb, rows, DS.specs(cfg), FINAL_CAL, cfg=cfg)
        e = EV.summarize(F, dec, cal, controls=controls, boot=True, rid_filter=Er,
                         benign_filter=lambda r: S.half(r['cluster']) == 1)
        a = EV.summarize(F, dec, cal, controls=controls, boot=False)
        ab.append({'factor': 'gate', 'value': v, 'is_final': False, 'E': e, 'all_targets': a['targets'],
                   'all_benign': a['benign'], 'all_controls': a['controls']})
        print('ablation gate', v, EV.brief('', e)[:160], flush=True)
    # calibration variants of FINAL
    calv = []
    for nm, cc in (('FINAL (configuration-compatible; campaign-specific stage-2 where identifiable)', FINAL_CAL),
                   ('configuration-verified only', dict(FINAL_CAL, admissibility='config_verified')),
                   ('strict same-month stage-2', {k: v for k, v in dict(FINAL_CAL, joint_pool='template_campaign').items()
                                                  if k != 'admissibility'}),
                   ('stage-2 template (pooled campaigns)', dict(FINAL_CAL, joint_pool='template')),
                   ('stage-2 family x campaign', dict(FINAL_CAL, joint_pool='family_campaign')),
                   ('stage-2 family x topology x campaign', dict(FINAL_CAL, joint_pool='family_topology_campaign')),
                   ('stage-1 template x campaign pools', dict(FINAL_CAL, pool='template_campaign')),
                   ('company / repository clusters (LOCO + designation)', dict(FINAL_CAL, cluster='company')),
                   ('equal weights', dict(FINAL_CAL, w={d: 1.0 for d in BK.DIMS})),
                   ('cross-fit two folds', dict(FINAL_CAL, cal='crossfit')),
                   ('min support 19', dict(FINAL_CAL, min_units=19))):
        st, cal, dec = decide_specs(mb, rows, DS.specs(FINAL_CFG), cc, cfg=FINAL_CFG)
        e = EV.summarize(F, dec, cal, controls=controls, boot=True, rid_filter=Er,
                         benign_filter=lambda r: S.half(r['cluster']) == 1)
        a = EV.summarize(F, dec, cal, controls=controls, boot=True)
        calv.append({'variant': nm, 'cal': cc, 'E': e, 'all': a, 'campaign': campaign_table(F, dec, cal, np.array(F.T))})
        print('calibration', nm, EV.brief('', a)[:170], flush=True)
    paths.jdump({'ablations': ab, 'calibration_variants': calv}, 'ablations.json')
    print('done', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
