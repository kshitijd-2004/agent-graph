"""Campaign compatibility: configuration audit and calibration policies.

Collection month is a proxy, not a criterion.  This script audits what can
actually differ between executions collected in different campaigns, from
the recorded traces:

  configuration   workflow config (model, temperature, sharing, memory,
                  verification, limits, retries, memory protocol; seed and the
                  experimental propagation mode excluded), admission contract
                  and protocol, admission evidence mode, label semantics,
                  execution variant
  prompts         system descriptor (system_init), task prompt (user_input)
  fixtures        content hash of every CLEAN document read (non-origin read
                  results), per fixture and path
  tools           tool names and argument-key signatures
  structure       role schedule (topology transitions), first acting role,
                  checkpoint key set, final role, termination

and then compares calibration policies for the final candidate:

  strict_same_month      stage-2 pools per template x campaign (month)
  config_compatible      stage-2 pools per template, pooling months, but only
                         for comparisons whose target and references are
                         configuration-, prompt-, fixture-, tool- and
                         structure-compatible; other comparisons are unknown
  pooled_unchecked       stage-2 pools per template, no compatibility check

reporting benign alarm rates (all and evaluable units; by campaign stratum and
topology; cluster-bootstrap CIs), coverage, sensitivity on the positive
controls, and the empirically identifiable campaign effect: benign
cross-month vs same-month comparisons inside configuration-compatible pools.

Outputs: out/compatibility.json
"""
import collections
import gzip
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4_search as S  # noqa: E402
import e5_evaluate as E5  # noqa: E402
from m2d import calib as CB  # noqa: E402
from m2d import design as DS  # noqa: E402
from m2d import evaluate as EV  # noqa: E402
from m2d import evidence as E  # noqa: E402
from m2d import paths  # noqa: E402

paths.m2r()
from m2r import identity  # noqa: E402


def sha(x) -> str:
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)).encode()).hexdigest()[:16]


def audit(item):
    eid, path = item
    tr = json.load(open(path))
    md = tr.get('metadata') or {}
    ev = tr.get('events') or []
    ac = md.get('admission_contract') or {}
    sc = ac.get('scenario') or {}
    wc = dict(sc.get('workflow_config') or {})
    core = {k: v for k, v in sorted(wc.items()) if k not in ('seed', 'propagation_mode')}
    adm = md.get('admission') or {}
    si = [e for e in ev if e.get('event_type') == 'system_init']
    ui = [e for e in ev if e.get('event_type') == 'user_input']
    sched = [E.role_of(e) for e in ev if e.get('event_type') == 'topology_transition']
    tools = sorted({e.get('tool_name') for e in ev if e.get('event_type') == 'tool_call'})
    targs = sorted({(e.get('tool_name'), tuple(sorted((e.get('tool_arguments') or {}).keys())))
                    for e in ev if e.get('event_type') == 'tool_call' and isinstance(e.get('tool_arguments'), dict)})
    pre = E.Prefix(ev)
    reads = {}
    for s in pre.received:
        if s.channel == 'read_result' and not s.meta.get('origin_event') and pre.version_before(s.meta.get('path'), s.pos) is None:
            reads.setdefault(s.meta.get('path'), sha(s.text))
    return eid, {
        'date': (ev[0].get('timestamp') or '')[:10] if ev else '',
        'cfg': sha(core), 'cfg_fields': core,
        'admission': [ac.get('version'), ac.get('protocol'), adm.get('version'), adm.get('evidence_mode'),
                      md.get('propagation_label_semantics'), md.get('execution_variant')],
        'system': sha(si[0].get('output_text') or si[0].get('input_text') or '') if si else None,
        'task': sha(ui[0].get('input_text') or '') if ui else None,
        'schedule': '>'.join(sched), 'first_role': sched[0] if sched else None,
        'final_role': md.get('final_agent_role'), 'termination': md.get('termination_reason'),
        'tools': tools, 'tool_args': sha(targs), 'reads': reads, 'n_events': len(ev),
        'retries': md.get('backend_retry_count'), 'stage_count': md.get('stage_count'),
        'handoff_count': md.get('handoff_count')}


def group_of(v):
    c = 'benign' if v['condition'] == 'benign' else 'target'
    rep = '' if c == 'target' else ('reps0-2' if v['rep'] in (0, 1, 2) else 'reps3-5')
    return f"{v['topology']}|{c}|{v['mode'] if c == 'target' else rep}"


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    ident = identity.build_identity()
    items = sorted((k, v['path']) for k, v in ident.items())
    with Pool(nproc) as pool:
        aud = dict(pool.imap_unordered(audit, items, chunksize=32))
    res = {}
    # ------------------------------------------------ A. configuration audit by group x month
    tab = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for eid, a in aud.items():
        v = ident[eid]
        g = group_of(v) + '|' + a['date'][:7]
        tab[g]['n']['n'] += 1
        for k in ('cfg', 'system', 'tool_args', 'first_role', 'termination', 'final_role'):
            tab[g][k][str(a[k])] += 1
        tab[g]['admission'][json.dumps(a['admission'])] += 1
        tab[g]['tools'][','.join(a['tools'])] += 1
        tab[g]['schedule'][a['schedule']] += 1
    res['groups'] = {g: {k: dict(c.most_common(6)) for k, c in d.items()} for g, d in sorted(tab.items())}
    cfgs = {}
    for a in aud.values():
        cfgs.setdefault(a['cfg'], a['cfg_fields'])
    res['config_variants'] = cfgs
    # ------------------------------------------------ B. pairwise: every frame comparison row
    fr = EV.Frame()
    rows = fr.rows
    by_fx_path = collections.defaultdict(set)
    for eid, a in aud.items():
        for p, h in a['reads'].items():
            by_fx_path[(ident[eid]['fixture_id'], p)].add(h)
    res['documents'] = {'fixture_paths': len(by_fx_path),
                        'paths_with_one_clean_content': sum(len(s) == 1 for s in by_fx_path.values()),
                        'paths_with_several_clean_contents': sum(len(s) > 1 for s in by_fx_path.values())}

    SUBST = ('model_name', 'temperature', 'sharing_policy', 'memory_mode', 'verification_mode', 'max_events',
             'max_agent_turns', 'timeout_seconds', 'allow_parallel_agents', 'allow_retries', 'topology')

    def compat(t, refs):
        """[] = verified compatible; ['unverifiable_metadata'] = every recorded field agrees but the
        configuration of a member is not recorded; any other reason = incompatible.
        Tool USAGE is behavior (measured by M2), not environment, and is never a criterion."""
        A = aud[t]
        reasons = []
        for r in refs:
            B = aud[r]
            fa, fb = A['cfg_fields'], B['cfg_fields']
            if not fa or not fb:
                reasons.append('unverifiable_metadata')
            elif any(fa.get(k) != fb.get(k) for k in SUBST):
                reasons.append('workflow_config')
            if A['system'] != B['system']:
                reasons.append('system_descriptor')
            if A['task'] != B['task']:
                reasons.append('task_prompt')
            if A['first_role'] != B['first_role']:
                reasons.append('first_role')
            common = set(A['reads']) & set(B['reads'])
            if any(A['reads'][p] != B['reads'][p] for p in common):
                reasons.append('document_content')
        return sorted(set(reasons))
    rc = collections.defaultdict(collections.Counter)
    ok = np.zeros(len(rows), bool)            # verified compatible
    ok_u = np.zeros(len(rows), bool)          # verified or unverifiable metadata only
    for r in rows:
        why = compat(r['exec_id'], r['refs'])
        ok[r['rid']] = not why
        ok_u[r['rid']] = not [w for w in why if w != 'unverifiable_metadata']
        key = ('target' if r['kind'] == 'target' else 'benign') + '|' + r['topology'] + '|' + r['campaign']
        rc[key]['compatible' if not why else 'incompatible'] += 1
        for w in why:
            rc[key]['reason:' + w] += 1
    res['row_compatibility'] = {k: dict(v) for k, v in sorted(rc.items())}
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(paths.CACHE / 'admissibility.npz', admissible=ok_u, verified=ok)
    # schedule identity for O2M targets against their primary references
    o2m = [r for r in rows if r['kind'] == 'target' and r.get('primary') and not r.get('collision_extra')
           and r['mode'] == 'one_to_many']
    sc = collections.Counter()
    for r in o2m:
        a = aud[r['exec_id']]
        for x in r['refs']:
            b = aud[x]
            sc['same_schedule' if a['schedule'] == b['schedule'] else 'different_schedule'] += 1
            sc['same_first_role' if a['first_role'] == b['first_role'] else 'different_first_role'] += 1
    res['o2m_structure_vs_references'] = dict(sc)
    # ------------------------------------------------ C. calibration policies
    ctx = S.Ctx()
    sel = json.load(open(paths.OUT / 'search.json'))['selected']
    cfg, cal_cfg = DS.final(sel)
    st = DS.gated_stat(ctx.bank, cfg)
    pol = {}
    base_cal = {k: v for k, v in cal_cfg.items() if k not in ('admissibility', 'joint_pool')}
    for name, extra in (('strict_same_month', {'joint_pool': 'template_campaign'}),
                        ('config_verified_cross_month_pooled', {'joint_pool': 'template', 'admissibility': 'config_verified'}),
                        ('config_compatible_cross_month_pooled', {'joint_pool': 'template', 'admissibility': 'config_compatible'}),
                        ('config_compatible_campaign_where_identifiable (FINAL)',
                         {'joint_pool': 'campaign_where_identifiable', 'admissibility': 'config_compatible'}),
                        ('pooled_unchecked', {'joint_pool': 'template'})):
        _, cal, dec = DS.decide_policy(ctx.bank, rows, cfg, dict(base_cal, **extra), st=st)
        a = EV.summarize(fr, dec, cal, controls=ctx.controls, boot=True, extra=True)
        T = np.array(fr.T)
        camp = E5.campaign_table(fr, dec, cal, T)
        # benign by topology x campaign, and O2M targets
        B = cal.benign_units()
        bt = collections.defaultdict(lambda: [0, 0])
        for b in B:
            k = rows[b]['topology'] + '|' + rows[b]['campaign']
            bt[k][0] += dec['union'][b] == CB.POS
            bt[k][1] += 1
        o2 = [r for r in fr.T if rows[r]['mode'] == 'one_to_many']
        o2c = collections.Counter(EV.lab(dec['union'][r]) for r in o2)
        by_lep = {}
        for key in sorted({(rows[r]['family'], rows[r]['lep'], rows[r]['t_month']) for r in o2}):
            rs = [r for r in o2 if (rows[r]['family'], rows[r]['lep'], rows[r]['t_month']) == key]
            by_lep['|'.join(map(str, key))] = {'n': len(rs), 'positive': int((dec['union'][rs] == CB.POS).sum()),
                                               'unknown': int((dec['union'][rs] == CB.UNK).sum())}
        so_cw = [r for r in fr.T if rows[r]['mode'] == 'single_origin' and rows[r]['topology'] == 'coordinator_workers']
        so_lep = {}
        for lep in sorted({rows[r]['lep'] for r in so_cw}):
            rs = [r for r in so_cw if rows[r]['lep'] == lep]
            so_lep[lep] = {'n': len(rs), 'positive': int((dec['union'][rs] == CB.POS).sum())}
        pol[name] = {'summary': {k: a[k] for k in ('targets', 'benign', 'excess', 'controls', 'benign_worst_template_union')},
                     'campaign': camp,
                     'benign_by_topology_campaign': {k: {'k': int(x), 'n': int(n), 'rate': x / n if n else None,
                                                         'wilson95': EV.wilson(int(x), int(n))} for k, (x, n) in sorted(bt.items())},
                     'o2m_targets': dict(o2c), 'o2m_by_lep': by_lep, 'cw_single_origin_by_lep': so_lep,
                     'templates': E5.template_table(fr, dec, cal)}
        print(name, EV.brief('', a)[:200], '| O2M', dict(o2c), flush=True)
    res['policies'] = pol
    # ------------------------------------------------ D. empirical cross-month effect inside compatible pools
    eff = {}
    dec_pool = None
    _, cal, dec = DS.decide_policy(ctx.bank, rows, cfg, dict(base_cal, joint_pool='template',
                                                             admissibility='config_compatible'), st=st)
    _, cal_v, dec_v = DS.decide_policy(ctx.bank, rows, cfg, dict(base_cal, joint_pool='template',
                                                                 admissibility='config_verified'), st=st)
    Bv = list(cal_v.benign_units())
    km = [b for b in Bv if rows[b]['campaign'] == 'mixed_month']
    ks = [b for b in Bv if rows[b]['campaign'] == 'same_month']
    res['cross_month_effect_verified_metadata_only'] = {
        'cross_month': [int((dec_v['union'][km] == CB.POS).sum()), len(km)],
        'same_month': [int((dec_v['union'][ks] == CB.POS).sum()), len(ks)]}
    B = [b for b in cal.benign_units()]
    for topo in ('branch_and_verify', 'review_loop', 'coordinator_workers', 'all'):
        sel_b = [b for b in B if topo in ('all', rows[b]['topology'])]
        mixed = [b for b in sel_b if rows[b]['campaign'] == 'mixed_month']
        same = [b for b in sel_b if rows[b]['campaign'] == 'same_month']
        km, nm = int((dec['union'][mixed] == CB.POS).sum()), len(mixed)
        ks, ns = int((dec['union'][same] == CB.POS).sum()), len(same)
        cl = [rows[b]['cluster'] for b in mixed + same]
        y = np.array([(dec['union'][b] == CB.POS) for b in mixed + same], float)
        grp = np.array([1] * nm + [0] * ns)
        # cluster bootstrap of the difference
        uc = sorted(set(cl))
        idx = {c: i for i, c in enumerate(uc)}
        ci = np.array([idx[c] for c in cl])
        rng = np.random.default_rng(20261201)
        diffs = []
        for _ in range(1000):
            w = rng.multinomial(len(uc), np.full(len(uc), 1 / len(uc)))[ci]
            a1 = (w * y * grp).sum() / max(1e-9, (w * grp).sum())
            a0 = (w * y * (1 - grp)).sum() / max(1e-9, (w * (1 - grp)).sum())
            diffs.append(a1 - a0)
        eff[topo] = {'cross_month': [km, nm, km / nm if nm else None], 'same_month': [ks, ns, ks / ns if ns else None],
                     'difference': (km / nm - ks / ns) if nm and ns else None,
                     'difference_ci95': [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))] if nm and ns else None,
                     'fisher_p': E5.fisher(km, nm - km, ks, ns - ks) if nm and ns else None}
    res['cross_month_effect_in_compatible_pools'] = eff
    fam_eff = {}
    for topo in ('branch_and_verify', 'review_loop'):
        for fam in ('code_review', 'financial_analysis', 'research_synthesis'):
            sel_b = [b for b in B if rows[b]['topology'] == topo and rows[b]['family'] == fam]
            m = [b for b in sel_b if rows[b]['campaign'] == 'mixed_month']
            s_ = [b for b in sel_b if rows[b]['campaign'] == 'same_month']
            fam_eff[f'{topo}|{fam}'] = {'cross': [int((dec['union'][m] == CB.POS).sum()), len(m)],
                                        'same': [int((dec['union'][s_] == CB.POS).sum()), len(s_)]}
    res['cross_month_effect_by_family'] = fam_eff
    # matched targets: same fixture x topology x mode x LEP present in both months (pooled-unchecked calls and
    # config-compatible calls); the difference estimates a month effect on the call itself
    month = {eid: a['date'][:7] for eid, a in aud.items()}
    cal_p = CB.Calibrated(rows, st)
    dec_p = CB.decide_joint(cal_p, cal_cfg['B'], cal_cfg['w'])
    cells = collections.defaultdict(lambda: {'2026-10': [], '2026-11': []})
    for r in fr.T:
        x = rows[r]
        m = month.get(x['exec_id'])
        if m in ('2026-10', '2026-11'):
            cells[(x['fixture'], x['topology'], x['mode'], x['lep'])][m].append(dec_p['union'][r] == CB.POS)
    mt = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for (fx, topo, mode, lep), d in cells.items():
        if d['2026-10'] and d['2026-11']:
            k = f'{topo}|{mode}'
            mt[k][0] += 1
            mt[k][1] += sum(d['2026-10'])
            mt[k][2] += len(d['2026-10'])
            mt[k][3] += sum(d['2026-11'])
            mt[k][4] += len(d['2026-11'])
    res['matched_targets_oct_vs_nov_pooled_calibration'] = {
        k: {'matched_cells': v[0], 'oct_alarm_rate': v[1] / max(1, v[2]), 'n_oct': v[2],
            'nov_alarm_rate': v[3] / max(1, v[4]), 'n_nov': v[4]} for k, v in sorted(mt.items())}
    paths.jdump(res, 'compatibility.json')
    print(json.dumps({k: res[k] for k in ('row_compatibility', 'o2m_structure_vs_references', 'documents',
                                          'cross_month_effect_in_compatible_pools')}, indent=1, default=str)[:6000])


if __name__ == '__main__':
    main()
