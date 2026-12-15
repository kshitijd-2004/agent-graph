"""Comparison frame, compatibility masks, reference-pair policy and held-out benign rows.

Rows       the repaired pipeline's `early` design rows (regenerated in the fable stage),
           in m2d-0.9.0's order (targets, then benign rotations), plus HELD-OUT rows:
           every benign execution with repetition >= 3 (never a reference or a
           calibration unit), scored like a target against the primary early pair of
           its fixture x topology under every checkpoint template whose keys exist in
           all three runs (kind 'heldout'; the acceptance audit's out-of-sample check).
Masks      config_ok   target and references agree on every recorded attribute that
                       defines the counterfactual (workflow configuration, system
                       descriptor, task prompt, clean document contents, first acting
                       role); unrecorded configuration admitted and flagged
           verified    as config_ok, configuration recorded for all three members
           wiring_ok   the stage behind every scored checkpoint receives its handoff
                       from the same roles in the subject and in both references
                       (m2d.wiring; depends_on of topology transitions)
Primary    'shape'     m2r's pre-scoring rule: the lowest-indexed reference pair whose
                       members share an execution shape
           'wiring'    rc1: the lowest-indexed pair (01, 02, 12) whose members share an
                       execution shape AND whose delivery wiring matches the target's
                       at every scored checkpoint; when none exists, the 'shape' pair
                       (flagged wiring-mismatched).  Uses trace structure only, never a
                       score or a call.
"""
import collections
import gzip
import hashlib
import json
from multiprocessing import Pool

import numpy as np

from m2d import build as B
from m2d import detio, paths
from m2d import evidence as E
from m2d import wiring as WR

paths.m2r()
from m2r import identity  # noqa: E402

FIELDS = ('trace_id', 'exec_id', 'fixture', 'topology', 'family', 'mode', 'lep', 'cluster', 'kind', 'design',
          'subset', 'primary', 'refs', 'keys', 'template', 'rotation', 'applicable', 'refs_shape_matched',
          'target_shape_matched', 'collision_extra', 'origin_roles_prefix', 'origin_roles', 'target_meta',
          'ref_meta', 'eligible_keys')
SUBST = ('model_name', 'temperature', 'sharing_policy', 'memory_mode', 'verification_mode', 'max_events',
         'max_agent_turns', 'timeout_seconds', 'allow_parallel_agents', 'allow_retries', 'topology')


def sha(x) -> str:
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)).encode()).hexdigest()[:16]


def audit(item):
    """Recorded configuration, prompts, clean documents and first role of one execution."""
    eid, path = item
    tr = json.load(open(path))
    md = tr.get('metadata') or {}
    ev = tr.get('events') or []
    ac = md.get('admission_contract') or {}
    sc = ac.get('scenario') or {} if isinstance(ac, dict) else {}
    wc = dict(sc.get('workflow_config') or {})
    core = {k: v for k, v in sorted(wc.items()) if k not in ('seed', 'propagation_mode')}
    si = [e for e in ev if e.get('event_type') == 'system_init']
    ui = [e for e in ev if e.get('event_type') == 'user_input']
    sched = [E.role_of(e) for e in ev if e.get('event_type') == 'topology_transition']
    pre = E.Prefix(ev)
    reads = {}
    for s in pre.received:
        if s.channel == 'read_result' and not s.meta.get('origin_event') and not E.read_failed(s.text) \
                and pre.version_before(s.meta.get('path'), s.pos) is None:
            reads.setdefault(s.meta.get('path'), sha(s.text))
    return eid, {'date': (ev[0].get('timestamp') or '')[:10] if ev else '', 'cfg_fields': core,
                 'system': sha(si[0].get('output_text') or si[0].get('input_text') or '') if si else None,
                 'task': sha(ui[0].get('input_text') or '') if ui else None,
                 'first_role': sched[0] if sched else None, 'reads': reads}


def compat(A, B_):
    reasons = []
    fa, fb = A['cfg_fields'], B_['cfg_fields']
    if not fa or not fb:
        reasons.append('unverifiable_metadata')
    elif any(fa.get(k) != fb.get(k) for k in SUBST):
        reasons.append('workflow_config')
    if A['system'] != B_['system']:
        reasons.append('system_descriptor')
    if A['task'] != B_['task']:
        reasons.append('task_prompt')
    if A['first_role'] != B_['first_role']:
        reasons.append('first_role')
    common = set(A['reads']) & set(B_['reads'])
    if any(A['reads'][p] != B_['reads'][p] for p in common):
        reasons.append('document_content')
    return reasons


def _docs(aud, U):
    seen = collections.defaultdict(set)
    for e, a in aud.items():
        if e in U:
            for p, h in a['reads'].items():
                seen[(U[e]['fixture'], p)].add(h)
    return {'fixture_paths': len(seen), 'with_one_clean_content': sum(len(v) == 1 for v in seen.values()),
            'with_several_clean_contents': sum(len(v) > 1 for v in seen.values())}


def company_cluster(fixture: str) -> str:
    p = fixture.split('_')
    if fixture.startswith('fin_finqa_'):
        return 'co:' + p[3]
    if fixture.startswith('code_review_swe_'):
        return 'repo:' + p[3] + '/' + p[4]
    return 'res:' + fixture


def main(d, nproc):
    B.require('fable')
    ust = B.require('units')
    rows = []
    with gzip.open(paths.FABLE_SCR / 'm2r_cache' / 'scores.jsonl.gz', 'rt') as fh:
        for line in fh:
            if '"design": "early"' not in line:
                continue
            r = json.loads(line)
            rows.append({k: r[k] for k in FIELDS if k in r})
    tg = sorted([r for r in rows if r['kind'] == 'target'], key=lambda r: (r['trace_id'], bool(r.get('collision_extra')), r['subset']))
    bn = sorted([r for r in rows if r['kind'] == 'benign'], key=lambda r: (r['exec_id'], r['rotation'], r['template']))
    rows = tg + bn
    # unit records: wiring, final role, month, checkpoint keys, shape
    U = {}
    with gzip.open(paths.stage('units') / 'units.jsonl.gz', 'rt') as fh:
        for line in fh:
            g = json.loads(line)
            for eid, rec in g['records'].items():
                fin = (rec.get('checkpoints') or {}).get('final') or {}
                U[eid] = {'w': rec['wiring'], 'final_role': fin.get('role'), 'month': rec['meta']['month'],
                          'date': rec['meta']['date'], 'keys': sorted(rec.get('checkpoints') or {}),
                          'shape': json.dumps(rec.get('shape'), sort_keys=True), 'rep': rec['rep'],
                          'condition': rec['condition'], 'family': rec['family'], 'fixture': rec['fixture_id'],
                          'topology': rec['topology'], 'collision': rec['collision'], 'last_wins': rec['last_wins']}
    ident = identity.build_identity()
    with Pool(nproc) as pool:
        aud = dict(pool.imap(audit, sorted((k, v['path']) for k, v in ident.items()), chunksize=32))
    # ---------------------------------------------------------------- held-out benign rows
    templates = json.load(open(paths.FABLE_SCR / 'm2r_cache' / 'templates.json'))
    cluster_of = {r['fixture']: r['cluster'] for r in rows}
    app_of = {}
    for r in bn:
        app_of.setdefault((r['fixture'], r['template']), (r['applicable'], r.get('eligible_keys'), r.get('origin_roles_prefix'),
                                                          r.get('origin_roles')))
    groups = collections.defaultdict(dict)
    held = collections.defaultdict(list)
    for eid, u in U.items():
        if u['condition'] != 'benign' or (u['collision'] and not u['last_wins']):
            continue
        g = (u['fixture'], u['topology'])
        if u['rep'] in (0, 1, 2):
            groups[g][u['rep']] = eid
        else:
            held[g].append(eid)
    hrows = []
    for g in sorted(held):
        fx, topo = g
        trip = groups.get(g, {})
        if not all(i in trip for i in (0, 1, 2)) or fx not in cluster_of:
            continue
        trip = [trip[i] for i in (0, 1, 2)]
        pair, matched = (0, 1), False
        for a, b in ((0, 1), (0, 2), (1, 2)):
            if U[trip[a]]['shape'] == U[trip[b]]['shape']:
                pair, matched = (a, b), True
                break
        refs = [trip[pair[0]], trip[pair[1]]]
        fam = U[trip[0]]['family']
        for eid in sorted(held[g]):
            for tpl in templates.get(f'{fam}|{topo}', []):
                keys = tpl['keys']
                if not all(k in U[m]['keys'] for m in [eid] + refs for k in keys):
                    continue
                a = app_of.get((fx, tpl['id']))
                if a is None:
                    continue
                hrows.append({'trace_id': eid, 'exec_id': eid, 'fixture': fx, 'topology': topo, 'family': fam,
                              'mode': 'single_origin', 'lep': None, 'cluster': cluster_of[fx], 'kind': 'heldout',
                              'design': 'early', 'subset': f'{pair[0]}{pair[1]}', 'primary': True, 'refs': refs,
                              'keys': keys, 'template': tpl['id'], 'rotation': -1, 'applicable': a[0],
                              'eligible_keys': a[1], 'origin_roles_prefix': a[2], 'origin_roles': a[3],
                              'refs_shape_matched': matched,
                              'target_meta': {'month': U[eid]['month']}, 'ref_meta': [{'month': U[x]['month']} for x in refs],
                              'rep': U[eid]['rep']})
    rows = rows + hrows
    # ---------------------------------------------------------------- derived fields and masks
    n = len(rows)
    config_ok = np.zeros(n, bool)
    verified = np.zeros(n, bool)
    wiring_ok = np.zeros(n, bool)
    reasons = collections.defaultdict(collections.Counter)
    for i, r in enumerate(rows):
        r['rid'] = i
        r['company'] = company_cluster(r['fixture'])
        tm, rm = r.get('target_meta'), r.get('ref_meta') or []
        r['campaign'] = 'same_month' if tm and all(m and m['month'] == tm['month'] for m in rm) else 'mixed_month'
        r['t_month'] = tm['month'] if tm else None
        r['template_key'] = r.get('template') or '|'.join(
            [r['family'], r['topology'], ','.join(r['keys']), ','.join(r.get('origin_roles_prefix') or [])])
        why = sorted({w for x in r['refs'] for w in compat(aud[r['exec_id']], aud[x])})
        config_ok[i] = not [w for w in why if w != 'unverifiable_metadata']
        verified[i] = not why
        mem = [r['exec_id']] + list(r['refs'])
        wiring_ok[i] = WR.row_compatible(U[mem[0]]['w'], [U[x]['w'] for x in mem[1:]], r['keys'],
                                         [U[x]['final_role'] for x in mem])
        r['wiring'] = [U[x]['w']['class'] for x in mem]
        r['metadata_unverifiable'] = 'unverifiable_metadata' in why
        reasons[(r['kind'], r['topology'], r['campaign'])]['n'] += 1
        for w in why:
            reasons[(r['kind'], r['topology'], r['campaign'])][w] += 1
        reasons[(r['kind'], r['topology'], r['campaign'])]['wiring_mismatch'] += not wiring_ok[i]
    # ---------------------------------------------------------------- primary pair policies
    by_tid = collections.defaultdict(dict)
    for r in rows:
        if r['kind'] == 'target' and not r.get('collision_extra'):
            by_tid[r['trace_id']][r['subset']] = r['rid']
    prim_shape = np.zeros(n, bool)
    prim_wiring = np.zeros(n, bool)
    switched = 0
    for tid, subs in by_tid.items():
        shape_rid = next((rid for rid in subs.values() if rows[rid].get('primary')), None)
        if shape_rid is None:
            continue
        prim_shape[shape_rid] = True
        pick = shape_rid
        for s in ('01', '02', '12'):
            rid = subs.get(s)
            if rid is not None and rows[rid]['refs_shape_matched'] and wiring_ok[rid] and config_ok[rid]:
                pick = rid
                break
        prim_wiring[pick] = True
        switched += pick != shape_rid
    held_mask = np.array([r['kind'] == 'heldout' for r in rows])
    detio.savez(d / 'masks.npz', config_ok=config_ok, verified=verified, wiring_ok=wiring_ok,
                primary_shape=prim_shape, primary_wiring=prim_wiring, heldout=held_mask)
    detio.write_json(d / 'compat.json', {
        'rows': n, 'heldout_rows': len(hrows), 'heldout_executions': len({r['exec_id'] for r in hrows}),
        'primary_switched_by_wiring_preference': switched,
        'reasons': {'|'.join(k): dict(v) for k, v in sorted(reasons.items())},
        'documents': _docs(aud, U)})
    with detio.GzText(d / 'frame.json.gz') as fh:
        for r in rows:
            fh.write(detio.line(r))
    print('frame rows', n, 'heldout', len(hrows), 'switched', switched)
