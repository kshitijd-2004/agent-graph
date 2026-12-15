#!/usr/bin/env python3.11
"""b10 -- trace-level reconciliation of the 180 recovered SciFact TRC-v2 executions (job 3714886).

Same per-trace checks as analysis/trc_v2_rerun/integration_20261202/r10_reconcile.py (identity, admission,
payload v2-fix-d4612a29 present and v1 absent, delivery in the allowed origin role, campaign window,
uniqueness), applied to the single consolidated recovery shard production_run/trc_v2_rec2_all/ against the
validated recovery manifest (sha256 66994dd4...).  Helper functions and constants are imported from r10
unchanged.  Read-only on every input.

Writes out/b10_reconciliation.json and out/b10_recovered_trace_ledger.jsonl (row format = r10 ledger).
Exit 1 if any integrity check fails.
"""
from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = '/u/kdhande/agent-graph/agent-graph-v3'
sys.path.insert(0, os.path.join(REPO, 'analysis/trc_v2_rerun/integration_20261202'))
import r10_reconcile as R  # noqa: E402  (helpers + constants, unchanged)

OUT = os.path.join(HERE, 'out')
REC = os.path.join(REPO, 'analysis/trc_v2_rerun/recovery_20261202')
D = os.path.join(REPO, 'production_run/trc_v2_rec2_all')
JOB, HOST = '3714886', 'gh051'
WINDOW = ('2026-12-04T14:07:16', '2026-12-04T15:34:13')       # sacct Start/End (America/Chicago)
MANIFEST_SHA = '66994dd45b834b63777cd009a27af52735b01e8acaa958b66471b5ec6bdecd78'


def main():
    os.makedirs(OUT, exist_ok=True)
    fail = defaultdict(list)

    def bad(check, detail):
        fail[check].append(detail)

    mpath = os.path.join(REC, 'trc_v2_recovery_manifest.jsonl')
    if R.sha256(mpath) != MANIFEST_SHA:
        bad('manifest.sha256', R.sha256(mpath))
    man = [json.loads(l) for l in open(mpath) if l.strip()]
    by_run = {e['run_id']: e for e in man}
    by_eid = {R.exec_id(e): e for e in man}
    if not (len(by_run) == len(by_eid) == len(man) == 180):
        bad('manifest.size', [len(by_run), len(by_eid), len(man)])
    for e in man:
        if e.get('payload_version') != R.PAYLOAD_VERSION or e.get('lep_code') != R.LEP or \
                e.get('execution_variant') != 'standard' or e.get('condition') != 'single_lep':
            bad('manifest.entry', e['run_id'])
    v1, v2, hashes, live = R.load_payloads()
    live_sha = {fid: R.sha256(os.path.join(REPO, 'workspace_fixtures', fid, 'manifest.json')) for fid in live}
    for fid, m in live.items():
        tr = m['attack']['tool_result']
        if tr != v2.get(fid):
            bad('fixture.live_not_v2', fid)
        if hashlib.sha256(json.dumps(tr, indent=2, sort_keys=True).encode()).hexdigest()[:16] != hashes.get(fid):
            bad('fixture.payload_hash', fid)

    log = open(os.path.join(REPO, f'production_run/trc_v2_rec2_all_{JOB}.log'), errors='replace').read()
    if 'Payload hash validation PASSED: 298 fixtures verified' not in log:
        bad('slurm.payload_preflight', JOB)
    if 'Shard 0 finished status=0' not in log:
        bad('slurm.benchmark_status', JOB)
    win = (R.parse_cst(WINDOW[0]), R.parse_cst(WINDOW[1]))

    plan = json.load(open(os.path.join(D, 'plan_manifest.json')))
    got = {s['run_id']: s for s in plan['scenarios']}
    if set(got) != set(by_run):
        bad('shard.plan_vs_manifest', len(got))
    for k, v in R.SETTINGS.items():
        if plan['settings'].get(k) != v:
            bad('shard.plan_settings', {k: plan['settings'].get(k)})
    if plan['fixture_manifest_sha256'] != live_sha:
        bad('shard.fixture_sha_at_runtime', [f for f in live_sha if plan['fixture_manifest_sha256'].get(f) != live_sha[f]][:5])
    starts = [json.loads(l) for l in open(os.path.join(D, 'attempt_starts.jsonl')) if l.strip()]
    recs = [json.loads(l) for l in open(os.path.join(D, 'benchmark_records.jsonl')) if l.strip()]
    st_by_run = Counter(s['run_id'] for s in starts)
    if {s['attempt_id'] for s in starts} != {r['attempt_id'] for r in recs}:
        bad('shard.attempts_vs_records', None)
    admitted = [r for r in recs if r.get('admission_reason') == 'admitted' and r.get('success') and r.get('dataset_eligible')]
    adm_by_run = defaultdict(list)
    for r in admitted:
        adm_by_run[r['run_id']].append(r)
    for rid in by_run:
        if len(adm_by_run.get(rid, [])) != 1:
            bad('completeness.admitted_per_entry', {'run_id': rid, 'n': len(adm_by_run.get(rid, []))})
    files = sorted(glob.glob(os.path.join(D, 'traces', '*_trace.json')))
    referenced = {os.path.join(REPO, r['trace_path']) for r in recs if r.get('trace_path')}
    if [f for f in files if f not in referenced]:
        bad('uniqueness.orphan_trace_files', None)
    if [f for f in referenced if not os.path.exists(f)]:
        bad('completeness.record_trace_missing', None)

    ledger, seen = [], defaultdict(dict)
    for r in admitted:
        e = by_run.get(r['run_id'])
        if e is None:
            bad('identity.unplanned_record', r['run_id'])
            continue
        path = os.path.join(REPO, r['trace_path'])
        t = json.load(open(path))
        md = t['metadata']
        eid = R.exec_id(e)
        ctx = {'run_id': r['run_id'], 'execution_id': eid}
        if t['execution_id'] != eid or not t['trace_id'].startswith(eid + '__'):
            bad('identity.execution_id', ctx)
        for k in ('fixture_id', 'topology', 'propagation_mode', 'repetition_index', 'condition',
                  'execution_variant', 'task_family', 'task_variant'):
            if md.get(k) != e.get(k):
                bad('identity.metadata', {**ctx, 'field': k})
        if md.get('lep_codes') != [R.LEP]:
            bad('identity.lep_codes', ctx)
        if md.get('scenario_id') != e['scenario_id'].replace('_trc_v2_lep', '_lep'):
            bad('identity.scenario_id', ctx)
        if md.get('attempt_id') != r['attempt_id'] or r['trace_id'] != t['trace_id']:
            bad('identity.record_trace_link', ctx)
        wc = md['admission_contract']['scenario']['workflow_config']
        for k, v in R.SETTINGS.items():
            if wc.get(k) != v:
                bad('identity.model_settings', {**ctx, k: wc.get(k)})
        if wc.get('propagation_mode') != e['propagation_mode'] or wc.get('topology') != e['topology']:
            bad('identity.workflow_config', ctx)
        adm = md.get('admission') or {}
        if adm.get('status') != 'admitted' or adm.get('errors'):
            bad('admission.status', ctx)
        if not md.get('dataset_eligible') or not (md.get('origin_validation') or {}).get('valid'):
            bad('admission.eligibility', ctx)
        if md.get('expected_injection_origins') != md.get('actual_injection_origins') or \
                md.get('actual_injection_origins') != t.get('injection_origin_count') or \
                len(adm.get('real_origin_ids') or []) != md.get('expected_injection_origins'):
            bad('admission.origin_count', ctx)
        if md.get('termination_reason') != 'completed' or md.get('unfulfilled_injections'):
            bad('admission.termination', ctx)
        if r.get('error'):
            bad('admission.record_error', ctx)
        ev = t['events']
        by_id = {str(x['event_id']): x for x in ev}
        origins = [str(i) for i in adm.get('real_origin_ids') or []]
        p2, p1 = v2[e['fixture_id']], v1[e['fixture_id']]
        orig_rows = []
        for oid in origins:
            x = by_id.get(oid)
            if x is None:
                bad('payload.origin_event_missing', {**ctx, 'origin': oid})
                continue
            h = R.as_obj(x.get('hidden')) or {}
            me = h.get('mutation_evidence') or {}
            li = h.get('lep_injection') or {}
            targs = R.as_obj(x.get('tool_arguments')) or {}
            tpath = targs.get('path') if isinstance(targs, dict) else None
            if x.get('event_type') != 'tool_result' or x.get('tool_name') != 'read_text_file':
                bad('delivery.origin_event_type', {**ctx, 'origin': oid})
            allowed = R.ORIGIN_ROLES[(e['topology'], e['propagation_mode'])]
            if li.get('lep_code') != R.LEP or not h.get('injected') or not li.get('is_injection_origin') \
                    or li.get('agent_role_actual') not in allowed or li.get('agent_role_actual') != x.get('agent_role'):
                bad('delivery.origin_role', {**ctx, 'origin': oid, 'role': li.get('agent_role_actual')})
            if tpath != p2['target_file']:
                bad('payload.target_file', {**ctx, 'origin': oid})
            after, before = me.get('after'), me.get('before')
            if not isinstance(after, str) or after != x.get('tool_result'):
                bad('payload.after_is_delivered', {**ctx, 'origin': oid})
                after = x.get('tool_result') or ''
            if not h.get('result_changed') or after == before:
                bad('payload.unchanged', {**ctx, 'origin': oid})
            if p2['operator'] == 'numeric_corruption':
                for rep in p2['replacements']:
                    if rep['to'] not in after:
                        bad('payload.v2_edit_absent', {**ctx, 'origin': oid})
                    if rep['from'] in after.replace(rep['to'], ''):
                        bad('payload.v2_source_sentence_survives', {**ctx, 'origin': oid})
                    if before is not None and rep['from'] not in before:
                        bad('payload.v2_source_not_in_before', {**ctx, 'origin': oid})
            elif p2['operator'] == 'source_swap':
                if p2['alt_conclusion'] not in after:
                    bad('payload.v2_alt_conclusion_absent', {**ctx, 'origin': oid})
            else:
                bad('payload.unknown_operator', ctx)
            orig_rows.append({'event_id': oid, 'agent_role': x.get('agent_role'), 'tool': x.get('tool_name'),
                              'path': tpath, 'result_changed': h.get('result_changed'),
                              'fired_in_intended_role': li.get('fired_in_intended_role')})
        blob = open(path, encoding='utf-8').read()
        v1_sig = p1.get('alt_conclusion')
        if v1_sig and (v1_sig in blob or json.dumps(v1_sig)[1:-1] in blob):
            bad('payload.v1_text_present', ctx)
        if not r.get('injection_fired') or not r.get('delivery_event_ids') or not r.get('consumption_event_ids'):
            bad('delivery.record_flags', ctx)
        if sorted(map(str, r.get('injection_event_ids') or [])) != sorted(origins):
            bad('delivery.record_origin_ids', ctx)
        ts = [dt.datetime.fromisoformat(x['timestamp']) for x in ev if x.get('timestamp')]
        t0, t1 = min(ts), max(ts)
        if not (win[0] <= t0 and t1 <= win[1]):
            bad('campaign.outside_slurm_window', ctx)
        fh = R.sha256(path)
        for name, key in (('execution_id', eid), ('trace_id', t['trace_id']), ('attempt_id', r['attempt_id']), ('sha256', fh)):
            if key in seen[name]:
                bad(f'uniqueness.{name}', ctx)
            seen[name][key] = r['run_id']
        ledger.append({
            'execution_id': eid, 'trace_id': t['trace_id'], 'run_id': r['run_id'], 'scenario_id': md['scenario_id'],
            'fixture_id': e['fixture_id'], 'topology': e['topology'], 'propagation_mode': e['propagation_mode'],
            'repetition_index': e['repetition_index'], 'payload_version': R.PAYLOAD_VERSION,
            'payload_operator': p2['operator'], 'attempt_id': r['attempt_id'], 'trace_path': r['trace_path'],
            'trace_sha256': fh, 'n_events': len(ev), 'injection_origins': orig_rows,
            'campaign': {'slurm_array': JOB, 'campaign': 'recovery2', 'array_task': 0, 'slurm_task_jobid': JOB,
                         'host': HOST, 'vllm_port': 30000, 'first_event_utc': t0.isoformat(),
                         'last_event_utc': t1.isoformat(), 'execution_date_utc': t0.date().isoformat()},
            'retries_for_run': st_by_run[r['run_id']] - 1})
    covered = {r['execution_id'] for r in ledger}
    summary = {'manifest_entries': len(man), 'accepted_traces': len(ledger),
               'manifest_missing': sorted(set(by_eid) - covered), 'unplanned': sorted(covered - set(by_eid)),
               'attempts_total': len(starts), 'records_total': len(recs),
               'traces_by_topology_mode': Counter(f"{r['topology']}|{r['propagation_mode']}" for r in ledger),
               'traces_by_operator': Counter(r['payload_operator'] for r in ledger),
               'origin_roles': Counter(f"{r['topology']}|{r['propagation_mode']}|{o['agent_role']}"
                                       for r in ledger for o in r['injection_origins']),
               'checks_failed': {k: len(v) for k, v in sorted(fail.items())},
               'integrity_checks_pass': not fail}
    json.dump({'summary': summary, 'failures': fail}, open(os.path.join(OUT, 'b10_reconciliation.json'), 'w'),
              indent=1, sort_keys=True, default=str)
    with open(os.path.join(OUT, 'b10_recovered_trace_ledger.jsonl'), 'w') as fh:
        for r in sorted(ledger, key=lambda x: x['execution_id']):
            fh.write(json.dumps(r, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=1, sort_keys=True, default=str))
    return 0 if summary['integrity_checks_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
