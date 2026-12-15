#!/usr/bin/env python3.11
"""D10 -- evidence for resolving trace IDs that occur twice in the provisional index (read-only).

For every trace_id with more than one index row: both physical copies are hashed and described by
admission metadata, workflow configuration, timestamps, attempt id, the campaign that produced them
(located by attempt id under production_run/bv_rl_regeneration_v2/{pilot,node_*}/traces), the Nov-21
consolidation provenance, and the regeneration inventory.  The recommendation applies the regeneration
package's documented consolidation rule (analysis/bv_rl_regeneration_v2/README.md sec. 3: records are
deduplicated by scenario_id keeping the full-batch record) -- never index order.

Also lists pilot traces that are the ONLY copy of their trace_id (not duplicates; reported for a
decision because the full-batch attempt of the same scenario was rejected).

Writes out/duplicate_evidence.json.  Nothing else is written.
"""
from __future__ import annotations

import collections
import csv
import glob
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
INDEX = '/work/nvme/biha/kdhande_trcv2_20261202/corpus/trace_index.jsonl'
REGEN = REPO / 'production_run' / 'bv_rl_regeneration_v2'
REGEN_DOC = REPO / 'analysis' / 'bv_rl_regeneration_v2'
PROV = REPO / 'analysis' / 'consolidated_20261121_bnd_v41' / 'provenance.jsonl'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def campaign_of(attempt):
    hits = glob.glob(str(REGEN / '*' / 'traces' / f'*{attempt}*'))
    return sorted({Path(h).parts[-3] for h in hits})


def describe(path):
    t = json.loads(Path(path).read_text())
    m, ev = t['metadata'], t['events']
    wc = m['admission_contract']['scenario']['workflow_config']
    att = Path(path).name
    attempt = next((a for a in [m.get('attempt_id')] if a), None)
    if attempt is None:                                   # attempt id is the filename suffix in campaign dirs
        attempt = None
    return {'path': path, 'sha256': sha(path), 'first_event_utc': ev[0]['timestamp'], 'n_events': len(ev),
            'scenario_id': m.get('scenario_id'), 'admission': m.get('admission'),
            'termination_reason': m.get('termination_reason'),
            'review_cap_forced_final': m.get('review_cap_forced_final'),
            'injection_origins': {'expected': m.get('expected_injection_origins'),
                                  'actual': m.get('actual_injection_origins')},
            'workflow_config': {k: wc.get(k) for k in sorted(wc)},
            'task_success': (m.get('evaluation') or {}).get('task_success')}


def main():
    rows = [json.loads(l) for l in open(INDEX)]
    by = collections.defaultdict(list)
    for r in rows:
        by[r['trace_id']].append(r['path'])
    # attempt ids from campaign file names: <scenario>_<attempt>_trace.json
    att_of = {}
    for f in glob.glob(str(REGEN / '*' / 'traces' / '*_trace.json')):
        h = sha(f)
        att_of[h] = (Path(f).parts[-3], Path(f).name.rsplit('_', 2)[-2], f)
    prov = [json.loads(l) for l in open(PROV)]
    inv = {r['scenario_id']: r for r in csv.DictReader(open(REGEN_DOC / 'regeneration_inventory.csv'))}
    full_records = {}
    for f in glob.glob(str(REGEN / 'node_*' / 'benchmark_records.jsonl')):
        for l in open(f):
            r = json.loads(l)
            full_records.setdefault(r['scenario_id'], []).append(
                {'node': Path(f).parent.name, 'attempt_id': r.get('attempt_id'),
                 'admission_reason': r.get('admission_reason')})
    out = {'index': INDEX, 'index_sha256': sha(INDEX), 'rule': 'regeneration README sec. 3: dedupe by scenario_id, '
           'keep the full-batch record; the pilot copy is retained outside the active corpus',
           'duplicates': [], 'pilot_sole_copies': []}
    for tid, paths in sorted(by.items()):
        if len(paths) < 2:
            continue
        copies = []
        for p in paths:
            d = describe(p)
            camp = att_of.get(d['sha256'])
            d['campaign'] = camp[0] if camp else 'not found in bv_rl_regeneration_v2'
            d['attempt_id'] = camp[1] if camp else None
            d['campaign_file'] = camp[2] if camp else None
            copies.append(d)
        sid = copies[0]['scenario_id']
        same_cfg = all(c['workflow_config'] == copies[0]['workflow_config'] for c in copies)
        full = [c for c in copies if c['campaign'].startswith('node_')]
        pilot = [c for c in copies if c['campaign'] == 'pilot']
        key_prov = [p for p in prov if p.get('kind') in ('lep_dedup', 'benign_dedup')
                    and {c['attempt_id'] for c in copies} <= set(p.get('kept_attempts') or [])]
        rec = {'trace_id': tid, 'scenario_id': sid, 'copies': copies, 'same_workflow_config': same_cfg,
               'all_admitted': all((c['admission'] or {}).get('status') == 'admitted' for c in copies),
               'regeneration_inventory': inv.get(sid), 'full_batch_records': full_records.get(sid),
               'nov21_provenance': key_prov,
               'provisional_resolution': paths[-1] + '  (last index occurrence)'}
        if len(full) == 1 and len(pilot) == 1 and (full[0]['admission'] or {}).get('status') == 'admitted':
            rec['recommended'] = {'keep': full[0]['path'], 'retain_outside_corpus': pilot[0]['path'],
                                  'reason': 'same scenario and configuration, both admitted; full-batch attempt is the '
                                            'planned production execution under the documented consolidation rule; '
                                            'pilot attempt superseded'}
        else:
            rec['recommended'] = {'keep': None, 'reason': 'rule not applicable -- needs a manual decision'}
        out['duplicates'].append(rec)
    for f in sorted(glob.glob(str(REGEN / 'pilot' / 'traces' / '*_trace.json'))):
        t = json.loads(Path(f).read_text())
        tid, sid = t['trace_id'], t['metadata']['scenario_id']
        if len(by.get(tid, [])) == 1:
            fr = full_records.get(sid)
            out['pilot_sole_copies'].append({
                'trace_id': tid, 'scenario_id': sid, 'corpus_slot': by[tid][0], 'pilot_file': f,
                'in_full_manifest': fr is not None, 'full_batch_records': fr,
                'kind': 'pilot-only benign control (README: consolidates as pilot-sourced)' if fr is None
                else 'full-batch attempt not admitted; pilot attempt is the only admitted execution'})
    (HERE / 'out').mkdir(exist_ok=True)
    (HERE / 'out' / 'duplicate_evidence.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    print(len(out['duplicates']), 'duplicate trace ids;',
          sum(1 for d in out['duplicates'] if d['recommended']['keep']), 'resolved by rule;',
          len(out['pilot_sole_copies']), 'pilot sole copies')


if __name__ == '__main__':
    main()
