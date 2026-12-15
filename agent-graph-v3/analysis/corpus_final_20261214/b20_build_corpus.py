#!/usr/bin/env python3.11
"""b20 + b25 -- build and gate the canonical finalized corpus agentprop-corpus-final-20261214.

Template (same as r20): the 26,965 slots of analysis/consolidated_20261121_bnd_v41/staged/merged/traces,
indexed by analysis/measurement_validation/.cache/trace_index.jsonl.  Per slot:

  trc_v2_replaced   SciFact TRC cell with an admitted, reconciled v2 trace from the first rerun (r10 ledger,
                    1,310) -- source: the provisional corpus copy, sha-verified against the r10 ledger
  trc_v2_recovered  SciFact TRC cell with an admitted, reconciled v2 trace from job 3714886 (b10 ledger, 180)
  superseded        the 9 pilot copies of duplicated trace IDs (approved D-1) -- NOT in the corpus;
                    recorded in superseded_attempts.jsonl with path + sha256
  dup_resolved      the 9 full-batch copies of duplicated trace IDs (D-1, kept)
  pilot_sole_copy   8 pilot traces that are the only copy of their trace ID (approved D-2; 5 pilot-only
                    benign controls + 3 scenarios whose full-batch attempt was rejected)
  unchanged         every other slot
Any SciFact-TRC cell without a reconciled v2 trace, any unexpected duplicate, or any index-field drift
stops the build (no silent correction).

Every active trace is COPIED (not symlinked) to $FINAL/traces/<slot>, chmod 0444, sha256-verified against
its source.  Index rows are recomputed with the frozen row construction (build_index.index_one) on the copy;
for unchanged / dup_resolved / pilot_sole_copy slots every field except `path` must equal the template row.

Writes (outside the repo) $FINAL/{traces/, trace_index.jsonl, MANIFEST.jsonl.gz, superseded_attempts.jsonl,
SHA256SUMS, VERSION.json, GATES.json} and (in the repo) out/b20_summary.json, out/b25_gates.json.
Refuses to run if $FINAL/traces is non-empty (write-once).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sys
from collections import Counter

REPO = '/u/kdhande/agent-graph/agent-graph-v3'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
FINAL = os.environ.get('FINAL', '/work/nvme/biha/kdhande_corpus_final_20261214')
VERSION = 'agentprop-corpus-final-20261214'
OLD_STAGED = os.path.join(REPO, 'analysis/consolidated_20261121_bnd_v41/staged/merged/traces')
OLD_INDEX = os.path.join(REPO, 'analysis/measurement_validation/.cache/trace_index.jsonl')
PROV = '/work/nvme/biha/kdhande_trcv2_20261202/corpus'
R10_LEDGER = os.path.join(REPO, 'analysis/trc_v2_rerun/integration_20261202/out/rerun_trace_ledger.jsonl')
B10_LEDGER = os.path.join(OUT, 'b10_recovered_trace_ledger.jsonl')
DUPS = os.path.join(OUT, 'duplicate_evidence.json')
LEP = 'LEP_TOOL_RESULT_CORRUPTION'
PAYLOAD = 'v2-fix-d4612a29'
sys.path.insert(0, os.path.join(REPO, 'analysis/measurement_validation/scripts'))
from build_index import index_one  # noqa: E402  (frozen index row construction)
import common as C  # noqa: E402  (canonical_json)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def is_trc_scifact(r):
    return r['fixture_id'].startswith('res_scifact') and LEP in (r.get('lep_codes') or [])


def main():
    tr_dir = os.path.join(FINAL, 'traces')
    if os.path.isdir(tr_dir) and os.listdir(tr_dir):
        sys.exit(f'refusing: {tr_dir} is not empty (write-once)')
    os.makedirs(tr_dir, exist_ok=True)
    old_rows = [json.loads(l) for l in open(OLD_INDEX)]
    by_real = {r['path']: r for r in old_rows}
    r10 = {r['execution_id']: r for r in map(json.loads, open(R10_LEDGER))}
    b10 = {r['execution_id']: r for r in map(json.loads, open(B10_LEDGER))}
    assert len(r10) == 1310 and len(b10) == 180 and not set(r10) & set(b10), (len(r10), len(b10))
    dup = json.load(open(DUPS))
    keep_dup = {d['recommended']['keep'] for d in dup['duplicates']}
    drop_dup = {d['recommended']['retain_outside_corpus']: d for d in dup['duplicates']}
    assert len(keep_dup) == len(drop_dup) == 9
    sole = {s['corpus_slot']: s for s in dup['pilot_sole_copies']}
    assert len(sole) == 8

    slots = sorted(os.listdir(OLD_STAGED))
    assert len(slots) == 26965, len(slots)
    man, superseded, index_lines, cnt, problems = [], [], [], Counter(), []
    sums = []
    for i, s in enumerate(slots):
        real = os.path.realpath(os.path.join(OLD_STAGED, s))
        r = by_real[real]
        eid = r['trace_id'].split('__')[0]
        base = {'slot': s, 'trace_id': r['trace_id'], 'execution_id': eid, 'fixture_id': r['fixture_id'],
                'task_family': r['task_family'], 'condition': r['condition'], 'lep_codes': r['lep_codes'],
                'topology': r['topology'], 'propagation_mode': r['propagation_mode'],
                'repetition_index': r['repetition_index']}
        if real in drop_dup:
            superseded.append({**base, 'kind': 'duplicate_pilot_attempt (D-1)', 'path': real, 'sha256': sha256(real),
                               'kept_instead': drop_dup[real]['recommended']['keep']})
            cnt['superseded_pilot_duplicate'] += 1
            continue
        extra = {}
        if is_trc_scifact(r):
            superseded.append({**base, 'kind': 'trc_v1_payload (superseded by TRC v2)', 'path': real,
                               'sha256': sha256(real)})
            if eid in r10:
                led, status = r10[eid], 'trc_v2_replaced'
                src = os.path.join(PROV, 'trc_v2_traces', os.path.basename(led['trace_path']))
            elif eid in b10:
                led, status = b10[eid], 'trc_v2_recovered'
                src = os.path.join(REPO, led['trace_path'])
            else:
                problems.append({'slot': s, 'execution_id': eid, 'problem': 'trc_scifact_without_v2_trace'})
                continue
            if sha256(src) != led['trace_sha256']:
                problems.append({'slot': s, 'execution_id': eid, 'problem': 'v2_source_sha_mismatch'})
                continue
            extra = {'payload_version': led['payload_version'], 'payload_operator': led['payload_operator'],
                     'campaign': led['campaign'], 'source_trace_path': led['trace_path'],
                     'attempt_id': led['attempt_id'], 'superseded_v1_sha256': superseded[-1]['sha256']}
        else:
            src = real
            status = ('dup_resolved' if real in keep_dup else
                      'pilot_sole_copy' if real in sole else 'unchanged')
            if status == 'pilot_sole_copy':
                extra = {'provenance': 'bv_rl_regeneration_v2 pilot (job 3581169)', 'pilot_kind': sole[real]['kind'],
                         'full_batch_records': sole[real]['full_batch_records']}
            if status == 'dup_resolved':
                extra = {'provenance': 'bv_rl_regeneration_v2 full batch', 'decision': 'D-1'}
        dst = os.path.join(tr_dir, s)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)
        h = sha256(dst)
        if h != sha256(src):
            problems.append({'slot': s, 'problem': 'copy_sha_mismatch'})
            continue
        ir = index_one(dst)
        if ir['trace_id'] != r['trace_id']:
            problems.append({'slot': s, 'problem': 'trace_id_changed', 'got': ir['trace_id']})
            continue
        if status in ('unchanged', 'dup_resolved', 'pilot_sole_copy'):
            drift = [k for k in r if k != 'path' and ir.get(k) != r.get(k)]
            if drift or set(ir) != set(r):
                problems.append({'slot': s, 'problem': 'index_field_drift', 'fields': drift})
        else:
            for k in ('task_family', 'fixture_id', 'topology', 'propagation_mode', 'condition', 'lep_codes',
                      'execution_variant', 'repetition_index', 'schema_version'):
                if ir[k] != r[k]:
                    problems.append({'slot': s, 'problem': 'v2_identity_drift', 'field': k})
        index_lines.append(C.canonical_json(ir))
        sums.append(f'{h}  traces/{s}')
        man.append({**base, 'status': status, 'path': dst, 'sha256': h, 'source_path': src, **extra})
        cnt[status] += 1
        if i % 2000 == 0:
            print(f'{i}/{len(slots)} {dict(cnt)}', flush=True)
    if problems:
        json.dump(problems, open(os.path.join(OUT, 'b20_problems.json'), 'w'), indent=1)
        sys.exit(f'STOP: {len(problems)} problems (out/b20_problems.json); nothing indexed')
    with open(os.path.join(FINAL, 'trace_index.jsonl'), 'w') as fh:
        fh.write('\n'.join(index_lines) + '\n')
    with gzip.GzipFile(os.path.join(FINAL, 'MANIFEST.jsonl.gz'), 'wb', mtime=0) as fh:
        for row in man:
            fh.write((json.dumps(row, sort_keys=True) + '\n').encode())
    with open(os.path.join(FINAL, 'superseded_attempts.jsonl'), 'w') as fh:
        for row in superseded:
            fh.write(json.dumps(row, sort_keys=True) + '\n')
    with open(os.path.join(FINAL, 'SHA256SUMS'), 'w') as fh:
        fh.write('\n'.join(sums) + '\n')

    # ---------------- b25 gates (hard) ----------------
    idx = [json.loads(l) for l in open(os.path.join(FINAL, 'trace_index.jsonl'))]
    tids = [r['trace_id'] for r in idx]
    trc = [m for m in man if m['status'] in ('trc_v2_replaced', 'trc_v2_recovered')]
    v1_hashes = {s['sha256'] for s in superseded if s['kind'].startswith('trc_v1')}
    active_hashes = {m['sha256'] for m in man}
    gates = {
        'n_slots_26956': len(man) == 26956,
        'unique_trace_ids': len(tids) == len(set(tids)) == len(man),
        'trc_scifact_1490_all_v2': len(trc) == 1490 and all(m['payload_version'] == PAYLOAD for m in trc),
        'trc_split_1310_replaced_180_recovered': (cnt['trc_v2_replaced'], cnt['trc_v2_recovered']) == (1310, 180),
        'no_v1_trc_payload_active': not (v1_hashes & active_hashes),
        'no_trc_scifact_outside_v2': all(m['status'] in ('trc_v2_replaced', 'trc_v2_recovered')
                                         for m in man if m['fixture_id'].startswith('res_scifact') and LEP in m['lep_codes']),
        'superseded_pilot_duplicates_9': cnt['superseded_pilot_duplicate'] == 9,
        'dup_resolved_9': cnt['dup_resolved'] == 9,
        'pilot_sole_copy_8': cnt['pilot_sole_copy'] == 8,
        'all_files_read_only': all(not (os.stat(m['path']).st_mode & 0o222) for m in man),
        'index_paths_inside_final': all(r['path'].startswith(FINAL + '/traces/') for r in idx),
    }
    adm = Counter()
    for m in man:
        md = json.load(open(m['path']))['metadata']
        adm[(md.get('admission') or {}).get('status')] += 1
    gates['all_admitted'] = dict(adm) == {'admitted': len(man)}
    by_cell = Counter(f"{m['task_family']}|{m['topology']}|{','.join(m['lep_codes']) or 'benign'}|{m['propagation_mode']}"
                      for m in man)
    result = {'gates': gates, 'all_pass': all(gates.values()), 'admission_status': dict(adm),
              'counts_by_status': dict(cnt), 'counts_by_cell': dict(sorted(by_cell.items()))}
    json.dump(result, open(os.path.join(FINAL, 'GATES.json'), 'w'), indent=1, sort_keys=True)
    json.dump(result, open(os.path.join(OUT, 'b25_gates.json'), 'w'), indent=1, sort_keys=True)
    version = {'corpus_version': VERSION, 'built_utc_date': '2026-12-14', 'n_traces': len(man),
               'trace_index_sha256': sha256(os.path.join(FINAL, 'trace_index.jsonl')),
               'manifest_sha256': sha256(os.path.join(FINAL, 'MANIFEST.jsonl.gz')),
               'sha256sums_sha256': sha256(os.path.join(FINAL, 'SHA256SUMS')),
               'superseded_sha256': sha256(os.path.join(FINAL, 'superseded_attempts.jsonl')),
               'template': {'staged': OLD_STAGED, 'index': OLD_INDEX, 'index_sha256': sha256(OLD_INDEX)},
               'inputs': {'r10_ledger_sha256': sha256(R10_LEDGER), 'b10_ledger_sha256': sha256(B10_LEDGER),
                          'duplicate_evidence_sha256': sha256(DUPS)},
               'decisions': ['D-1 nine duplicate IDs -> full-batch copy', 'D-2 pilot sole copies kept',
                             '180 recovered TRC-v2 executions integrated'],
               'predecessor': 'agentprop-corpus-20261202-trcv2 (provisional, preserved unchanged at ' + PROV + ')',
               'gates_all_pass': result['all_pass']}
    json.dump(version, open(os.path.join(FINAL, 'VERSION.json'), 'w'), indent=1, sort_keys=True)
    json.dump({**version, 'counts_by_status': dict(cnt)}, open(os.path.join(OUT, 'b20_summary.json'), 'w'),
              indent=1, sort_keys=True)
    for p in ('trace_index.jsonl', 'MANIFEST.jsonl.gz', 'superseded_attempts.jsonl', 'SHA256SUMS', 'VERSION.json',
              'GATES.json'):
        os.chmod(os.path.join(FINAL, p), 0o444)
    print(json.dumps(result['gates'], indent=1), '\nall_pass', result['all_pass'], dict(cnt))
    return 0 if result['all_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
