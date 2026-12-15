#!/usr/bin/env python3.11
"""b25 -- hard gates on the finalized corpus (standalone; reads the b20 outputs, never copies or edits traces).

Written after b20 stopped while serializing its gate record (a `None` admission-status key could not be sorted
for JSON).  The copy, index, manifest, checksums and superseded list were complete; only GATES.json was a partial
27-byte file.  This stage recomputes every gate from the files on disk and writes GATES.json, VERSION.json and
out/b25_gates.json, out/b20_summary.json.

Admission gate, explicitly by provenance class (no silent pass):
  contract_admitted     metadata.admission.status == 'admitted'
  pre_contract          no metadata.admission AND no metadata.admission_contract: produced before the admission
                        contract existed (October 'preadmission' campaigns); admitted to the canonical corpus by the
                        Nov-21 consolidation (provenance.jsonl) -- allowed only for status 'unchanged'
  anything else         (a contract with status != admitted, or a contract without an admission record) FAILS
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
from collections import Counter

REPO = '/u/kdhande/agent-graph/agent-graph-v3'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
FINAL = os.environ.get('FINAL', '/work/nvme/biha/kdhande_corpus_final_20261214')
VERSION = 'agentprop-corpus-final-20261214'
LEP = 'LEP_TOOL_RESULT_CORRUPTION'
PAYLOAD = 'v2-fix-d4612a29'
OLD_STAGED = os.path.join(REPO, 'analysis/consolidated_20261121_bnd_v41/staged/merged/traces')
OLD_INDEX = os.path.join(REPO, 'analysis/measurement_validation/.cache/trace_index.jsonl')
R10_LEDGER = os.path.join(REPO, 'analysis/trc_v2_rerun/integration_20261202/out/rerun_trace_ledger.jsonl')
B10_LEDGER = os.path.join(OUT, 'b10_recovered_trace_ledger.jsonl')
DUPS = os.path.join(OUT, 'duplicate_evidence.json')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    man = [json.loads(l) for l in gzip.open(os.path.join(FINAL, 'MANIFEST.jsonl.gz'))]
    sup = [json.loads(l) for l in open(os.path.join(FINAL, 'superseded_attempts.jsonl'))]
    idx = [json.loads(l) for l in open(os.path.join(FINAL, 'trace_index.jsonl'))]
    sums = dict(reversed(l.split('  traces/')) for l in open(os.path.join(FINAL, 'SHA256SUMS')).read().split('\n') if l)
    cnt = Counter(m['status'] for m in man)
    cnt['superseded_pilot_duplicate'] = sum(1 for s in sup if s['kind'].startswith('duplicate_pilot'))
    tids = [r['trace_id'] for r in idx]
    trc = [m for m in man if m['status'] in ('trc_v2_replaced', 'trc_v2_recovered')]
    v1 = {s['sha256'] for s in sup if s['kind'].startswith('trc_v1')}
    adm, bad_adm, rehash_bad = Counter(), [], []
    for m in man:
        p = m['path']
        md = json.load(open(p))['metadata']
        a, c = md.get('admission'), md.get('admission_contract')
        if a and a.get('status') == 'admitted':
            cls = 'contract_admitted'
        elif a is None and c is None:
            cls = 'pre_contract'
            if m['status'] != 'unchanged':
                bad_adm.append({'trace_id': m['trace_id'], 'why': 'pre-contract trace with status ' + m['status']})
        else:
            cls = f"contract_status_{(a or {}).get('status')}"
            bad_adm.append({'trace_id': m['trace_id'], 'why': cls})
        adm[(cls, m['status'], m['condition'])] += 1
        if sums.get(os.path.basename(p)) != m['sha256'] or sha256(p) != m['sha256']:
            rehash_bad.append(m['trace_id'])
    gates = {
        'n_slots_26956': len(man) == len(idx) == len(sums) == 26956,
        'unique_trace_ids': len(tids) == len(set(tids)) == len(man),
        'index_equals_manifest_ids': set(tids) == {m['trace_id'] for m in man},
        'trc_scifact_1490_all_v2': len(trc) == 1490 and all(m.get('payload_version') == PAYLOAD for m in trc),
        'trc_split_1310_replaced_180_recovered': (cnt['trc_v2_replaced'], cnt['trc_v2_recovered']) == (1310, 180),
        'no_v1_trc_payload_active': not (v1 & {m['sha256'] for m in man}),
        'no_trc_scifact_outside_v2': all(m['status'] in ('trc_v2_replaced', 'trc_v2_recovered') for m in man
                                         if m['fixture_id'].startswith('res_scifact') and LEP in m['lep_codes']),
        'superseded_v1_1490': sum(1 for s in sup if s['kind'].startswith('trc_v1')) == 1490,
        'superseded_pilot_duplicates_9': cnt['superseded_pilot_duplicate'] == 9,
        'dup_resolved_9': cnt['dup_resolved'] == 9,
        'pilot_sole_copy_8': cnt['pilot_sole_copy'] == 8,
        'all_files_read_only': all(not (os.stat(m['path']).st_mode & 0o222) for m in man),
        'index_paths_inside_final': all(r['path'].startswith(FINAL + '/traces/') for r in idx),
        'sha256_reverified_all': not rehash_bad,
        'admission_by_provenance_class': not bad_adm,
    }
    result = {'gates': gates, 'all_pass': all(gates.values()),
              'admission_classes': {f'{k[0]}|{k[1]}|{k[2]}': v for k, v in sorted(adm.items())},
              'admission_failures': bad_adm, 'sha_failures': rehash_bad,
              'counts_by_status': dict(sorted(cnt.items())),
              'counts_by_cell': dict(sorted(Counter(
                  f"{m['task_family']}|{m['topology']}|{','.join(m['lep_codes']) or 'benign'}|{m['propagation_mode']}"
                  for m in man).items())),
              'note': 'b20 stopped while writing GATES.json (unsortable None admission key); gates recomputed by b25'}
    gp = os.path.join(FINAL, 'GATES.json')
    if os.path.exists(gp):
        os.chmod(gp, 0o644)
    json.dump(result, open(gp, 'w'), indent=1, sort_keys=True)
    json.dump(result, open(os.path.join(OUT, 'b25_gates.json'), 'w'), indent=1, sort_keys=True)
    version = {'corpus_version': VERSION, 'built_utc_date': '2026-12-15', 'n_traces': len(man),
               'trace_index_sha256': sha256(os.path.join(FINAL, 'trace_index.jsonl')),
               'manifest_sha256': sha256(os.path.join(FINAL, 'MANIFEST.jsonl.gz')),
               'sha256sums_sha256': sha256(os.path.join(FINAL, 'SHA256SUMS')),
               'superseded_sha256': sha256(os.path.join(FINAL, 'superseded_attempts.jsonl')),
               'gates_sha256': sha256(gp),
               'template': {'staged': OLD_STAGED, 'index': OLD_INDEX, 'index_sha256': sha256(OLD_INDEX)},
               'inputs': {'r10_ledger_sha256': sha256(R10_LEDGER), 'b10_ledger_sha256': sha256(B10_LEDGER),
                          'duplicate_evidence_sha256': sha256(DUPS)},
               'decisions': ['D-1 nine duplicate trace IDs -> full-batch copy (pilot copies superseded)',
                             'D-2 eight pilot sole copies kept (5 pilot-only benign controls; 3 scenarios whose '
                             'full-batch attempt was not admitted)',
                             '1,310 TRC-v2 replaced + 180 TRC-v2 recovered (job 3714886); 1,490 v1 payloads superseded'],
               'predecessor': 'agentprop-corpus-20261202-trcv2 (provisional, unchanged at '
                              '/work/nvme/biha/kdhande_trcv2_20261202/corpus)',
               'gates_all_pass': result['all_pass']}
    vp = os.path.join(FINAL, 'VERSION.json')
    json.dump(version, open(vp, 'w'), indent=1, sort_keys=True)
    json.dump({**version, 'counts_by_status': result['counts_by_status']},
              open(os.path.join(OUT, 'b20_summary.json'), 'w'), indent=1, sort_keys=True)
    if result['all_pass']:
        for p in ('trace_index.jsonl', 'MANIFEST.jsonl.gz', 'superseded_attempts.jsonl', 'SHA256SUMS',
                  'VERSION.json', 'GATES.json'):
            os.chmod(os.path.join(FINAL, p), 0o444)
    print(json.dumps(gates, indent=1), '\nall_pass', result['all_pass'])
    print(json.dumps(result['admission_classes'], indent=1))
    print('failures', bad_adm[:10], rehash_bad[:10])
    return 0 if result['all_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
