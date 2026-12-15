"""sha256 snapshot of every directory this investigation must not modify
(the repaired pipeline, both prior investigations, the contextual audit, every
freeze, the semantic-validation ledger incl. annotations, development
directories, the frozen benchmark code and the manuscript).

  protect.py snapshot <file.json>
  protect.py compare  <file.json> <result.json>
"""
import hashlib, json, os, sys
from pathlib import Path
FINAL = Path('/u/kdhande/agent-graph/agent-graph-v3/analysis/behavioral_divergence_final')
REPO = FINAL.parents[1]
PROT = [FINAL / 'm2_evidence_repair_20261201', FINAL / 'independent_m2_audit_20261201',
        FINAL / 'm2_root_cause_investigation_20261130', FINAL / 'independent_contextual_audit_20261130',
        FINAL / 'v44_freeze', FINAL / 'calibration_v3', FINAL / 'm2_semantic_validation',
        FINAL / 'v45_development', FINAL / 'v46_evidence_recoverability',
        REPO / 'benchmark', REPO / 'ICLR2027_MAGRAPH_Bench']
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()
out = {}
for d in PROT:
    for root, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if x != '__pycache__')
        for f in sorted(files):
            p = Path(root) / f
            if p.is_symlink() and not p.exists():
                out[str(p.relative_to(REPO))] = 'dangling-symlink'
                continue
            out[str(p.relative_to(REPO))] = sha(p)
if sys.argv[1] == 'snapshot':
    json.dump(out, open(sys.argv[2], 'w'), indent=0, sort_keys=True)
    print('files', len(out))
else:                                   # compare <snapshot.json> <result.json>
    a = json.load(open(sys.argv[2]))
    diff = sorted(set(a) ^ set(out)) + sorted(k for k in set(a) & set(out) if a[k] != out[k])
    res = {'files_at_start': len(a), 'files_now': len(out), 'identical': not diff, 'changed_added_or_removed': diff}
    json.dump(res, open(sys.argv[3], 'w'), indent=1)
    print({k: v for k, v in res.items() if k != 'changed_added_or_removed'}, len(diff))
