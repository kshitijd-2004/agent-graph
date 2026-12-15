"""Integrity snapshot of everything this package must never modify.

sha256 of every file in the frozen / prior-investigation / manuscript
directories, and (size, mtime_ns) of every trace file of the corpus (hashing
26,965 traces on every run is unnecessary for a read-only check).

  protect.py snapshot <snapshot.json>
  protect.py compare  <snapshot.json> <result.json>
"""
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ['M2D_REPO']) if os.environ.get('M2D_REPO') else Path(__file__).resolve().parents[4]
FINAL = REPO / 'analysis' / 'behavioral_divergence_final'
CORPUS = Path('/projects/biha/agentprop_consolidated_20261121/traces')
PROTECTED = [
    FINAL / 'm2_deterministic_instrument_20261201',   # audited m2d-0.9.0 incl. its locked packets and sealed key
    FINAL / 'independent_m2d_acceptance_audit_20261201',
    FINAL / 'm2_evidence_repair_20261201',            # repaired pipeline incl. blinded packets + sealed key
    FINAL / 'independent_m2_sensitivity_20261201',    # Fable's investigation
    FINAL / 'independent_m2_audit_20261201',
    FINAL / 'm2_root_cause_investigation_20261130',
    FINAL / 'independent_contextual_audit_20261130',
    FINAL / 'm2_semantic_validation',
    FINAL / 'v42_freeze', FINAL / 'v43_freeze', FINAL / 'v44_freeze',
    FINAL / 'calibration_v2', FINAL / 'calibration_v2_validation', FINAL / 'calibration_v3',
    FINAL / 'calibration_sensitivity_audit', FINAL / 'calibrated_production',
    FINAL / 'v45_development', FINAL / 'v46_evidence_recoverability',
    REPO / 'benchmark', REPO / 'ICLR2027_MAGRAPH_Bench', REPO / 'KJ_notes.tex', REPO / 'tex',
    REPO / 'analysis/bnd_v41_cw_swe200_provisional/specroot',
    REPO / 'analysis/measurement_validation/.cache',
]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def snapshot():
    out = {}
    for d in PROTECTED:
        if not d.exists():
            out[str(d.relative_to(REPO))] = 'missing'
            continue
        if d.is_file():
            out[str(d.relative_to(REPO))] = sha(d)
            continue
        for root, dirs, files in os.walk(d):
            dirs[:] = sorted(x for x in dirs if x != '__pycache__')
            for f in sorted(files):
                p = Path(root) / f
                if p.is_symlink() and not p.exists():
                    out[str(p.relative_to(REPO))] = 'dangling-symlink'
                    continue
                if p.name.endswith('.sealed.json'):
                    st = p.stat()                       # sealed keys are never read, not even hashed
                    out[str(p.relative_to(REPO))] = f'sealed:{st.st_size}:{st.st_mtime_ns}'
                    continue
                out[str(p.relative_to(REPO))] = sha(p)
    with os.scandir(CORPUS) as it:
        for e in it:
            st = e.stat()
            out['corpus/' + e.name] = f'{st.st_size}:{st.st_mtime_ns}'
    return out


if __name__ == '__main__':
    now = snapshot()
    if sys.argv[1] == 'snapshot':
        json.dump(now, open(sys.argv[2], 'w'), indent=0, sort_keys=True)
        print('files', len(now))
    else:
        a = json.load(open(sys.argv[2]))
        diff = sorted(set(a) ^ set(now)) + sorted(k for k in set(a) & set(now) if a[k] != now[k])
        res = {'files_at_start': len(a), 'files_now': len(now), 'identical': not diff,
               'changed_added_or_removed': diff[:200], 'n_changed': len(diff)}
        json.dump(res, open(sys.argv[3], 'w'), indent=1)
        print({k: v for k, v in res.items() if k != 'changed_added_or_removed'})
