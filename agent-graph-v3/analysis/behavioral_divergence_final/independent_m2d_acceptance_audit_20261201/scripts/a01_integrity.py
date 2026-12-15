"""Audit integrity snapshot: sha256 of every protected file (including the audited m2d package, its
validation packets and sealed key -- digests only, contents never parsed), size:mtime of corpus traces,
git HEAD.   usage: a01_integrity.py snapshot <file> | compare <start> <result>"""
import hashlib, json, os, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
REPO = Path('/u/kdhande/agent-graph/agent-graph-v3')
FINAL = REPO / 'analysis' / 'behavioral_divergence_final'
CORPUS = Path('/projects/biha/agentprop_consolidated_20261121/traces')
AUDIT_DIR_PREFIX = 'analysis/behavioral_divergence_final/independent_m2d_acceptance_audit_'
ROOTS = [FINAL, REPO / 'benchmark', REPO / 'ICLR2027_MAGRAPH_Bench',
         REPO / 'analysis/bnd_v41_cw_swe200_provisional/specroot', REPO / 'analysis/measurement_validation/.cache']
def sha(p):
    h = hashlib.sha256()
    try:
        with open(p, 'rb') as fh:
            for c in iter(lambda: fh.read(1 << 20), b''):
                h.update(c)
    except OSError as e:
        return 'ERR:' + repr(e)[:60]
    return h.hexdigest()
def files():
    out = []
    for d in ROOTS:
        if not d.exists():
            continue
        for root, dirs, fs in os.walk(d):
            dirs[:] = sorted(x for x in dirs if x != '__pycache__')
            for f in sorted(fs):
                p = Path(root) / f
                rel = str(p.relative_to(REPO))
                if rel.startswith(AUDIT_DIR_PREFIX):
                    continue                      # this audit's own output directory
                out.append(p)
    return out
def snapshot():
    fl = files()
    with Pool(24) as pool:
        hs = pool.map(sha, fl, chunksize=64)
    out = {str(p.relative_to(REPO)): h for p, h in zip(fl, hs)}
    with os.scandir(CORPUS) as it:
        for e in it:
            st = e.stat()
            out['corpus/' + e.name] = f'{st.st_size}:{st.st_mtime_ns}'
    out['git/HEAD'] = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    out['git/branch'] = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--abbrev-ref', 'HEAD'], capture_output=True, text=True).stdout.strip()
    return out
if __name__ == '__main__':
    now = snapshot()
    if sys.argv[1] == 'snapshot':
        json.dump(now, open(sys.argv[2], 'w'), indent=0, sort_keys=True)
        print('files', len(now), 'HEAD', now['git/HEAD'])
    else:
        a = json.load(open(sys.argv[2]))
        diff = sorted(set(a) ^ set(now)) + sorted(k for k in set(a) & set(now) if a[k] != now[k])
        res = {'entries_at_start': len(a), 'entries_now': len(now), 'identical': not diff, 'n_changed': len(diff),
               'changed_added_or_removed': diff[:200], 'git_head_start': a.get('git/HEAD'), 'git_head_now': now.get('git/HEAD')}
        json.dump(res, open(sys.argv[3], 'w'), indent=1)
        print({k: v for k, v in res.items() if k != 'changed_added_or_removed'}, diff[:20])
