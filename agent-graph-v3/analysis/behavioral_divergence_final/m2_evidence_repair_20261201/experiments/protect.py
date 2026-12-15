"""Hash snapshot of every protected directory (frozen V4.4, original
investigation, independent audits, contextual ablation outputs, manuscript,
frozen benchmark code).  ``snapshot`` writes out/protected_<tag>.json;
``compare`` verifies two snapshots are identical (gate G-integrity)."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2r.paths import OUT, PROTECTED, REPO, sha256_file  # noqa: E402


def snapshot():
    out = {}
    for d in PROTECTED:
        for root, dirs, files in os.walk(d):
            dirs[:] = [x for x in dirs if x != '__pycache__']
            for f in files:
                p = Path(root) / f
                out[str(p.relative_to(REPO))] = sha256_file(p)
    return out


if __name__ == '__main__':
    cmd, tag = sys.argv[1], sys.argv[2]
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == 'snapshot':
        s = snapshot()
        (OUT / f'protected_{tag}.json').write_text(json.dumps(s, indent=1, sort_keys=True))
        print('files', len(s))
    elif cmd == 'compare':
        a = json.load(open(OUT / f'protected_{tag}.json'))
        b = snapshot()
        diff = sorted(set(a) ^ set(b)) + sorted(k for k in set(a) & set(b) if a[k] != b[k])
        res = {'files_start': len(a), 'files_now': len(b), 'changed_or_added_or_removed': diff,
               'identical': not diff}
        (OUT / 'protected_integrity.json').write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != 'changed_or_added_or_removed'}), len(diff))
