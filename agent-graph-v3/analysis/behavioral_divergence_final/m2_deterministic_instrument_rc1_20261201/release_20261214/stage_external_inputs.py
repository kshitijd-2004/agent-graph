"""Copy the inputs that are deliberately not in git into a checkout, verifying sha256 (EXTERNAL_INPUTS.json).

    python3.11 -B stage_external_inputs.py --repo-src DIR --v44-src DIR [--hashed-only]

--repo-src  a repository tree that holds the excluded repository files (author's Delta checkout:
            /u/kdhande/agent-graph/agent-graph-v3)
--v44-src   a repository tree that holds the corpus-specific V4.4 outputs and trace index for the corpus being
            measured (Dec-14 Qwen run: /work/nvme/biha/kdhande_final_recompute_20261214/mirror_new/agent-graph-v3)
--hashed-only  also copy files that the pipeline only hashes (needed only to approach the Dec-14 inputs manifest)

Copies only; never modifies the instrument.  Exits non-zero on any missing file or hash mismatch."""
import argparse, hashlib, json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-src', required=True)
    ap.add_argument('--v44-src', required=True)
    ap.add_argument('--hashed-only', action='store_true')
    a = ap.parse_args()
    spec = json.load(open(HERE / 'EXTERNAL_INPUTS.json'))
    todo = [(Path(a.v44_src), e) for e in spec['corpus_specific_inputs']]
    for e in spec['excluded_repository_files']:
        if e['use'].startswith('READ') or (a.hashed_only and e['in_dec14_inputs_manifest']):
            todo.append((Path(a.repo_src), e))
    bad = 0
    for src, e in todo:
        s, d = src / e['path'], REPO / e['path']
        if not s.is_file():
            print('MISSING', s); bad += 1; continue
        h = sha(s)
        ok = h == e['sha256']
        print('ok      ' if ok else 'SHA-DIFF', e['path'], h[:16], '' if ok else '(expected %s)' % e['sha256'][:16])
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        bad += 0 if ok else 1
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
