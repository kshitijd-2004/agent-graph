"""Input manifest: SHA-256 of every raw input the pipeline reads.

trace index, every indexed trace file, every fixture manifest, the frozen V4.4
frame / ledger files read by the repaired pipeline, its audit and investigation
inputs, and the audited m2d-0.9.0 package and acceptance audit (read-only, used
only for the before/after comparison and the clean reproduction of the
published code)."""
import json
import os
from multiprocessing import Pool
from pathlib import Path

from m2d import detio, paths

FINAL = paths.FINAL


def _h(p):
    return str(p), paths.sha256_file(p)


def files():
    out = [paths.INDEX]
    out += [Path(json.loads(l)['path']) for l in open(paths.INDEX)]
    out += sorted(paths.SPECROOT.glob('*/manifest.json'))
    out += [FINAL / 'calibration_v3/out_v44/checkpoint_pairs_v44.jsonl', FINAL / 'calibration_v3/out_v44/final/per_execution_v44.jsonl',
            FINAL / 'm2_root_cause_investigation_20261130/out/count_score_rows.jsonl',
            FINAL / 'm2_semantic_validation/ledger/reference_A.json']
    out += sorted((FINAL / 'independent_m2_audit_20261201').glob('*.json'))
    for d in (paths.PUB, paths.AUDIT, paths.M2R_PKG / 'out', paths.FABLE / 'out'):
        out += sorted(p for p in d.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                      and not p.name.endswith('.sealed.json'))
    return sorted(set(out))


def main(d, nproc):
    fs = files()
    with Pool(min(nproc, 48)) as pool:
        hs = dict(pool.imap(_h, fs, chunksize=64))
    rel = {}
    for k, v in hs.items():
        try:
            rel[str(Path(k).relative_to(paths.REPO))] = v
        except ValueError:
            rel[k] = v
    detio.write_json(d / 'inputs_manifest.json', {'n_files': len(rel), 'sha256': rel})
    print('inputs hashed', len(rel))
