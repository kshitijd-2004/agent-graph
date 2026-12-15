"""Build the K4 mirror: a copy of the frozen final M2 mirror whose trace index is the frozen index plus the control
rows APPENDED (every original row keeps its byte content and position).  Nothing in the source mirror is modified.

    python3.11 -B m2ctx/mirror.py --src-root <frozen mirror root> --dst-root <new mirror root> \
        --control-rows <controls>/control_index_rows.jsonl

then run the instrument's own stages in a fresh scratch (CPU; login node, niced, NPROC <= 4 -- see slurm/k4_mirror.sh):

    cd <dst-root>/analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201
    M2D_REPO=<dst-root> M2D_SCRATCH=<scratch> M2D_OUT=<scratch>/out PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 \
        nice -n 19 python3.11 -B pipeline.py inputs fable units frame banks controls evaluate --nproc 4

Code is COPIED (never hard-linked: a write through a link would change the frozen mirror); the instrument packages'
validation/ directories (sealed keys) are never copied; the run writes only to its own scratch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

INDEX_REL = Path('analysis/measurement_validation/.cache/trace_index.jsonl')
PKG_REL = Path('analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201')


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


#: never copied: staged trace views (the index holds absolute trace paths) and caches
EXCLUDE_REL = {Path('analysis/consolidated_20261121_bnd_v41/staged')}
CODE_SUFFIXES = ('.py', '.sh')


def _skip(rel: Path, d: str) -> bool:
    """Caches everywhere, staged trace views, and the instrument packages' validation/ (sealed keys never copied)."""
    if d in ('__pycache__', '.pytest_cache', '.git') or (rel / d) in EXCLUDE_REL:
        return True
    return d == 'validation' and rel.name.startswith('m2_deterministic_instrument')


def copy_tree(src: Path, dst: Path) -> dict:
    n, total, links = 0, 0, 0
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        keep = []
        for d in dirs:
            if _skip(rel, d):
                continue
            s = Path(root) / d
            if s.is_symlink():                                  # recreate directory links, never descend
                (dst / rel).mkdir(parents=True, exist_ok=True)
                os.symlink(os.readlink(s), dst / rel / d)
                links += 1
                continue
            keep.append(d)
        dirs[:] = keep
        for f in files:
            s = Path(root) / f
            (dst / rel).mkdir(parents=True, exist_ok=True)
            if s.is_symlink():
                os.symlink(os.readlink(s), dst / rel / f)
                links += 1
                continue
            shutil.copy2(s, dst / rel / f)
            n += 1
            total += s.stat().st_size
    return {'files': n, 'bytes': total, 'symlinks': links}


def rewrite_roots(src: Path, dst: Path) -> dict:
    """The source mirror's code carries its own root as hard-coded absolute paths (r30_build_mirror.sh rewrote the
    repository root to it): rewrite them to the new root in CODE files (logged), and list every remaining reference
    to the source root (other text files, symlink targets) -- a remaining reference voids the run until reviewed."""
    s_root, d_root = str(src), str(dst)
    patched, remaining = [], []
    for root, _, files in os.walk(dst):
        for f in files:
            p = Path(root) / f
            if p.is_symlink():
                if os.readlink(p).startswith(s_root):
                    remaining.append(f'symlink {p.relative_to(dst)} -> {os.readlink(p)}')
                continue
            try:
                txt = p.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            if s_root not in txt:
                continue
            if p.suffix in CODE_SUFFIXES:
                p.write_text(txt.replace(s_root, d_root))
                patched.append(f'{txt.count(s_root)} {p.relative_to(dst)}')
            else:
                remaining.append(f'text {p.relative_to(dst)} ({txt.count(s_root)})')
    return {'patched_code_files': patched, 'remaining_references': remaining}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src-root', required=True)
    ap.add_argument('--dst-root', required=True)
    ap.add_argument('--control-rows', required=True)
    a = ap.parse_args()
    src, dst = Path(a.src_root).resolve(), Path(a.dst_root).resolve()
    if dst.exists():
        raise SystemExit(f'refusing: {dst} exists')
    if not (src / PKG_REL / 'm2d').is_dir() or not (src / INDEX_REL).exists():
        raise SystemExit(f'not an m2d mirror root: {src}')
    stats = copy_tree(src, dst)
    roots = rewrite_roots(src, dst)
    idx_src, idx_dst = src / INDEX_REL, dst / INDEX_REL
    original = idx_src.read_bytes()
    if not original.endswith(b'\n'):
        raise SystemExit('frozen index does not end with a newline')
    seen = {json.loads(line)['trace_id'] for line in original.decode().splitlines() if line.strip()}
    add = Path(a.control_rows).read_bytes()
    for line in add.decode().splitlines():
        r = json.loads(line)
        if r['trace_id'] in seen:
            raise SystemExit(f'control trace id collides with the corpus: {r["trace_id"]}')
        if int(r['repetition_index']) < 3 or r['condition'] != 'benign':
            raise SystemExit('a control row must be a benign held-out repetition (>= 3)')
        seen.add(r['trace_id'])
    if idx_dst.is_symlink() or idx_dst.exists():
        idx_dst.unlink()
    idx_dst.write_bytes(original + add)
    assert idx_dst.read_bytes()[:len(original)] == original
    rec = {'src_root': str(src), 'dst_root': str(dst), 'copied': stats, 'frozen_index_sha256': _sha(idx_src),
           'extended_index_sha256': _sha(idx_dst), 'control_rows': len(add.decode().splitlines()),
           'control_rows_sha256': hashlib.sha256(add).hexdigest(), 'src_index_unchanged': _sha(idx_src) == hashlib.sha256(original).hexdigest(),
           'root_rewrite': roots, 'usable': not roots['remaining_references']}
    (dst / 'K4_MIRROR.json').write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in rec.items() if k != 'root_rewrite'}, indent=1))
    print(f"patched code files: {len(roots['patched_code_files'])}; remaining references: {len(roots['remaining_references'])}")
    if roots['remaining_references']:
        raise SystemExit('remaining references to the source mirror root: review K4_MIRROR.json before running')


if __name__ == '__main__':
    main()
