"""Verify the external inputs, or rebuild them instead of copying them (INPUTS.md).  Everything is read from and written to $AGENTPROP_INPUTS.

    python make_inputs.py verify                                              every file against inputs.sha256
    python make_inputs.py tasks    --task-root DIR                            tasks.jsonl.gz from DIR/<folder>/<task>/manifest.json
    python make_inputs.py qwen     --index INDEX.jsonl --references REFS.jsonl    qwen_runs.jsonl.gz and qwen_references.json.gz

``llama_expected.jsonl.gz`` and ``expected/`` cannot be rebuilt: they are our results, and yours are compared with them."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

from common import HERE, inputs_dir

SUMS = HERE / 'inputs.sha256'


def content_sha(p: Path) -> str:
    """sha256 of the content; for .gz of the uncompressed content, because compressed bytes depend on the zlib version."""
    h = hashlib.sha256()
    with (gzip.open if p.suffix == '.gz' else open)(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(root: Path) -> list:
    """[(file, 'ok' | 'missing' | 'different')]"""
    out = []
    for line in SUMS.read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        p = root / name
        out.append((name, 'missing' if not p.exists() else 'ok' if content_sha(p) == sha else 'different'))
    return out


def write_gz(p: Path, lines) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, filename='') as z:
        for line in lines:
            z.write(line.encode())


def task_lines(root: Path):
    missing = []
    with open(HERE / 'task_groups.tsv') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            p = root / r['folder'] / r['task'] / 'manifest.json'
            if not p.exists():
                missing.append(str(p))
                continue
            b = p.read_bytes()
            yield json.dumps({'fixture_id': r['task'], 'group': r['group'], 'manifest_sha256': hashlib.sha256(b).hexdigest(), 'manifest': json.loads(b)},
                             sort_keys=True) + '\n'
    if missing:
        raise SystemExit(f'{len(missing)} task files not found, for example {missing[0]}')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('verify')
    sub.add_parser('tasks').add_argument('--task-root', type=Path, required=True)
    p = sub.add_parser('qwen')
    p.add_argument('--index', required=True)
    p.add_argument('--references', required=True, help="JSON lines with 'trace_id' and 'reference_set'")
    a = ap.parse_args(argv)
    root = inputs_dir()
    if a.cmd == 'tasks':
        write_gz(root / 'tasks.jsonl.gz', list(task_lines(a.task_root)))
    elif a.cmd == 'qwen':
        import extract
        if extract.main(['--index', a.index, '--out', str(root / 'qwen_runs.jsonl.gz')]):
            return 1
        with open(a.references) as f:
            refs = {r['trace_id']: r['reference_set'] for r in map(json.loads, f)}
        write_gz(root / 'qwen_references.json.gz', [json.dumps(refs, sort_keys=True)])
    res = verify(root)
    for name, state in res:
        print(f'{state:9s} {name}')
    ok = all(s == 'ok' for _, s in res)
    print('external inputs OK' if ok else 'external inputs INCOMPLETE OR DIFFERENT: see INPUTS.md')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
