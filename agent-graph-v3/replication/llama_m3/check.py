"""Step 2.  Does your extraction equal ours, run by run?

    python check.py out/llama_runs.jsonl.gz

The external input ``llama_expected.jsonl.gz`` holds one digest per run of our extraction of the same corpus (grade, verdict lines, wiring, dates,
...).  Only digests are shared, so that nobody sees an effect by perturbation before the facts are confirmed.  Writes ``out/check.json``."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from common import digest, input_file, read_runs


def compare(runs: dict, expected: dict) -> dict:
    same = [i for i in runs if expected.get(i) == digest(runs[i])]
    return {'runs': len(runs), 'expected': len(expected), 'identical': len(same), 'different': sorted(i for i in runs if i in expected and expected[i] != digest(runs[i])),
            'only_yours': sorted(set(runs) - set(expected)), 'only_ours': sorted(set(expected) - set(runs)),
            'ok': len(same) == len(expected) == len(runs)}


def main(argv=None) -> int:
    path = Path((argv or sys.argv[1:] or ['out/llama_runs.jsonl.gz'])[0])
    with gzip.open(input_file('llama_expected.jsonl.gz'), 'rt') as f:
        expected = dict(json.loads(line) for line in f)
    r = compare(read_runs(path), expected)
    (path.parent / 'check.json').write_text(json.dumps(r, indent=1))
    print(f"{r['identical']} of {r['expected']} runs identical; different {len(r['different'])}, only in yours {len(r['only_yours'])}, only in ours {len(r['only_ours'])}")
    for k in ('different', 'only_yours', 'only_ours'):
        for i in r[k][:10]:
            print(f'   {k}: {i}')
    print('OK' if r['ok'] else 'NOT IDENTICAL: send us out/check.json before you go on')
    return 0 if r['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
