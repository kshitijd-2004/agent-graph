"""Step 3.  What is comparable between the two corpora?  Prints tables; no effect of any perturbation.

    python compare_corpora.py out/llama_runs.jsonl.gz"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

from common import FAMILIES, GRADED, MESSAGE_FAULTS, TOOL_FAULTS, input_file, read_runs

COORD = 'coordinator-workers'


def share(a: int, b: int) -> str:
    return f'{a} of {b} ({100 * a / b:.1f}%)' if b else 'none'


def benign(runs: dict, one_to_many: bool = False) -> dict:
    """(fixture, topology) -> benign runs by repetition.  Benign runs labelled one-to-many form a separate pool (one_to_many=True): they are the
    references of one-to-many runs only, never of single-origin runs."""
    out = collections.defaultdict(list)
    for r in sorted(runs.values(), key=lambda r: (r['rep'], r['id'])):
        if r['perturbation'] is None and (r.get('mode') == 'one_to_many') == one_to_many:
            out[r['fixture'], r['topology']].append(r)
    return out


def matched(run: dict, refs: dict) -> list:
    """Benign runs of the same task and topology; for coordinator-workers also with the same wiring."""
    return [b for b in refs.get((run['fixture'], run['topology']), []) if b['wiring'] == run['wiring']]


FILTERS = ('shared scenarios', 'same perturbed agent and boundary', 'same delivered content', 'matched benign wiring in both corpora', 'same wiring in both models',
           'gradeable, with two gradeable references, in both')


def like_for_like(a: dict, b: dict, perturbation: str) -> tuple:
    """Scenarios that are the same in both corpora, filter by filter.  Returns (ids left before the gradeability filter, counts)."""
    ra, rb, counts, keep = benign(a), benign(b), collections.defaultdict(collections.Counter), []
    for i in sorted(set(a) & set(b)):
        x, y = a[i], b[i]
        if x['perturbation'] != perturbation:
            continue
        fx, fy, ok = x['fault'] or {}, y['fault'] or {}, [True]
        ok.append(bool(fx and fy) and (fx['role'], fx['event']) == (fy['role'], fy['event']))
        ok.append(ok[-1] and (perturbation in MESSAGE_FAULTS or fx['content'] == fy['content']))      # a message is the model's own text
        ok.append(ok[-1] and bool(matched(x, ra)) and bool(matched(y, rb)))
        ok.append(ok[-1] and x['wiring'] == y['wiring'])
        if ok[-1]:
            keep.append(i)
        ok.append(ok[-1] and all(r['grade'] in GRADED and sum(q['grade'] in GRADED for q in matched(r, s)) >= 2 for r, s in ((x, ra), (y, rb))))
        for name, v in zip(FILTERS, ok):
            counts[x['family']][name] += v
    return keep, counts


def main(argv=None) -> int:
    q, l = read_runs(input_file('qwen_runs.jsonl.gz')), read_runs(Path((argv or sys.argv[1:] or ['out/llama_runs.jsonl.gz'])[0]))
    both = sorted(set(q) & set(l))
    print(f'Qwen {len(q)} runs, Llama {len(l)} runs, shared scenarios {len(both)} ({sum(q[i]["perturbation"] is not None for i in both)} perturbed)')
    print('task prompt identical:', share(sum(q[i]['prompt'] == l[i]['prompt'] for i in both), len(both)))
    n = collections.defaultdict(lambda: [0, 0])
    src = [collections.defaultdict(dict) for _ in range(2)]
    for s, runs in zip(src, (q, l)):
        for r in runs.values():
            for p, d in (r.get('sources') or {}).items():
                s[r['fixture'], r['family']].setdefault(p, d)
    for k in set(src[0]) & set(src[1]):
        for p in set(src[0][k]) & set(src[1][k]):
            n[k[1]][0] += src[0][k][p] == src[1][k][p]
            n[k[1]][1] += 1
    print('source documents identical:', {f: share(*n[f]) for f in FAMILIES})
    print('\nDelivered fault text identical in the same scenario')
    for p in TOOL_FAULTS + MESSAGE_FAULTS:
        c = collections.defaultdict(lambda: [0, 0])
        for i in both:
            if q[i]['perturbation'] == p and q[i]['fault'] and l[i]['fault']:
                c[q[i]['family']][0] += q[i]['fault']['content'] == l[i]['fault']['content']
                c[q[i]['family']][1] += 1
        print(f'  {p:4s}', {f: share(*c[f]) for f in FAMILIES})
    for name, runs in (('Qwen', q), ('Llama', l)):
        refs = benign(runs)
        print(f'\n{name}: coordinator wiring by condition')
        c = collections.defaultdict(collections.Counter)
        for r in runs.values():
            if r['topology'] == COORD:
                c[r['mode'] if r['perturbation'] else 'benign, one-to-many label' if r['mode'] else 'benign'][r['wiring']] += 1
        for k in sorted(c):
            print(f'  {k:14s}', dict(c[k].most_common()))
        p = [r for r in runs.values() if r['perturbation']]
        for mode in ('single_origin', 'one_to_many'):
            x = [r for r in p if r['topology'] == COORD and r['mode'] == mode]
            print(f'  coordinator {mode} with a benign run of the same wiring:', share(sum(bool(matched(r, refs)) for r in x), len(x)))
        x, o2m = [r for r in p if r['topology'] == COORD and r['mode'] == 'one_to_many'], benign(runs, one_to_many=True)
        print('  coordinator one_to_many with a benign run labelled one-to-many of the same wiring:', share(sum(bool(matched(r, o2m)) for r in x), len(x)))
        print(f'{name}: collection dates')
        for f in FAMILIES:
            d = collections.defaultdict(set)
            for r in runs.values():
                if r['family'] == f:
                    d[r['perturbation'] or 'benign'].add(r['date'])
            print(f'  {f:19s}', {k: f'{min(v)} to {max(v)}' for k, v in sorted(d.items())})
        print(f'{name}: denominators (measurement v6.1)')
        for f in FAMILIES:
            for cond, sel in (('benign', None), ('perturbed, pooled', 1)):
                g = [r['grade'] for r in runs.values() if r['family'] == f and (r['perturbation'] is None) == (sel is None) and (sel or not r['mode'])]
                k = sum(x in GRADED for x in g)
                print(f'  {f:19s} {cond:18s} gradeable {share(k, len(g)):26s}' + ('' if sel else f" of these wrong {share(g.count('incorrect'), k)}"))
    print('\nLike-for-like scenarios')
    for p in TOOL_FAULTS + MESSAGE_FAULTS:
        _, c = like_for_like(q, l, p)
        for f in FAMILIES:
            print(f'  {p:4s} {f:19s}', ' -> '.join(str(c[f][k]) for k in FILTERS))
    print('  (' + ' -> '.join(FILTERS) + ')')
    return 0


if __name__ == '__main__':
    sys.exit(main())
