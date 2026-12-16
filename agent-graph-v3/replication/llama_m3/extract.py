"""Step 1.  One text-free record per run of a corpus (reads the traces once, writes nothing next to them).

    python extract.py --index INDEX.jsonl --out out/llama_runs.jsonl.gz [--root DIR] [--limit N]

INDEX has one JSON object per run with ``trace_id`` and ``trace_path`` (or ``path``; relative paths are resolved against --root).  Rows with
``dataset_eligible: false``, the memory variant and memory poisoning are skipped.  Texts are stored only as digests."""
from __future__ import annotations

import argparse
import ast
import collections
import gzip
import json
import posixpath
import re
import sys
import time
from pathlib import Path
from typing import Dict, Optional

from common import digest, grade, parse_id

VERDICT = re.compile(r'Claim (\d+): (SUPPORTED|CONTRADICTED|NOT ENOUGH INFO)(?![A-Za-z0-9])')
WRITTEN = re.compile(r'^\s*Write completed successfully')


def _obj(x):
    """Some traces store nested fields as strings."""
    if isinstance(x, str) and x[:1] in '{[':
        for f in (json.loads, ast.literal_eval):
            try:
                return f(x)
            except Exception:  # noqa: BLE001
                pass
    return x


def _dict(x) -> dict:
    x = _obj(x)
    return x if isinstance(x, dict) else {}


def _path(p) -> Optional[str]:
    if not p or not isinstance(p, str):
        return None
    p = p.strip().replace('\\', '/')
    while p.startswith('./'):
        p = p[2:]
    return posixpath.normpath(p.lstrip('/')) if p.lstrip('/') else None


def verdict_lines(text: Optional[str]) -> Dict[str, str]:
    """claim -> verdict for lines that start with 'Claim N: VERDICT' (a citation may follow).  Contradictory lines for one claim: left out."""
    seen = collections.defaultdict(set)
    for line in str(text or '').splitlines():
        m = VERDICT.match(line.strip())
        if m:
            seen[m.group(1)].add(m.group(2))
    return {c: next(iter(v)) for c, v in sorted(seen.items()) if len(v) == 1}


def final_verdicts(events: list) -> Dict[str, str]:
    """Verdict lines of the final deliverable: the last successful write to the submitted report before the last ``submit_final`` call; the
    call's own summary if there is no such file."""
    calls, written, out = {}, {}, {}
    for e in events:
        a, tool, kind = _dict(e.get('tool_arguments')), e.get('tool_name'), e.get('event_type')
        if kind == 'tool_call':
            if e.get('tool_call_id'):
                calls[e['tool_call_id']] = a
            if tool == 'submit_final':
                report = _path(a.get('report_path'))
                out = verdict_lines(written[report] if report in written else a.get('summary'))
        elif kind == 'tool_result' and tool == 'write_file':
            a = a if a.get('content') is not None else calls.get(e.get('tool_call_id')) or {}
            if _path(a.get('path')) and not e.get('tool_error') and WRITTEN.match(str(e.get('output_text') or e.get('tool_result') or '')):
                written[_path(a.get('path'))] = a.get('content')
    return out


def record(trace: dict, run: Dict[str, object]) -> Dict[str, object]:
    ev = sorted(trace.get('events') or [], key=lambda e: int(e.get('event_index') or 0))
    role = lambda e: e.get('agent_role') or e.get('agent_id')  # noqa: E731
    text = lambda e: e.get('output_text') or e.get('tool_result') or ''  # noqa: E731
    by_id = {str(e.get('event_id')): e for e in ev}
    stages = [e for e in ev if e.get('event_type') == 'topology_transition']
    roles = [role(e) for e in stages]
    fault = None
    for e in ev:
        h = _dict(e.get('hidden'))
        if h.get('injected') or h.get('corrupted') or h.get('mutation_evidence') or h.get('perturbed_hash'):
            fault = {'event': e.get('event_type'), 'role': role(e), 'content': digest(text(e))}
            break
    wiring = None
    if run['topology'] == 'coordinator-workers':                 # who opens, and does worker b receive worker a's message?
        b = next((e for e in stages if role(e) == 'specialist_b'), None)
        src = {role(by_id[str(d)]) for d in (b or {}).get('depends_on') or [] if str(d) in by_id and by_id[str(d)].get('event_type') == 'agent_handoff'}
        wiring = f"{'coordinator' if roles[:1] == ['coordinator'] else 'worker'} first, {'chain' if 'specialist_a' in src else 'fan-out'}"
    prompt = next((e.get('input_text') or e.get('output_text') or '' for e in ev if e.get('event_type') == 'user_input'), '')
    rec = {**run, 'date': str((ev[0].get('timestamp') if ev else '') or '')[:10], 'prompt': digest(prompt), 'stages': len(stages), 'wiring': wiring,
           'fault': fault, 'final_role': next((role(e) for e in ev if e.get('event_type') == 'final_response'), None),
           'grade': grade(trace, str(run['fixture']))}
    if run['family'] == 'research synthesis':
        rec['verdicts'] = final_verdicts(ev)
    if run['perturbation'] is None and run['rep'] == 0:          # source documents as the first reader saw them
        src, wrote = {}, set()
        for i, e in enumerate(ev):
            if e.get('event_type') != 'tool_call':
                continue
            p = _path(_dict(e.get('tool_arguments')).get('path'))
            if e.get('tool_name') == 'write_file':
                wrote.add(p)
            elif e.get('tool_name') == 'read_text_file' and p and p not in wrote and i + 1 < len(ev) and ev[i + 1].get('event_type') == 'tool_result':
                src.setdefault(p, digest(text(ev[i + 1])))
        rec['sources'] = src
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--index', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', default='.')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args(argv)
    t0, n, skipped, bad = time.time(), 0, collections.Counter(), []
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    for line in open(a.index):
        r = json.loads(line)
        run, p = parse_id(r['trace_id']), r.get('trace_path') or r.get('path')
        why = 'not eligible' if r.get('dataset_eligible') is False else 'other variant or perturbation' if run is None else 'no trace path' if not p else None
        if why:
            skipped[why] += 1
        else:
            rows[r['trace_id']] = (run, Path(a.root) / p)
    with gzip.open(a.out, 'wt') as f:
        for rid in sorted(rows)[:a.limit]:
            run, p = rows[rid]
            try:
                f.write(json.dumps(record(json.loads(p.read_text()), run), sort_keys=True) + '\n')
                n += 1
            except (OSError, ValueError, KeyError) as e:
                bad.append(f'{rid}: {type(e).__name__} {e}')
            if n % 5000 == 0 and n:
                print(f'  {n} runs, {time.time() - t0:.0f} s', flush=True)
    print(f'{n} runs written to {a.out} in {time.time() - t0:.0f} s; skipped {dict(skipped)}; unreadable {len(bad)}')
    for b in bad[:20]:
        print('  ', b)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
