#!/usr/bin/env python3.11
"""S4 splice for the FINAL-corpus mirror (adapts r41_splice_s4.py; same purpose, stricter rule).

Background (r41): the frozen per_trace_v6.jsonl is not bitwise reproducible (last-ulp float differences
from hash-ordered summation), so for rows whose inputs are unchanged the FROZEN row is used.  On the final
corpus more inputs changed than on the provisional one: the 1,490 SciFact-TRC traces AND the 9 duplicate
trace IDs now resolved to their full-batch copies (D-1), whose benign repetitions also feed other rows.
Rule here (no positional assumption about which rows changed):
  * SciFact-TRC rows and rows of the 9 resolved trace IDs: FRESH (inputs changed by construction);
  * every other row: the FROZEN row if it equals the fresh row up to float tolerance (rel 1e-9, abs 1e-12)
    -- i.e. the difference is the known summation-order noise; otherwise the FRESH row, and the trace id
    is listed in the report (an input change we did not anticipate is surfaced, never masked).

usage: b41_splice_s4_final.py <mirror repo root> <dup evidence json> <report json>
"""
import collections
import json
import math
import os
import shutil
import sys

REAL = '/u/kdhande/agent-graph/agent-graph-v3'


def trc(t):
    return t.startswith('res_scifact') and '.LEP_TOOL_RESULT_CORRUPTION.' in t


def close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return False
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or (math.isnan(a) and math.isnan(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def main():
    mirror, dup_json, rep = sys.argv[1:4]
    dups = {d['trace_id'] for d in json.load(open(dup_json))['duplicates']}
    out = os.path.join(mirror, 'analysis/measurement_v6/out/per_trace_v6.jsonl')
    fresh = out.replace('.jsonl', '.fresh.jsonl')
    if not os.path.exists(fresh):
        shutil.move(out, fresh)
    frozen = collections.defaultdict(list)
    for l in open(os.path.join(REAL, 'analysis/measurement_v6/out/per_trace_v6.jsonl')):
        frozen[json.loads(l)['trace_id']].append(l)
    lines, cnt, surfaced = [], collections.Counter(), []
    for l in open(fresh):
        r = json.loads(l)
        t = r['trace_id']
        if trc(t):
            lines.append(l); cnt['fresh_trc_v2'] += 1; continue
        if t in dups:
            lines.append(l); cnt['fresh_resolved_duplicate'] += 1; continue
        cands = frozen.get(t) or []
        if len(cands) != 1:
            lines.append(l); cnt['fresh_no_unique_frozen_row'] += 1; surfaced.append({'trace_id': t, 'why': f'{len(cands)} frozen rows'})
            continue
        fl = cands[0]
        if fl == l:
            lines.append(fl); cnt['frozen_bitwise_equal'] += 1
        elif close(json.loads(fl), r):
            lines.append(fl); cnt['frozen_float_noise_only'] += 1
        else:
            lines.append(l); cnt['fresh_input_changed'] += 1
            fz = json.loads(fl)
            surfaced.append({'trace_id': t, 'why': 'differs beyond float tolerance',
                             'fields': sorted(k for k in set(fz) | set(r) if not close(fz.get(k), r.get(k)))})
    open(out, 'w').writelines(lines)
    rr = {'rows': len(lines), 'counts': dict(cnt), 'surfaced': surfaced}
    json.dump(rr, open(rep, 'w'), indent=1, sort_keys=True)
    print(json.dumps({'rows': len(lines), 'counts': dict(cnt), 'n_surfaced': len(surfaced)}))


if __name__ == '__main__':
    main()
