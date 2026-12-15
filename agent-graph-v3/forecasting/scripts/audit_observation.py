"""Real-trace audit of the receiver-visible observation model and of the checkpoint-act structure
(docs/OBSERVATION_MODEL.md, docs/LABELS.md sec. 3.1).  Read-only, small samples, login-node safe.

    python -m forecasting.scripts.audit_observation [--index PATH] [--per-stratum 6] [--hc-extra 30]
        [--seed 20261202] [--out audit.json]

Checks, on a stratified sample (condition/LEP x topology):
  A. checkpoint acts: the event before every agent_handoff / final_response is the same agent's
     handoff / submit_final call; whether the final answer text is already in the submit_final call.
  B. handoff visibility: argument key sets of handoff calls per condition; sender summary vs
     delivered text; whether the observed (masked) call contains the delivered text.
  C. side channels of handoff corruption: clock deltas around the handoff, observable keys,
     event-type sequence around the handoff.
  D. residual visibility: text segments removed by corruption that remain visible elsewhere in the
     observed view, and in which event types (legitimate observations, e.g. the sender's own report).
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.core import observe as O  # noqa: E402
from forecasting.core.checkpoints import checkpoints  # noqa: E402

DEFAULT_INDEX = 'analysis/measurement_validation/.cache/trace_index.jsonl'


def _q(x):
    x = sorted(x)
    if not x:
        return None
    return {'n': len(x), 'median': x[len(x) // 2], 'p90': x[int(0.9 * (len(x) - 1))], 'max': x[-1]}


def audit(rows, per_stratum=6, hc_extra=30, seed=20261202):
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for r in rows:
        by[((r.get('lep_codes') or ['BENIGN'])[0], r['topology'])].append(r)
    sample = []
    for k in sorted(by):
        n = per_stratum + (hc_extra // 3 if k[0] == 'LEP_HANDOFF_CORRUPTION' else 0)
        sample += rng.sample(by[k], min(n, len(by[k])))
    C = collections.Counter
    out = {'n_traces': len(sample), 'seed': seed, 'per_stratum': per_stratum, 'hc_extra': hc_extra}
    acts, answer, keys, differ, masked_has_delivered = C(), C(), C(), C(), C()
    seq, obskeys, removed = C(), C(), C()
    dt_call, dt_trans = collections.defaultdict(list), collections.defaultdict(list)
    for r in sample:
        lep = (r.get('lep_codes') or ['BENIGN'])[0]
        ev = json.loads(Path(r['path']).read_text())['events']
        obs = O.observe_events(ev)
        for c in checkpoints(ev):
            p = ev[c.pos - 1] if c.pos > 0 else {}
            kind = 'final' if c.is_final else 'handoff'
            ok = (c.issue == c.pos - 1)
            acts[f'{kind}:issuing_call_immediately_before={ok}'] += 1
            if c.is_final and c.key == 'final':
                ans = O._text(ev[c.pos].get('output_text')).strip()
                cc = obs[c.issue].content if ok else ''
                answer[('head_or_tail_in_submit_call' if ans and (ans[:100] in cc or ans[-100:] in cc)
                        else 'not_found')] += 1
        for i, e in enumerate(ev):
            et = e.get('event_type')
            if et in ('agent_handoff', 'topology_transition'):
                obskeys[f'{lep}|{et}|{",".join(sorted(O._observable(e)))}'] += 1
            if not (et == 'tool_call' and e.get('tool_name') == 'handoff') or i + 1 >= len(ev):
                continue
            a = O._args(e)
            keys[f'{lep}|{",".join(sorted(a))}'] += 1
            s = O._text(a.get('summary')).strip()
            d = O._text(ev[i + 1].get('output_text')).strip()
            dif = s != d
            differ[f'{lep}|differs={dif}'] += 1
            masked_has_delivered[f'masked_call_contains_delivered={bool(d) and d[:60] in obs[i].content}'] += 1
            tag = lep + ('|corrupted' if dif else '')
            dt_call[tag].append(round(obs[i + 1].t_rel - obs[i].t_rel, 3))
            if i + 2 < len(ev):
                dt_trans[tag].append(round(obs[i + 2].t_rel - obs[i + 1].t_rel, 3))
            seq['>'.join(x.get('event_type') for x in ev[i:i + 4])] += 1
            if dif:
                sm = difflib.SequenceMatcher(None, s, d, autojunk=False)
                for t, a0, a1, _, _ in sm.get_opcodes():
                    if t in ('replace', 'delete') and a1 - a0 >= 25:
                        seg = s[a0:a1]
                        removed['removed_segments'] += 1
                        hits = sorted({o.event_type for o in obs if seg in o.content})
                        if hits:
                            removed['still_visible'] += 1
                            removed['visible_in:' + ','.join(hits)] += 1
                            if any(o.idx == i for o in obs if seg in o.content):
                                removed['visible_in_masked_sender_call'] += 1
    out.update({'A_checkpoint_acts': dict(acts), 'A_final_answer_in_submit_call': dict(answer),
                'B_handoff_arg_keys': dict(keys), 'B_sender_vs_delivered': dict(differ),
                'B_masked_call_contains_delivered': dict(masked_has_delivered),
                'C_dt_call_to_delivery_s': {k: _q(v) for k, v in sorted(dt_call.items())},
                'C_dt_delivery_to_transition_s': {k: _q(v) for k, v in sorted(dt_trans.items())},
                'C_observable_keys': dict(obskeys), 'C_event_sequence_from_handoff_call': dict(seq),
                'D_removed_segments': dict(removed)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--index', default=DEFAULT_INDEX)
    ap.add_argument('--per-stratum', type=int, default=6)
    ap.add_argument('--hc-extra', type=int, default=30)
    ap.add_argument('--seed', type=int, default=20261202)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(a.index)]
    rep = audit(rows, a.per_stratum, a.hc_extra, a.seed)
    txt = json.dumps(rep, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
