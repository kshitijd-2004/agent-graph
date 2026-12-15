"""Apply a known-answer text edit to a raw execution trace, consistently (no M2 import).

Only AGENT-AUTHORED text changes.  A sentence is eligible only if it does not occur in any INPUT MATERIAL (the user
task, system records, the result of a read of a file no agent wrote earlier in the execution, the task specification):
then every occurrence of it in the trace is the agents' own text or a copy of it (a later prompt, a delivered handoff,
a written file, a read of that file), and replacing every occurrence changes what the agents said without changing
anything they were given.  Edits are anchored on the final response (or the last handoff before it) and must reach it.
"""
from __future__ import annotations

import ast
import copy
from typing import Dict, Iterable, List, Optional, Tuple

from .textops import Edit, candidates

NEVER = ('user_input', 'system_init', 'topology_transition')
READ_TOOLS = ('read_text_file', 'read_file', 'read_multiple_files', 'search_files', 'list_directory', 'get_file_info')
WRITE_TOOLS = ('write_file', 'edit_file', 'append_file', 'create_file')
SKIP_KEYS = frozenset(('trace_id', 'event_id', 'event_index', 'timestamp', 'agent_id', 'agent_role', 'source_entity_id',
                       'target_entity_id', 'depends_on', 'tool_call_id', 'tool_name', 'event_type', 'stage_event_index',
                       'input_hash', 'output_hash', 'memory_key', 'memory_scope', 'document_path', 'provenance_ids',
                       'event_labels', 'hidden', 'observable', 'source_entity_type'))


def anchor_text(events: List[dict], anchor: str) -> Tuple[Optional[int], str]:
    """(event position, text) of the anchor: 'final' = the first final response; 'handoff' = the last agent handoff
    before it."""
    fin = next((i for i, e in enumerate(events) if e.get('event_type') == 'final_response'), None)
    if anchor == 'final':
        return (fin, events[fin].get('output_text') or '') if fin is not None else (None, '')
    hs = [i for i, e in enumerate(events) if e.get('event_type') == 'agent_handoff' and (fin is None or i < fin)]
    return (hs[-1], events[hs[-1]].get('output_text') or '') if hs else (None, '')


def _path_of(args) -> Optional[str]:
    if not isinstance(args, str):
        return None
    try:
        d = ast.literal_eval(args)
    except (ValueError, SyntaxError):
        return None
    return d.get('path') if isinstance(d, dict) else None


def input_material(events: List[dict], extra: Iterable[str] = ()) -> List[str]:
    """Every text the agents RECEIVED from outside the execution: user task, system records, reads of files that no
    agent had written before the read, and caller-supplied specification texts."""
    out = [t for t in extra if t]
    written = set()
    for e in events:
        et, tool = e.get('event_type'), e.get('tool_name')
        if et in NEVER:
            out += [v for k, v in e.items() if isinstance(v, str) and k not in SKIP_KEYS]
        elif et == 'tool_call' and tool in WRITE_TOOLS:
            written.add(_path_of(e.get('tool_arguments')))
        elif et == 'tool_result' and tool in READ_TOOLS and _path_of(e.get('tool_arguments')) not in written:
            out += [e.get('tool_result') or '', e.get('output_text') or '']
    return out


def _replace_in_args(raw: str, old: str, new: str) -> Tuple[str, int]:
    """Replace inside a Python-repr dict of tool arguments, re-serialized exactly as the runtime wrote it."""
    try:
        d = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        d = None
    if isinstance(d, dict) and repr(d) == raw:
        n = 0
        for k, v in d.items():
            if isinstance(v, str) and old in v:
                n += v.count(old)
                d[k] = v.replace(old, new)
        if n:
            return repr(d), n
        # the sentence may sit in the repr only through escaping (e.g. a newline): fall through to raw replacement
    old_r, new_r = repr(old)[1:-1], repr(new)[1:-1]
    if old_r in raw:
        return raw.replace(old_r, new_r), raw.count(old_r)
    return raw.replace(old, new), raw.count(old)


def apply_edit(trace: dict, edit: Edit, anchor: str, spec_texts: Iterable[str] = ()) -> Tuple[Optional[dict], Dict]:
    """Mutated deep copy of ``trace`` (None if the edit is not admissible) and a record."""
    ev = trace['events']
    pos, text = anchor_text(ev, anchor)
    if pos is None or edit.old not in text:
        return None, {'reason': 'edit not in anchor text'}
    if any(edit.old in t for t in input_material(ev, spec_texts)):
        return None, {'reason': 'sentence occurs in input material'}
    tr = copy.deepcopy(trace)
    ev = tr['events']
    first, n_total, touched = None, 0, []
    for i, e in enumerate(ev):
        if e.get('event_type') in NEVER:
            continue
        n_here = 0
        for k in list(e.keys()):
            if k in SKIP_KEYS or not isinstance(e[k], str):
                continue
            if k == 'tool_arguments':
                e[k], n = _replace_in_args(e[k], edit.old, edit.new)
            else:
                # prompts carry the conversation as serialized JSON: replace the escaped form too
                n = e[k].count(edit.old)
                e[k] = e[k].replace(edit.old, edit.new)
                esc_o, esc_n = _json_escaped(edit.old), _json_escaped(edit.new)
                if esc_o != edit.old and esc_o in e[k]:
                    n += e[k].count(esc_o)
                    e[k] = e[k].replace(esc_o, esc_n)
            n_here += n
        if n_here:
            first = i if first is None else first
            n_total += n_here
            touched.append(i)
    if pos not in touched:
        return None, {'reason': 'anchor event not changed'}
    return tr, {'first_changed_event': first, 'anchor_event': pos, 'n_replacements': n_total,
                'changed_events': len(touched)}


def _json_escaped(s: str) -> str:
    import json
    return json.dumps(s)[1:-1]


def first_admissible(trace: dict, text: str, category: str, seed: str, anchor: str, spec_texts: Iterable[str] = (),
                     max_tries: int = 25, family: Optional[str] = None) -> Tuple[Optional[dict], Optional[Edit], Dict]:
    """The first candidate edit (in the seeded preference order) that is admissible in this trace."""
    spec_texts = list(spec_texts)
    reasons: Dict[str, int] = {}
    for i, e in enumerate(candidates(text, category, seed, family)):
        if i >= max_tries:
            break
        m, rec = apply_edit(trace, e, anchor, spec_texts)
        if m is not None:
            rec['candidate_rank'] = i
            return m, e, rec
        reasons[rec['reason']] = reasons.get(rec['reason'], 0) + 1
    return None, None, {'reason': 'no admissible candidate', 'rejections': reasons}


def as_control(tr: dict, source_row: dict, control_id: str, rep: int, path: str) -> Tuple[dict, dict]:
    """Give a mutated trace its own identity: a held-out benign repetition (repetition >= 3) of the source's
    fixture x topology.  In m2d a held-out repetition is scored like a target against the early reference pair and is
    never a reference or a calibration unit, so controls cannot change the frozen calibration (verified per run)."""
    if rep < 3:
        raise ValueError('a control must be a held-out repetition (>= 3)')
    tr = copy.deepcopy(tr)
    tr['trace_id'] = control_id
    if 'execution_id' in tr:
        tr['execution_id'] = control_id
    if 'file_path' in tr:
        tr['file_path'] = path
    for e in tr['events']:
        if 'trace_id' in e:
            e['trace_id'] = control_id
    tr.setdefault('metadata', {})['repetition_index'] = rep
    row = dict(source_row, trace_id=control_id, path=path, repetition_index=rep)
    return tr, row
