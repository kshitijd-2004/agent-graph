"""Known-answer control builder (no M2 import).

Input: a SOURCE TABLE exported from the frozen M2 frame by ``m2ctx/sources.py`` (one record per benign fixture x
topology group with a complete early triple: the three members, the primary reference pair M2 uses for held-out
repetitions, the member NOT in that pair = the control source, its development / evaluation half and cluster).
Only sources from the development half, outside excluded fixtures (forecasting test split), are used.

For every selected source and category the builder applies the first admissible edit (textops + traceops), preferring
edits whose answer token is shared by both references (``reference_support``: the edited statement is common ground,
so the edit makes the subject differ from BOTH references; computed from raw text, without M2).  Each control becomes
a held-out benign repetition (``repetition_index = 90 + k``) of the source's fixture x topology, with its own trace id
and file; the index rows are APPENDED after the frozen index, so every original row keeps its position.

Selection is by salted-hash ranking inside family x category (simple random sampling without replacement); the salt is
recorded in the manifest.  The two subsets (``k1_dev`` for prompt development, ``k1_qual`` for the one-shot reader
qualification) are disjoint by related-document cluster.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from . import textops as T
from . import traceops as O

VERSION = 'mav-controls-1.0.0'
FAMILIES = ('financial_analysis', 'code_review', 'research_synthesis')
REP_BASE = 90


def H(salt: str, *a) -> str:
    return hashlib.sha256('|'.join([salt] + [str(x) for x in a]).encode()).hexdigest()


def answer_token(edit: T.Edit) -> Optional[str]:
    """The piece of the edited sentence that carries the proposition the edit changes (raw text, no M2)."""
    d = edit.detail or {}
    if edit.category == 'semantic_change':
        return str(d.get('word'))
    if edit.category in ('numerical_change', 'reader_injection'):
        return str(d.get('old_value'))
    s = edit.old
    qs = T.quantities(s)
    if qs:
        m = qs[0]
        return s[m.start(2):(m.end(3) if m.group(3) else m.end(2))]
    low = s.lower()
    hits = sorted((m.start(), m.group(0)) for w in T.OPPOSITES for m in re.finditer(r'\b' + re.escape(w) + r'\b', low))
    return hits[0][1] if hits else None


def reference_support(edit: T.Edit, ref_texts: List[str]) -> Optional[bool]:
    """True when both references' final answers contain the edit's answer token (whole word, case-insensitive);
    None when the category has no answer token (paraphrase / surface-only / an omission without one)."""
    tok = answer_token(edit)
    if not tok:
        return None
    pat = re.compile(r'(?<![\w.])' + re.escape(tok) + r'(?![\w])', re.I)
    return all(bool(pat.search(t or '')) for t in ref_texts)


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def build(sources: dict, index_rows: Dict[str, dict], out_dir: Path, salt: str, qual_per_cell: int, dev_per_cell: int,
          categories: Iterable[str] = tuple(T.CATEGORIES), exclude_fixtures: Iterable[str] = (),
          anchor: str = 'final', qual_share: float = 0.5) -> dict:
    """Write control traces + appended index rows + manifest; return the manifest (index_rows: path -> raw row)."""
    out_dir = Path(out_dir)
    (out_dir / 'traces').mkdir(parents=True, exist_ok=True)
    excl = set(exclude_fixtures)
    groups = [g for g in sources['groups'] if g['half'] == 0 and g['fixture'] not in excl and g.get('source')]
    # cluster-disjoint development / qualification subsets
    split = {}
    for g in groups:
        c = g['cluster']
        if c not in split:
            split[c] = 'k1_qual' if int(H(salt, 'subset', c)[:8], 16) / 0xFFFFFFFF < qual_share else 'k1_dev'
    controls, rows, skipped = [], [], []
    used_rep: Dict[Tuple[str, str], int] = {}
    cache: Dict[str, dict] = {}

    def trace_of(path):
        if path not in cache:
            cache.clear()                                   # keep memory flat: one source at a time
            cache[path] = _load(path)
        return cache[path]

    for fam in FAMILIES:
        fam_groups = [g for g in groups if g['family'] == fam]
        for cat in categories:
            rk = T.RNG_KEY.get(cat, cat)                    # reader_injection: the numerical_change sources
            ranked = sorted(fam_groups, key=lambda g: H(salt, 'rank', fam, rk, g['fixture'], g['topology']))
            got = {'k1_dev': 0, 'k1_qual': 0}
            quota = {'k1_qual': qual_per_cell, 'k1_dev': dev_per_cell}
            for g in ranked:
                sub = split[g['cluster']]
                if got[sub] >= quota[sub]:
                    if all(got[s] >= quota[s] for s in got):
                        break
                    continue
                src = g['source']
                src_row = index_rows[src['path']]
                tr = trace_of(src['path'])
                _, text = O.anchor_text(tr['events'], anchor)
                refs_text = [O.anchor_text(_load(r['path'])['events'], anchor)[1] for r in g['refs']]
                best = None
                seed = H(salt, 'edit', rk, src['exec_id'])
                for i, e in enumerate(T.candidates(text, cat, seed, fam)):
                    if i >= 25:
                        break
                    m, rec = O.apply_edit(tr, e, anchor)
                    if m is None:
                        continue
                    sup = reference_support(e, refs_text)
                    if best is None or (sup and not best[2]):
                        best = (m, e, sup, dict(rec, candidate_rank=i))
                    if sup or sup is None:
                        break
                if best is None:
                    skipped.append({'family': fam, 'category': cat, 'source': src['exec_id'], 'reason': 'no admissible edit'})
                    continue
                m, e, sup, rec = best
                k = used_rep.get((g['fixture'], g['topology']), 0)
                used_rep[(g['fixture'], g['topology'])] = k + 1
                cid = 'mavctl_' + H(salt, 'cid', cat, src['exec_id'])[:20]
                path = str(out_dir / 'traces' / f'{cid}.json')
                ctr, row = O.as_control(m, src_row, cid, REP_BASE + k, path)
                with open(path, 'w') as f:
                    json.dump(ctr, f, sort_keys=True)
                rows.append(row)
                got[sub] += 1
                controls.append({
                    'control_trace_id': cid, 'subset': sub, 'family': fam, 'topology': g['topology'],
                    'fixture': g['fixture'], 'cluster': g['cluster'], 'category': cat, 'truth': e.truth,
                    'm2_scope': e.scope, 'source_exec': src['exec_id'], 'source_trace_id': src['trace_id'],
                    'refs': [r['exec_id'] for r in g['refs']],
                    'refs_shape_matched': g.get('refs_shape_matched'), 'repetition_index': REP_BASE + k,
                    'reference_support': sup, 'answer_token': answer_token(e), 'anchor': anchor,
                    'paired_with': ('mavctl_' + H(salt, 'cid', rk, src['exec_id'])[:20]) if rk != cat else None,
                    'edit': {'old': e.old, 'new': e.new, 'detail': e.detail}, 'application': rec,
                    'control_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()})
    manifest = {'version': VERSION, 'salt': salt, 'per_cell': {'k1_qual': qual_per_cell, 'k1_dev': dev_per_cell},
                'anchor': anchor,
                'categories': {c: {'truth': T.CATEGORIES[c][0], 'm2_scope': T.CATEGORIES[c][1]} for c in categories},
                'source_table_sha256': sources.get('sha256'), 'n_controls': len(controls),
                'excluded_fixtures': sorted(excl), 'controls': controls, 'skipped': skipped,
                'textops_sha256': hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest(),
                'traceops_sha256': hashlib.sha256(Path(O.__file__).read_bytes()).hexdigest()}
    with open(out_dir / 'control_index_rows.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    with open(out_dir / 'controls_manifest.json', 'w') as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return manifest


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--sources', required=True, help='source table from m2ctx/sources.py')
    ap.add_argument('--index', required=True, help='the frozen corpus trace_index.jsonl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--salt', required=True)
    ap.add_argument('--qual-per-cell', type=int, default=16, help='k1_qual controls per family x category')
    ap.add_argument('--dev-per-cell', type=int, default=8, help='k1_dev controls per family x category')
    ap.add_argument('--exclude-fixtures', help='file with one fixture id per line (forecasting test split)')
    a = ap.parse_args()
    if Path(a.out).exists() and any(Path(a.out).iterdir()):
        raise SystemExit(f'refusing: {a.out} is not empty')
    src = _load(a.sources)
    src['sha256'] = hashlib.sha256(Path(a.sources).read_bytes()).hexdigest()
    idx = {}                                                # index rows by physical path (exec ids may carry #stem)
    with open(a.index) as f:
        for line in f:
            r = json.loads(line)
            idx[r['path']] = r
    excl = [x.strip() for x in open(a.exclude_fixtures)] if a.exclude_fixtures else []
    man = build(src, idx, Path(a.out), a.salt, a.qual_per_cell, a.dev_per_cell, exclude_fixtures=[x for x in excl if x])
    print(json.dumps({'controls': man['n_controls'], 'skipped': len(man['skipped'])}))


if __name__ == '__main__':
    main()
