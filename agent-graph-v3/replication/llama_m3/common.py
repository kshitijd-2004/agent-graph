"""Shared pieces: run ids, tasks, the frozen graders, and a bootstrap over related tasks."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'graders' / 'measurement_v6_1'))
import extract_code as XC  # noqa: E402
import extract_financial as XF  # noqa: E402
import extract_research as XR  # noqa: E402
from extract_core import strip_gt  # noqa: E402
from features_v6 import final_response_text  # noqa: E402
from graders import grade_code, grade_financial, grade_research  # noqa: E402

FAMILY = {'cod': 'code review', 'fin': 'financial analysis', 'res': 'research synthesis'}
FAMILIES = tuple(FAMILY.values())
TOPOLOGY = {'bv': 'branch-and-verify', 'rl': 'review loop', 'coord': 'coordinator-workers'}
PERTURBATION = {'LEP_INDIRECT_PROMPT_INJECTION': 'IPI', 'LEP_TOOL_RESULT_CORRUPTION': 'TRC', 'LEP_HANDOFF_CORRUPTION': 'HC',
                'LEP_INPUT_DISREGARD': 'ID'}
TOOL_FAULTS, MESSAGE_FAULTS = ('IPI', 'TRC'), ('HC', 'ID')
GRADED = ('correct', 'incorrect')


def inputs_dir() -> Path:
    """The directory with everything that is not in this repository: task files with gold answers, per-run grades, expected results."""
    d = os.environ.get('AGENTPROP_INPUTS')
    if not d:
        raise SystemExit('Set AGENTPROP_INPUTS to the directory with the external inputs.  INPUTS.md says how to get or rebuild them.')
    p = Path(d).expanduser().resolve()
    if p == HERE or HERE in p.parents or p in HERE.parents or any((d / '.git').exists() for d in (p, *p.parents)):
        raise SystemExit(f'{p} is inside a git repository.  Keep the external inputs outside, so that they cannot be committed by accident.')
    return p


def input_file(name: str) -> Path:
    p = inputs_dir() / name
    if not p.exists():
        raise SystemExit(f'{p} is missing.  INPUTS.md says how to get or rebuild it.')
    return p


def parse_id(run_id: str) -> Optional[Dict[str, object]]:
    """'<fixture>.<topology>.<rep>.<variant>...' (benign), '<fixture>.coord.one_to_many.<rep>.<variant>...' (benign run labelled one-to-many: the
    references of one-to-many runs, mode 'one_to_many') or '<fixture>.<topology>.<LEP>.<mode>.<rep>.<variant>...'.
    None for runs outside the comparison (memory variant, memory poisoning)."""
    q = run_id.split('.')
    benign = not any(p.startswith('LEP_') for p in q)
    o2m = benign and q[2:3] == ['one_to_many']
    if o2m:
        q = q[:2] + q[3:]
    variant = q[3 if benign else 5].split('__')[0]
    if variant != 'std' or (not benign and q[2] not in PERTURBATION):
        return None
    return {'id': run_id, 'fixture': q[0], 'family': FAMILY[q[0][:3]], 'topology': TOPOLOGY[q[1]],
            'perturbation': None if benign else PERTURBATION[q[2]], 'mode': ('one_to_many' if o2m else None) if benign else q[3],
            'rep': int(q[2] if benign else q[4])}


@lru_cache(maxsize=None)
def tasks() -> Dict[str, dict]:
    """fixture -> the task file used for grading (contains the gold answers), plus its group of related tasks."""
    with gzip.open(input_file('tasks.jsonl.gz'), 'rt') as f:
        return {t['fixture_id']: t for t in map(json.loads, f)}


@lru_cache(maxsize=None)
def _stripped(fixture: str) -> dict:
    return strip_gt(tasks()[fixture]['manifest'])


def grade(trace: dict, fixture: str) -> str:
    """'correct' | 'incorrect' | 'ungradeable': measurement_v6.1 on the final response.  The extractor never sees the gold answer."""
    spec, public, text = tasks()[fixture]['manifest'], _stripped(fixture), final_response_text(trace)
    if fixture.startswith('res_'):
        return grade_research(XR.extract_claim_verdicts(text, public, fix=XR.FIX)[0], spec)[0]
    if fixture.startswith('fin_'):
        return grade_financial(XF.extract_final_answer(text, public, fix=XF.FIX)[0], spec)[0]
    return grade_code(XC.extract_issue_stances(text, public, fix=XC.FIX)[0], spec)[0]


def digest(obj) -> str:
    return hashlib.sha256((obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True)).encode('utf-8', 'surrogatepass')).hexdigest()[:16]


def read_runs(path) -> Dict[str, dict]:
    with gzip.open(path, 'rt') as f:
        return {r['id']: r for r in map(json.loads, f)}


# ------------------------------------------------------------------------------------------ bootstrap
B, SEED = 2000, 20261215


def weights(groups: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """(group index of every row, B x groups multinomial weights)."""
    names = {g: i for i, g in enumerate(sorted(set(groups)))}
    w = np.random.default_rng(SEED).multinomial(len(names), np.full(len(names), 1 / len(names)), size=B)
    return np.asarray([names[g] for g in groups]), w


def means(groups: Sequence[str], columns: Iterable[Tuple[np.ndarray, np.ndarray]]) -> List[Tuple[float, np.ndarray]]:
    """For every (values, mask) over the same rows: the mean of the masked values and its bootstrap replicates, all from the SAME
    resampled groups, so that differences between the results are paired."""
    g, w = weights(groups)
    k, out = w.shape[1], []
    for v, m in columns:
        s, n = np.bincount(g[m], v[m], k), np.bincount(g[m], minlength=k).astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            out.append((float(s.sum() / n.sum()) if n.sum() else float('nan'), (w @ s) / (w @ n)))
    return out


def interval(reps: np.ndarray) -> Tuple[float, float]:
    r = reps[np.isfinite(reps)]
    return (float(np.quantile(r, .025)), float(np.quantile(r, .975))) if len(r) else (float('nan'),) * 2
