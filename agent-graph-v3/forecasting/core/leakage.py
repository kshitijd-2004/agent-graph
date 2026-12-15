"""Generic adversarial leakage checks usable with any forecaster or feature extractor.

``check_prefix_invariance(score_fn, ex, cutoffs)`` asserts, for every cutoff t, that the score at
t is unchanged when

  (a) the execution is truncated after t;
  (b) every event after t is adversarially mutated (content, type, role, tool, paths,
      dependencies, timestamps) and extra events are appended;
  (c) the execution is extended with a different final response / completion.

``score_fn(ex, cutoffs) -> array`` is typically ``forecaster.score_execution`` or a feature
extractor returning one row per cutoff.
"""
from __future__ import annotations

import dataclasses
import random
from typing import Callable, Sequence

import numpy as np

from .schema import EVENT_TYPES, ObservedEvent, ObservedExecution


def mutate_future(ex: ObservedExecution, t: int, seed: int = 0, n_extra: int = 7) -> ObservedExecution:
    """Return a copy of ``ex`` whose events after ``t`` are replaced by adversarial ones."""
    rng = random.Random(seed * 1000003 + t)
    keep = list(ex.events[: t + 1])
    tail = list(ex.events[t + 1:])
    base_t = keep[-1].t_rel if keep else 0.0
    out = list(keep)
    roles = sorted({e.role for e in ex.events}) + ['intruder_role']
    for k, e in enumerate(tail + [None] * n_extra):
        i = len(out)
        et = rng.choice(EVENT_TYPES[:-1])
        deps = tuple(sorted(rng.sample(range(i), min(i, rng.randint(0, 3)))))
        out.append(ObservedEvent(
            idx=i, event_id=f'mut{i}', event_type=et, t_rel=base_t + rng.uniform(0, 1e4) * (k + 1),
            role=rng.choice(roles), agent_id=f'agent_{rng.randint(0, 99):03d}',
            tool_name=rng.choice([None, 'read_text_file', 'write_file', 'handoff', 'submit_final', 'evil_tool']),
            artifact_path=rng.choice([None, 'documents/x.md', 'reports/new_artifact.txt']),
            artifact_refs=tuple(rng.sample(['a.md', 'b.md', 'c.md'], rng.randint(0, 2))),
            handoff_from=rng.choice([None] + roles), handoff_to=rng.choice([None] + roles),
            transition_mode=rng.choice([None, 'orchestrator_controlled']),
            prior_stage=rng.choice([None] + roles), depends_on=deps,
            content=('MUTATED FUTURE CONTENT ' * rng.randint(1, 50)) + str(rng.random()),
            tool_error=rng.random() < 0.5, stage_event_index=rng.randint(0, 50)))
    return ObservedExecution(ex.uid, tuple(out), ex.context)


def check_prefix_invariance(score_fn: Callable[[ObservedExecution, Sequence[int]], np.ndarray],
                            ex: ObservedExecution, cutoffs: Sequence[int], atol: float = 1e-6,
                            seeds: Sequence[int] = (0, 1)) -> None:
    cutoffs = sorted(cutoffs)
    full = np.asarray(score_fn(ex, cutoffs), np.float64)
    for k, t in enumerate(cutoffs):
        trunc = np.asarray(score_fn(ex.prefix(t), [t]), np.float64)
        np.testing.assert_allclose(full[k], trunc[0], atol=atol,
                                   err_msg=f'score at cutoff {t} changes when the execution is truncated')
        for s in seeds:
            mut = mutate_future(ex, t, seed=s)
            mm = np.asarray(score_fn(mut, [t]), np.float64)
            np.testing.assert_allclose(full[k], mm[0], atol=atol,
                                       err_msg=f'score at cutoff {t} changes when future events are mutated')


def replace_events(ex: ObservedExecution, **changes) -> ObservedExecution:
    return ObservedExecution(ex.uid, tuple(dataclasses.replace(e, **changes) for e in ex.events), ex.context)
