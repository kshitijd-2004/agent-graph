"""Execution-level M3 (observed matched task degradation) labels -- a SEPARATE secondary target.

M3(x) = 1[fail(g(x)) and at least one gradeable matched benign reference is correct]  (frozen V4.4
classes; ``M3_selected.matched_degraded_observed`` / ``observed_class == 'degraded'``).

Eligibility: an execution is grading-eligible iff its own grade is gradeable AND at least one
matched reference is gradeable (``measurement_availability.gradeable``; equivalently
``observed_class != 'not_gradeable'``).  Not-gradeable executions are excluded, never negatives.

Benign executions have NO M3 label: M3 is defined for a perturbed execution relative to its
matched benign references, and the per-execution M3 file contains perturbed executions only.
(A benign execution's own grade exists, but "benign failure" is the baseline M3 is read against,
not an instance of M3.)  Benign executions are therefore excluded from the M3 task.

M2 and M3 are never merged: this module does not read any M2 field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

M3_CLASSES = ('degraded', 'persistent_failure', 'persistent_correct', 'improved', 'not_gradeable',
              'mixed_or_unavailable')


@dataclass(frozen=True)
class M3Label:
    status: str                    # 'positive' | 'negative' | 'not_gradeable' | 'excluded'
    population: Optional[str]      # 'm3_degraded' | 'm3_not_degraded' | None
    observed_class: Optional[str] = None
    reason: Optional[str] = None

    @property
    def determinate(self) -> bool:
        return self.status in ('positive', 'negative')


def m3_label(rec: Optional[Mapping], condition: str) -> M3Label:
    if condition == 'benign':
        return M3Label('excluded', None, reason='benign_execution_has_no_m3')
    if rec is None:
        return M3Label('excluded', None, reason='no_m3_row')
    cls = rec.get('observed_class')
    gradeable = rec.get('gradeable')
    if cls not in M3_CLASSES:
        return M3Label('excluded', None, observed_class=cls, reason='unknown_m3_class')
    eligible = cls != 'not_gradeable'
    if gradeable is not None and bool(gradeable) != eligible:
        return M3Label('excluded', None, observed_class=cls, reason='m3_gradeability_inconsistent')
    if not eligible:
        return M3Label('not_gradeable', None, observed_class=cls, reason='not_gradeable')
    degraded = bool(rec.get('degraded'))
    if degraded != (cls == 'degraded'):
        return M3Label('excluded', None, observed_class=cls, reason='m3_class_flag_inconsistent')
    return M3Label('positive' if degraded else 'negative', 'm3_degraded' if degraded else 'm3_not_degraded',
                   observed_class=cls)
