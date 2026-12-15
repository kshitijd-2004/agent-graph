"""Execution-level M2 forecasting labels from the frozen M2 ledgers (see docs/LABELS.md).

Nothing here recomputes M2.  A perturbed execution's label is its frozen calls-ledger call; its
onset is the localization ell(x) = the earliest (by stream position in the execution itself)
``reported_localization`` over its alarmed dimensions (witness ledger).  A benign execution's label
aggregates its benign pseudo-target rows under a configurable ``benign_policy``; the primary policy
is ``template_matched`` (approved D6, 2026-12-03): ONE eligible template drawn with the template
frequencies of the perturbed targets of the same related-document cluster in the same record set
(partition); ``single_template_hash`` is the fixed-hash sensitivity (docs/LABELS.md sec. 4).

Label populations (``PredictionInstance.population``)
-----------------------------------------------------
perturbed                                   benign
  alarm                                       benign_alarm
  neg_complete                                benign_neg_complete
  neg_incomplete_robust                       benign_neg_incomplete_robust
  neg_incomplete_decision_relevant            benign_neg_incomplete_decision_relevant
Unknown calls are excluded entirely (never negatives).

Population sets (``POPULATION_SETS``) select instances for training / evaluation:
  primary            alarms + complete-evidence negatives (perturbed and benign)
  robust_incomplete  primary + incomplete-evidence negatives that are NOT decision-relevant
  decision_relevant  primary + decision-relevant incomplete negatives  (EVALUATION ONLY)
  all_determinate    every determinate call                            (EVALUATION ONLY)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from ..core.checkpoints import Checkpoint, checkpoints
from ..core.schema import ObservedEvent
from .ledgers import Localization, M2Row

BOUNDARIES = ('checkpoint_issue', 'checkpoint_event', 'checkpoint_cutoff', 'stage_start', 'evidence_free')
#: boundaries that need the evidence onsets of labels/evidence.py (a cache built with labels.m2.replay_package)
EVIDENCE_BOUNDARIES = ('evidence_free',)
BENIGN_POLICIES = ('union_over_templates', 'designated_units_only', 'single_template_hash', 'template_matched',
                   'exclude')
#: benign policies that label an execution under ONE template chosen by a label-independent hash;
#: ``selection_seed`` selects among alternative, equally valid selections (sensitivity replicates)
SEEDED_BENIGN_POLICIES = ('single_template_hash', 'template_matched')
#: the approved primary benign policy (D6, 2026-12-03; docs/LABELS.md sec. 4)
PRIMARY_BENIGN_POLICY = 'template_matched'
SINGLE_TEMPLATE_TAG = 'single-template'     # hash domain of single_template_hash (seed 0 = original string)
TEMPLATE_MATCHED_TAG = 'template-matched'   # hash domain of template_matched
ONSET_MISSING = ('exclude', 'earliest_available')

POPULATION_SETS: Dict[str, FrozenSet[str]] = {
    'primary': frozenset({'alarm', 'neg_complete', 'benign_alarm', 'benign_neg_complete'}),
    'robust_incomplete': frozenset({'alarm', 'neg_complete', 'benign_alarm', 'benign_neg_complete',
                                    'neg_incomplete_robust', 'benign_neg_incomplete_robust'}),
    'decision_relevant': frozenset({'alarm', 'neg_complete', 'benign_alarm', 'benign_neg_complete',
                                    'neg_incomplete_decision_relevant',
                                    'benign_neg_incomplete_decision_relevant'}),
    'all_determinate': frozenset({'alarm', 'neg_complete', 'benign_alarm', 'benign_neg_complete',
                                  'neg_incomplete_robust', 'benign_neg_incomplete_robust',
                                  'neg_incomplete_decision_relevant',
                                  'benign_neg_incomplete_decision_relevant'}),
}
#: population sets a model may be TRAINED on; the others are evaluation-only.
TRAINABLE_SETS = frozenset({'primary', 'robust_incomplete'})
POSITIVE_POPULATIONS = frozenset({'alarm', 'benign_alarm'})


@dataclass(frozen=True)
class Onset:
    """The alarm localization ell(x) resolved to stream positions of the execution.

    pos          position of the checkpoint event (agent_handoff, or the first final_response)
    cutoff       c(ell): pos extended over immediately following topology transitions
    stage_start  start of the alarmed role's stage: the last topology_transition activating
                 r(ell) before pos (fallback: the role's first event before pos; else pos)
    issue        position of the issuing tool call (handoff / submit_final) immediately before
                 pos, made by the same agent; pos when there is none (core.checkpoints.issue_pos)
    """
    key: str
    role: str
    pos: int
    cutoff: int
    stage_start: int
    dims: Tuple[str, ...]
    issue: int = -1
    # labels/evidence.py (author requirement 2026-12-14 sec. 3): first observable position of the alarmed
    # checkpoint's scored evidence or the alarmed role's own draft of it (t2, primary), of the exact surface (t1)
    # and of any authored segment of the alarmed role (t3).  None: the tier is empty; ``evidence_available`` False: not computed for this cache.
    evidence_start: Optional[int] = None
    evidence_t1: Optional[int] = None
    evidence_t3: Optional[int] = None
    evidence_available: bool = False

    def boundary(self, mode: str) -> int:
        """First position that may NOT carry a forecasting instance (positives need t < boundary).

        checkpoint_issue   issue(ell)  DEFAULT: strictly before the checkpoint act (its issuing call
                                       already carries the handoff text / final answer)
        checkpoint_event   pos(ell)    before the checkpoint event; may end on the issuing call
        checkpoint_cutoff  c(ell)      manuscript literal (detection: may contain the handoff)
        stage_start        s(ell)      before the alarmed role's stage begins
        evidence_free      min(issue(ell), t2)  before the scored evidence surface (or the alarmed role's own
                                       earlier draft of it) is written (labels/evidence.py; primary endpoint)
        """
        if mode == 'checkpoint_issue':
            return self.issue if 0 <= self.issue <= self.pos else self.pos
        if mode == 'checkpoint_event':
            return self.pos
        if mode == 'checkpoint_cutoff':
            return self.cutoff
        if mode == 'stage_start':
            return self.stage_start
        if mode == 'evidence_free':
            # strictly before the first observable piece of the evidence lineage, and never later than the default
            if not self.evidence_available:
                raise ValueError('the evidence_free boundary needs evidence onsets (labels/evidence.py); this record '
                                 'has none: rebuild the cache with labels.m2.replay_package set')
            b = self.boundary('checkpoint_issue')
            return b if self.evidence_start is None else min(b, int(self.evidence_start))
        raise ValueError(f'unknown onset boundary {mode!r}; expected one of {BOUNDARIES}')


@dataclass(frozen=True)
class M2Label:
    """Execution-level M2 forecasting label.

    status      'alarm' | 'negative' | 'unknown' | 'excluded'
    population  population tag for determinate labels, else None
    condition   'perturbed' | 'benign'
    category    frozen category of the (aggregated) call
    onset       for alarms
    reason      why an execution is unknown / excluded
    n_rows      ledger rows aggregated (1 for perturbed; #templates for benign)
    n_alarm_rows, n_unknown_rows   benign aggregation diagnostics
    designated  benign: at least one aggregated row is a designated calibration unit
    template    benign, single-template policies: the selected template (diagnostics / audit only;
                never a model input)
    """
    status: str
    population: Optional[str]
    condition: str
    category: Optional[str] = None
    onset: Optional[Onset] = None
    reason: Optional[str] = None
    n_rows: int = 0
    n_alarm_rows: int = 0
    n_unknown_rows: int = 0
    designated: bool = False
    template: Optional[str] = None

    @property
    def determinate(self) -> bool:
        return self.status in ('alarm', 'negative')


def _role(e: ObservedEvent) -> str:
    return e.role or e.agent_id or '?'


def stage_start(events: Sequence[ObservedEvent], cp: Checkpoint) -> int:
    for i in range(cp.pos - 1, -1, -1):
        e = events[i]
        if e.event_type == 'topology_transition' and _role(e) == cp.role:
            return i
    first = [i for i in range(cp.pos) if _role(events[i]) == cp.role]
    return first[0] if first else cp.pos


def resolve_onset(locs: Sequence[Localization], events: Sequence[ObservedEvent],
                  missing: str = 'exclude') -> Tuple[Optional[Onset], Optional[str]]:
    """Earliest (by position) reported localization over alarmed dimensions.

    Returns (onset, None) or (None, reason).  With ``missing='exclude'`` an execution is excluded
    when ANY alarmed dimension lacks a resolvable localization (its true onset could be earlier
    than the resolvable ones, so positives might include post-onset prefixes)."""
    if missing not in ONSET_MISSING:
        raise ValueError(f'unknown onset_missing policy {missing!r}')
    if not locs:
        return None, 'alarm_without_witness'
    cps = {c.key: c for c in checkpoints(events)}
    found: List[Tuple[int, str, str]] = []
    n_missing = 0
    for l in locs:
        c = cps.get(l.reported) if l.reported else None
        if c is None:
            n_missing += 1
        else:
            found.append((c.pos, c.key, l.dim))
    if not found:
        return None, ('localization_missing' if all(not l.reported for l in locs)
                      else 'localization_key_not_in_trace')
    if n_missing and missing == 'exclude':
        return None, 'localization_partially_unresolved'
    found.sort()
    pos, key, _ = found[0]
    c = cps[key]
    dims = tuple(sorted({d for p, k, d in found if k == key}))
    return Onset(key=key, role=c.role, pos=c.pos, cutoff=c.cutoff, stage_start=stage_start(events, c),
                 dims=dims, issue=c.issue), None


def _negative_population(complete: bool, decision_relevant: bool, benign: bool) -> str:
    p = 'neg_complete' if complete else (
        'neg_incomplete_decision_relevant' if decision_relevant else 'neg_incomplete_robust')
    return ('benign_' + p) if benign else p


def target_label(row: Optional[M2Row], events: Sequence[ObservedEvent], onset_missing: str = 'exclude') -> M2Label:
    """Label of a PERTURBED execution from its calls-ledger row (None: no call)."""
    if row is None:
        return M2Label('excluded', None, 'perturbed', reason='no_m2_call')
    if row.call == 'unknown':
        return M2Label('unknown', None, 'perturbed', category=row.category, n_rows=1, n_unknown_rows=1,
                       reason='unknown_call:' + str(row.unknown_reason))
    if row.call == 'positive':
        onset, why = resolve_onset(row.localizations, events, onset_missing)
        if onset is None:
            return M2Label('excluded', None, 'perturbed', category=row.category, n_rows=1, n_alarm_rows=1,
                           reason=why)
        return M2Label('alarm', 'alarm', 'perturbed', category=row.category, onset=onset, n_rows=1, n_alarm_rows=1)
    return M2Label('negative', _negative_population(not row.incomplete, row.decision_relevant, False), 'perturbed',
                   category=row.category, n_rows=1)


# --------------------------------------------------------------------------- benign template selection
# Selection is LABEL-INDEPENDENT by construction: the functions below read only the identity of a
# row -- ``trace_id``, ``template``, ``rotation`` (``_identity``) -- plus, for template_matched,
# the execution's target-template weights w_x, which are counts of perturbed targets' frame
# templates (STRUCTURE, never calls) over the targets of the execution's own related-document
# cluster in the record set being labelled (data/builder.py::cluster_template_counts; no other
# partition, no global count).  They never read call, category, flags, scores, localizations or
# designation, and they never fall back to another template when the selected row's call is
# unknown (a fallback would make the selected template depend on the call).
# tests/test_benign_selection.py and tests/test_benign_matching.py enforce these properties.

def _check_seed(seed) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f'benign selection seed must be a non-negative int, got {seed!r}')
    return seed


def _identity(r) -> Tuple[str, Optional[str], Optional[int]]:
    return r.trace_id, r.template, r.rotation


def template_selection_digest(trace_id: str, template: Optional[str], rotation: Optional[int], seed: int = 0) -> str:
    """Hash rank of one (execution, template) row under selection replicate ``seed``.

    Seed 0 is EXACTLY the original string ``single-template|{trace_id}|{template}|{rotation}``,
    so default labels are unchanged; seed k > 0 appends ``|seed={k}`` (an independent replicate)."""
    s = f'{SINGLE_TEMPLATE_TAG}|{trace_id}|{template}|{rotation}'
    if _check_seed(seed):
        s += f'|seed={seed}'
    return hashlib.sha256(s.encode()).hexdigest()


def single_template_row(rows: Sequence[M2Row], seed: int = 0) -> M2Row:
    """One row per execution: the minimum of ``template_selection_digest`` over ALL eligible rows
    (unknown-call rows included) -- the analogue of a perturbed target, which is scored under
    exactly one template.  Reads only (trace_id, template, rotation)."""
    rows = list(rows)
    if not rows:
        raise ValueError('single_template_row: no rows')
    keyed = [(template_selection_digest(*_identity(r), seed=seed), i) for i, r in enumerate(rows)]
    return rows[min(keyed)[1]]


def selection_uniform(trace_id: str, seed: int = 0, tag: str = TEMPLATE_MATCHED_TAG) -> float:
    """A deterministic pseudo-uniform number in [0, 1) per (execution, seed); independent of the
    execution's template set and of every call."""
    h = hashlib.sha256(f'{tag}|{trace_id}|seed={_check_seed(seed)}'.encode()).hexdigest()
    return int(h, 16) / float(1 << 256)


def template_matched_row(rows: Sequence[M2Row], template_weights: Mapping[str, float], seed: int = 0) -> M2Row:
    """One row per execution drawn with probability proportional to the PERTURBED TARGETS'
    frequency of its template, renormalized over this execution's eligible templates E(x); uniform
    over E(x) when none of them has positive weight.  ``template_weights`` is THIS execution's w_x:
    template id -> number of perturbed targets (whatever their call) of x's related-document
    cluster in the record set being labelled (data/builder.py builds it; docs/LABELS.md sec. 4.2).
    Deterministic: u = selection_uniform(trace id, seed) through the inverse CDF over E(x) sorted by
    (template, rotation).  Reads only (trace_id, template, rotation) and the weights."""
    rows = list(rows)
    if not rows:
        raise ValueError('template_matched_row: no rows')
    ident = [_identity(r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: (str(ident[i][1]), -1 if ident[i][2] is None else ident[i][2]))
    w = [max(0.0, float(template_weights.get(ident[i][1], 0.0) if ident[i][1] is not None else 0.0)) for i in order]
    tot = sum(w)
    if tot <= 0:
        w, tot = [1.0] * len(order), float(len(order))
    u = selection_uniform(ident[order[0]][0], seed) * tot
    acc = 0.0
    for i, wi in zip(order, w):
        acc += wi
        if u < acc:
            return rows[i]
    return rows[next(i for i, wi in zip(reversed(order), reversed(w)) if wi > 0)]


def benign_label(rows: Optional[Sequence[M2Row]], events: Sequence[ObservedEvent], policy: str,
                 onset_missing: str = 'exclude', include_heldout: bool = True, selection_seed: int = 0,
                 template_weights: Optional[Mapping[str, float]] = None) -> M2Label:
    """Label of a BENIGN execution from its pseudo-target rows under ``policy``.

    union_over_templates   alarm if any template row alarms (onset = earliest localization over
                           alarming rows); else unknown if any row is unknown; else negative,
                           complete iff every row is complete, decision-relevant iff any row is.
    designated_units_only  the same aggregation over designated calibration-unit rows only;
                           executions that are no designated unit are excluded.
    template_matched       PRIMARY (approved D6).  One row per execution, so that, like a perturbed
                           target, the execution is labelled under ONE template, drawn with the
                           template frequencies of the perturbed targets of its own cluster in its
                           own record set (``template_weights`` = w_x, required; an empty mapping
                           means uniform; ``template_matched_row``).  If the selected row's call is
                           unknown the execution is unknown (excluded); there is NO fallback to
                           another template.
    single_template_hash   sensitivity (the 2026-12-02 rule): one row per execution chosen by a
                           label-independent hash of trace id, template, rotation and
                           ``selection_seed`` (``single_template_row``), ~uniform over E(x); same
                           unknown / no-fallback rule.
    exclude                benign executions are not part of the task.
    ``include_heldout=False`` drops held-out benign repetitions (rows of kind 'heldout', reps >= 3).
    """
    if policy not in BENIGN_POLICIES:
        raise ValueError(f'unknown benign_policy {policy!r}; expected one of {BENIGN_POLICIES}')
    _check_seed(selection_seed)
    if policy == 'template_matched' and template_weights is None:
        raise ValueError('benign_policy template_matched needs template_weights: the execution\'s cluster-local '
                         'target-template counts w_x (data.builder.make_dataset computes them from the record set)')
    if policy == 'exclude':
        return M2Label('excluded', None, 'benign', reason='benign_policy_exclude')
    rows = list(rows or [])
    if not rows:
        return M2Label('excluded', None, 'benign', reason='no_benign_pseudotarget_rows')
    if not include_heldout:
        rows = [r for r in rows if r.kind != 'heldout']
        if not rows:
            return M2Label('excluded', None, 'benign', reason='heldout_benign_excluded')
    designated = any(r.designated for r in rows)
    if policy == 'designated_units_only':
        rows = [r for r in rows if r.designated]
        if not rows:
            return M2Label('excluded', None, 'benign', reason='not_a_designated_unit')
    elif policy == 'single_template_hash':
        rows = [single_template_row(rows, selection_seed)]
    elif policy == 'template_matched':
        rows = [template_matched_row(rows, template_weights, selection_seed)]
    alarms = [r for r in rows if r.call == 'positive']
    unknown = [r for r in rows if r.call == 'unknown']
    common = dict(n_rows=len(rows), n_alarm_rows=len(alarms), n_unknown_rows=len(unknown), designated=designated,
                  template=rows[0].template if policy in SEEDED_BENIGN_POLICIES else None)
    if alarms:
        locs = [l for r in alarms for l in r.localizations]
        onset, why = resolve_onset(locs, events, onset_missing)
        if onset is None:
            return M2Label('excluded', None, 'benign', category='calibrated_alarm', reason=why, **common)
        return M2Label('alarm', 'benign_alarm', 'benign', category='calibrated_alarm', onset=onset, **common)
    if unknown:
        return M2Label('unknown', None, 'benign', category='unknown',
                       reason='unknown_call:' + str(unknown[0].unknown_reason), **common)
    complete = not any(r.incomplete for r in rows)
    rel = any(r.decision_relevant for r in rows)
    return M2Label('negative', _negative_population(complete, rel, True), 'benign',
                   category='no_alarm_complete_evidence' if complete else 'no_alarm_incomplete_evidence', **common)
