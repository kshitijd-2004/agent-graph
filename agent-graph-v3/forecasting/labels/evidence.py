"""Where the evidence of a future M2 alarm first becomes observable (author requirement 2026-12-14, sec. 3).

M2 scores an alarmed checkpoint ``l`` (role ``r(l)``) on its EVIDENCE SURFACE (frozen m2d-1.0.0-rc1,
``m2d/evidence.py::surfaces``, built on the repaired replay ledger ``m2r.replay.Prefix``):

* the checkpoint message (handoff text / final answer + submit summary): issued at ``issue(l)``, so never in a
  forecasting prefix under any boundary at or before ``checkpoint_issue``;
* ``own_artifacts``: for every workspace path, the latest admissible version AUTHORED BY ``r(l)`` at ``c(l)``;
* final checkpoints only: the SUBMITTED file's version (whoever wrote it).

A write's content is observable from its ``write_file`` tool call on (``core/observe.py::content_of`` keeps the
tool arguments), so a prefix that contains such a write may already contain the divergent content: forecasting
from it is partly recognition of observable divergence.  This module locates, with the instrument's own replay
code (imported read-only, never re-implemented), the first stream position of each evidence tier:

``t1``  exact surface: earliest ``call_pos`` of the versions on the alarmed checkpoint's surface (the role's
        current versions and, for ``final``, the submitted version, whoever wrote it);
``t2``  PRIMARY: ``min(t1, earliest call_pos of any earlier version of a surface path written BY THE ALARMED ROLE)``
        -- the affected agent's own drafts count (repeated roles in review loops / re-activated coordinators);
``t2_any``  lineage by any author (reported only): earlier versions of a surface path written by OTHER roles are
        upstream content that the alarmed role later rewrites -- the propagation signal a forecaster is meant to
        use, not evidence produced by the affected agent;
``t3``  role activity (reported only): earliest authored segment of ``r(l)`` (write, handoff, submit, final).

The evaluation boundary ``evidence_free`` (labels/m2.py::Onset.boundary) is ``min(issue(l), t2)``: positives
strictly before the affected agent's evidence (or the scored submission) is observable.  ``None`` means the tier is empty (the
surface holds only the message, or a source-input submission).  Positions are stream positions of the raw
events, identical to the observed positions (one observed event per raw event; checked).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

#: repository-relative location of the repaired replay ledger package (``m2r``) used by m2d-1.0.0-rc1
DEFAULT_REPLAY_PACKAGE = 'analysis/behavioral_divergence_final/m2_evidence_repair_20261201'
EVIDENCE_TIERS = ('t1', 't2', 't2_any', 't3')
PRIMARY_TIER = 't2'


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def replay_module(package: Optional[str] = None):
    """Import ``m2r.replay`` read-only (no bytecode written into the measurement package)."""
    p = Path(package or DEFAULT_REPLAY_PACKAGE)
    if not p.is_absolute():
        p = _repo_root() / p
    if not (p / 'm2r' / 'replay.py').exists():
        raise FileNotFoundError(f'm2r replay package not found under {p}')
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
        from m2r import replay  # noqa: WPS433
    finally:
        sys.dont_write_bytecode = old
    return replay


def replay_digest(package: Optional[str] = None) -> str:
    """sha256 of the replay module that defines the surfaces (recorded in cache manifests)."""
    p = Path(package or DEFAULT_REPLAY_PACKAGE)
    if not p.is_absolute():
        p = _repo_root() / p
    return hashlib.sha256((p / 'm2r' / 'replay.py').read_bytes()).hexdigest()


def evidence_for_checkpoint(replay, raw_events: Sequence[dict], key: str, role: str, cutoff: int) -> Dict[str, Any]:
    """Evidence tiers of the checkpoint ``key`` (role ``role``, cutoff ``c``) of one raw execution."""
    pre = replay.Prefix(list(raw_events), cutoff)
    surface: Dict[str, List[int]] = {}
    for path, v in pre.role_current_versions(role).items():
        surface.setdefault(path, []).append(int(v.call_pos))
    sub_status = None
    if key == 'final' or key.startswith('final#'):
        sub = pre.final_submission()
        if sub is not None:
            sub_status = sub.status
            if sub.version is not None:
                surface.setdefault(sub.version.path, []).append(int(sub.version.call_pos))
    t1 = min((p for ps in surface.values() for p in ps), default=None)
    own_lineage = [int(v.call_pos) for v in pre.versions if v.path in surface and v.author == role]
    any_lineage = [int(v.call_pos) for v in pre.versions if v.path in surface]
    t2 = min([x for x in (t1, min(own_lineage, default=None)) if x is not None], default=None)
    t2_any = min([x for x in (t1, min(any_lineage, default=None)) if x is not None], default=None)
    t3 = min((int(s.pos) for s in pre.authored if s.role == role), default=None)
    return {'key': key, 'role': role, 'cutoff': int(cutoff), 't1': t1, 't2': t2, 't2_any': t2_any, 't3': t3,
            'n_surface_paths': len(surface), 'n_own_lineage_versions': len(own_lineage),
            'n_any_lineage_versions': len(any_lineage), 'submission_status': sub_status}


def evidence_for_row(replay, raw_events: Sequence[dict], observed_events, localizations) -> Dict[str, Dict[str, Any]]:
    """Evidence tiers for every resolvable localization key of one alarmed calls-ledger row (the label code picks
    the onset key later, labels/m2.py::resolve_onset)."""
    from ..core.checkpoints import checkpoints
    if len(raw_events) != len(observed_events):
        raise ValueError(f'raw ({len(raw_events)}) and observed ({len(observed_events)}) event counts differ')
    cps = {c.key: c for c in checkpoints(observed_events)}
    keys = []
    for loc in localizations or ():                 # labels.ledgers.Localization: ``reported`` = checkpoint key
        k = loc.get('reported') if isinstance(loc, dict) else getattr(loc, 'reported', loc)
        if isinstance(k, str) and k in cps and k not in keys:
            keys.append(k)
    return {k: evidence_for_checkpoint(replay, raw_events, k, cps[k].role, cps[k].cutoff) for k in keys}
