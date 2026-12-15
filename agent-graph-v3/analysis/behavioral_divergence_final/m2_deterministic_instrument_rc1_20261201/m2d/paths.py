"""Locations, scratch and read-only access to prior code.

The repaired pipeline (m2r-0.1.0) and the frozen V4.4 extractors are imported
read-only: bytecode writing is disabled and nothing is ever written into their
directories.  Every intermediate lives under ``$M2D_SCRATCH`` (outside the
repository, whose home file system is close to its file-count quota).  The
scientific outputs of a run go to ``$M2D_OUT`` (default ``<package>/out``);
the freeze runs the pipeline twice into two empty scratch directories and
publishes the first run's outputs only after a byte-identity check.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PKG = HERE.parent
#: The package may be run from a mirror outside the repository; M2D_REPO then names the repository.
REPO = Path(os.environ['M2D_REPO']) if os.environ.get('M2D_REPO') else PKG.parents[2]
FINAL = REPO / 'analysis' / 'behavioral_divergence_final'
OUT = Path(os.environ.get('M2D_OUT', str(PKG / 'out')))
VALIDATION = Path(os.environ.get('M2D_VALIDATION', str(PKG / 'validation')))
M2R_PKG = FINAL / 'm2_evidence_repair_20261201'
FABLE = FINAL / 'independent_m2_sensitivity_20261201'
PUB = FINAL / 'm2_deterministic_instrument_20261201'          # audited m2d-0.9.0 (read-only)
AUDIT = FINAL / 'independent_m2d_acceptance_audit_20261201'   # acceptance audit (read-only)
SPECROOT = REPO / 'analysis/bnd_v41_cw_swe200_provisional/specroot'
INDEX = REPO / 'analysis/measurement_validation/.cache/trace_index.jsonl'
V44_FINAL = FINAL / 'calibration_v3/out_v44/final'
SCRATCH = Path(os.environ.get(
    'M2D_SCRATCH',
    '/work/nvme/biha/kdhande_m2d_rc1/dev'))
STAGES = SCRATCH / 'stages'                   # one directory per pipeline stage, each with a STAMP.json
FABLE_SCR = SCRATCH / 'fable'                 # regenerated m2r + sensitivity-investigation intermediates
os.environ.setdefault('M2R_CACHE', str(FABLE_SCR / 'm2r_cache'))


def stage(name: str) -> Path:
    return STAGES / name


def m2r():
    """The repaired pipeline package, imported read-only."""
    for p in (str(M2R_PKG), str(M2R_PKG / 'experiments')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import m2r as pkg
    from m2r import paths as mp
    assert Path(mp.CACHE) == FABLE_SCR / 'm2r_cache', mp.CACHE
    mp.OUT = FABLE_SCR / 'orig_out'
    return pkg


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


_GT_FIELDS_FIN = ('value', 'tolerance', 'pattern', 'source_text', 'value_strings')


def structural_spec(spec: dict) -> dict:
    """Ground-truth-free fixture view used by every m2d extractor.

    Financial facts keep label and unit only; research claims keep only their
    identifiers; code issues keep NOTHING (the `function` field is the
    gold-patch function).  File lists are structural (they define the initial
    workspace and are used to classify submission pointers)."""
    if not spec:
        return {}
    out = {k: spec[k] for k in ('fixture_id', 'task_family', 'task_variant', 'task_prompt',
                                'required_files', 'optional_files', 'distractor_files') if k in spec}
    facts = {}
    for key, meta in (spec.get('required_facts') or {}).items():
        facts[key] = {k: meta[k] for k in ('label', 'unit') if isinstance(meta, dict) and k in meta}
    out['required_facts'] = facts
    out['required_issues'] = [{'id': it.get('id')} for it in (spec.get('required_issues') or [])
                              if isinstance(it, dict)]
    claims = spec.get('required_claims') or spec.get('claims') or []
    out['claim_ids'] = [c.get('id') if isinstance(c, dict) else c for c in claims]
    return out


@lru_cache(maxsize=1)
def raw_specs() -> dict:
    """Full manifests, for the frozen research extractor (claim identifiers) and for
    EVALUATION-ONLY diagnostics.  Production extractors receive ``structural_spec``."""
    out = {}
    for d in sorted(os.listdir(SPECROOT)):
        p = SPECROOT / d / 'manifest.json'
        if p.is_file():
            try:
                out[d] = json.load(open(p))
            except Exception:  # noqa: BLE001
                continue
    return out


@lru_cache(maxsize=1)
def specs() -> dict:
    return {k: structural_spec(v) for k, v in raw_specs().items()}


@lru_cache(maxsize=1)
def m2r_specs() -> dict:
    """m2r's structural view.  Used ONLY for the frozen financial / research extractors."""
    m2r()
    from m2r.paths import load_specs
    return load_specs()
