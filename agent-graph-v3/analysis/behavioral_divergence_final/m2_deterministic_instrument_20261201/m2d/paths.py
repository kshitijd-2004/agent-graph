"""Locations, scratch cache and read-only access to prior code.

The repaired pipeline (m2r-0.1.0) and the frozen V4.4 extractors are imported
read-only: bytecode writing is disabled and nothing is ever written into
their directories.  Large intermediates go to ``$M2D_SCRATCH`` (outside the
repository, which is at its file-count quota).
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
#: The package may be run from a mirror outside the repository (e.g. while the home file system is
#: at its quota); M2D_REPO then names the repository.  By default the repository is located from here.
REPO = Path(os.environ['M2D_REPO']) if os.environ.get('M2D_REPO') else PKG.parents[2]
FINAL = REPO / 'analysis' / 'behavioral_divergence_final'
OUT = PKG / 'out'
VALIDATION = PKG / 'validation'
M2R_PKG = FINAL / 'm2_evidence_repair_20261201'
FABLE = FINAL / 'independent_m2_sensitivity_20261201'
SPECROOT = REPO / 'analysis/bnd_v41_cw_swe200_provisional/specroot'
WORKSPACE = REPO / 'workspace_fixtures'
V44_FINAL = FINAL / 'calibration_v3/out_v44/final'
SCRATCH = Path(os.environ.get(
    'M2D_SCRATCH',
    '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/455c94b0-8cf1-45db-b365-fb78fb5ad29f/scratchpad'))
CACHE = SCRATCH / 'm2d_cache'
FABLE_SCR = SCRATCH / 'fable'                 # regenerated m2r + Fable intermediates (repro/run_fable.py)
os.environ.setdefault('M2R_CACHE', str(FABLE_SCR / 'm2r_cache'))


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


def code_hash(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).name.encode())
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def jdump(obj, name, indent=1):
    OUT.mkdir(exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=indent, sort_keys=True, default=str))
    return p


_GT_FIELDS_FIN = ('value', 'tolerance', 'pattern', 'source_text', 'value_strings')


def structural_spec(spec: dict) -> dict:
    """Ground-truth-free fixture view used by every m2d extractor.

    Financial facts keep label and unit only; research claims keep only
    their identifiers; code issues keep NOTHING (no function, location or
    description: the `function` field is the gold-patch function, see the
    sensitivity investigation section 4).  File lists are structural.
    """
    if not spec:
        return {}
    out = {k: spec[k] for k in ('fixture_id', 'task_family', 'task_variant', 'task_prompt',
                                'required_files', 'optional_files') if k in spec}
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
    """Full manifests, for the frozen research extractor (which needs claim
    identifiers) and for EVALUATION-ONLY diagnostics.  Production extractors
    receive ``structural_spec`` views or the m2r structural view."""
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
    """m2r's structural view (keeps code-issue anchors).  Used ONLY for the
    frozen financial / research extractors, never for code review."""
    m2r()
    from m2r.paths import load_specs
    return load_specs()
