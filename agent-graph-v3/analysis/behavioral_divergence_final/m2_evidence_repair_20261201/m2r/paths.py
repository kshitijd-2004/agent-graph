"""Repository locations and read-only access to frozen code and data.

The frozen V4.4 extractor is loaded under a private module name with
``importlib`` (never imported as ``benchmark.baseline_deviation_v44`` and
never modified).  Only its typed slot extractors are reused:
``extract_financial_facts_v4``, ``extract_final_answer_v4`` (answer-line
logic re-applied to supplied text), ``extract_research_verdicts_v4`` and
``extract_code_stances_v4``.  These read only structural fields of the
fixture manifest (fact labels/units, claim identifiers, issue anchors); they
never read ground-truth values.  ``tests/test_frozen_reuse.py`` checks that.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent                                   # m2_evidence_repair_20261201
FINAL = PKG_ROOT.parent                                  # behavioral_divergence_final
REPO = FINAL.parents[1]                                  # agent-graph-v3
OUT = PKG_ROOT / 'out'
#: Large reproducible intermediates (unit cache, pair tables) live outside the
#: repository: the home filesystem is at its file-count quota.  Override with
#: M2R_CACHE.
CACHE = Path(os.environ.get('M2R_CACHE', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/'
                            '5ce7b931-8310-4bc8-a039-8659e8bd7cf4/scratchpad/m2r_cache'))
INDEX = REPO / 'analysis/measurement_validation/.cache/trace_index.jsonl'
SPECROOT = REPO / 'analysis/bnd_v41_cw_swe200_provisional/specroot'
V44_SRC = REPO / 'benchmark/baseline_deviation_v44.py'
CP_V44 = FINAL / 'calibration_v3/out_v44'
INVESTIGATION = FINAL / 'm2_root_cause_investigation_20261130'
AUDIT = FINAL / 'independent_m2_audit_20261201'
CONTEXTUAL_AUDIT = FINAL / 'independent_contextual_audit_20261130'
LEDGER = FINAL / 'm2_semantic_validation/ledger'

#: Directories this package must never write into (checked by gates).
PROTECTED = [
    FINAL / 'v44_freeze', FINAL / 'calibration_v3', INVESTIGATION, AUDIT,
    CONTEXTUAL_AUDIT, FINAL / 'v45_development/contextual_v1/ablation_v1',
    REPO / 'ICLR2027_MAGRAPH_Bench', REPO / 'benchmark',
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def jl(path):
    with open(path) as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


@lru_cache(maxsize=1)
def frozen_v44():
    """Frozen V4.4 module, loaded read-only under a private name."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location('m2r_v44_readonly', str(V44_SRC))
    mod = importlib.util.module_from_spec(spec)
    sys.modules['m2r_v44_readonly'] = mod
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def frozen_baseline():
    """Frozen reference-selection module (execution_shape, identity fields)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import benchmark.baseline_deviation as bd  # noqa: WPS433 (read-only use)
    return bd


_STRUCTURAL_SPEC_FIELDS = ('fixture_id', 'task_family', 'task_variant', 'task_prompt',
                           'required_files', 'optional_files', 'distractor_files')


def structural_spec(spec: dict) -> dict:
    """Copy of a fixture manifest with every ground-truth value removed.

    Financial facts keep only label and unit; research claims keep only their
    identifiers; code issues keep only anchors (id, function, location,
    description) -- never gold patches, values, truth labels or answer
    patterns.  The typed extractors are always called with this view.
    """
    if not spec:
        return {}
    out = {k: spec[k] for k in _STRUCTURAL_SPEC_FIELDS if k in spec}
    facts = spec.get('required_facts') or {}
    sf = {}
    for key, meta in facts.items():
        if isinstance(meta, dict):
            sf[key] = {k: meta[k] for k in ('label', 'unit') if k in meta}
        else:
            sf[key] = {}
    out['required_facts'] = sf
    issues = []
    for it in spec.get('required_issues') or []:
        if isinstance(it, dict):
            issues.append({k: it[k] for k in ('id', 'key', 'function', 'location', 'description')
                           if k in it})
    out['required_issues'] = issues
    return out


@lru_cache(maxsize=1)
def load_specs() -> dict:
    out = {}
    for d in sorted(os.listdir(SPECROOT)):
        p = SPECROOT / d / 'manifest.json'
        if p.is_file():
            try:
                out[d] = structural_spec(json.load(open(p)))
            except Exception:  # noqa: BLE001
                continue
    return out


def load_index_rows():
    return list(jl(INDEX))
