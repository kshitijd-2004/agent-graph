"""Related-document clusters and coarser company / repository groups of fixtures.

Restated (not imported) from the measurement code so that the forecasting package does not import
analysis code at training time.  ``tests/test_splits.py`` compares both restatements with the
originals when they are importable.

related_document_clusters(fixtures)
    Restates ``analysis/behavioral_divergence_final/m2_evidence_repair_20261201/experiments/
    frames.py::clusters`` (identical to ``manuscript_m2_integration_20261202/scripts/common.py::
    related_document_clusters``): union-find over the keys
        'fin:'   + filing key       (FinQA fixtures   fin_finqa_<i>_<company>_<year>      -> company_year)
        'doc:'   + each SciFact id  (SciFact fixtures res_scifact_<i>_<doc>_<doc>...)
        'issue:' + SWE-bench issue  (SWE fixtures     code_review_swe_<i>_<owner>_<repo>_<n>)
    Fixtures without a key (hand-written fixtures such as ``code_review_conflicting``) are their own
    cluster.  The cluster id is the union-find root, a fixture id.  This is the unit the frozen M2
    calibration excludes from a subject's own null (leave-one-cluster-out).

    The partition depends on the FIXTURE UNIVERSE passed in (two fixtures can be linked only
    through a third), so it must be computed once over every fixture of the corpus -- never per
    split.  The builder does exactly that and records the universe's size in the cache manifest.

m2d_company_cluster(fixture)
    Verbatim restatement of ``m2_deterministic_instrument_rc1_20261201/experiments/s20_frame.py::
    company_cluster`` (used by m2d only for its ``cluster='company'`` sensitivity).  NOTE: for
    SWE-bench fixtures it keys on ``p[3] + '/' + p[4]`` = '<index>/<owner>', i.e. it is
    (almost) per-fixture, not per-repository, under the current fixture naming
    ``code_review_swe_<index>_<owner>_<repo>_<n>``; for research fixtures it is per-fixture and
    therefore FINER than the related-document cluster.  It is kept only for cross-checking.

cluster_ticker_groups(fixtures)
    PRIMARY split grouping (approved 2026-12-14): related-document keys + the FinQA ticker across years + two
    manual links between near-identical hand-written fixtures.  Every cluster lies inside one group.

company_groups(fixtures)
    The grouping used by the split option ``grouping: company``: union-find over the
    related-document keys AND company keys ('co:' + FinQA company ticker, 'repo:' + SWE-bench
    owner_repo).  It is by construction at least as coarse as the related-document cluster
    (every cluster lies inside one group), which the split code relies on.
"""
from __future__ import annotations

from typing import Dict, Iterable, List


def _doc_keys(f: str) -> List[str]:
    p = f.split('_')
    if f.startswith('fin_finqa_'):
        return ['fin:' + '_'.join(p[3:])]
    if f.startswith('res_scifact_'):
        return ['doc:' + x for x in p[3:]]
    if f.startswith('code_review_swe_'):
        return ['issue:' + '_'.join(p[4:])]
    return []


def _company_keys(f: str) -> List[str]:
    p = f.split('_')
    if f.startswith('fin_finqa_') and len(p) > 3:
        return ['co:' + p[3]]
    if f.startswith('code_review_swe_') and len(p) > 5:
        return ['repo:' + '_'.join(p[4:-1])]
    return []


#: hand-written fixture pairs that are near-identical variants of one task (audit 2026-12-13, splits F3; author
#: approval 2026-12-14): linked so that both members always share a split
HANDWRITTEN_LINKS = {'code_review_conflicting': 'code_review_easy',
                     'financial_version_conflict': 'financial_clean'}


def _ticker_keys(f: str) -> List[str]:
    """FinQA company ticker across filing years (consecutive 10-K filings of one company are near-duplicates:
    25 cross-year pairs above 0.5 similarity, maximum 0.98; DECISIONS_20261214.md sec. 1.4)."""
    p = f.split('_')
    if f.startswith('fin_finqa_') and len(p) > 3:
        return ['co:' + p[3]]
    return []


def _manual_keys(f: str) -> List[str]:
    if f in HANDWRITTEN_LINKS:
        return ['hw:' + HANDWRITTEN_LINKS[f]]
    if f in HANDWRITTEN_LINKS.values():
        return ['hw:' + f]
    return []


def _union_find(fixtures: Iterable[str], key_fn) -> Dict[str, str]:
    fixtures = sorted(set(fixtures))
    parent = {f: f for f in fixtures}
    owners: Dict[str, str] = {}

    def root(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f
    for f in fixtures:
        for k in key_fn(f):
            if k in owners:
                parent[root(f)] = root(owners[k])
            else:
                owners[k] = f
    return {f: root(f) for f in fixtures}


def related_document_clusters(fixtures: Iterable[str]) -> Dict[str, str]:
    """fixture -> related-document cluster id (exact restatement of the m2r / m2d rule)."""
    return _union_find(fixtures, _doc_keys)


def cluster_ticker_groups(fixtures: Iterable[str]) -> Dict[str, str]:
    """fixture -> PRIMARY split group (approved 2026-12-14, D-d): the related-document cluster, coarsened by the
    FinQA ticker across years and the two hand-written links.  SWE-bench issues stay per issue and SciFact
    documents per document (repository sharing is a stated limitation; the company grouping is the sensitivity)."""
    return _union_find(fixtures, lambda f: _doc_keys(f) + _ticker_keys(f) + _manual_keys(f))


def company_groups(fixtures: Iterable[str]) -> Dict[str, str]:
    """fixture -> company / repository group id (a coarsening of cluster_ticker, hence of the cluster)."""
    return _union_find(fixtures, lambda f: _doc_keys(f) + _company_keys(f) + _manual_keys(f))


def m2d_company_cluster(fixture: str) -> str:
    """Verbatim restatement of m2d's ``company_cluster`` (cross-checking only; see module doc)."""
    p = fixture.split('_')
    if fixture.startswith('fin_finqa_'):
        return 'co:' + p[3]
    if fixture.startswith('code_review_swe_'):
        return 'repo:' + p[3] + '/' + p[4]
    return 'res:' + fixture


GROUPINGS = ('cluster', 'cluster_ticker', 'company')
#: the grouping of the primary split manifests (written to the splits directory itself; others to grouping_<g>/)
PRIMARY_GROUPING = 'cluster_ticker'


def grouping(fixtures: Iterable[str], kind: str = 'cluster') -> Dict[str, str]:
    """fixture -> split group under ``kind`` in :data:`GROUPINGS`."""
    if kind == 'cluster':
        return related_document_clusters(fixtures)
    if kind == 'cluster_ticker':
        return cluster_ticker_groups(fixtures)
    if kind == 'company':
        return company_groups(fixtures)
    raise ValueError(f'unknown grouping {kind!r}; expected one of {GROUPINGS}')
