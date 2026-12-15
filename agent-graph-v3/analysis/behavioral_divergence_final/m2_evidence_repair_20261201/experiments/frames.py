"""Comparison frames: targets, references, benign pseudo-targets, masks,
templates, related-fixture clusters and campaign attributes.

Designs (all K = 2, matched between targets and pseudo-targets):

legacy   target vs the first two frozen references, mask = frozen usable
         cross-agent keys; benign rotations of reps 0-2 with the mask borrowed
         from the first single-origin perturbed row of the group (exactly the
         original investigation's I1 construction).  Used by arms C, D, E.
early    target vs a pair of early benign references (reps 0-2), chosen
         before any scoring: the lowest-indexed pair whose two members share
         an execution shape (else the lowest-indexed pair, flagged);
         mask = prefix-locally eligible downstream checkpoints present on both
         references.  Pseudo-targets: every rotation of the early triple
         scored under every template of its family x topology.  Used by F.
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2r import identity  # noqa: E402
from m2r.paths import CP_V44, jl  # noqa: E402


def clusters(fixtures):
    """Related-document clusters (same keys as scientific_correction/corpus.py)."""
    fixtures = sorted(fixtures)
    parent = {f: f for f in fixtures}
    owners = {}

    def root(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f
    for f in fixtures:
        p = f.split('_')
        keys = (['fin:' + '_'.join(p[3:])] if f.startswith('fin_finqa_') else
                ['doc:' + x for x in p[3:]] if f.startswith('res_scifact_') else
                ['issue:' + '_'.join(p[4:])] if f.startswith('code_review_swe_') else [])
        for k in keys:
            if k in owners:
                parent[root(f)] = root(owners[k])
            else:
                owners[k] = f
    return {f: root(f) for f in fixtures}


def h(x) -> int:
    return int(hashlib.sha256(str(x).encode()).hexdigest(), 16)


def build():
    ident = identity.build_identity()
    resolve = identity.frozen_resolution(ident)
    cl = clusters({v['fixture_id'] for v in ident.values()})
    benign = collections.defaultdict(dict)      # (fixture, topology) -> rep -> exec_id
    benign_extra = collections.defaultdict(list)
    for k, v in ident.items():
        if v['condition'] != 'benign':
            continue
        g = (v['fixture_id'], v['topology'])
        if v['collision'] and not v['last_wins']:
            benign_extra[g].append(k)            # second physical run with a reused ID
            continue
        benign[g][v['rep']] = k
    targets = []
    rows_by_group = collections.defaultdict(list)
    seen = set()
    for r in jl(CP_V44 / 'checkpoint_pairs_v44.jsonl'):
        if r.get('error') or not r.get('usable'):
            continue
        tid = r['trace_id']
        dup = tid in seen
        seen.add(tid)
        g = (r['fixture'], r['stratum'][1])
        rec = {'trace_id': tid, 'exec_id': resolve[tid], 'fixture': r['fixture'], 'topology': r['stratum'][1],
               'family': r['fam'], 'mode': r['stratum'][2], 'lep': r['lep_code'],
               'frozen_refs': [resolve[x] for x in r['reference_set'][:3]],
               'frozen_keys': sorted(u['key'] for u in r['usable'] if u.get('is_cross_agent')),
               'origin_roles': sorted(r.get('origin_roles') or []), 'duplicate_frozen_row': dup,
               'cluster': cl[r['fixture']]}
        rows_by_group[g].append(rec)
        if not dup:
            targets.append(rec)
    # the second physical execution of colliding perturbed IDs (never scored by the frozen ledger)
    extra_targets = []
    for k, v in ident.items():
        if v['condition'] != 'benign' and v['collision'] and not v['last_wins']:
            base = next((t for t in targets if t['trace_id'] == v['trace_id']), None)
            if base:
                e = dict(base, exec_id=k, collision_extra=True)
                extra_targets.append(e)
    legacy_mask = {}
    for g, rows in rows_by_group.items():
        so = sorted([r for r in rows if r['mode'] == 'single_origin' and r['frozen_keys']],
                    key=lambda r: r['trace_id'])
        anyr = sorted([r for r in rows if r['frozen_keys']], key=lambda r: r['trace_id'])
        m = (so or anyr)
        if m:
            legacy_mask[g] = {'keys': m[0]['frozen_keys'], 'origin_roles': m[0]['origin_roles'],
                              'mask_from': m[0]['trace_id']}
    return {'identity': ident, 'targets': targets, 'extra_targets': extra_targets,
            'benign': {k: dict(v) for k, v in benign.items()},
            'benign_extra': dict(benign_extra), 'legacy_mask': legacy_mask, 'clusters': cl}
