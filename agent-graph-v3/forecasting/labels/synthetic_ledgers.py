"""Synthetic M2 / M3 ledgers in the frozen formats, for tests and smoke runs.

``synthetic_ledgers(traces, seed)`` returns
    calls    calls-ledger rows (one per perturbed trace)
    witness  witness-ledger rows (one per alarmed dimension of an alarmed perturbed trace)
    benign   benign-export rows (one per benign trace x checkpoint template; held-out benign
             repetitions (rep >= 3) get kind 'heldout' and are never designated units)
    m3       per-execution V4.4 rows (one per perturbed trace), including LEGACY M1/M2 fields that
             label construction must ignore
    target_templates  the export's target_templates.jsonl.gz rows (one per perturbed trace that has
             a benign template of its fixture x topology, else of its family x topology): a template
             drawn from those benign templates, skewed toward the first in sorted order (structure
             only; an independent random stream, so the other ledgers do not depend on it)
Labels are random but structurally valid (call/category/flags consistent; localizations are real
checkpoint keys of the trace).  They carry no scientific meaning.
"""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from ..core.checkpoints import checkpoints

DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
_CALL_MIX = (('alarm', .35), ('neg_complete', .25), ('neg_robust', .15), ('neg_relevant', .1), ('unknown', .15))
_M3_MIX = (('degraded', .25), ('persistent_failure', .2), ('persistent_correct', .3), ('improved', .05),
           ('not_gradeable', .2))


def _pick(rng: random.Random, mix) -> str:
    x = rng.random()
    acc = 0.0
    for k, p in mix:
        acc += p
        if x < acc:
            return k
    return mix[-1][0]


def _dims_block(rng: random.Random, kind: str) -> dict:
    out = {}
    for d in DIMS:
        a = rng.choice([0.01, 0.02, 0.05])
        call = 'negative'
        if kind == 'alarm' and d in ('assertions', 'outcomes'):
            call = 'positive' if rng.random() < .7 else 'negative'
        if kind == 'unknown' and d == 'assertions':
            call = 'unknown'
        out[d] = {'call': call, 'lo': float(rng.randint(0, 30000)), 'hi': float(rng.randint(0, 30000)) if call != 'unknown' else 'inf',
                  'p_lo': rng.random(), 'p_hi': rng.random(), 'alpha_d': a, 'n_calibration': rng.randint(39, 300),
                  'unattainable': False}
    if kind == 'alarm' and not any(v['call'] == 'positive' for v in out.values()):
        out['outcomes']['call'] = 'positive'
    return out


def _call_fields(kind: str, rng: random.Random) -> dict:
    if kind == 'alarm':
        return {'call': 'positive', 'category': 'calibrated_alarm', 'unknown_reason': None,
                'flags': {'action_only': False, 'scale_ambiguity': False, 'wiring_mismatched_reference': False}}
    if kind == 'unknown':
        return {'call': 'unknown', 'category': 'unknown',
                'unknown_reason': rng.choice(['undetermined_statistic_missing_evidence',
                                              'inadmissible_comparison_structure_or_configuration']),
                'flags': {'scale_ambiguity': False}}
    inc = kind in ('neg_robust', 'neg_relevant')
    return {'call': 'negative', 'category': 'no_alarm_incomplete_evidence' if inc else 'no_alarm_complete_evidence',
            'unknown_reason': None,
            'flags': {'incomplete_evidence': inc, 'decision_relevant_missing_evidence': kind == 'neg_relevant',
                      'scale_ambiguity': False}}


def _witness(trace_id: str, keys: List[str], dims: dict, rng: random.Random, extra: dict,
             p_missing: float) -> List[dict]:
    out = []
    for d, v in dims.items():
        if v['call'] != 'positive':
            continue
        k = rng.choice(keys) if keys else None
        if rng.random() < p_missing:
            k = None
        out.append(dict(extra, trace_id=trace_id, dim=d, alpha_d=v['alpha_d'], lo=v['lo'], reported_localization=k,
                        first_abnormal_prefix=k, first_coherent_contradiction=k, first_observed_discrepancy=k,
                        magnitude_checkpoint=k, n_scored_checkpoints=len(keys), witness_slots=[], magnitude_slots=[]))
    return out


def synthetic_ledgers(traces: List[dict], seed: int = 0, p_missing_localization: float = 0.03) -> Dict[str, List[dict]]:
    rng = random.Random(seed)
    calls, witness, benign, m3 = [], [], [], []
    for tr in traces:
        md = tr['metadata']
        tid = tr['trace_id']
        cps = [c for c in checkpoints(tr['events']) if not c.key.startswith('final#')]
        keys = [c.key for c in cps]
        base = {'family': md['task_family'], 'topology': md['topology']}
        if md['lep_codes']:
            kind = _pick(rng, _CALL_MIX)
            dims = _dims_block(rng, kind)
            row = dict(base, trace_id=tid, lep=md['lep_codes'][0], mode=md['propagation_mode'],
                       campaign=rng.choice(['same_month', 'mixed_month']), half=rng.choice('DE'),
                       reference_pair='01', references=[f'{md["fixture_id"]}.ref0', f'{md["fixture_id"]}.ref1'],
                       wiring=['fixed'] * 3, threshold_m=rng.random() / 10, dims=dims, **_call_fields(kind, rng))
            calls.append(row)
            if kind == 'alarm':
                # localizations after the first checkpoint, as downstream-eligible ones would be
                witness.extend(_witness(tid, keys[1:] or keys, dims, rng, dict(base, lep=row['lep']),
                                        p_missing_localization))
            cls = _pick(rng, _M3_MIX)
            m3.append({'trace_id': tid, 'execution_id': tid, 'fixture_id': md['fixture_id'], 'lep_code': md['lep_codes'][0],
                       'task_family': md['task_family'], 'topology': md['topology'],
                       'propagation_mode': md['propagation_mode'], 'comparable': True,
                       'M1_selected': {'positive': rng.random() < .5},
                       'M2_selected': {'positive': rng.random() < .5, 'operating_point': 'LEGACY-NEVER-READ'},
                       'M3_selected': {'observed_class': cls, 'matched_degraded_observed': cls == 'degraded',
                                       'operating_point': 'observed'},
                       'measurement_availability': {'gradeable': cls != 'not_gradeable',
                                                    'lep_grade': 'ungradeable' if cls == 'not_gradeable' else 'correct',
                                                    'n_gradeable_benign': 0 if cls == 'not_gradeable' else 2,
                                                    'benign_grades': ['correct'] * 3}})
        else:
            rep = int(md.get('repetition_index') or 0)
            heldout = rep >= 3
            # 1-3 templates per execution; each scores a non-empty subset of its checkpoints
            n_t = rng.randint(1, 3)
            for j in range(n_t):
                tkeys = sorted(rng.sample(keys, rng.randint(1, len(keys)))) if keys else []
                origin = rng.choice(['researcher', 'analyst', 'coordinator', 'specialist_a'])
                tpl = f'{md["task_family"]}|{md["topology"]}|{",".join(tkeys)}|{origin}'
                kind = _pick(rng, _CALL_MIX)
                dims = _dims_block(rng, kind)
                row = dict(base, trace_id=tid, exec_id=tid, kind='heldout' if heldout else 'benign',
                           fixture=md['fixture_id'], cluster=None, lep=None, mode='single_origin',
                           campaign=rng.choice(['same_month', 'mixed_month']), half=rng.choice('DE'),
                           template=tpl, template_key=tpl, rotation=-1 if heldout else rep,
                           references=['r1', 'r2'], reference_pair=None, admissible=True,
                           designated_unit=(not heldout) and rng.random() < .5, designated_dims=[],
                           threshold_m=rng.random() / 10, dims=dims, **_call_fields(kind, rng))
                if row['designated_unit']:
                    row['designated_dims'] = list(DIMS)
                row['witness'] = (_witness(tid, tkeys, dims, rng, {}, p_missing_localization)
                                  if kind == 'alarm' else [])
                benign.append(row)
    return {'calls': calls, 'witness': witness, 'benign': benign, 'm3': m3,
            'target_templates': synthetic_target_templates(traces, benign, seed)}


def synthetic_target_templates(traces: List[dict], benign: List[dict], seed: int = 0) -> List[dict]:
    """Target-template rows (export format) for the perturbed traces; see ``synthetic_ledgers``."""
    rng = random.Random(1_000_003 + seed)
    by_fx: Dict[tuple, set] = {}
    by_ft: Dict[tuple, set] = {}
    for r in benign:
        by_fx.setdefault((r['fixture'], r['family'], r['topology']), set()).add(r['template'])
        by_ft.setdefault((r['family'], r['topology']), set()).add(r['template'])
    out = []
    for tr in traces:
        md = tr['metadata']
        if not md['lep_codes']:
            continue
        ts = sorted(by_fx.get((md['fixture_id'], md['task_family'], md['topology']))
                    or by_ft.get((md['task_family'], md['topology'])) or [])
        if ts:
            k = min(int(rng.expovariate(1.0)), len(ts) - 1)
            out.append({'trace_id': tr['trace_id'], 'family': md['task_family'], 'topology': md['topology'],
                        'template_key': ts[k]})
    return sorted(out, key=lambda r: r['trace_id'])


def write_ledgers(led: Dict[str, List[dict]], out_dir) -> Dict[str, str]:
    """Write synthetic ledgers in the frozen file formats; returns the label-path config block."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {'calls_ledger': ('calls', 'calls_ledger.jsonl.gz'), 'witness_ledger': ('witness', 'witness_ledger.jsonl.gz'),
             'benign_export': ('benign', 'benign_pseudotargets.jsonl.gz'), 'm3_per_execution': ('m3', 'per_execution_v44.jsonl')}
    if 'target_templates' in led:          # next to the benign export, as the exporter writes it
        files['target_templates'] = ('target_templates', 'target_templates.jsonl.gz')
    paths: Dict[str, str] = {}
    for k, (src, name) in files.items():
        p = out / name
        op = gzip.open if name.endswith('.gz') else open
        with op(p, 'wt') as fh:
            for r in led[src]:
                fh.write(json.dumps(r, sort_keys=True) + '\n')
        paths[k] = str(p)
    return paths


def write_index(traces: List[dict], trace_dir, index_path) -> str:
    """Write synthetic traces as JSON files plus a trace index in the corpus index format."""
    trace_dir = Path(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    with open(index_path, 'w') as fh:
        for i, tr in enumerate(traces):
            p = trace_dir / f'original_{i:07d}_trace.json'
            p.write_text(json.dumps(tr))
            md = tr['metadata']
            finals = any(e['event_type'] == 'final_response' for e in tr['events'])
            fh.write(json.dumps({'trace_id': tr['trace_id'], 'fixture_id': md['fixture_id'],
                                 'task_family': md['task_family'], 'topology': md['topology'],
                                 'condition': md['condition'], 'lep_codes': md['lep_codes'],
                                 'propagation_mode': md['propagation_mode'],
                                 'repetition_index': md['repetition_index'], 'path': str(p),
                                 'n_events': len(tr['events']), 'has_final_response': finals,
                                 'schema_version': '3.0.0'}, sort_keys=True) + '\n')
    return str(index_path)


def synthetic_m2_row_kinds(led: Dict[str, List[dict]]) -> Dict[str, Optional[str]]:
    """trace_id -> category of the calls-ledger row (test helper)."""
    return {r['trace_id']: r['category'] for r in led['calls']}
