"""Quantify alarm-evidence overlap of forecasting prefixes over a whole cache (author requirement 2026-12-14, sec. 3).

For every perturbed alarmed execution (M2 call positive, onset resolvable under the configured policy) it locates the
first observable position of the alarmed checkpoint's M2 evidence (labels/evidence.py: t1 exact surface, t2 lineage
= primary, t3 any authored segment of the alarmed role) and reports how many forecasting instances already contain
it:

* event level: execution-balanced share of positive instances (default boundary) with ``t >= t_k``;
* handoff landmarks k <= K (the primary-endpoint rows): rows at risk under the default boundary whose prefix
  contains evidence, by tier, topology, onset type (handoff / final), landmark and repeated-role status;
* the primary eligibility ``evidence_free`` (``t < min(issue(l), t2)``): rows and executions kept / excluded, and a
  check that no kept row contains any version of the evidence lineage (violations must be 0).

Counts are descriptive corpus statistics of the instrument (no model, no prediction).  Login node: niced, single
process; a cache built without evidence onsets is completed from the raw traces (``EvalMeta.path``) with the same
replay code (about 70 ms per alarm).

    python -m forecasting.scripts.evidence_overlap --profile trcv2_provisional --out DIR [--landmark-k 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.core.checkpoints import handoff_cutoffs, instance_end  # noqa: E402
from forecasting.data import config as C  # noqa: E402
from forecasting.data.builder import attach_evidence, iter_cache  # noqa: E402
from forecasting.labels.m2 import target_label  # noqa: E402

TIERS = ('t1', 't2', 't2_any', 't3')


def _first(v: Optional[int]) -> float:
    return float('inf') if v is None else float(v)


def analyse(records, k_max: int = 4, onset_missing: str = 'exclude', replay=None, log=print,
            rows_sink: Optional[list] = None) -> Dict:
    rows_out: List[dict] = []
    n_computed = 0
    for rec in records:
        if rec.meta.condition != 'perturbed' or rec.m2_target is None or rec.m2_target.call != 'positive':
            continue
        ev = rec.m2_evidence
        if ev is None:
            if replay is None:
                raise SystemExit('the cache has no evidence onsets; pass --compute-missing')
            from forecasting.labels.evidence import evidence_for_row
            raw = json.loads(Path(rec.meta.path).read_text()).get('events') or []
            ev = evidence_for_row(replay, raw, rec.ex.events, rec.m2_target.localizations)
            n_computed += 1
        lab = target_label(rec.m2_target, rec.ex.events, onset_missing)
        if lab.status != 'alarm':
            continue
        lab = attach_evidence(lab, ev)
        on = lab.onset
        e = on.boundary('checkpoint_issue')
        end = instance_end(rec.ex.events, 'final_issue')
        b = min(e, end)
        bf = min(on.boundary('evidence_free'), end)
        hc = handoff_cutoffs(rec.ex.events)
        t = {'t1': on.evidence_t1, 't2': on.evidence_start, 't2_any': ev[on.key].get('t2_any'), 't3': on.evidence_t3}
        lm = []
        for k, c in enumerate(hc[:k_max], 1):
            if c >= b:
                break
            lm.append({'k': k, 'c': c, **{f'overlap_{x}': c >= _first(t[x]) for x in TIERS}, 'eligible': c < bf})
        rows_out.append({'uid': rec.ex.uid, 'topology': rec.meta.topology, 'family': rec.meta.task_family,
                         'lep': rec.meta.lep, 'onset': 'final' if on.key.startswith('final') else 'handoff',
                         'stage_start': on.stage_start, 'issue': e, 'n_pos': max(b, 0), 'n_free': max(bf, 0),
                         'repeated_role': on.evidence_t3 is not None and on.evidence_t3 < on.stage_start,
                         **t, 'landmarks': lm, 'submission_written_by_other': None})
    if rows_sink is not None:
        rows_sink.extend(rows_out)
    log(f'[evidence_overlap] {len(rows_out)} alarmed executions ({n_computed} evidence onsets computed from traces)')
    return summarise(rows_out, k_max) | {'n_onsets_computed_from_traces': n_computed}


def summarise(rows: List[dict], k_max: int) -> Dict:
    out: Dict = {'n_alarmed_executions': len(rows), 'landmark_k': k_max}
    # event level: execution-balanced share of positive instances with t >= t_x
    ev = {}
    for x in TIERS:
        sh = [max(0.0, (r['n_pos'] - min(_first(r[x]), r['n_pos'])) / r['n_pos']) for r in rows if r['n_pos'] > 0]
        ev[x] = {'exec_balanced_share_of_positive_instances': round(float(np.mean(sh)), 4) if sh else None,
                 'executions_with_any_overlapping_instance': int(sum(s > 0 for s in sh))}
    ev['executions_with_positive_instances'] = sum(r['n_pos'] > 0 for r in rows)
    ev['evidence_free_positive_instances_kept_share'] = round(
        sum(r['n_free'] for r in rows) / max(sum(r['n_pos'] for r in rows), 1), 4)
    ev['executions_without_any_evidence_free_instance'] = sum(r['n_pos'] > 0 and r['n_free'] == 0 for r in rows)
    out['event_level'] = ev

    def lm_table(sel):
        n = Counter()
        for r in sel:
            for l in r['landmarks']:
                n['rows'] += 1
                n['eligible'] += l['eligible']
                for x in TIERS:
                    n[f'overlap_{x}'] += l[f'overlap_{x}']
        return {'rows_at_risk_default_boundary': n['rows'], 'rows_eligible_evidence_free': n['eligible'],
                **{f'rows_overlap_{x}': n[f'overlap_{x}'] for x in TIERS},
                **{f'share_overlap_{x}': round(n[f'overlap_{x}'] / n['rows'], 4) if n['rows'] else None for x in TIERS},
                'alarmed_executions': len(sel),
                'alarmed_executions_with_a_row': sum(bool(r['landmarks']) for r in sel),
                'alarmed_executions_with_an_eligible_row': sum(any(l['eligible'] for l in r['landmarks']) for r in sel)}

    out['handoff_landmarks'] = {'all': lm_table(rows)}
    for field in ('topology', 'onset', 'family', 'lep', 'repeated_role'):
        groups = defaultdict(list)
        for r in rows:
            groups[str(r[field])].append(r)
        out['handoff_landmarks'][f'by_{field}'] = {g: lm_table(v) for g, v in sorted(groups.items())}
    byk = Counter()
    for r in rows:
        for l in r['landmarks']:
            byk[(l['k'], 'rows')] += 1
            byk[(l['k'], 'overlap_t2')] += l['overlap_t2']
            byk[(l['k'], 'eligible')] += l['eligible']
    out['handoff_landmarks']['by_k'] = {k: {'rows': byk[(k, 'rows')], 'overlap_t2': byk[(k, 'overlap_t2')],
                                            'eligible': byk[(k, 'eligible')]} for k in range(1, k_max + 1)}
    # invariant: no eligible row contains any version of the evidence lineage, none reaches the issuing call
    viol = sum(1 for r in rows for l in r['landmarks'] if l['eligible'] and (l['c'] >= _first(r['t2']) or l['c'] >= r['issue']))
    out['eligible_rows_containing_evidence_lineage_or_issue'] = viol
    out['eligible_rows_containing_role_activity_t3'] = sum(
        1 for r in rows for l in r['landmarks'] if l['eligible'] and l['overlap_t3'])
    return out


def render(rep: Dict) -> str:
    a = rep['handoff_landmarks']['all']
    lines = ['# Alarm-evidence overlap of forecasting prefixes', '',
             f"Alarmed executions: {rep['n_alarmed_executions']}; handoff landmarks k <= {rep['landmark_k']}.", '',
             '| tier | event level: exec-balanced share of positive instances | landmark rows overlapping |',
             '|---|---|---|']
    for x in TIERS:
        lines.append(f"| {x} | {rep['event_level'][x]['exec_balanced_share_of_positive_instances']} | "
                     f"{a[f'rows_overlap_{x}']} / {a['rows_at_risk_default_boundary']} ({a[f'share_overlap_{x}']}) |")
    lines += ['', f"Primary eligibility (evidence_free): {a['rows_eligible_evidence_free']} of "
              f"{a['rows_at_risk_default_boundary']} landmark rows kept; alarmed executions with an eligible row "
              f"{a['alarmed_executions_with_an_eligible_row']} of {a['alarmed_executions']}; violations "
              f"{rep['eligible_rows_containing_evidence_lineage_or_issue']}.", '']
    for f in ('topology', 'onset', 'repeated_role'):
        lines += [f'## by {f}', '', '| value | rows | overlap t1 | overlap t2 | overlap t3 | eligible | alarms with eligible row |',
                  '|---|---|---|---|---|---|---|']
        for g, t in rep['handoff_landmarks'][f'by_{f}'].items():
            lines.append(f"| {g} | {t['rows_at_risk_default_boundary']} | {t['rows_overlap_t1']} | {t['rows_overlap_t2']} | "
                         f"{t['rows_overlap_t3']} | {t['rows_eligible_evidence_free']} | "
                         f"{t['alarmed_executions_with_an_eligible_row']} / {t['alarmed_executions']} |")
        lines.append('')
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--cache-dir', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--landmark-k', type=int, default=None)
    ap.add_argument('--compute-missing', action='store_true',
                    help='compute evidence onsets from the raw traces when the cache has none')
    a = ap.parse_args(argv)
    cfg = C.load_config(a.data_config, a.profile)
    cache = a.cache_dir or C.get(cfg, 'cache.dir')
    k = a.landmark_k or int(C.get(cfg, 'evaluation.landmarks.handoff_k', 4))
    replay = None
    if a.compute_missing:
        from forecasting.labels.evidence import replay_module
        rp = C.get(cfg, 'labels.m2.replay_package')
        replay = replay_module(C.resolve_path(rp) if rp else None)
    rows_sink: list = []
    rep = analyse(iter_cache(cache), k, C.get(cfg, 'policy.onset_missing', 'exclude'), replay, rows_sink=rows_sink)
    rep['cache_dir'] = cache
    rep['profile'] = a.profile
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'evidence_overlap.json').write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    (out / 'evidence_overlap.md').write_text(render(rep))
    import gzip
    with gzip.open(out / 'evidence_rows.jsonl.gz', 'wt') as fh:          # per alarmed execution (uid-keyed)
        for r in rows_sink:
            fh.write(json.dumps(r, sort_keys=True, default=str) + '\n')
    print(render(rep))
    return 0


if __name__ == '__main__':
    sys.exit(main())
