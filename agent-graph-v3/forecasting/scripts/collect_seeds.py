"""Aggregate the headline metrics of one setting over the training seeds (audit 2026-12-13, fairness F1).

Each method of a setting has one report for the selected trial (``<method>/report.json``) and one per refit
seed (``<method>/seeds/seed<k>/report.json``; ``slurm/launch.sh`` evaluate_setting).  A single report's
bootstrap CI covers test-sample variance only; this collector adds the seed-to-seed variation:

* per method and headline column: the estimate of every seed, mean, SD, min, max;
* seed-matched paired differences method - PropHunter (the selected run against the selected run, seed k
  against seed k): every difference, mean, min, max and the number of seeds where PropHunter is ahead.

    python -m forecasting.scripts.collect_seeds --run-dir $FC/runs/<profile>/<name>/<manifest stem> \
        [--reference prophunter] [--out <run dir>/seed_summary.json]

Reads JSON only (login-safe).  Methods without seed reports appear with their one estimate (n = 1).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

SELECTED = 'selected'


def _method_row(h: Mapping) -> Optional[str]:
    roles = h.get('row_roles') or {}
    for name, role in roles.items():
        if role == 'evaluated forecasting method':
            return name
    return next(iter(h.get('rows') or {}), None)


def headline_estimates(report_path: Path) -> Dict[str, Optional[float]]:
    """Column -> estimate of the evaluated method's headline row in one report."""
    h = json.loads(Path(report_path).read_text()).get('headline_summary') or {}
    row = (h.get('rows') or {}).get(_method_row(h)) or {}
    return {c: (row.get(c) or {}).get('estimate') for c in h.get('columns', [])}


def method_reports(method_dir: Path) -> Dict[str, Path]:
    """Seed label -> report path ('selected' and 'seed<k>')."""
    out = {}
    if (method_dir / 'report.json').exists():
        out[SELECTED] = method_dir / 'report.json'
    for p in sorted((method_dir / 'seeds').glob('seed*/report.json')):
        out[p.parent.name] = p
    return out


def _stats(xs: List[float]) -> Dict[str, Any]:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return {'n': 0}
    return {'n': len(xs), 'mean': statistics.fmean(xs), 'sd': statistics.stdev(xs) if len(xs) > 1 else None,
            'min': min(xs), 'max': max(xs)}


def collect(run_dir: Path, reference: str = 'prophunter') -> Dict[str, Any]:
    run_dir = Path(run_dir)
    est: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for d in sorted(p for p in run_dir.iterdir() if p.is_dir() and not p.name.startswith('_')):
        reps = method_reports(d)
        if reps:
            est[d.name] = {s: headline_estimates(p) for s, p in reps.items()}
    cols = sorted({c for m in est.values() for s in m.values() for c in s})
    out: Dict[str, Any] = {'run_dir': str(run_dir), 'reference': reference, 'columns': cols, 'methods': {},
                           'paired_vs_reference': {}}
    for m, by_seed in est.items():
        out['methods'][m] = {'seeds': sorted(by_seed),
                             'columns': {c: dict(_stats([by_seed[s].get(c) for s in by_seed]),
                                                 values={s: by_seed[s].get(c) for s in sorted(by_seed)})
                                         for c in cols}}
    ref = est.get(reference)
    if ref:
        for m, by_seed in est.items():
            if m == reference:
                continue
            common = sorted(set(by_seed) & set(ref))
            col_out = {}
            for c in cols:
                diffs = {s: by_seed[s][c] - ref[s][c] for s in common
                         if by_seed[s].get(c) is not None and ref[s].get(c) is not None}
                st = _stats(list(diffs.values()))
                st.update(values=diffs, n_reference_ahead=sum(1 for v in diffs.values() if v < 0))
                col_out[c] = st
            out['paired_vs_reference'][m] = {'seeds_matched': common, 'columns': col_out}
    return out


def render_markdown(s: Mapping) -> str:
    def f(v):
        return '-' if v is None else f'{v:.3f}'
    lines = [f"# Seed summary: {s['run_dir']}", '',
             'Mean [min, max] over training seeds (n); SD in parentheses.  The bootstrap CIs of the single '
             'reports cover test-sample variance only.', '']
    for c in s['columns']:
        lines += [f'## {c}', '', '| method | n | mean | SD | min | max | minus ' + s['reference'] +
                  ' (seed-matched mean [min, max]) | seeds with ' + s['reference'] + ' ahead |',
                  '|---|---|---|---|---|---|---|---|']
        for m, r in s['methods'].items():
            x = r['columns'][c]
            p = ((s['paired_vs_reference'].get(m) or {}).get('columns') or {}).get(c) or {}
            pd = f"{p['mean']:+.3f} [{p['min']:+.3f}, {p['max']:+.3f}]" if p.get('n') else '-'
            lines.append(f"| {m} | {x.get('n', 0)} | {f(x.get('mean'))} | {f(x.get('sd'))} | {f(x.get('min'))} | "
                         f"{f(x.get('max'))} | {pd} | {p.get('n_reference_ahead', '-') if p.get('n') else '-'}"
                         f"{'/' + str(p['n']) if p.get('n') else ''} |")
        lines.append('')
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--reference', default='prophunter')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    s = collect(Path(a.run_dir), a.reference)
    out = Path(a.out) if a.out else Path(a.run_dir) / 'seed_summary.json'
    out.write_text(json.dumps(s, indent=1, sort_keys=True))
    out.with_suffix('.md').write_text(render_markdown(s))
    print(out.with_suffix('.md').read_text())
    return 0


if __name__ == '__main__':
    sys.exit(main())
