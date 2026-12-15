#!/usr/bin/env python3.11
"""b70 -- manuscript statistics on the FINAL corpus (no manuscript file is written).

Runs the manuscript integration's UNMODIFIED stages with redirected inputs/outputs:
  p10 join   ICLR2027_MAGRAPH_Bench_Condensed/provisional_data/p10_join.py logic (per_execution_v44 x m2d calls)
  s20 reach  localized + execution-level dependency evidence (traces read via the FINAL trace index)
  s30        aggregates incl. the fixture-cluster bootstrap (seed 20270301, 4,000 draws) -- nothing removed,
             because the dependency evidence IS recomputed here
Outputs go to <out dir> only (joined_executions, reach_ledger, m2_results.json, ...).

usage: PYTHONHASHSEED=0 REACH_PROCS=32 python3.11 -B b70_manuscript_stats.py \
          <per_execution_v44.jsonl> <m2d out dir> <final trace_index.jsonl> <mirror repo root> <out dir>
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

REPO = Path('/u/kdhande/agent-graph/agent-graph-v3')
INTEG = REPO / 'analysis/behavioral_divergence_final/manuscript_m2_integration_20261202/scripts'
P10 = REPO / 'ICLR2027_MAGRAPH_Bench_Condensed/provisional_data/p10_join.py'


def main():
    pe, m2, index, mirror, out = (Path(a) for a in sys.argv[1:6])
    assert os.environ.get('PYTHONHASHSEED') == '0'
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(INTEG))
    import common as C  # noqa: E402
    # ---- p10 (join), unmodified script
    sys.argv = ['p10_join.py', str(pe), str(m2), str(out)]
    try:
        runpy.run_path(str(P10), run_name='__main__')
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    # ---- s20 (dependency evidence) against the FINAL corpus
    C.OUT = out
    C.RC1_OUT = m2
    C.TRACE_INDEX = index
    C.SPECROOT = mirror / 'analysis/bnd_v41_cw_swe200_provisional/specroot'
    # s20 reads the operational ledger ONLY for `benign_refs` of executions without an M2 reference pair.  The
    # mirror's S12 extraction has no production records, so the frozen ledger's benign_refs are used (execution ids
    # and benign repetitions are unchanged); executions absent from it get benign_refs=[] -> s20 itself reports
    # ref_guard_available=False for them.  The shim and its coverage are written to <out>.
    import json as _j
    frozen_ops = REPO / 'analysis/operational_impact_v44/out/operational_impact_per_execution.jsonl'
    refs = {}
    for line in open(frozen_ops):
        r = _j.loads(line)
        refs[r['trace_id']] = r.get('benign_refs') or []
    joined = [x['trace_id'] for x in C.jl(out / 'joined_executions.jsonl.gz')]
    shim = out / 'ops_benign_refs_shim.jsonl'
    with open(shim, 'w') as fh:
        for t in joined:
            fh.write(_j.dumps({'trace_id': t, 'benign_refs': refs.get(t, [])}) + '\n')
    C.dump_json({'frozen_ops': str(frozen_ops), 'joined': len(joined),
                 'missing_in_frozen_ops': sorted(t for t in joined if t not in refs)}, out / 'ops_shim_coverage.json')
    C.OPS_PER_EXEC = shim
    import s20_reach as S20  # noqa: E402  (unmodified)
    S20.main()
    # ---- s30 (aggregates + bootstrap), unmodified
    import s30_aggregate as S30  # noqa: E402
    S30.main()
    res = C.load_json(out / 'm2_results.json')
    res['provenance'] = {'stage': 'b70 (p10 + s20 + s30 unmodified, redirected I/O)', 'per_execution': str(pe),
                         'm2_out': str(m2), 'trace_index': str(index),
                         'bootstrap': 'fixture-cluster bootstrap, seed 20270301, 4,000 draws'}
    C.dump_json(res, out / 'm2_results.json')
    print('b70 done', out)


if __name__ == '__main__':
    main()
