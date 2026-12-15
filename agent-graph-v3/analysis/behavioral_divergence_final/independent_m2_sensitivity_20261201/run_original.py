"""Run a stage of the ORIGINAL repaired pipeline without writing into it.

paths.OUT / CACHE / validation dir are redirected to scratch *before* the
experiment modules are imported (they bind those names at import time).
Usage: run_original.py <stage> [args...]   stage in build_units|score|analyze|validation_cases|gates
"""
import os, sys, runpy
from pathlib import Path
PKG = Path('/u/kdhande/agent-graph/agent-graph-v3/analysis/behavioral_divergence_final/m2_evidence_repair_20261201')
SCR = Path(os.environ.get('INV_SCRATCH', '/tmp/claude-97307/-u-kdhande-agent-graph-agent-graph-v3/d90be69a-90a1-495d-9686-2a083a7ec3bf/scratchpad'))
os.environ['M2R_CACHE'] = str(SCR / 'm2r_cache')
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / 'experiments'))
from m2r import paths
assert str(paths.CACHE) == str(SCR / 'm2r_cache'), paths.CACHE
paths.OUT = SCR / 'orig_out'
stage = sys.argv[1]
sys.argv = [str(PKG / 'experiments' / (stage + '.py'))] + sys.argv[2:]
if stage == 'validation_cases':
    import validation_cases as V
    V.VAL = SCR / 'orig_val'
    V.main()
elif stage == 'gates':
    import gates as G
    G.main()
else:
    mod = __import__(stage)
    mod.main()
