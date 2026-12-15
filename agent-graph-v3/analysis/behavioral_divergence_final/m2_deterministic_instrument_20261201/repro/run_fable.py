"""Re-run the repaired pipeline (m2r-0.1.0) and Fable's sensitivity
investigation from their own, unmodified source, with every output redirected
to this package's scratch directory.

    run_fable.py m2r   <build_units|score|analyze|validation_cases|gates> [args]
    run_fable.py fable <script stem, e.g. s9_repairs> [args]

Nothing is written into either package: bytecode writing is disabled, the
m2r cache / out paths and Fable's INV_SCRATCH / OUT paths point to
``$M2D_SCRATCH/fable``.  The regenerated copy of the sealed review key that
``validation_cases`` would write is never produced by this runner (that stage
is not needed for R0-R7 and is refused here).
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(os.environ['M2D_REPO']) if os.environ.get('M2D_REPO') else Path(__file__).resolve().parents[4]
FINAL = REPO / 'analysis' / 'behavioral_divergence_final'
M2R_PKG = FINAL / 'm2_evidence_repair_20261201'
FABLE = FINAL / 'independent_m2_sensitivity_20261201'
SCR = Path(os.environ['M2D_SCRATCH']) / 'fable'
os.environ['INV_SCRATCH'] = str(SCR)
os.environ['M2R_CACHE'] = str(SCR / 'm2r_cache')

kind, stage = sys.argv[1], sys.argv[2]
if kind == 'm2r':
    if stage == 'validation_cases':
        raise SystemExit('refused: validation_cases regenerates the sealed key; not needed for R0-R7')
    sys.path.insert(0, str(M2R_PKG))
    sys.path.insert(0, str(M2R_PKG / 'experiments'))
    from m2r import paths
    assert Path(paths.CACHE) == SCR / 'm2r_cache', paths.CACHE
    paths.OUT = SCR / 'orig_out'
    sys.argv = [str(M2R_PKG / 'experiments' / (stage + '.py'))] + sys.argv[3:]
    mod = __import__(stage)
    mod.main()
elif kind == 'fable':
    sys.path.insert(0, str(FABLE))
    import common as X
    assert X.SCRATCH == SCR, X.SCRATCH
    X.OUT = SCR / 'fable_out'
    X.OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [str(FABLE / (stage + '.py'))] + sys.argv[3:]
    mod = __import__(stage)
    mod.main()
else:
    raise SystemExit('usage: run_fable.py m2r|fable <stage> [args]')
