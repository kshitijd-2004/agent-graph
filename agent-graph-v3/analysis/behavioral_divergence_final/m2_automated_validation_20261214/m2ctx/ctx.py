"""Enter an M2 package context (the frozen final package, or a mirror of it) read-only.

Everything under m2ctx/ runs INSIDE the instrument's own code and caches (it is M2 scoring and packet rendering, not
adjudication).  The adjudication side (mav/) never imports this module or any m2d / m2r module.

Environment, as for the package itself: M2D_SCRATCH = the run's scratch directory (a frozen run, or the mirror run);
M2D_REPO = the mirror root when the package runs from a mirror.  Bytecode writing is disabled.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True


def enter(pkg: str) -> SimpleNamespace:
    pkg = Path(pkg).resolve()
    if not (pkg / 'm2d' / '__init__.py').exists():
        raise SystemExit(f'not an m2d package: {pkg}')
    if not os.environ.get('M2D_SCRATCH'):
        raise SystemExit('set M2D_SCRATCH to the run whose stages are read')
    for p in (str(pkg / 'experiments'), str(pkg / 'postfreeze'), str(pkg)):
        if p not in sys.path:
            sys.path.insert(0, p)
    saved = sys.argv
    sys.argv = sys.argv[:1]                    # pipeline / s80 parse nothing at import, but never see our flags
    try:
        import pipeline  # noqa: F401  (stage registry: require() verifies stamps)
        import common as C
        from m2d import bank as BK
        from m2d import calib as CB
        from m2d import detio, paths
        from m2d import evaluate as EV
        from m2d import evidence as E
        paths.m2r()
        from m2r import identity
    finally:
        sys.argv = saved
    return SimpleNamespace(pkg=pkg, C=C, BK=BK, CB=CB, EV=EV, E=E, detio=detio, paths=paths, identity=identity)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def row_key(r: dict) -> str:
    """Identity of a frame row that does not depend on its position (held-out rows are appended in group order)."""
    return '|'.join([r['kind'], r['exec_id'], str(r.get('template_key') or r.get('template')), ','.join(r['refs']),
                     str(r.get('subset')), str(r.get('rotation'))])
