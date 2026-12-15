import os
import sys
from pathlib import Path

# Login-node safety: cap BLAS / OpenMP / torch threads before numerical libraries load.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
os.environ.setdefault('PYTHONHASHSEED', '0')

# repository root on sys.path so ``import forecasting`` works from any cwd
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    torch.set_num_threads(4)
except Exception:  # pragma: no cover
    pass
