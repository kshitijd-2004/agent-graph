"""Report the forecasting environment: interpreter, package versions and origins, CUDA, GPU.

    python forecasting/env/check_env.py                 # human-readable report
    python forecasting/env/check_env.py --json          # machine-readable (for run manifests)
    python forecasting/env/check_env.py --require-gpu   # exit 3 when no usable CUDA GPU (Slurm preflight)

Nothing is downloaded and nothing is written.  On a login node (no GPU) the GPU section reports
``cuda_available: false``.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict

#: (distribution, import name, required?)  -- 'required' = needed by the forecasting core/tests.
PACKAGES = [
    ('numpy', 'numpy', True), ('scipy', 'scipy', True), ('scikit-learn', 'sklearn', True),
    ('pyyaml', 'yaml', True), ('xgboost', 'xgboost', True), ('torch', 'torch', True),
    ('torch_geometric', 'torch_geometric', True), ('pytest', 'pytest', True),
    # content encoders (optional extra 'encoders')
    ('transformers', 'transformers', False), ('tokenizers', 'tokenizers', False),
    ('safetensors', 'safetensors', False), ('huggingface_hub', 'huggingface_hub', False),
    ('brotli', 'brotli', False),
    # PyG optional compiled extensions (NOT required; pure-PyTorch fallbacks are used)
    ('pyg_lib', 'pyg_lib', False), ('torch_scatter', 'torch_scatter', False),
    ('torch_sparse', 'torch_sparse', False),
]


def _origin(dist: md.Distribution) -> str:
    loc = str(dist.locate_file(''))
    if sys.prefix != sys.base_prefix and loc.startswith(sys.prefix):
        return 'venv'
    if '/.local/' in loc:
        return 'user-site (~/.local)'
    return loc


def packages() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for dist_name, mod, required in PACKAGES:
        rec: Dict[str, Any] = {'required': required}
        try:
            d = md.distribution(dist_name)
            rec.update(version=d.version, origin=_origin(d))
        except md.PackageNotFoundError:
            rec['version'] = None
        try:
            importlib.import_module(mod)
            rec['import'] = 'ok'
        except Exception as exc:  # noqa: BLE001 - report any import failure
            rec['import'] = f'{type(exc).__name__}: {exc}'[:200]
        out[dist_name] = rec
    return out


def gpu() -> Dict[str, Any]:
    rec: Dict[str, Any] = {}
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {'error': f'torch import failed: {exc}'}
    rec['torch'] = torch.__version__
    rec['torch_cuda_build'] = torch.version.cuda
    rec['cudnn'] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    rec['cuda_available'] = bool(torch.cuda.is_available())
    rec['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    if rec['cuda_available']:
        devs = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            devs.append({'index': i, 'name': p.name, 'total_memory_GiB': round(p.total_memory / 2 ** 30, 1),
                         'capability': f'{p.major}.{p.minor}', 'multiprocessors': p.multi_processor_count})
        rec['devices'] = devs
        rec['bf16_supported'] = bool(torch.cuda.is_bf16_supported())
        try:                                    # tiny smoke test: bf16 matmul + SDPA
            x = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16)
            y = (x @ x).float().sum().item()
            q = torch.randn(2, 4, 64, 32, device='cuda', dtype=torch.bfloat16)
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
            # ops that torch >= 2.13 may route to runtime-compiled Triton kernels (torch._native: bmm outer
            # product, scatter_add, topk, norm), forward + backward: the 2026-12-13 pilot failed here on the
            # compute nodes (no Python.h for Triton's helper build); slurm/common.sh sets TORCH_DISABLE_NATIVE_JIT=1
            a = torch.randn(8, 16, 1, device='cuda', requires_grad=True)
            b = torch.randn(8, 1, 12, device='cuda', requires_grad=True)
            o = torch.bmm(a, b)
            o = o + torch.zeros(8, 16, 12, device='cuda').scatter_add(1, torch.zeros(8, 16, 12, dtype=torch.long,
                                                                                    device='cuda'), o)
            (o.norm(dim=-1).sum() + o.flatten(1).topk(3, dim=-1).values.sum()).backward()
            torch.cuda.synchronize()
            rec['torch_disable_native_jit'] = os.environ.get('TORCH_DISABLE_NATIVE_JIT')
            rec['smoke'] = 'ok' if y == y else 'nan'
        except Exception as exc:  # noqa: BLE001
            rec['smoke'] = f'{type(exc).__name__}: {exc}'[:200]
    smi = shutil.which('nvidia-smi')
    if smi:
        try:
            q = subprocess.run([smi, '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=20)
            rec['nvidia_smi'] = q.stdout.strip() or q.stderr.strip()
        except Exception as exc:  # noqa: BLE001
            rec['nvidia_smi'] = f'error: {exc}'
    else:
        rec['nvidia_smi'] = None
    return rec


def storage() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in ('HF_HOME', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE', 'PYTHONDONTWRITEBYTECODE', 'PYTHONHASHSEED',
              'SLURM_JOB_ID', 'SLURM_JOB_PARTITION', 'OMP_NUM_THREADS'):
        out[k] = os.environ.get(k)
    for p in ('/work/nvme/biha/kdhande_forecasting', '/projects/biha/agentprop_consolidated_20261121/traces'):
        out[p] = {'exists': os.path.isdir(p), 'writable': os.access(p, os.W_OK)}
    return out


def report() -> Dict[str, Any]:
    return {
        'python': sys.version.split()[0], 'executable': sys.executable, 'prefix': sys.prefix,
        'in_venv': sys.prefix != sys.base_prefix, 'user_site_enabled': bool(getattr(sys.flags, 'no_user_site', 0) == 0),
        'machine': platform.machine(), 'platform': platform.platform(), 'host': platform.node(),
        'packages': packages(), 'gpu': gpu(), 'env': storage(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--require-gpu', action='store_true')
    a = ap.parse_args(argv)
    r = report()
    if a.json:
        print(json.dumps(r, indent=1, sort_keys=True))
    else:
        print(f"python {r['python']} ({r['executable']}, venv={r['in_venv']}, user-site={r['user_site_enabled']}) "
              f"on {r['machine']} {r['host']}")
        for name, p in r['packages'].items():
            flag = '' if p['import'] == 'ok' else f"  [{p['import']}]"
            req = 'required' if p['required'] else 'optional'
            print(f"  {name:18s} {str(p.get('version')):18s} {req:8s} {p.get('origin', '')}{flag}")
        g = r['gpu']
        print(f"torch {g.get('torch')} cuda-build {g.get('torch_cuda_build')} cudnn {g.get('cudnn')} "
              f"cuda_available={g.get('cuda_available')}")
        for d in g.get('devices', []):
            print(f"  GPU{d['index']}: {d['name']} {d['total_memory_GiB']} GiB cc {d['capability']}")
        if g.get('nvidia_smi'):
            print(f"  nvidia-smi: {g['nvidia_smi']}")
        if 'smoke' in g:
            print(f"  smoke test: {g['smoke']}")
        for k, v in r['env'].items():
            print(f'  {k}: {v}')
    missing = [n for n, p in r['packages'].items() if p['required'] and p['import'] != 'ok']
    if missing:
        print(f'MISSING required packages: {missing}', file=sys.stderr)
        return 2
    if a.require_gpu and not (r['gpu'].get('cuda_available') and r['gpu'].get('smoke') == 'ok'):
        print('no usable CUDA GPU', file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
