"""GPU packing test, exact OOM-fallback check and checkpoint / resume check (approved N6 / N7 / sec. 10, 2026-12-14).

Runs inside ONE 1-GPU allocation (slurm/packing_test_interactive.sbatch, <= 30 min = <= 1 SU on ghx4-interactive) on a
pilot-sample cache with evidence onsets, never on production test data (scripts/train.py --trial-index only: no
selection, no test prediction).  PROVISIONAL measurements; nothing here is a result.

Phases (each method at its trial-0 default, fixed epoch count, patience disabled, OMP/MKL threads per process fixed):
  solo:<m>       one training process of PropHunter, GRU, DyGFormer alone on the GPU
  pack4:<m>      four concurrent processes of the same method (seeds 0-3), PropHunter and DyGFormer
  mixed          PropHunter (seed 1), GRU (seed 1), DyGFormer (seed 1), PropHunter (seed 2) concurrently
  oom_check      PropHunter at its widest allowed point on a batch of the 16 LONGEST training executions: peak memory
                 with expandable segments, and the gradient of the forced micro-batch split vs the unsplit gradient
  resume_check   GRU interrupted by SIGUSR1 (exit 99), resumed (exit 0); training history vs the uninterrupted run
Per process: training events / second (fit), wall time, CPU seconds (rusage), peak GPU memory; per phase: GPU
utilization and memory (nvidia-smi, 1 s).  Adoption rule (pre-specified): pack k = 4 default-class trials per GPU only
if EVERY method's packed per-process throughput is >= 0.75 of its solo throughput; SU factor = 4 x that ratio.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PKG = Path(__file__).resolve().parents[1]
METHODS = ('prophunter', 'gru', 'dygformer')
ADOPT_RATIO = 0.75
PACK_K = 4


def derived_config(out: Path, method: str, epochs: int) -> Path:
    import yaml
    y = yaml.safe_load((PKG / 'configs' / f'{method}.yaml').read_text())
    y['hpo']['n_trials'] = 1
    y['hpo']['max_epochs'] = epochs
    y['trainer']['epochs'] = epochs
    y['trainer']['patience'] = 10 ** 6                 # fixed work per run
    p = out / 'configs' / f'{method}__packtest.yaml'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(y, sort_keys=False))
    return p


class Sampler:
    """nvidia-smi every second into a CSV (utilization %, memory used MiB)."""

    def __init__(self, path: Path):
        self.path = path
        self.p = None

    def __enter__(self):
        try:
            self.p = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used',
                                       '--format=csv,noheader,nounits', '-l', '1'],
                                      stdout=open(self.path, 'w'), stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            self.p = None
        return self

    def __exit__(self, *a):
        if self.p is not None:
            self.p.terminate()
            self.p.wait(timeout=10)

    def summary(self) -> Dict[str, Optional[float]]:
        u, m = [], []
        for line in self.path.read_text().splitlines() if self.path.exists() else []:
            parts = [x.strip() for x in line.split(',')]
            if len(parts) == 3:
                try:
                    u.append(float(parts[1]))
                    m.append(float(parts[2]))
                except ValueError:
                    pass
        return {'gpu_util_mean': sum(u) / len(u) if u else None, 'gpu_util_max': max(u) if u else None,
                'gpu_mem_used_max_mib': max(m) if m else None, 'n_samples': len(u)}


def run_group(a, out: Path, phase: str, runs: List[Dict], env: Dict[str, str]) -> Dict:
    procs = []
    d = out / 'phases' / phase
    d.mkdir(parents=True, exist_ok=True)
    with Sampler(d / 'nvidia_smi.csv') as smp:
        t0 = time.time()
        for r in runs:
            rd = d / f"{r['method']}_s{r['seed']}"
            cmd = [sys.executable, '-B', '-m', 'forecasting.scripts.train', '--config', str(r['config']),
                   '--run-dir', str(rd), '--split-manifest', a.split_manifest, '--profile', a.profile,
                   '--cache-dir', a.cache_dir, '--content-config', a.content_config, '--trial-index', '0',
                   '--seed', str(r['seed'])] + (['--resume'] if r.get('resume') else [])
            log = open(d / f"{r['method']}_s{r['seed']}.log", 'a')
            p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(PKG.parent))
            procs.append((r, rd, p, time.time()))
        res = []
        pending = {p.pid: (r, rd, p, ts) for r, rd, p, ts in procs}
        while pending:
            for pid, (r, rd, p, ts) in list(pending.items()):
                # interrupt once the first epoch's checkpoint exists (time-guard path: SIGUSR1 -> checkpoint -> 99)
                if r.get('signal_after_first_checkpoint') and (rd / 'trials' / '000' / 'ckpt' / 'ckpt_last.pt').exists():
                    os.kill(pid, signal.SIGUSR1)
                    r['signal_after_first_checkpoint'] = False
                    r['signalled_at'] = time.time() - ts
                try:
                    wpid, status, ru = os.wait4(pid, os.WNOHANG)
                except ChildProcessError:                 # already reaped elsewhere
                    wpid, status, ru = pid, None, None
                if wpid == 0:
                    continue
                code = p.returncode if status is None else os.waitstatus_to_exitcode(status)
                rec = {'method': r['method'], 'seed': r['seed'], 'exit_code': code, 'wall_seconds': time.time() - ts,
                       'signalled_at_seconds': r.get('signalled_at'),
                       'cpu_seconds': (ru.ru_utime + ru.ru_stime) if ru else None,
                       'max_rss_kb': ru.ru_maxrss if ru else None}
                rp = rd / 'trials' / '000' / 'result.json'
                if rp.exists():
                    rj = json.loads(rp.read_text())
                    fr = rj.get('fit_report') or {}
                    hist = fr.get('history') or []
                    rec.update(fit_seconds=rj.get('fit_seconds'), epochs_run=len(hist),
                               peak_gpu_memory_bytes=fr.get('peak_gpu_memory_bytes'),
                               train_loss=[h.get('train_loss') for h in hist],
                               val_metric=[h.get('val_selection_metric') for h in hist],
                               val_selection_metric=rj.get('val_selection_metric'),
                               selection_metric_name=rj.get('selection_metric_name'),
                               selection_fallback=rj.get('selection_fallback'),
                               oom_splits=len(fr.get('oom_microbatch_splits') or []))
                    if a.train_events and rec.get('fit_seconds'):
                        rec['train_events_per_s'] = a.train_events * rec['epochs_run'] / rec['fit_seconds']
                res.append(rec)
                del pending[pid]
            time.sleep(0.5)
        wall = time.time() - t0
    return {'phase': phase, 'wall_seconds': wall, 'runs': res, 'gpu': smp.summary()}


def train_events(a) -> int:
    """Training events processed per epoch (sum over training executions of the last training cutoff + 1)."""
    from forecasting.data import config as C
    from forecasting.data.builder import cache_manifest, label_policy, load_cache, split_datasets
    cfg = C.load_config(None, a.profile)
    man = json.loads(Path(a.split_manifest).read_text())
    recs = load_cache(a.cache_dir, [u for u, s in man['assignment'].items() if s == 'train'])
    ds = split_datasets(recs, man, 'm2', benign_export_available=cache_manifest(a.cache_dir).get(
        'benign_export_available', False), **label_policy(cfg))
    tr = ds['train'][0]
    return int(sum(max(cs) + 1 for cs in tr.cutoffs_by_uid().values()))


def oom_check(a, out: Path) -> Dict:
    """Peak memory of the widest PropHunter point on the 16 longest training executions, and the exactness of the
    micro-batch fallback on the GPU (forced split vs unsplit gradient)."""
    import torch
    import yaml
    from forecasting.data import config as C
    from forecasting.data.builder import cache_manifest, label_policy, load_cache, split_datasets
    from forecasting.features.encoders import build_content
    from forecasting.models.prophunter import PropHunter
    rec: Dict = {}
    cfg = C.load_config(None, a.profile)
    man = json.loads(Path(a.split_manifest).read_text())
    recs = load_cache(a.cache_dir, [u for u, s in man['assignment'].items() if s == 'train'])
    ds = split_datasets(recs, man, 'm2', benign_export_available=cache_manifest(a.cache_dir).get(
        'benign_export_available', False), **label_policy(cfg))
    tr = ds['train'][0].model_view()
    content = build_content((yaml.safe_load(Path(a.content_config).read_text()) or {}).get('content'))
    y = yaml.safe_load((PKG / 'configs' / 'prophunter.yaml').read_text())
    c = dict(y['trainer'])
    c.update(y['model'])
    c.update({'hidden_dim': 256, 'n_layers': 2, 'n_neighbors': 20, 'message_function': 'mlp', 'aggregator': 'last',
              'dropout': 0.0, 'device': 'cuda'})
    m = PropHunter(c, content)
    dev = torch.device('cuda')
    m.featurizer.fit(tr.executions)
    m.module = m.build_module().to(dev)
    tg = m._group(tr)
    arrays = lambda e: m.featurizer.transform(e)  # noqa: E731

    def batch(uids):
        return ([tr.by_uid[u].prefix(int(tg[u]['t'].max())) for u in uids],
                [torch.as_tensor(tg[u]['t'], device=dev) for u in uids])

    def grads():
        return [None if p.grad is None else p.grad.detach().clone() for p in m.module.parameters()]

    # (1) memory: the 16 LONGEST training executions in one batch (worst case), widest point, fallback enabled
    longest = sorted(tg, key=lambda u: -int(tg[u]['t'].max()))[:16]
    exs, cuts = batch(longest)
    rec['longest_batch_events'] = int(sum(len(e.events) for e in exs))
    rec['longest_execution_events'] = int(max(len(e.events) for e in exs))
    torch.cuda.reset_peak_memory_stats(dev)
    m.module.zero_grad(set_to_none=True)
    m.oom_splits = []
    t0 = time.time()
    try:
        m._batch_backward(longest, exs, cuts, tg, arrays, None, dev, float(len(longest)))
        rec['longest_batch'] = 'ok'
    except torch.cuda.OutOfMemoryError as exc:
        rec['longest_batch'] = f'single-execution OOM: {exc}'[:300]
    rec['longest_batch_seconds'] = time.time() - t0
    rec['longest_batch_oom_splits'] = list(m.oom_splits)
    rec['longest_peak_allocated_gb'] = torch.cuda.max_memory_allocated(dev) / 1e9
    rec['longest_peak_reserved_gb'] = torch.cuda.max_memory_reserved(dev) / 1e9
    del exs, cuts
    m.module.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    # (2) exactness on the GPU: a batch of 8 median-length executions, unsplit vs forced micro-batch split
    order = sorted(tg, key=lambda u: int(tg[u]['t'].max()))
    mid = order[len(order) // 2 - 4: len(order) // 2 + 4]
    exs, cuts = batch(mid)
    m.module.eval()                                  # no dropout: the two passes see identical masks
    m.oom_splits = []
    m._batch_backward(mid, exs, cuts, tg, arrays, None, dev, float(len(mid)))
    g_full = grads()
    m.module.zero_grad(set_to_none=True)
    real = m._micro_loss

    def forced(b, *x, **k):
        if len(b) > 2:
            raise torch.cuda.OutOfMemoryError('forced split (packing_test)')
        return real(b, *x, **k)
    m._micro_loss = forced
    m._batch_backward(mid, exs, cuts, tg, arrays, None, dev, float(len(mid)))
    m._micro_loss = real
    g_split = grads()
    diffs = [float((a_ - b_).abs().max()) for a_, b_ in zip(g_full, g_split) if a_ is not None and b_ is not None]
    mags = [float(a_.abs().max()) for a_ in g_full if a_ is not None]
    rec.update(exactness_batch_events=int(sum(len(e.events) for e in exs)), forced_splits=len(m.oom_splits),
               n_param_grads=len(diffs), grad_max_abs_diff=max(diffs) if diffs else None,
               grad_max_abs=max(mags) if mags else None, alloc_conf=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--profile', default='trcv2_provisional')
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--split-manifest', required=True)
    ap.add_argument('--content-config', required=True)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--budget-seconds', type=float, default=1500.0)
    ap.add_argument('--phases', default='solo,pack4,mixed,oom,resume',
                    help='comma list of: solo, pack2, pack4, pack4_gru, mixed, oom, resume')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    a.train_events = train_events(a)
    cfgs = {m: derived_config(out, m, a.epochs) for m in METHODS}
    want = set(a.phases.split(','))
    plan = []
    if 'solo' in want:
        plan += [(f'solo_{m}', [{'method': m, 'seed': 0}]) for m in METHODS]
    if 'pack2' in want:
        plan += [(f'pack2_{m}', [{'method': m, 'seed': s} for s in range(2)]) for m in METHODS]
    if 'pack4' in want:
        plan += [(f'pack4_{m}', [{'method': m, 'seed': s} for s in range(PACK_K)]) for m in ('prophunter', 'dygformer')]
    if 'pack4_gru' in want:
        plan += [('pack4_gru', [{'method': 'gru', 'seed': s} for s in range(PACK_K)])]
    if 'mixed' in want:
        plan += [('mixed', [{'method': 'prophunter', 'seed': 11}, {'method': 'gru', 'seed': 11},
                            {'method': 'dygformer', 'seed': 11}, {'method': 'prophunter', 'seed': 12}])]
    results = {'provisional': True, 'epochs': a.epochs, 'threads_per_process': a.threads,
               'train_events_per_epoch': a.train_events, 'phases': {}}
    for name, runs in plan:
        if time.time() - t_start > a.budget_seconds:
            results['phases'][name] = {'skipped': 'budget'}
            continue
        for r in runs:
            r['config'] = cfgs[r['method']]
        results['phases'][name] = run_group(a, out, name, runs, env)
        (out / 'packing_test.json').write_text(json.dumps(results, indent=1, default=str))
    if 'oom' in want and time.time() - t_start < a.budget_seconds:
        try:
            results['oom_check'] = oom_check(a, out)
        except Exception as exc:  # noqa: BLE001 -- recorded, never hidden
            results['oom_check'] = {'error': repr(exc)[:500]}
    if 'resume' in want and time.time() - t_start < a.budget_seconds:
        first = run_group(a, out, 'resume_interrupt', [{'method': 'gru', 'seed': 0, 'config': cfgs['gru'],
                                                        'signal_after_first_checkpoint': True}], env)
        second = run_group(a, out, 'resume_interrupt', [{'method': 'gru', 'seed': 0, 'config': cfgs['gru'],
                                                         'resume': True}], env)
        solo = next((r for r in results['phases'].get('solo_gru', {}).get('runs', [])), {})
        res = (second['runs'] or [{}])[0]
        results['resume_check'] = {
            'interrupted_exit_code': (first['runs'] or [{}])[0].get('exit_code'),
            'resumed_exit_code': res.get('exit_code'),
            'train_loss_max_abs_diff_vs_uninterrupted': (max(abs(x - y) for x, y in zip(res.get('train_loss') or [],
                                                                                        solo.get('train_loss') or []))
                                                         if res.get('train_loss') and solo.get('train_loss') else None),
            'val_metric_uninterrupted': solo.get('val_selection_metric'), 'val_metric_resumed': res.get('val_selection_metric')}
    results['summary'] = summarise(results)
    results['elapsed_seconds'] = time.time() - t_start
    (out / 'packing_test.json').write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps(results['summary'], indent=1, default=str))
    return 0


def summarise(res: Dict) -> Dict:
    ph = res['phases']

    def tput(phase, method):
        rs = [r.get('train_events_per_s') for r in (ph.get(phase) or {}).get('runs', [])
              if r.get('method') == method and r.get('train_events_per_s')]
        return sum(rs) / len(rs) if rs else None
    out = {'per_method': {}, 'adoption_rule': f'every method packed/solo >= {ADOPT_RATIO} at the chosen k'}
    for m in METHODS:
        solo = tput(f'solo_{m}', m)
        rec = {'solo_events_per_s': solo}
        for k, phase in ((2, f'pack2_{m}'), (4, f'pack4_{m}' if m != 'gru' else 'pack4_gru')):
            packed = tput(phase, m)
            ratio = (packed / solo) if (solo and packed) else None
            rec[f'k{k}'] = {'packed_events_per_s': packed, 'packed_over_solo': ratio,
                            'su_factor': (k * ratio) if ratio else None}
        mixed = tput('mixed', m)
        rec['mixed_over_solo'] = (mixed / solo) if (solo and mixed) else None
        out['per_method'][m] = rec
    for k in (2, 4):
        rs = [v[f'k{k}']['packed_over_solo'] for v in out['per_method'].values()]
        out[f'adopt_k{k}'] = bool(rs and all(r is not None and r >= ADOPT_RATIO for r in rs))
    out['adopt_packing'] = out['adopt_k4'] or out['adopt_k2']
    # reproducibility: same seed solo vs packed (PropHunter seed 0)
    s0 = next((r for r in (ph.get('solo_prophunter') or {}).get('runs', []) if r.get('seed') == 0), {})
    p0 = next((r for r in (ph.get('pack4_prophunter') or {}).get('runs', []) if r.get('seed') == 0), {})
    if s0.get('train_loss') and p0.get('train_loss'):
        out['reproducibility_prophunter_seed0'] = {
            'train_loss_max_abs_diff_solo_vs_packed': max(abs(x - y) for x, y in zip(s0['train_loss'], p0['train_loss'])),
            'val_metric_solo': s0.get('val_selection_metric'), 'val_metric_packed': p0.get('val_selection_metric')}
    out['gpu'] = {k: (v.get('gpu') if isinstance(v, dict) else None) for k, v in ph.items()}
    return out


if __name__ == '__main__':
    sys.exit(main())
