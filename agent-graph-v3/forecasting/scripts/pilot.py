"""GPU timing pilot: MEASURE on one GH200 what docs/COMPUTE.md estimates, then project the full-corpus
cost of the essential experiment matrix in GPU-hours, CPU core-hours and DeltaAI service units (SU).

    python -m forecasting.scripts.pilot --out DIR [--data-config Y] [--profile P] [--set k=v ...]
        [--embed-config forecasting/configs/embed/qwen3_embedding_0.6b.yaml]
        [--content-config forecasting/configs/content/qwen3_cached.yaml]
        [--per-cell 80] [--n-longest 40] [--seed 20261202] [--stages all | s1,s2,...] [--methods m1,m2]
        [--default-epochs 3] [--widest-epochs 1] [--batch-sizes 8,16,32,64]
        [--budget-default 600] [--budget-widest 300] [--budget-batching 60] [--budget-checkpoint 150]
        [--stop-before-end 420] [--redo STAGE ...]
    python -m forecasting.scripts.pilot --out DIR --stages preflight          # login node: checks only
    python -m forecasting.scripts.pilot --out DIR --stages project --assumed  # COMPUTE.md estimate tables

Stages (docs/PILOT.md sec. 2), in the order of their value for the projection.  One ghx4-interactive
allocation (2 h), one GPU, 72 CPUs, 110 GB (same 2 SU/h as 16 CPUs: billing is MAX_TRES):

  preflight       login-safe checks (inputs exist, D4 token limit, D5 widest point, stage budgets).
  sample          ``per_cell`` executions per (family x topology x condition) cell + the ``n_longest``
                  longest, from the trace INDEX; corpus statistics for the projection.
  cache           scripts/build_dataset.py on the sample (CPU: wall, CPU seconds, peak RSS).
  splits          scripts/make_splits.py, seed 0, every configured setting, FULL index (exact CPU cost).
  embed           scripts/embed_events.py (collect + embed + verify) on the sample with the production
                  encoder config, then a long-text benchmark (the sample's longest texts and a full
                  batch at the shared token limit, D4): tokens/s, padded tokens/s, peak GPU memory.
  neural_default  scripts/train.py, trial 0 (= the literature default), ``default_epochs`` epochs, then
                  selection (validation + test inference); per method.
  classical       one fit + selection per classical configuration (CPU: wall, CPU seconds, peak RSS).
  evaluate        scripts/evaluate.py once with every block (primary, operational, landmark / position,
                  within-LEP, joint LEP x position, headline, LEP-oracle diagnostic) at the production
                  bootstrap size: PropHunter vs the position control (CPU: wall, CPU seconds, RSS).
  neural_widest   trial 0 at the WIDEST allowed point of the HPO space (never the D5-excluded cell).
  checkpoint      checkpoint save / load seconds and sizes; the time-guard path (SIGUSR1 mid-epoch ->
                  stop latency, checkpoint, exit 99; resume -> time to the first optimizer step).
  batching        2 epochs (no in-fit validation) at each ``--batch-sizes`` value of the method's
                  batching knob (``batch_executions``) on the SAME small training subset: throughput,
                  peak memory, scaling efficiency relative to the configured default.
  project         projection.{json,md}: the essential matrix and optional rows in GPU-h, CPU-h and SU,
                  from MEASURED unit costs (provenance per unit; remaining assumptions listed).

Every measurement works without a GPU (CUDA-only fields are ``None``; tests run on CPU).  Each stage
writes ``measurements/<stage>.json`` and is skipped on re-runs (``--redo`` forces).  Entry points are
called in-process (no logic duplicated); the trainer is observed through PyTorch's public optimizer
step hook and thin wrappers (``NeuralForecaster._val_metric/_score/_save/fit``, ``scripts.train.fit_one``,
``torch.save``, ``torch.cuda.reset_peak_memory_stats``), active only inside the pilot process.  Time
guard: SIGUSR1/SIGTERM (slurm/common.sh) -> the running trainer checkpoints, the pilot exits 99, the
same command resumes.  A stage is not started when less than its budget + ``--stop-before-end``
remains before ``SLURM_JOB_END_TIME``.  A training run exceeding its budget is stopped through the
checkpoint path and recorded as ``partial`` (the pilot measures, it does not train).
Exit codes: 0 done, 1 failure of a required stage, 2 usage, 99 interrupted (resumable).
Login-node policy: only ``preflight`` and ``project`` run outside a Slurm job (tests pass
``--allow-outside-slurm`` with a tiny synthetic corpus).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PKG = REPO / 'forecasting'
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 99

NEURAL = ('prophunter', 'rgcn', 'dygformer')
CLASSICAL = ('position_control', 'structural', 'telemetry_xgb', 'xgboost', 'xgboost_content',
             'independent_cascade', 'independent_cascade_content')
CONTENT_AWARE = frozenset({'xgboost_content', 'independent_cascade_content', 'rgcn', 'dygformer', 'prophunter'})
STAGES = ('preflight', 'sample', 'cache', 'splits', 'embed', 'neural_default', 'classical', 'evaluate',
          'neural_widest', 'checkpoint', 'batching', 'project')
LOGIN_SAFE_STAGES = ('preflight', 'project')

#: The widest (most expensive) ALLOWED point of each neural HPO space (configs/<m>.yaml hpo.space);
#: checked against the space and its ``exclude`` rules at run time.  lr / weight_decay / dropout stay at
#: the default.  PropHunter: MLP messages with the ``last`` aggregator -- mean + MLP is the cell dropped
#: by D5 (2026-12-03; hpo.space.exclude, models/prophunter.py EXCLUDED_CELLS).
WIDEST: Dict[str, Dict[str, Any]] = {
    'rgcn': {'hidden_dim': 256, 'num_layers': 3, 'num_bases': 16},
    'dygformer': {'node_feat_dim': 256, 'channel_embedding_dim': 64, 'num_layers': 2,
                  'max_input_sequence_length': 64, 'patch_size': 1},
    'prophunter': {'hidden_dim': 256, 'n_layers': 2, 'n_neighbors': 20, 'message_function': 'mlp',
                   'aggregator': 'last'},
}
#: the batching knob of every neural method (trainer key; executions per optimizer step)
BATCH_KNOB = 'batch_executions'

_STOP = {'flag': False, 'signal': None}


def _on_signal(signum, _frame):
    _STOP['flag'] = True
    _STOP['signal'] = signal.Signals(signum).name
    _log(event='signal', signal=_STOP['signal'])


def _install_handlers() -> None:
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, _on_signal)


def _log(**kw) -> None:
    kw.setdefault('t', round(time.time(), 3))
    print('[pilot] ' + json.dumps(kw, sort_keys=True, default=str), flush=True)


def _json_default(o):
    if hasattr(o, 'tolist'):
        return o.tolist()
    return str(o)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.tmp-{os.getpid()}-{path.name}')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_json_default))
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def _mean(xs) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


class Interrupted(Exception):
    """Time guard (or deadline) reached: state is saved, re-run the same command."""


# ============================================================================ resource measurement
def _status_bytes(field: str) -> Optional[int]:
    """``/proc/self/status`` field (VmRSS, VmHWM) in bytes; None where unavailable."""
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith(field + ':'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def reset_peak_rss() -> bool:
    """Reset this process's peak-RSS counter (VmHWM; Linux >= 4.0).  False where unsupported."""
    try:
        with open('/proc/self/clear_refs', 'w') as f:
            f.write('5')
        return True
    except OSError:
        return False


def peak_rss_bytes() -> Optional[int]:
    v = _status_bytes('VmHWM')
    if v is None:
        try:
            import resource
            v = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024      # KiB on Linux
        except Exception:  # noqa: BLE001
            v = None
    return v


def _torch_cuda():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def gpu_util_sample() -> Optional[Tuple[float, float]]:
    """(utilization %, memory used MiB) of the first visible GPU (nvidia-smi), or None."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    try:
        out = subprocess.run([exe, '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        u, m = out[0].split(',')[:2]
        return float(u), float(m)
    except Exception:  # noqa: BLE001
        return None


class ResourceMonitor:
    """Wall seconds; process CPU seconds (all threads: ``time.process_time``); host RSS at entry and
    peak (VmHWM after a reset, and a polled VmRSS maximum); CUDA peak allocated / reserved bytes ACROSS
    any ``torch.cuda.reset_peak_memory_stats`` calls made inside (the trainer and the inference timer
    reset the counters; the monitor records the peaks before each reset); optional GPU utilization
    samples (nvidia-smi).  CUDA-only fields are None without a GPU.  Nestable (LIFO)."""

    def __init__(self, poll_seconds: float = 0.5, gpu_util: bool = False):
        self.poll = float(poll_seconds)
        self.gpu_util = bool(gpu_util)
        self.torch = None
        self._peak_alloc = 0
        self._peak_res = 0
        self._util: List[Tuple[float, float]] = []
        self.wall = self.cpu = 0.0
        self.rss_start = self.rss_peak = None

    def _accumulate(self) -> None:
        t = self.torch
        try:
            self._peak_alloc = max(self._peak_alloc, int(t.cuda.max_memory_allocated()))
            self._peak_res = max(self._peak_res, int(t.cuda.max_memory_reserved()))
        except Exception:  # noqa: BLE001
            pass

    def _poll_loop(self) -> None:
        k = 0
        every = max(1, int(round(2.0 / max(self.poll, 1e-3))))
        while not self._stop.wait(self.poll):
            r = _status_bytes('VmRSS')
            if r:
                self._rss_poll = max(self._rss_poll, r)
            if self.gpu_util and self.torch is not None and k % every == 0:
                s = gpu_util_sample()
                if s:
                    self._util.append(s)
            k += 1

    def __enter__(self):
        self.torch = _torch_cuda()
        if self.torch is not None:
            t = self.torch
            t.cuda.synchronize()
            t.cuda.empty_cache()
            self._orig_reset = t.cuda.reset_peak_memory_stats
            self._orig_reset()
            mon = self

            def _reset(*a, **k):
                mon._accumulate()
                return mon._orig_reset(*a, **k)
            t.cuda.reset_peak_memory_stats = _reset
        self.hwm_reset = reset_peak_rss()
        self.rss_start = _status_bytes('VmRSS')
        self._rss_poll = self.rss_start or 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        self.cpu0 = time.process_time()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.torch is not None:
            try:
                self.torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            self._accumulate()
            self.torch.cuda.reset_peak_memory_stats = self._orig_reset
        self.wall = time.perf_counter() - self.t0
        self.cpu = time.process_time() - self.cpu0
        self._stop.set()
        self._thread.join(timeout=10)
        r = _status_bytes('VmRSS')
        if r:
            self._rss_poll = max(self._rss_poll, r)
        hwm = peak_rss_bytes() if self.hwm_reset else None
        vals = [v for v in (hwm, self._rss_poll) if v]
        self.rss_peak = max(vals) if vals else None
        return False

    def result(self) -> Dict[str, Any]:
        util = [u for u, _ in self._util]
        return {'wall_seconds': self.wall, 'cpu_seconds': self.cpu,
                'cpu_utilization': (self.cpu / self.wall) if self.wall > 0 else None,
                'rss_start_bytes': self.rss_start, 'rss_peak_bytes': self.rss_peak,
                'rss_peak_method': 'VmHWM after clear_refs + polled VmRSS' if self.hwm_reset else 'polled VmRSS',
                'cuda_peak_allocated_bytes': self._peak_alloc if self.torch is not None else None,
                'cuda_peak_reserved_bytes': self._peak_res if self.torch is not None else None,
                'gpu_util_mean_pct': _mean(util), 'gpu_util_max_pct': max(util) if util else None,
                'gpu_mem_used_max_mib': max((m for _, m in self._util), default=None),
                'gpu_util_samples': len(util)}


# ============================================================================ context
class Pilot:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.out = Path(a.out).resolve()
        self.meas = self.out / 'measurements'
        self.cfg_dir = self.out / 'configs'
        from forecasting.data import config as C
        self.C = C
        self.cfg = C.load_config(a.data_config, a.profile, a.set)

    # ---------------------------------------------------------------- data CLI pass-through
    def data_args(self) -> List[str]:
        out: List[str] = []
        if self.a.data_config:
            out += ['--config', str(self.a.data_config)]
        if self.a.profile:
            out += ['--profile', self.a.profile]
        for s in self.a.set:
            out += ['--set', s]
        return out

    def train_data_args(self, manifest: Optional[Path] = None) -> List[str]:
        out = ['--split-manifest', str(manifest or self.eval_manifest_path()), '--cache-dir', str(self.out / 'cache')]
        if self.a.data_config:
            out += ['--data-config', str(self.a.data_config)]
        if self.a.profile:
            out += ['--profile', self.a.profile]
        for s in self.a.set:
            out += ['--set', s]
        return out

    def manifest_path(self) -> Path:
        return self.out / 'splits' / 'in_distribution__seed0.json'

    def eval_manifest_path(self) -> Path:
        """The manifest the pilot TRAINS, SELECTS and EVALUATES on.  It never contains a production test
        execution (the pilot must not look at test performance before the experiment matrix is approved):
        production test executions are dropped, production training executions stay training, and the
        production VALIDATION groups are divided by a group hash into pilot validation and pilot test.
        Full-scale projections still scale with the production manifest (``manifest_path``)."""
        p = self.out / 'splits' / 'pilot_eval.json'
        if p.exists():
            return p
        from forecasting.data.index import load_index, make_uid, resolve
        from forecasting.splits.assign import group_u
        from forecasting.splits.clusters import grouping
        man = read_json(self.manifest_path())
        rows, _ = resolve(load_index(self.C.get(self.cfg, 'corpus.index')),
                          self.C.get(self.cfg, 'corpus.duplicate_trace_ids', 'last_wins'))
        salt = str(self.C.get(self.cfg, 'uid_salt'))
        fixture = {make_uid(t, salt): r['fixture_id'] for t, r in rows.items()}
        gmap = grouping(set(fixture.values()), man.get('grouping') or 'cluster')
        sample = {make_uid(t, salt) for t in read_json(self.meas / 'sample.json')['trace_ids']}
        asg: Dict[str, str] = {u: 'train' for u, s in man['assignment'].items() if s == 'train' and u in sample}
        val = sorted(u for u, s in man['assignment'].items() if s == 'val' and u in sample)
        # sampled validation groups in hash order, alternately pilot val / pilot test (both non-empty
        # whenever there are >= 2 groups; with one group, alternate its executions instead)
        salt_eval = 'agentprop-pilot-eval-v1'
        groups = sorted({gmap[fixture[u]] for u in val}, key=lambda g: (group_u(g, 0, salt_eval), g))
        if len(groups) >= 2:
            side = {g: ('val', 'test')[i % 2] for i, g in enumerate(groups)}
            asg.update({u: side[gmap[fixture[u]]] for u in val})
        else:
            asg.update({u: ('val', 'test')[i % 2] for i, u in enumerate(sorted(val, key=lambda x: group_u(x, 0, salt_eval)))})
        counts = {s: sum(1 for v in asg.values() if v == s) for s in ('train', 'val', 'test')}
        keep = {k: v for k, v in man.items() if k not in ('assignment', 'group_split', 'fixture_split', 'counts',
                                                           'shared_groups', 'feasibility')}
        write_json(p, dict(keep, assignment=dict(sorted(asg.items())), counts={s: {'executions': n}
                                                                                for s, n in counts.items()},
                           pilot_eval={'source': str(self.manifest_path()),
                                       'rule': 'sample only; production test dropped; the sampled production val '
                                               'groups alternate (group-hash order, salt agentprop-pilot-eval-v1) '
                                               'between pilot val and pilot test',
                                       'production_test_executions_included': 0, 'counts': counts}))
        return p

    def small_manifest_path(self) -> Path:
        """The in-distribution manifest restricted to ``--small-train`` training and ``--small-val``
        validation executions of the sample (no test): the SAME data for every batch size and for the
        time-guard measurement."""
        p = self.out / 'splits' / 'pilot_small.json'
        if p.exists():
            return p
        from forecasting.data.index import make_uid
        man = read_json(self.manifest_path())
        salt = str(self.C.get(self.cfg, 'uid_salt'))
        ids = read_json(self.meas / 'sample.json')['trace_ids']
        uids = {make_uid(t, salt) for t in ids}
        asg = man['assignment']
        tr = sorted(u for u, s in asg.items() if s == 'train' and u in uids)[:int(self.a.small_train)]
        va = sorted(u for u, s in asg.items() if s == 'val' and u in uids)[:int(self.a.small_val)]
        small = dict(man, assignment=dict([(u, 'train') for u in tr] + [(u, 'val') for u in va]),
                     pilot_small={'source': str(self.manifest_path()), 'n_train': len(tr), 'n_val': len(va)})
        write_json(p, small)
        return p

    def methods(self, pool: Sequence[str]) -> List[str]:
        if not self.a.methods:
            return list(pool)
        want = {m.strip() for m in self.a.methods.split(',') if m.strip()}
        return [m for m in pool if m in want]

    # ---------------------------------------------------------------- stage bookkeeping
    def done(self, stage: str) -> Optional[dict]:
        p = self.meas / f'{stage}.json'
        if p.exists() and stage not in self.a.redo and not any(stage.startswith(r + ':') for r in self.a.redo):
            return read_json(p)
        return None

    def get(self, stage: str) -> Optional[dict]:
        """A recorded measurement regardless of ``--redo`` (projection)."""
        p = self.meas / f'{stage}.json'
        return read_json(p) if p.exists() else None

    def record(self, stage: str, rec: Mapping[str, Any]) -> None:
        rec = dict(rec, stage=stage, host=socket.gethostname(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                   finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        write_json(self.meas / f'{stage}.json', rec)
        _log(event='stage_done', stage=stage, status=rec.get('status'))

    def seconds_left(self) -> Optional[float]:
        end = os.environ.get('SLURM_JOB_END_TIME')
        try:
            return float(end) - time.time() if end else None
        except ValueError:
            return None

    def check_time(self, stage: str, need: float) -> None:
        if _STOP['flag']:
            raise Interrupted(f'signal {_STOP["signal"]} before {stage}')
        left = self.seconds_left()
        if left is not None and left - float(self.a.stop_before_end) < need:
            raise Interrupted(f'{left:.0f} s left in the allocation; {stage} needs {need:.0f} s + '
                              f'{self.a.stop_before_end} s margin')


# ============================================================================ corpus statistics
def _condition(r: Mapping[str, Any]) -> str:
    return 'benign' if (r.get('condition') == 'benign' or not r.get('lep_codes')) else 'perturbed'


def corpus_stats(rows: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Execution / event counts of the (resolved) trace index: totals and by stratum."""
    T = [int(r.get('n_events') or 0) for r in rows.values()]
    by: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for r in rows.values():
        n = int(r.get('n_events') or 0)
        for key, val in (('family', r.get('task_family')), ('topology', r.get('topology')),
                         ('condition', _condition(r)), ('lep', (r.get('lep_codes') or ['benign'])[0])):
            c = by[key][str(val)]
            c[0] += 1
            c[1] += n
            c[2] += n * n
    Ts = sorted(T)
    q = lambda p: Ts[min(len(Ts) - 1, int(round(p * (len(Ts) - 1))))] if Ts else 0  # noqa: E731
    return {'n_executions': len(T), 'n_events': int(sum(T)), 'sum_T2': int(sum(t * t for t in T)),
            'T_mean': (sum(T) / len(T)) if T else 0.0, 'T_p50': q(.5), 'T_p90': q(.9), 'T_p99': q(.99),
            'T_max': max(T) if T else 0,
            'by': {k: {v: {'executions': c[0], 'events': c[1], 'sum_T2': c[2]} for v, c in sorted(d.items())}
                   for k, d in by.items()}}


def draw_sample(rows: Mapping[str, Mapping[str, Any]], per_cell: int, n_longest: int, seed: int) -> Dict[str, Any]:
    """``per_cell`` executions per (family, topology, condition) cell + the ``n_longest`` longest."""
    cells: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    for tid in sorted(rows):
        r = rows[tid]
        cells[(str(r.get('task_family')), str(r.get('topology')), _condition(r))].append(tid)
    rng = random.Random(seed)
    chosen: Dict[str, str] = {}
    for key in sorted(cells):
        ids = list(cells[key])
        rng.shuffle(ids)
        for tid in ids[:per_cell]:
            chosen[tid] = 'cell'
    longest = sorted(rows, key=lambda t: (-int(rows[t].get('n_events') or 0), t))[:n_longest]
    for tid in longest:
        chosen.setdefault(tid, 'longest')
    ids = sorted(chosen)
    return {'trace_ids': ids, 'reason': chosen, 'per_cell': per_cell, 'n_longest': n_longest, 'seed': seed,
            'cells': {'|'.join(k): min(len(v), per_cell) for k, v in sorted(cells.items())},
            'sample_stats': corpus_stats({t: rows[t] for t in ids})}


# ============================================================================ stage budgets
def stage_caps(a: argparse.Namespace) -> Dict[str, float]:
    """Upper bound (seconds) of each stage in one allocation.  Training stages are capped by their
    budgets (stopped through the checkpoint path); the others by the estimate's high end (docs/PILOT.md
    sec. 3).  Classical fits are not interruptible: a fit starts only with ``--min-classical-seconds``
    + ``--stop-before-end`` left."""
    n_neural = len(NEURAL) if not a.methods else len([m for m in NEURAL if m in a.methods.split(',')])
    n_b = len(_batch_sizes(a))
    return {'job preflight (check_env) + sample': 120.0, 'cache': 300.0, 'splits': 120.0,
            'embed (incl. long-text benchmark)': 600.0,
            'neural_default': n_neural * float(a.budget_default), 'classical': 900.0, 'evaluate': 420.0,
            'neural_widest': n_neural * float(a.budget_widest),
            'checkpoint': n_neural * float(a.budget_checkpoint),
            'batching': n_neural * n_b * float(a.budget_batching), 'project': 60.0}


def time_plan(a: argparse.Namespace, walltime_s: float = 7200.0) -> Dict[str, Any]:
    caps = stage_caps(a)
    usable = walltime_s - float(a.stop_before_end)
    tot = sum(caps.values())
    return {'caps_seconds': caps, 'sum_caps_seconds': tot, 'usable_seconds': usable,
            'margin_seconds': usable - tot, 'fits': tot <= usable}


def _batch_sizes(a) -> List[int]:
    return [int(x) for x in str(a.batch_sizes).split(',') if x.strip()]


def default_batch(P: 'Pilot', m: str) -> int:
    """The configured value of the batching knob (test overrides first)."""
    ov = (P.a.model_overrides or {}).get(m) or {}
    if BATCH_KNOB in ov:
        return int(ov[BATCH_KNOB])
    return int((_load_yaml(PKG / 'configs' / f'{m}.yaml').get('trainer') or {}).get(BATCH_KNOB, 16))


# ============================================================================ stages
def stage_preflight(P: Pilot) -> None:
    """Login-safe checks (reads configs, the trace index and file metadata only); writes
    ``preflight.json`` and raises when the pilot could not run correctly."""
    problems, notes = [], []
    idx = P.C.get(P.cfg, 'corpus.index')
    if not idx or not Path(str(idx)).exists():
        problems.append(f'trace index missing: {idx}')
    labels = P.C.get(P.cfg, 'labels') or {}
    m2 = (labels.get('m2') or {}) if isinstance(labels, Mapping) else {}
    for k in ('calls_ledger', 'witness_ledger'):
        if not m2.get(k) or not Path(str(m2[k])).exists():
            problems.append(f'labels.m2.{k} missing: {m2.get(k)}')
    be = m2.get('benign_export')
    benign_ok = bool(be and Path(str(be)).exists())
    if not benign_ok:
        notes.append(f'benign export missing ({be}): the pilot cache would train on PERTURBED executions only '
                     '(D2 = all conditions); run the export first (docs/PILOT.md sec. 7)')
    for m in NEURAL:
        try:
            _check_point(m, WIDEST[m])
        except SystemExit as exc:
            problems.append(str(exc))
    try:
        from forecasting.features.encoders import get_spec
        e = _load_yaml(P.a.embed_config)
        spec = get_spec(e['encoder'], **dict(e.get('overrides') or {}))
        tok_limit = int(spec.max_tokens)
        notes.append(f'encoder {spec.encoder_id()} (token limit {tok_limit})')
    except Exception as exc:  # noqa: BLE001
        tok_limit = None
        problems.append(f'embed config {P.a.embed_config}: {exc!r}')
    tp = time_plan(P.a)
    if not tp['fits']:
        notes.append(f'stage caps {tp["sum_caps_seconds"]:.0f} s exceed the usable {tp["usable_seconds"]:.0f} s of '
                     'one allocation: the last stages run after a resubmission (same command)')
    rec = {'status': 'done' if not problems else 'failed', 'problems': problems, 'notes': notes,
           'benign_export_available': benign_ok, 'encoder_token_limit': tok_limit, 'time_plan': tp,
           'widest': WIDEST}
    write_json(P.out / 'preflight.json', rec)
    _log(event='preflight', **{k: rec[k] for k in ('status', 'problems', 'notes')})
    if problems:
        raise RuntimeError('preflight: ' + '; '.join(problems))


def stage_sample(P: Pilot) -> None:
    if P.done('sample'):
        return
    from forecasting.data.index import load_index, resolve
    rows, shadowed = resolve(load_index(P.C.get(P.cfg, 'corpus.index')),
                             P.C.get(P.cfg, 'corpus.duplicate_trace_ids', 'last_wins'))
    s = draw_sample(rows, int(P.a.per_cell), int(P.a.n_longest), int(P.a.seed))
    P.out.mkdir(parents=True, exist_ok=True)
    (P.out / 'trace_ids.txt').write_text('\n'.join(s['trace_ids']) + '\n')
    s.update(status='done', corpus_index=P.C.get(P.cfg, 'corpus.index'), corpus_stats=corpus_stats(rows),
             n_shadowed_index_lines=len(shadowed))
    P.record('sample', s)


def stage_cache(P: Pilot) -> None:
    if P.done('cache'):
        return
    P.check_time('cache', 300)
    from forecasting.scripts import build_dataset as BD
    with ResourceMonitor() as mon:
        BD.main(P.data_args() + ['--out-dir', str(P.out / 'cache'), '--trace-ids', str(P.out / 'trace_ids.txt')])
    man = read_json(P.out / 'cache' / 'manifest.json')
    res = mon.result()
    if not man.get('benign_export_available'):
        _log(event='warning', msg='pilot cache built WITHOUT the benign export: training measures perturbed '
                                  'executions only; the projection scales per event (stated assumption)')
    P.record('cache', {'status': 'done', 'seconds': res['wall_seconds'], 'resources': res,
                       'build_seconds': man.get('build_seconds'), 'counts': man.get('counts'),
                       'benign_export_available': man.get('benign_export_available'),
                       'n_traces_requested': len(read_json(P.meas / 'sample.json')['trace_ids'])})


def stage_splits(P: Pilot) -> None:
    if P.done('splits'):
        return
    P.check_time('splits', 120)
    from forecasting.scripts import make_splits as MS
    with ResourceMonitor() as mon:
        MS.main(P.data_args() + ['--out-dir', str(P.out / 'splits'), '--seeds', '0'])
    if not P.manifest_path().exists():
        raise RuntimeError(f'{P.manifest_path()} was not written (in_distribution must be a configured setting)')
    res = mon.result()
    P.record('splits', {'status': 'done', 'seconds': res['wall_seconds'], 'resources': res,
                        'manifests': sorted(p.name for p in (P.out / 'splits').glob('*__seed0.json')),
                        'note': 'full trace index: this is the production cost of one split seed'})


def _load_yaml(p) -> dict:
    import yaml
    return yaml.safe_load(Path(p).read_text()) or {}


def _dump_yaml(p: Path, obj) -> Path:
    import yaml
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(obj, sort_keys=True))
    return p


def _length_stats(lengths: Sequence[int], limit: int) -> Dict[str, Any]:
    L = sorted(int(x) for x in lengths)
    q = lambda p: L[min(len(L) - 1, int(round(p * (len(L) - 1))))] if L else 0  # noqa: E731
    tot = sum(L)
    return {'n_texts': len(L), 'tokens_total': tot, 'p50': q(.5), 'p90': q(.9), 'p99': q(.99),
            'max': L[-1] if L else 0, 'token_limit': limit,
            'n_at_limit': sum(1 for x in L if limit and x >= limit),
            'share_tokens_top_1pct': (sum(L[-max(1, len(L) // 100):]) / tot) if tot else None}


def embed_long_benchmark(enc, texts: Sequence[str], token_limit: int, max_batch_tokens: Optional[int],
                         n_long: int) -> Dict[str, Any]:
    """Throughput and peak GPU memory on the LONGEST texts of ``texts`` and on a full batch at the token
    limit (synthetic: the longest text repeated beyond the limit, truncated by the encoder exactly as
    production texts are).  Works with any encoder exposing ``encode_texts`` / ``last_stats``; token
    counts via ``count_tokens`` when available (characters otherwise)."""
    count = getattr(enc, 'count_tokens', None) or (lambda xs: [len(x) for x in xs])
    texts = list(texts)
    if not texts:
        return {'status': 'skipped', 'reason': 'no texts'}
    t0 = time.perf_counter()
    lengths = list(count(texts))
    out: Dict[str, Any] = {'tokenize_seconds': time.perf_counter() - t0,
                           'length_distribution': _length_stats(lengths, token_limit)}
    order = sorted(range(len(texts)), key=lambda i: (-lengths[i], i))
    groups: Dict[str, List[str]] = {'longest_sample': [texts[i] for i in order[:max(1, int(n_long))]]}
    if token_limit and max(lengths) < token_limit:
        s = texts[order[0]] or 'x'
        while count([s])[0] < token_limit and len(s) < 50_000_000:
            s = s + '\n' + s
        n_at = max(2, 2 * (int(max_batch_tokens) // int(token_limit))) if max_batch_tokens else 4
        groups['at_token_limit'] = [f'{k}\n{s}' for k in range(n_at)]
    elif token_limit:
        out['note'] = 'the sample already contains texts at the token limit'
    enc.encode_texts([texts[i] for i in order[-min(8, len(order)):]])          # warm-up (kernels, allocator)
    for name, g in groups.items():
        with ResourceMonitor() as mon:
            t1 = time.perf_counter()
            enc.encode_texts(g)
            sec = time.perf_counter() - t1
        st = dict(getattr(enc, 'last_stats', {}) or {})
        res = mon.result()
        tok, pad = st.get('n_tokens'), st.get('n_padded_tokens')
        out[name] = {'n_texts': len(g), 'seconds': sec, 'tokens': tok, 'padded_tokens': pad,
                     'max_len_tokens': max(count(g)), 'tokens_per_s': (tok / sec) if tok and sec > 0 else None,
                     'padded_tokens_per_s': (pad / sec) if pad and sec > 0 else None,
                     'texts_per_s': len(g) / sec if sec > 0 else None,
                     'cuda_peak_allocated_bytes': res['cuda_peak_allocated_bytes'],
                     'cuda_peak_reserved_bytes': res['cuda_peak_reserved_bytes']}
    out['status'] = 'done'
    return out


def stage_embed(P: Pilot) -> None:
    if P.done('embed'):
        return
    P.check_time('embed', 600)
    from forecasting.scripts import embed_events as J
    from forecasting.features.encoders import EmbeddingStore, get_spec
    base = _load_yaml(P.a.embed_config)
    cfg = dict(base)
    cfg.update(texts_dir=str(P.out / 'emb_texts'), store_root=str(P.out / 'emb_store'), num_shards=1,
               trace_index=str(P.C.get(P.cfg, 'corpus.index')), trace_ids=str(P.out / 'trace_ids.txt'),
               trace_paths=None, limit_traces=None)
    if P.a.allow_cpu:
        cfg['device'] = 'cpu'
    ec = _dump_yaml(P.cfg_dir / 'embed.yaml', cfg)
    t0 = time.time()
    argv = ['--config', str(ec), '--stage', 'all', '--stop-before-end', str(P.a.stop_before_end)]
    if P.a.allow_cpu:
        argv.append('--allow-cpu')
    with ResourceMonitor() as mon:
        rc = J.main(argv)
    _install_handlers()
    if rc == J.EXIT_INTERRUPTED:
        raise Interrupted('embedding interrupted (time guard / deadline)')
    if rc != 0:
        raise RuntimeError(f'embed_events exited {rc}')
    spec = get_spec(cfg['encoder'], **dict(cfg.get('overrides') or {}))
    store = EmbeddingStore.open(P.out / 'emb_store', spec.encoder_id())
    runs = [read_json(p) for p in sorted((store.path / 'runs').glob('run-*.json'))]
    chunks = [c for r in runs for c in r.get('chunks', [])]
    tok = sum(c.get('tokens') or 0 for c in chunks)
    pad = sum(c.get('padded_tokens') or 0 for c in chunks)
    secs = sum(c.get('seconds') or 0 for c in chunks)
    rows = sum(c.get('rows') or 0 for c in chunks)
    col = read_json(P.out / 'emb_texts' / J.COLLECT_MANIFEST)
    chars = sum(s.get('chars', 0) for s in col['shards'])
    # long texts (D4: shared token limit), with the production encoder settings
    long_rec: Dict[str, Any]
    try:
        P.check_time('embed long-text benchmark', 120)
        texts = [t for i in range(int(cfg['num_shards'])) for _, t in J._read_shard(P.out / 'emb_texts', i, int(cfg['num_shards']))]
        enc = J._encoder(cfg, bool(P.a.allow_cpu))
        tl = time.time()
        if hasattr(enc, 'load_model'):
            enc.load_model()
        long_rec = embed_long_benchmark(enc, texts, int(spec.max_tokens or 0), cfg.get('max_batch_tokens'),
                                        int(P.a.embed_long_n))
        long_rec['model_load_seconds'] = time.time() - tl
        del enc
    except Interrupted:
        raise
    except Exception as exc:  # noqa: BLE001
        long_rec = {'status': 'failed', 'error': repr(exc)}
    # pilot content config = the production content config with the pilot store
    cc = _load_yaml(P.a.content_config)
    c = dict(cc.get('content') or {})
    if c.get('kind') != 'cached':
        raise SystemExit(f'{P.a.content_config}: the pilot needs a cached content config')
    if get_spec(c.get('encoder'), **dict(c.get('overrides') or {})).encoder_id() != spec.encoder_id():
        raise SystemExit('content config and embed config resolve to different encoder ids')
    c['store'] = str(P.out / 'emb_store')
    _dump_yaml(P.cfg_dir / 'content.yaml', {'content': c})
    P.record('embed', {
        'status': 'done', 'seconds': time.time() - t0, 'encoder_id': spec.encoder_id(),
        'token_limit': int(spec.max_tokens or 0), 'resources': mon.result(),
        'collect_seconds': col.get('seconds'), 'collect_read_seconds': col.get('read_seconds'),
        'n_traces': col.get('n_traces'), 'n_events_observed': col.get('n_events_observed'),
        'content_flags': col.get('content_flags'), 'n_unique': col.get('n_unique'), 'unique_chars': chars,
        'embedded_rows': rows, 'embed_seconds': secs, 'tokens': tok, 'padded_tokens': pad,
        'tokens_per_s': tok / secs if secs else None, 'texts_per_s': rows / secs if secs else None,
        'padded_tokens_per_s': pad / secs if secs else None, 'padding_factor': pad / tok if tok else None,
        'chars_per_token': chars / tok if tok and rows == col.get('n_unique') else None,
        'model_load_seconds': max((r.get('model_load_seconds') or 0) for r in runs) if runs else None,
        'peak_gpu_mem_bytes': (max((r.get('peak_gpu_mem_bytes') or 0) for r in runs) or None) if runs else None,
        'gpu_name': next((r.get('gpu_name') for r in runs if r.get('gpu_name')), None),
        'batch_size': cfg.get('batch_size'), 'max_batch_tokens': cfg.get('max_batch_tokens'),
        'long_texts': long_rec, 'chunks': chunks})


# ---------------------------------------------------------------------------- training probes
def _ds_stats(ds) -> Dict[str, Any]:
    cuts = ds.cutoffs_by_uid()
    T = [len(ex.events) for ex in ds.executions]
    return {'executions': len(ds.executions), 'instances': len(ds.instances), 'events': int(sum(T)),
            'sum_T2': int(sum(t * t for t in T)),
            'prefix_events': int(sum(max(c) + 1 for c in cuts.values())) if cuts else 0}


def _file_bytes(p) -> Optional[int]:
    try:
        return os.path.getsize(p)
    except (OSError, TypeError):
        return None


class TrainProbe:
    """Observes one in-process ``scripts.train.main`` call (no change to the trainer).

    * ``torch.optim.optimizer.register_optimizer_step_post_hook``: one (CUDA-synchronized) timestamp per
      optimizer step, any method; optionally sends SIGUSR1 to this process after ``signal_after_steps``
      steps (time-guard measurement);
    * wrappers of ``NeuralForecaster._val_metric`` (validation time + execution-balanced validation BCE),
      ``_score``, ``_save`` (start / end of every checkpoint: epoch boundaries and the time-guard
      checkpoint), ``fit`` (start / end; CUDA peaks of the training loop);
    * ``torch.save``: seconds and bytes of every checkpoint file;
    * ``scripts.train.fit_one``: dataset sizes, wall and process-CPU seconds, peak RSS of every fit.
    Missing attributes (renamed internals) degrade to ``None`` measurements, never to errors."""

    def __init__(self, signal_after_steps: Optional[int] = None):
        self.steps: List[float] = []
        self.saves: List[Dict[str, Any]] = []
        self.torch_saves: List[Dict[str, Any]] = []
        self.val: List[Dict[str, float]] = []
        self.fits: List[Dict[str, Any]] = []
        self.fit_start: Optional[float] = None
        self.fit_end: Optional[float] = None
        self.main_start: Optional[float] = None
        self.fit_cuda: Dict[str, Optional[int]] = {}
        self.signal_after_steps = signal_after_steps
        self.signal_time: Optional[float] = None
        self._patches: List[Tuple[Any, str, Any]] = []
        self._hook = None
        self._val_scores: Optional[List] = None

    def _patch(self, owner, name, make):
        orig = getattr(owner, name, None)
        if orig is None:
            return
        setattr(owner, name, make(orig))
        self._patches.append((owner, name, orig))

    def __enter__(self):
        import numpy as np
        probe = self
        torch = None
        try:
            import torch
            from torch.optim.optimizer import register_optimizer_step_post_hook

            def _step(*_a, **_k):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                probe.steps.append(time.perf_counter())
                if (probe.signal_after_steps and probe.signal_time is None
                        and len(probe.steps) >= probe.signal_after_steps):
                    probe.signal_time = time.perf_counter()
                    os.kill(os.getpid(), signal.SIGUSR1)
            self._hook = register_optimizer_step_post_hook(_step)

            def mk_tsave(orig):
                def save(obj, f, *a, **k):
                    t0 = time.perf_counter()
                    r = orig(obj, f, *a, **k)
                    name = os.path.basename(str(f)) if isinstance(f, (str, os.PathLike)) else type(f).__name__
                    probe.torch_saves.append({'name': name[:-4] if name.endswith('.tmp') else name,
                                              'seconds': time.perf_counter() - t0, 'bytes': _file_bytes(f)})
                    return r
                return save
            self._patch(torch, 'save', mk_tsave)
        except Exception:  # noqa: BLE001
            self._hook = None
        try:
            from forecasting.training.neural import NeuralForecaster as NF
        except Exception:  # noqa: BLE001
            NF = None
        if NF is not None:
            def mk_val(orig):
                def _val_metric(self, val, vg, device):
                    t0 = time.perf_counter()
                    probe._val_scores = []
                    try:
                        m = orig(self, val, vg, device)
                    finally:
                        scores, probe._val_scores = probe._val_scores, None
                    rec = {'start': t0, 'seconds': time.perf_counter() - t0, 'metric': float(m)}
                    try:
                        items = sorted(vg.items())
                        if len(scores) == len(items):
                            tot = 0.0
                            for (u, d), s in zip(items, scores):
                                p = np.clip(np.asarray(s, np.float64), 1e-7, 1 - 1e-7)
                                y = np.asarray(d['y'], np.float64)
                                w = np.asarray(d['w'], np.float64)
                                tot += float((w * -(y * np.log(p) + (1 - y) * np.log(1 - p))).sum())
                            rec['val_loss'] = tot / max(len(items), 1)
                    except Exception:  # noqa: BLE001
                        pass
                    probe.val.append(rec)
                    return m
                return _val_metric

            def mk_score(orig):
                def _score(self, ex, cutoffs, device, **kw):
                    s = orig(self, ex, cutoffs, device, **kw)
                    if probe._val_scores is not None:
                        probe._val_scores.append(s)
                    return s
                return _score

            def mk_save(orig):
                def _save(self, run_dir, epoch, best, bad, history, best_state, opt, in_epoch=None, **kw):
                    t0 = time.perf_counter()
                    try:
                        return orig(self, run_dir, epoch, best, bad, history, best_state, opt, in_epoch=in_epoch, **kw)
                    finally:
                        probe.saves.append({'start': t0, 'end': time.perf_counter(), 'epoch': epoch,
                                            'in_epoch': in_epoch, 'next_batch': kw.get('next_batch')})
                return _save

            def mk_fit(orig):
                def fit(self, train, val):
                    probe.fit_start = time.perf_counter()
                    try:
                        return orig(self, train, val)
                    finally:
                        probe.fit_end = time.perf_counter()
                        if torch is not None and torch.cuda.is_available():
                            torch.cuda.synchronize()
                            probe.fit_cuda = {'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                                              'peak_reserved_bytes': int(torch.cuda.max_memory_reserved())}
                return fit
            self._patch(NF, '_val_metric', mk_val)
            self._patch(NF, '_score', mk_score)
            self._patch(NF, '_save', mk_save)
            self._patch(NF, 'fit', mk_fit)
        from forecasting.scripts import train as T

        def mk_fit_one(orig):
            def fit_one(cls, cfg, d, train, val, *args, **kwargs):
                hwm = reset_peak_rss()
                rec = {'dir': str(d), 'train': _ds_stats(train), 'val': _ds_stats(val),
                       'rss_start_bytes': _status_bytes('VmRSS')}
                c0, t0 = time.process_time(), time.perf_counter()
                rec['start'] = t0
                try:
                    return orig(cls, cfg, d, train, val, *args, **kwargs)
                finally:
                    rec['seconds'] = time.perf_counter() - t0
                    rec['cpu_seconds'] = time.process_time() - c0
                    rec['rss_peak_bytes'] = peak_rss_bytes() if hwm else None
                    probe.fits.append(rec)
            return fit_one
        self._patch(T, 'fit_one', mk_fit_one)
        return self

    def __exit__(self, *exc):
        for owner, name, orig in reversed(self._patches):
            setattr(owner, name, orig)
        self._patches = []
        if self._hook is not None:
            self._hook.remove()
        return False

    def summary(self) -> Dict[str, Any]:
        """Per-epoch train / validation / checkpoint seconds (epoch 0 includes featurization), step
        throughput, startup, checkpoint files, time-guard latency."""
        ends = [s for s in self.saves if s['in_epoch'] is None]
        ep = []
        prev = self.fit_start
        for s in ends:
            lo = prev if prev is not None else -math.inf
            v = next((x for x in self.val if lo <= x['start'] <= s['start']), None)
            t_train_end = v['start'] if v else s['start']
            v_end = (v['start'] + v['seconds']) if v else s['start']
            steps = [t for t in self.steps if lo < t <= t_train_end]
            ep.append({'epoch': s['epoch'], 'seconds': (s['end'] - prev) if prev is not None else None,
                       'train_seconds': (t_train_end - prev) if prev is not None else None,
                       'val_seconds': v['seconds'] if v else 0.0, 'ckpt_seconds': s['end'] - v_end,
                       'ckpt_last_seconds': s['end'] - s['start'],
                       'val_loss': v.get('val_loss') if v else None, 'val_metric': v.get('metric') if v else None,
                       'optimizer_steps': len(steps)})
            prev = s['end']
        st = sorted(self.steps)
        gaps = [b - a for a, b in zip(st, st[1:])]
        first_end = ends[0]['end'] if ends else None
        later = [g for g, s in zip(gaps, st[1:]) if first_end is not None and s > first_end]
        intr = [s for s in self.saves if s['in_epoch'] is not None]
        by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in self.torch_saves:
            by_name[r['name']].append(r)
        return {'epochs': ep, 'n_optimizer_steps': len(st),
                'step_seconds_median': sorted(gaps)[len(gaps) // 2] if gaps else None,
                'step_seconds_mean_after_first_epoch': _mean(later),
                'fit_seconds': (self.fit_end - self.fit_start) if self.fit_start and self.fit_end else None,
                'startup_seconds': (self.fit_start - self.main_start) if self.fit_start and self.main_start else None,
                'first_step_after_fit_start_seconds': (st[0] - self.fit_start) if st and self.fit_start else None,
                'first_step_after_main_start_seconds': (st[0] - self.main_start) if st and self.main_start else None,
                'fit_cuda': self.fit_cuda or None,
                'torch_saves': {k: {'n': len(v), 'seconds_mean': _mean(x['seconds'] for x in v),
                                    'seconds_max': max(x['seconds'] for x in v),
                                    'bytes_max': max((x['bytes'] or 0) for x in v) or None} for k, v in by_name.items()},
                'signal_after_steps': self.signal_after_steps,
                'time_guard': ({'signal_to_checkpoint_seconds': (intr[0]['end'] - self.signal_time),
                                'checkpoint_seconds': intr[0]['end'] - intr[0]['start'],
                                'stopped_at_batch': intr[0].get('next_batch')}
                               if intr and self.signal_time is not None else None),
                'fits': self.fits}


def run_train(P: Pilot, argv: Sequence[str], budget: Optional[float], signal_after_steps: Optional[int] = None,
              gpu_util: bool = True) -> Tuple[int, bool, bool, Dict[str, Any]]:
    """(exit code, budget fired, time guard fired, probe summary incl. resources) of one in-process
    ``train.main`` call."""
    from forecasting.scripts import train as T
    T._Stop.requested = False
    fired = {'v': False}
    timer = None
    if budget:
        def _fire():
            fired['v'] = True
            os.kill(os.getpid(), signal.SIGUSR1)
        timer = threading.Timer(float(budget), _fire)
        timer.daemon = True
    with ResourceMonitor(gpu_util=gpu_util) as mon:
        with TrainProbe(signal_after_steps) as probe:
            probe.main_start = time.perf_counter()
            if timer is not None:
                timer.start()
            try:
                rc = T.main(list(argv))
            finally:
                if timer is not None:
                    timer.cancel()
                _install_handlers()
    planned = probe.signal_time is not None
    guard = bool((T._Stop.requested or _STOP['flag']) and not fired['v'] and not planned)
    T._Stop.requested = False
    if fired['v'] or planned:
        _STOP['flag'], _STOP['signal'] = False, None
    summ = probe.summary()
    summ['resources'] = mon.result()
    return rc, fired['v'], guard, summ


def _check_point(method_file: str, point: Mapping[str, Any], space: Optional[Mapping[str, Any]] = None) -> None:
    """SystemExit unless ``point`` lies in the method's HPO space and matches no ``exclude`` rule (D5)."""
    if space is None:
        space = ((_load_yaml(PKG / 'configs' / f'{method_file}.yaml').get('hpo') or {}).get('space') or {})
    d = dict(space.get('default') or {})
    for k, v in point.items():
        allowed = space.get(k)
        if allowed is None or k in ('default', 'exclude'):
            raise SystemExit(f'{method_file}: {k} is not an HPO dimension of the config')
        if isinstance(allowed, list) and v not in allowed:
            raise SystemExit(f'{method_file}: widest value {k}={v!r} not in the HPO space {allowed}')
        d[k] = v
    try:
        from forecasting.training.hpo import excluded_by
        hit = excluded_by(d, space)
    except ImportError:                                            # older hpo.py: same rule inline
        hit = next((r for r in (space.get('exclude') or []) if all(d.get(a) == b for a, b in r.items())), None)
    if hit:
        raise SystemExit(f'{method_file}: point {dict(point)} is the excluded cell {dict(hit)} (hpo.space.exclude)')


def derived_method_config(P: Pilot, method_file: str, variant: str, epochs: Optional[int],
                          space_default: Optional[Mapping[str, Any]] = None,
                          trainer: Optional[Mapping[str, Any]] = None) -> Path:
    """configs/<method_file>.yaml with ONE trial (the space default, or another allowed point), the
    pilot's epoch count, optional trainer overrides (batch size, validation cadence) and (tests only)
    ``--model-overrides``.  Written to <out>/configs/."""
    y = copy.deepcopy(_load_yaml(PKG / 'configs' / f'{method_file}.yaml'))
    hp = y.setdefault('hpo', {})
    hp['n_trials'] = 1
    if epochs is not None:
        hp['max_epochs'] = int(epochs)
    ov = dict(((P.a.model_overrides or {}).get(method_file)) or {})
    placed = set()
    for sec in ('model', 'trainer'):
        for k, v in ov.items():
            if k in (y.get(sec) or {}):
                y[sec][k] = v
                placed.add(k)
    if set(ov) - placed:
        y.setdefault('model', {}).update({k: v for k, v in ov.items() if k not in placed})
    if trainer:
        y.setdefault('trainer', {}).update(dict(trainer))
    space = hp.get('space') or {}
    if space or space_default:
        _check_point(method_file, dict(space_default or {}), space)
        d = dict(space.get('default') or {})
        d.update({k: v for k, v in ov.items() if k in d})
        d.update(dict(space_default or {}))
        hp['space'] = {'default': d}             # n_trials 1: trial 0 is exactly this point
    return _dump_yaml(P.cfg_dir / f'{method_file}__{variant}.yaml', y)


def _trial_result(run_dir: Path) -> Optional[dict]:
    p = run_dir / 'trials' / '000' / 'result.json'
    return read_json(p) if p.exists() else None


def neural_metrics(rec: Mapping[str, Any]) -> Dict[str, Any]:
    """Throughput, epoch cost, memory and checkpoint figures of one recorded training run (sample
    scale; the projection scales them)."""
    pr = rec.get('probe') or {}
    fits = pr.get('fits') or []
    eps = [e for e in pr.get('epochs') or [] if e.get('train_seconds')]
    out: Dict[str, Any] = {'n_epochs_measured': len(eps), 'steady_state': len(eps) >= 2}
    if fits:
        f0 = fits[0]
        tr, va = f0['train'], f0['val']
        out['train_executions'], out['train_events'] = tr['executions'], tr['events']
        steady = eps[1:] or eps
        if steady:
            trs = _mean(e['train_seconds'] for e in steady)
            vas = [e['val_seconds'] for e in steady if e.get('val_seconds')]
            out.update(train_seconds_per_epoch=trs, val_seconds_per_epoch=_mean(vas),
                       ckpt_seconds_per_epoch=_mean(e.get('ckpt_seconds') or 0.0 for e in steady),
                       train_events_per_s=tr['prefix_events'] / trs if trs else None,
                       train_executions_per_s=tr['executions'] / trs if trs else None,
                       train_instances_per_s=tr['instances'] / trs if trs else None,
                       val_events_per_s=(va['prefix_events'] / _mean(vas)) if vas and va['prefix_events'] else None,
                       val_executions_per_s=(va['executions'] / _mean(vas)) if vas else None)
            if len(eps) >= 2:
                out['first_epoch_extra_seconds'] = max(0.0, eps[0]['train_seconds'] - trs)
        elif pr.get('step_seconds_median'):
            bs = int(rec.get('batch_executions') or 16)
            out['train_executions_per_s'] = bs / pr['step_seconds_median']
            out['train_events_per_s'] = out['train_executions_per_s'] * (tr['prefix_events'] / max(tr['executions'], 1))
            out['from'] = 'optimizer-step timestamps (no completed epoch)'
        out['fit_one_seconds'] = f0.get('seconds')
        out['fit_cpu_seconds'] = f0.get('cpu_seconds')
        out['post_fit_seconds'] = (f0['seconds'] - pr['fit_seconds']) if pr.get('fit_seconds') else None
    inf = rec.get('inference') or {}
    if inf.get('inference_seconds'):
        out['inference_events_per_s'] = inf['n_events_processed'] / inf['inference_seconds']
        out['inference_instances_per_s'] = inf.get('n_instances', 0) / inf['inference_seconds']
        out['per_event_latency_ms'] = inf.get('per_event_latency_ms')
        out['inference_peak_allocated_bytes'] = inf.get('peak_gpu_mem_bytes')
    out['startup_seconds'] = pr.get('startup_seconds')
    out['first_step_after_main_start_seconds'] = pr.get('first_step_after_main_start_seconds')
    fc = pr.get('fit_cuda') or {}
    res = pr.get('resources') or {}
    out.update(train_peak_allocated_bytes=fc.get('peak_allocated_bytes'),
               train_peak_reserved_bytes=fc.get('peak_reserved_bytes'),
               run_peak_allocated_bytes=res.get('cuda_peak_allocated_bytes'),
               run_peak_reserved_bytes=res.get('cuda_peak_reserved_bytes'),
               rss_peak_bytes=res.get('rss_peak_bytes'), gpu_util_mean_pct=res.get('gpu_util_mean_pct'))
    ts = pr.get('torch_saves') or {}
    for k in ('ckpt_last.pt', 'ckpt_best.pt', 'model.pt'):
        if k in ts:
            key = k.replace('.pt', '')
            out[f'{key}_save_seconds'] = ts[k]['seconds_mean']
            out[f'{key}_bytes'] = ts[k]['bytes_max']
    return out


def _train_run(P: Pilot, stage: str, method_file: str, cfgp: Path, run_dir: Path, select: bool,
               budget: Optional[float], manifest: Optional[Path] = None,
               signal_after_steps: Optional[int] = None) -> Dict[str, Any]:
    # The pilot (2026-12-13) measured costs with the former pooled-AUPRC selection pass (every validation instance
    # scored each epoch); it keeps that protocol so its probe stays comparable.  Production runs select on the
    # primary endpoint (fewer validation rows: the pilot's validation cost is an upper bound).
    argv = (['--config', str(cfgp), '--run-dir', str(run_dir), '--n-trials', '1', '--resume',
             '--selection-metric', 'pooled_auprc'] + P.train_data_args(manifest))
    if method_file in CONTENT_AWARE:
        argv += ['--content-config', str(P.cfg_dir / 'content.yaml')]
    if not select:
        argv += ['--trial-index', '0']
    t0 = time.time()
    rc, fired, guard, summ = run_train(P, argv, budget, signal_after_steps, gpu_util=method_file in NEURAL)
    rec: Dict[str, Any] = {'method': method_file, 'config': str(cfgp), 'exit_code': rc,
                           'wall_seconds': time.time() - t0, 'budget_seconds': budget, 'probe': summ,
                           'budget_fired': fired}
    res = _trial_result(run_dir)
    if res:
        fr = res.get('fit_report') or {}
        rec.update(fit_seconds=res.get('fit_seconds'), n_parameters=fr.get('n_parameters'),
                   peak_gpu_mem_bytes=fr.get('peak_gpu_memory_bytes'), history=fr.get('history'),
                   device=fr.get('device'), val_selection_metric=res.get('val_selection_metric'))
    rt = run_dir / 'selected' / 'runtime.json'
    if rt.exists():
        rec['inference'] = read_json(rt)
    if guard:
        write_json(P.meas / f'{stage}.partial.json', rec)
        raise Interrupted(f'time guard during {stage}')
    rec['status'] = 'done' if rc == 0 else ('partial' if fired else 'failed')
    return rec


def _train_stage(P: Pilot, stage: str, method_file: str, variant: str, epochs: Optional[int],
                 budget: Optional[float], widest: Optional[Mapping[str, Any]], select: bool,
                 need: float) -> None:
    if P.done(stage):
        return
    P.check_time(stage, need)
    cfgp = derived_method_config(P, method_file, variant, epochs, widest)
    rec = _train_run(P, stage, method_file, cfgp, P.out / 'runs' / f'{method_file}__{variant}', select, budget)
    rec.update(variant=variant, hpo_point=dict(widest or {'trial': 0}))
    rec['metrics'] = neural_metrics(rec)
    P.record(stage, rec)


def stage_neural(P: Pilot, kind: str) -> None:
    for m in P.methods(NEURAL):
        if kind == 'default':
            _train_stage(P, f'neural_default:{m}', m, 'default', P.a.default_epochs, P.a.budget_default, None,
                         select=True, need=P.a.budget_default)
        else:
            _train_stage(P, f'neural_widest:{m}', m, 'widest', P.a.widest_epochs, P.a.budget_widest, WIDEST[m],
                         select=False, need=P.a.budget_widest)


def stage_classical(P: Pilot) -> None:
    for m in P.methods(CLASSICAL):
        _train_stage(P, f'classical:{m}', m, 'default', None, None, None, select=True,
                     need=P.a.min_classical_seconds)


def stage_evaluate(P: Pilot) -> None:
    if P.done('evaluate'):
        return
    a = P.out / 'runs' / 'prophunter__default' / 'selected'
    b = P.out / 'runs' / 'position_control__default' / 'selected'
    if not ((a / 'test_pred.npz').exists() and (b / 'test_pred.npz').exists()):
        P.record('evaluate', {'status': 'skipped', 'reason': 'prophunter or position_control predictions missing'})
        return
    P.check_time('evaluate', 420)
    from forecasting.scripts import evaluate as EV
    argv = P.data_args() + ['--cache-dir', str(P.out / 'cache'), '--split-manifest', str(P.eval_manifest_path()),
                            '--val-pred', str(a / 'val_pred.npz'), '--test-pred', str(a / 'test_pred.npz'),
                            '--reference-val-pred', str(b / 'val_pred.npz'),
                            '--reference-test-pred', str(b / 'test_pred.npz'), '--reference-name', 'position_control',
                            '--out', str(P.out / 'evaluate' / 'report_prophunter.json')]
    with ResourceMonitor() as mon:
        try:
            EV.main(argv)
            status = 'done'
        except SystemExit as exc:          # argparse of an older/newer evaluate.py
            status = f'failed: SystemExit {exc.code}'
    _install_handlers()
    import numpy as np
    with np.load(a / 'test_pred.npz', allow_pickle=False) as z:
        n_test = int(len(z['score']))
        last: Dict[str, int] = {}
        for u, c in zip(z['uid'].tolist(), z['cutoff'].tolist()):
            last[u] = max(last.get(u, -1), int(c))
    res = mon.result()
    P.record('evaluate', {'status': status, 'seconds': res['wall_seconds'], 'resources': res,
                          'n_test_instances': n_test, 'n_test_executions': len(last),
                          'test_prefix_events': int(sum(v + 1 for v in last.values())),
                          'n_boot': int((P.C.get(P.cfg, 'evaluation') or {}).get('n_boot', 2000)),
                          'report_blocks': _report_blocks(P.out / 'evaluate' / 'report_prophunter.json')})


def _report_blocks(p: Path) -> Optional[List[str]]:
    """Top-level blocks of the evaluated report (which blocks the timing includes)."""
    try:
        return sorted(read_json(p))
    except Exception:  # noqa: BLE001
        return None


def _load_seconds(paths: Sequence[Path]) -> Dict[str, Any]:
    """torch.load seconds and size of checkpoint files (map_location = the training device)."""
    out: Dict[str, Any] = {}
    try:
        import torch
    except Exception:  # noqa: BLE001
        return out
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for p in paths:
        if not p.exists():
            continue
        t0 = time.perf_counter()
        obj = torch.load(p, map_location=dev, weights_only=False)
        if dev == 'cuda':
            torch.cuda.synchronize()
        out[p.name] = {'load_seconds': time.perf_counter() - t0, 'bytes': _file_bytes(p)}
        del obj
    return out


def stage_checkpoint(P: Pilot) -> None:
    """Checkpoint save / load cost and the time-guard path, per neural method, on the small manifest:
    (1) torch.load of the default run's ckpt_last / ckpt_best / model files; (2) one epoch with SIGUSR1
    sent after half of the epoch's optimizer steps -> signal-to-checkpoint latency, exit 99; (3) the same
    command again -> resume cost (call to first optimizer step) and completion."""
    for m in P.methods(NEURAL):
        st = f'checkpoint:{m}'
        if P.done(st):
            continue
        P.check_time(st, P.a.budget_checkpoint)
        tdir = P.out / 'runs' / f'{m}__default' / 'trials' / '000'
        loads = _load_seconds([tdir / 'ckpt' / 'ckpt_last.pt', tdir / 'ckpt' / 'ckpt_best.pt',
                               tdir / 'model' / 'model.pt'])
        small = P.small_manifest_path()
        n_train = int(read_json(small)['pilot_small']['n_train'])
        bs = default_batch(P, m)
        k = max(1, (n_train // max(bs, 1)) // 2)
        cfgp = derived_method_config(P, m, 'guard', 1)
        run_dir = P.out / 'runs' / f'{m}__guard'
        t0 = time.time()
        r1 = _train_run(P, st, m, cfgp, run_dir, False, P.a.budget_checkpoint / 2, small, signal_after_steps=k)
        r2 = None
        if r1['exit_code'] == EXIT_INTERRUPTED and not r1['budget_fired']:
            r2 = _train_run(P, st, m, cfgp, run_dir, False, P.a.budget_checkpoint / 2, small)
        tg = (r1['probe'] or {}).get('time_guard') or {}
        rec = {'status': 'done' if (r2 and r2['status'] == 'done' and tg) else 'partial',
               'method': m, 'seconds': time.time() - t0, 'loads': loads, 'signal_after_steps': k,
               'interrupted_exit_code': r1['exit_code'], 'resumed_exit_code': r2['exit_code'] if r2 else None,
               'signal_to_checkpoint_seconds': tg.get('signal_to_checkpoint_seconds'),
               'interrupt_checkpoint_seconds': tg.get('checkpoint_seconds'),
               'interrupt_checkpoint_bytes': ((r1['probe'] or {}).get('torch_saves') or {}).get('ckpt_last.pt', {}).get('bytes_max'),
               'fresh_first_step_seconds': (r1['probe'] or {}).get('first_step_after_main_start_seconds'),
               'resume_first_step_seconds': (r2['probe'] or {}).get('first_step_after_main_start_seconds') if r2 else None,
               'resume_startup_seconds': (r2['probe'] or {}).get('startup_seconds') if r2 else None,
               'runs': {'interrupted': r1, 'resumed': r2}}
        P.record(st, rec)


def stage_batching(P: Pilot) -> None:
    """Two epochs (no in-fit validation) per batch size on the SAME small training subset."""
    small = None
    for m in P.methods(NEURAL):
        for b in _batch_sizes(P.a):
            st = f'batching:{m}:b{b}'
            if P.done(st):
                continue
            P.check_time(st, P.a.budget_batching)
            small = small or P.small_manifest_path()
            cfgp = derived_method_config(P, m, f'b{b}', 2, trainer={BATCH_KNOB: int(b), 'val_every': 10 ** 6})
            rec = _train_run(P, st, m, cfgp, P.out / 'runs' / f'{m}__b{b}', False, P.a.budget_batching, small)
            rec.update(batch_executions=int(b), variant=f'b{b}')
            rec['metrics'] = neural_metrics(rec)
            P.record(st, rec)


def batching_table(P: Pilot, m: str) -> List[Dict[str, Any]]:
    """Per batch size: throughput, peak memory, scaling efficiency relative to the configured default."""
    rows = []
    for p in sorted(P.meas.glob(f'batching:{m}:b*.json')):
        r = read_json(p)
        x = r.get('metrics') or {}
        rows.append({'batch_executions': r.get('batch_executions'), 'status': r.get('status'),
                     'train_events_per_s': x.get('train_events_per_s'),
                     'train_executions_per_s': x.get('train_executions_per_s'),
                     'train_seconds_per_epoch': x.get('train_seconds_per_epoch'),
                     'peak_allocated_bytes': x.get('train_peak_allocated_bytes'),
                     'peak_reserved_bytes': x.get('train_peak_reserved_bytes'),
                     'rss_peak_bytes': x.get('rss_peak_bytes'), 'gpu_util_mean_pct': x.get('gpu_util_mean_pct')})
    rows.sort(key=lambda r: r['batch_executions'] or 0)
    d = default_batch(P, m)
    ref = next((r for r in rows if r['batch_executions'] == d), None)
    for r in rows:
        r['is_default'] = r['batch_executions'] == d
        if ref and ref.get('train_events_per_s') and r.get('train_events_per_s'):
            r['throughput_vs_default'] = r['train_events_per_s'] / ref['train_events_per_s']
            r['scaling_efficiency'] = r['throughput_vs_default'] / (r['batch_executions'] / d)
        if ref and ref.get('peak_allocated_bytes') and r.get('peak_allocated_bytes'):
            r['memory_vs_default'] = r['peak_allocated_bytes'] / ref['peak_allocated_bytes']
    return rows


# ============================================================================ projection: DeltaAI facts
#: DeltaAI facts (read-only checks 2026-12-03; docs/COMPUTE.md sec. 1).  PriorityFlags=MAX_TRES, so a
#: job's billing is the MAXIMUM of its weighted TRES: ghx4 CPU=13.888888, Mem=9.06195/GiB, GPU=1000
#: (ghx4-interactive doubled).  One GPU = 1000 = 72 CPUs = 110.35 GiB: a 1-GPU job with <= 72 CPUs and
#: <= 110 GiB bills 1000 (1 SU per hour on ghx4, 2 on ghx4-interactive).  Charge (SU) = billing x
#: elapsed_s / 1000 / 3600 (/sw/user/scripts/jobcharge).  Jobs without a GPU are rejected.
DELTA: Dict[str, Any] = {
    'su_per_hour': {'ghx4': 1.0, 'ghx4-interactive': 2.0},
    'alloc_cpus': 72, 'alloc_mem_gb': 110.0, 'mem_headroom': 0.9, 'gpu_mem_gb': 120.0,
    'balance_su': 788.0, 'deposited_su': 1749.0, 'balance_date': '2026-12-03',
}


def pool_k(cores: float, mem_gb: float) -> int:
    """Concurrent CPU tasks in one 1-GPU allocation (<= 72 cores, <= 90% of 110 GB)."""
    by_cpu = int(DELTA['alloc_cpus'] // max(1, int(math.ceil(cores))))
    by_mem = int((DELTA['alloc_mem_gb'] * DELTA['mem_headroom']) // max(float(mem_gb), 1e-9))
    return max(1, min(by_cpu, by_mem))


def pool_hours(walls: Sequence[float], k: int, upper: bool) -> float:
    """Allocation hours of a pool of tasks run k at a time (list scheduling, Graham 1969):
    lower bound max(sum/k, max), upper bound sum/k + max."""
    walls = [w for w in walls if w > 0]
    if not walls:
        return 0.0
    s, mx = sum(walls) / k, max(walls)
    return s + mx if upper else max(s, mx)


# ============================================================================ projection: units
#: Unit-cost ASSUMPTIONS (docs/COMPUTE.md sec. 3.1), each (low, high); replaced by the pilot (sec. 5).
ASSUMED_UNITS: Dict[str, Any] = {
    'source': 'estimate (docs/COMPUTE.md sec. 3.1, no GPU measurement)',
    # GPU: wall-hours on one GH200 per epoch of the full primary training split (all conditions, D2) incl.
    # the perturbed-only validation pass (D3) and the epoch checkpoint, default (trial 0) configuration
    'epoch_hours': {'rgcn': (0.5 / 60, 2 / 60), 'dygformer': (1 / 60, 3 / 60), 'prophunter': (0.5 / 60, 2.5 / 60)},
    'widest_factor': {'rgcn': (1.5, 4.0), 'dygformer': (1.5, 4.0), 'prophunter': (1.5, 4.0)},
    'epochs_per_run': (15, 30),
    # GPU: per run, data load + featurization + post-fit validation scoring + selection inference (x2)
    'run_overhead_hours': {'rgcn': (2 / 60, 15 / 60), 'dygformer': (2 / 60, 15 / 60), 'prophunter': (2 / 60, 15 / 60)},
    # CPU: wall-hours per classical fit (fit + validation scoring) on the full primary split, 4 cores each
    'fit_hours': {'position_control': (0.01, 0.1), 'structural': (0.02, 0.2), 'telemetry_xgb': (0.05, 0.5),
                  'telemetry_xgb_notime': (0.05, 0.5), 'xgboost': (0.1, 1.0), 'xgboost_content': (0.1, 1.0),
                  'independent_cascade': (0.08, 0.8), 'independent_cascade_content': (0.08, 0.8)},
    'fit_cores': 4,
    'fit_rss_gb': (4.0, 12.0),                   # peak host RSS of one classical train.py process (full corpus)
    'infer_fraction': (0.1, 0.5),                # selection inference (val + test) / fit wall, classical
    # one evaluate.py report, 2,000 bootstrap replicates, every block (primary, operational, landmark /
    # position, within-LEP, joint LEP x position, headline, LEP-oracle diagnostic), single thread:
    # measured 6.9 s for 33k rows x 100 replicates -> x (262k / 33k test rows) x 20 = ~18 min
    'eval_report_hours': (5 / 60, 25 / 60),
    'eval_cores': 1,
    'eval_rss_gb': (2.0, 8.0),
    # Qwen3-0.6B bf16, FLOP model at the 8,192-token limit (D4): 1.09 GFLOP/token -> 106k-349k tokens/s
    'embed_tokens_per_s': (106e3, 349e3),        # docs/ENCODERS.md sec. 7
    # texts at the limit: + ~1.9 GFLOP/token of attention (~2.6x slower per token); their token share
    'embed_tokens_per_s_long': (41e3, 41e3),
    'embed_long_token_share': (0.01, 0.05),      # sample: 0.86% of unique tokens in texts > 4,096 tokens
    'unique_tokens': (72e6, 129e6),              # primary + sender view at 8,192 tokens, docs/ENCODERS.md sec. 7
    'embed_model_load_hours': (1 / 60, 5 / 60),
    'embed_collect_hours': (11 / 60, 26 / 60),   # CPU / I/O, one process
    'cache_build_hours': (1.0, 2.0),             # CPU, one process
    'splits_hours': (0.05, 0.25),                # CPU, one process, one split seed, every setting
    'confound_audit_hours': (0.5, 2.0),          # CPU, one process
    'benign_export_hours': (0.1, 1.0),           # CPU, one process (ESTIMATE "minutes"; 1 h walltime)
    'split_local_labels_hours': (1.0, 4.0),      # CPU, one process per manifest (labels workstream)
    'pilot_hours': (2.0, 2.0),
    'pilot_partition': 'ghx4-interactive',
}

#: Approved search protocol (training/hpo.py; 2026-12-03).  Run counts are READ FROM THE CONFIGS
#: (hpo.n_trials) by ``run_plan``; these constants are the expectation the projection checks.
PROTOCOL = {'neural_trials': 8, 'classical_trials': 20, 'refit_seeds': (1, 2, 3, 4)}
N_REFIT_SEEDS = len(PROTOCOL['refit_seeds'])
#: essential ablations at the selected configuration (one training seed each)
ESSENTIAL_ABLATIONS: Dict[str, Any] = {'prophunter': 'all', 'rgcn': ['no_content', 'no_temporal_scalars'],
                                       'dygformer': ['no_content', 'no_time_encoding', 'no_temporal_scalars'],
                                       'xgboost_content': 'all'}
#: PROPOSED minimal set of ablations that get the 4 refit seeds (decision with the author after the
#: pilot): one per component claim -- PropHunter memory, all temporal information, content; and the
#: content ablation of each competitor (the cross-method content claim).
PROPOSED_SEEDED_ABLATIONS = {'prophunter': ['no_memory', 'no_temporal_information', 'no_content'],
                             'rgcn': ['no_content'], 'dygformer': ['no_content']}
LEARNED_CLASSICAL = ('structural', 'telemetry_xgb', 'xgboost', 'xgboost_content', 'independent_cascade',
                     'independent_cascade_content')
#: classical configs whose fit depends on the seed (structural and the content-free IC are deterministic)
SEEDED_CLASSICAL = ('telemetry_xgb', 'xgboost', 'xgboost_content', 'independent_cascade_content', 'position_control')


def _method_plan(name: str, cfg_dir: Path) -> Dict[str, Any]:
    """Trials and ablations of one method config, as scripts/train.py reads them (hpo.n_trials,
    1 without a space; ablations of the main file + configs/<method>_ablations/*.yaml)."""
    y = _load_yaml(cfg_dir / f'{name}.yaml')
    hp = y.get('hpo') or {}
    n = int(hp.get('n_trials', PROTOCOL['classical_trials'])) if hp.get('space') else 1
    abl = list((y.get('ablations') or {}).keys())
    adir = cfg_dir / f'{y.get("method", name)}_ablations'
    if adir.is_dir():
        for f in sorted(adir.glob('*.yaml')):
            a = _load_yaml(f)
            if 'ablation' in a and a['ablation'] not in abl:
                abl.append(a['ablation'])
    return {'n_trials': n, 'ablations': abl}


def run_plan(cfg_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Run counts of the essential matrix, from the method configs (the same numbers launch.sh uses)."""
    cfg_dir = Path(cfg_dir or PKG / 'configs')
    m = {k: _method_plan(k, cfg_dir) for k in NEURAL + CLASSICAL + ('telemetry_xgb_notime',)}
    ess = {}
    for k, v in ESSENTIAL_ABLATIONS.items():
        names = m[k]['ablations'] if v == 'all' else list(v)
        missing = [a for a in names if a not in m[k]['ablations']]
        if missing:
            raise SystemExit(f'{k}: essential ablations {missing} not in the config')
        ess[k] = names
    warn = []
    for k in NEURAL:
        if m[k]['n_trials'] != PROTOCOL['neural_trials']:
            warn.append(f'{k}: hpo.n_trials {m[k]["n_trials"]} != protocol {PROTOCOL["neural_trials"]}')
    for k in LEARNED_CLASSICAL:
        if m[k]['n_trials'] != PROTOCOL['classical_trials']:
            warn.append(f'{k}: hpo.n_trials {m[k]["n_trials"]} != protocol {PROTOCOL["classical_trials"]}')
    return {'methods': m, 'essential_ablations': ess, 'warnings': warn,
            'other_ablations': {k: [a for a in m[k]['ablations'] if a not in ess.get(k, [])]
                                for k in NEURAL + LEARNED_CLASSICAL}}


def size_factors(stats: Mapping[str, Any]) -> Dict[str, Tuple[float, str]]:
    """Training events of each setting relative to the primary in-distribution split (analytic,
    fractions 0.6 / 0.2 / 0.2 of groups; exact values come from the pilot's split manifests)."""
    by = stats['by']
    N = float(stats['n_events']) or 1.0
    share = lambda k, v: by.get(k, {}).get(v, {}).get('events', 0) / N  # noqa: E731
    fam = sorted(by.get('family', {}))
    top = sorted(by.get('topology', {}))
    lep = sorted(v for v in by.get('lep', {}) if v != 'benign')
    pert = share('condition', 'perturbed')
    out: Dict[str, Tuple[float, str]] = {'in_distribution': (1.0, 'definition')}
    out['heldout_family'] = (sum(0.75 * (1 - share('family', f)) / 0.6 for f in fam), f'{len(fam)} values, 0.75(1-s_F)/0.6 each')
    out['heldout_topology_strict'] = (sum(1 - share('topology', t) for t in top), f'{len(top)} values, (1-s_T) each')
    out['heldout_lep_strict'] = (sum(1 - share('lep', v) for v in lep), f'{len(lep)} values, (1-s_k) each')
    out['heldout_lep_coverage'] = (sum(1 - share('lep', v) for v in lep), f'{len(lep)} values, (1-s_k) each')
    out['campaign_settings'] = (2 * 3 * 0.5, 'ASSUMED 3 campaigns x 2 settings x 0.5 (strata table not built)')
    out['m3'] = (pert, 'perturbed share of events')
    out['train_condition_perturbed'] = (pert, 'perturbed share of events')
    out['handoff_level'] = (1.0, 'upper bound: same event stream, fewer cutoffs')
    return out


# ============================================================================ projection: rows
def budget_rows(units: Mapping[str, Any], stats: Mapping[str, Any],
                sizes: Optional[Mapping[str, Tuple[float, str]]] = None,
                plan: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """The compute budget of docs/COMPUTE.md sec. 3 as rows.  Every row has ONE resource class:
    ``GPU-h`` (work that needs a GPU: neural training / inference, embedding, the pilot) or ``CPU-h``
    (CPU core-hours reserved: wall-hours x cores per task), never both; and the DeltaAI charge ``su``
    of the row under the packing plan (CPU work rides in 1-GPU ghx4 allocations of <= 72 cores /
    110 GB at 1 SU/h).  ``low`` / ``high`` repeat the row's own resource."""
    sizes = dict(sizes or size_factors(stats))
    plan = plan or run_plan()
    PM = plan['methods']
    E = units['epochs_per_run']
    rate = DELTA['su_per_hour']
    rows: List[Dict[str, Any]] = []

    def add(row_id, item, cls, resource, count, lo, hi, su_lo, su_hi, packing, arithmetic='',
            recommended=False, partition='ghx4'):
        rows.append({'id': row_id, 'item': item, 'class': cls, 'recommended': bool(recommended),
                     'resource': resource, 'count': count, 'low': float(lo), 'high': float(hi),
                     'gpu_h': [float(lo), float(hi)] if resource == 'GPU-h' else [0.0, 0.0],
                     'cpu_h': [float(lo), float(hi)] if resource == 'CPU-h' else [0.0, 0.0],
                     'su': [float(su_lo), float(su_hi)], 'partition': partition, 'packing': packing,
                     'arithmetic': arithmetic})

    def run_h(m: str, i: int, mix: bool) -> float:
        """GPU-hours of one neural run on the full primary split (i = 0 low, 1 high).  mix: the run's
        configuration is a random draw of the space (high end: between the default and the widest)."""
        e = units['epoch_hours'][m][i]
        if mix and i == 1:
            e *= (1 + units['widest_factor'][m][1]) / 2
        return e * E[i] + units['run_overhead_hours'][m][i]

    def neural(prefix, item, cls, runs: Mapping[str, Sequence[Tuple[int, bool]]], s: float, rec=False, note=''):
        """runs: method -> [(count, mix)]; one GPU row per method."""
        for m in NEURAL:
            spec = [(n, mix) for n, mix in runs.get(m, ()) if n]
            if not spec:
                continue
            lo = s * sum(n * run_h(m, 0, mix) for n, mix in spec)
            hi = s * sum(n * run_h(m, 1, mix) for n, mix in spec)
            n_tot = sum(n for n, _ in spec)
            ar = (f'{n_tot} runs x {s:.2f} x (epochs {E[0]}-{E[1]} x epoch {units["epoch_hours"][m][0] * 60:.2f}-'
                  f'{units["epoch_hours"][m][1] * 60:.2f} min' + (f' x mix <= (1+{units["widest_factor"][m][1]:.2f})/2'
                                                                 if any(x for _, x in spec) else '')
                  + f' + overhead {units["run_overhead_hours"][m][0] * 60:.0f}-{units["run_overhead_hours"][m][1] * 60:.0f} min)')
            add(f'{prefix}:{m}', f'{item} -- {m}', cls, 'GPU-h', f'{n_tot:g} runs' + (f' x {s:.2f}' if s != 1 else ''),
                lo, hi, lo * rate['ghx4'], hi * rate['ghx4'], '1 run per GPU, ghx4 (1 SU/GPU-h)', ar + note, rec)

    def classical_pool(row_id, item, cls, fits: Mapping[str, float], s: float, rec=False, mult=(1.0, 1.0), note=''):
        """fits: config -> number of fits (wall = fit_hours x s x mult); packed k per allocation."""
        c = units['fit_cores']
        k = (pool_k(c, units['fit_rss_gb'][0]), pool_k(c, units['fit_rss_gb'][1]))
        w = [[], []]
        for m, n in fits.items():
            for i in (0, 1):
                w[i] += [units['fit_hours'][m][i] * s * mult[i]] * int(round(n))
        cpu = [sum(w[i]) * c for i in (0, 1)]
        su = [pool_hours(w[0], k[0], False) * rate['ghx4'], pool_hours(w[1], k[1], True) * rate['ghx4']]
        n_fits = sum(int(round(n)) for n in fits.values())
        add(row_id, item, cls, 'CPU-h', f'{n_fits} fits' + (f' x {s:.2f}' if s != 1 else ''), cpu[0], cpu[1],
            su[0], su[1], f'pool: {k[1]}-{k[0]} fits x {c} cores per 1-GPU ghx4 allocation (<= 72 cores, '
            f'<= {DELTA["alloc_mem_gb"] * DELTA["mem_headroom"]:.0f} GB at {units["fit_rss_gb"][0]:.0f}-'
            f'{units["fit_rss_gb"][1]:.0f} GB each)',
            ', '.join(f'{m} {n:g}' for m, n in fits.items()) + f'; CPU-h = sum(wall) x {c} cores; '
            'SU = pool makespan (list scheduling)' + note, rec)

    def evaluation(row_id, item, cls, n_reports: int, s: float, rec=False):
        c = units['eval_cores']
        k = (pool_k(c, units['eval_rss_gb'][0]), pool_k(c, units['eval_rss_gb'][1]))
        w = [[units['eval_report_hours'][i] * max(s, 1.0)] * n_reports for i in (0, 1)]
        add(row_id, item, cls, 'CPU-h', f'{n_reports} reports' + (f' x {max(s, 1.0):.2f}' if s > 1 else ''),
            sum(w[0]) * c, sum(w[1]) * c, pool_hours(w[0], k[0], False), pool_hours(w[1], k[1], True),
            f'pool: {k[1]}-{k[0]} reports x {c} core per 1-GPU ghx4 allocation',
            f'{n_reports} x {units["eval_report_hours"][0] * 60:.0f}-{units["eval_report_hours"][1] * 60:.0f} min', rec)

    def single(row_id, item, cls, key, count, cores=1, partition='ghx4', rec=False, note=''):
        lo, hi = units[key]
        add(row_id, item, cls, 'CPU-h', count, lo * cores, hi * cores, lo * rate[partition], hi * rate[partition],
            f'its own 1-GPU allocation ({partition}) or the CPU-stages allocation', note, rec, partition)

    nt = {m: PM[m]['n_trials'] for m in PM}
    ess_abl = plan['essential_ablations']
    seeds = N_REFIT_SEEDS
    # ------------------------------------------------------------------ ESSENTIAL: infrastructure
    single('benign_export', 'benign pseudo-target export (labels; D2 training on all conditions needs it)',
           'ESSENTIAL', 'benign_export_hours', '1 process')
    single('confound_audit', 'confound audit (strata table, audit, split feasibility)', 'ESSENTIAL',
           'confound_audit_hours', '1 process')
    single('cache', 'dataset cache (26,956 executions)', 'ESSENTIAL', 'cache_build_hours', '1 process')
    single('splits', 'split manifests (seed 0, every configured setting)', 'ESSENTIAL', 'splits_hours', '1 process')
    tl, th = units['unique_tokens']
    rl, rh = units['embed_tokens_per_s']
    rll = min(units.get('embed_tokens_per_s_long', units['embed_tokens_per_s'])[0], rl)
    s_long = units.get('embed_long_token_share', (0.0, 0.0))[1]
    slow = 1 + s_long * (rl / rll - 1)            # high end: the long-text share at the long-text rate
    ml, mh = units['embed_model_load_hours']
    single('embed_collect', 'embedding: collect unique texts (CPU, I/O bound)', 'ESSENTIAL', 'embed_collect_hours',
           '1 process')
    e_lo, e_hi = tl / rh / 3600 + ml, th / rl / 3600 * slow + mh
    add('embed', 'embedding generation (default encoder, token limit 8,192)', 'ESSENTIAL', 'GPU-h',
        f'{tl / 1e6:.0f}-{th / 1e6:.0f}M unique tokens', e_lo, e_hi, e_lo * rate['ghx4'], e_hi * rate['ghx4'],
        'ghx4 (can share the CPU-stages allocation: its GPU is otherwise idle)',
        f'U / rate x long-text factor + load: {tl / 1e6:.0f}M / {rh / 1e3:.0f}k tok/s ... {th / 1e6:.0f}M / '
        f'{rl / 1e3:.0f}k tok/s x (1 + {s_long:.2f} x ({rl / 1e3:.0f}k / {rll / 1e3:.0f}k - 1)) '
        f'+ {ml * 60:.0f}-{mh * 60:.0f} min load')
    pl, ph = units['pilot_hours']
    pp = units.get('pilot_partition', 'ghx4-interactive')
    add('pilot', 'GPU timing pilot (this script; includes its own small CPU stages)', 'ESSENTIAL', 'GPU-h',
        '1 allocation', pl, ph, pl * rate[pp], ph * rate[pp], f'one {pp} allocation, 72 CPUs, 110 GB', '', False, pp)
    # ------------------------------------------------------------------ ESSENTIAL: primary setting
    neural('primary_hpo', f'primary HPO ({"/".join(str(nt[m]) for m in NEURAL)} trials: default + seeded draws)',
           'ESSENTIAL', {m: [(1, False), (nt[m] - 1, True)] for m in NEURAL}, 1.0)
    neural('primary_seeds', f'primary training seeds ({seeds} refits of the selected trial)', 'ESSENTIAL',
           {m: [(seeds, True)] for m in NEURAL}, 1.0)
    neural('primary_ablations', 'primary ablations at the selected configuration (1 seed each)', 'ESSENTIAL',
           {m: [(len(ess_abl.get(m, [])), True)] for m in NEURAL}, 1.0)
    classical_pool('primary_classical_hpo', 'primary classical HPO (20 trials each; position control 1)', 'ESSENTIAL',
                   dict({m: nt[m] for m in LEARNED_CLASSICAL}, position_control=nt['position_control']), 1.0)
    infer = units['infer_fraction']
    refit_fits = dict({m: seeds for m in SEEDED_CLASSICAL})
    refit_fits['xgboost_content'] = refit_fits.get('xgboost_content', 0) + len(ess_abl.get('xgboost_content', []))
    classical_pool('primary_classical_refits', f'primary classical refits: {seeds} seeds of the stochastic configs + '
                   f'{len(ess_abl.get("xgboost_content", []))} XGBoost group ablations', 'ESSENTIAL', refit_fits, 1.0,
                   mult=(1 + 2 * infer[0], 1 + 2 * infer[1]),
                   note=f'; each fit + 2 x selection inference ({infer[0]:.1f}-{infer[1]:.1f} x fit)')
    n_reports = (len(NEURAL) + len(LEARNED_CLASSICAL) + 1 + seeds * (len(NEURAL) + len(SEEDED_CLASSICAL))
                 + sum(len(ess_abl.get(m, [])) for m in NEURAL) + len(ess_abl.get('xgboost_content', [])))
    evaluation('eval_primary', 'evaluation: primary (perturbed-only) + operational + landmark / position + '
               'within-LEP + joint LEP x position (one evaluate.py report each)', 'ESSENTIAL', n_reports, 1.0)
    # ------------------------------------------------------------------ OPTIONAL
    other = plan['other_ablations']
    neural('opt_seeded_ablations', f'seeds for the proposed minimal ablation set ({seeds} each: '
           + '; '.join(f'{m} {",".join(v)}' for m, v in PROPOSED_SEEDED_ABLATIONS.items()) + ')', 'OPTIONAL',
           {m: [(seeds * len(v), True)] for m, v in PROPOSED_SEEDED_ABLATIONS.items()}, 1.0, rec=True)
    evaluation('opt_seeded_ablations_eval', 'evaluation of the seeded ablations', 'OPTIONAL',
               seeds * sum(len(v) for v in PROPOSED_SEEDED_ABLATIONS.values()), 1.0, rec=True)
    neural('opt_ablation_seeds_rest', f'seeds for every other essential ablation ({seeds} each)', 'OPTIONAL',
           {m: [(seeds * (len(ess_abl.get(m, [])) - len(PROPOSED_SEEDED_ABLATIONS.get(m, []))), True)] for m in NEURAL}, 1.0)
    neural('opt_ablations', 'other neural ablations (1 seed each)', 'OPTIONAL',
           {m: [(len(other.get(m, [])), True)] for m in NEURAL}, 1.0)
    classical_pool('opt_classical_ablations', 'other classical ablations', 'OPTIONAL',
                   {m: len(other.get(m, [])) for m in LEARNED_CLASSICAL if other.get(m) and m != 'xgboost_content'}, 1.0,
                   mult=(1 + 2 * infer[0], 1 + 2 * infer[1]))
    evaluation('opt_eval_benign_replicates', 'benign template-selection replicates (evaluation-time relabelling, 5 x 10)',
               'OPTIONAL', 50, 1.0)
    cl_setting = dict({m: nt[m] for m in LEARNED_CLASSICAL}, position_control=nt['position_control'])
    for key, item, rec in (('heldout_lep_strict', 'generalization: held-out LEP, strict', True),
                           ('m3', 'secondary target M3', True),
                           ('heldout_lep_coverage', 'generalization: held-out LEP, coverage', False),
                           ('heldout_family', 'generalization: held-out family', False),
                           ('heldout_topology_strict', 'generalization: held-out topology, strict', False),
                           ('campaign_settings', 'generalization: within-campaign + campaign-held-out', False),
                           ('handoff_level', 'handoff-level setting', False)):
        s, why = sizes[key]
        neural(f'opt_{key}', f'{item} (HPO + {seeds} seeds)', 'OPTIONAL',
               {m: [(1, False), (nt[m] - 1, True), (seeds, True)] for m in NEURAL}, s, rec, f'; size factor: {why}')
        classical_pool(f'opt_{key}_classical', f'{item} -- classical HPO + seeds', 'OPTIONAL',
                       {m: cl_setting[m] + (seeds if m in SEEDED_CLASSICAL else 0) for m in cl_setting}, s, rec)
        evaluation(f'opt_{key}_eval', f'{item} -- evaluation', 'OPTIONAL',
                   len(NEURAL) + len(LEARNED_CLASSICAL) + 1 + seeds * (len(NEURAL) + len(SEEDED_CLASSICAL)), s, rec)
    # sensitivities that change training labels / inputs: refit at the primary selected configuration
    for key, item, n_var, s in (('onset_boundary', 'onset boundary (checkpoint_event / checkpoint_cutoff)', 2, 1.0),
                                ('robust_incomplete', 'robust incomplete-evidence negatives', 1, 1.0),
                                ('sender_view', 'handoff sender view (own cache)', 1, 1.0),
                                ('split_local', 'split-local calibration (train_units)', 1, 1.0),
                                ('train_perturbed', 'train-condition perturbed', 1, sizes['train_condition_perturbed'][0]),
                                ('encoder', 'encoder sensitivity (gte embeddings), content-aware', 1, 1.0)):
        neural(f'sens_{key}', f'sensitivity: {item}, refit', 'OPTIONAL', {m: [(n_var, True)] for m in NEURAL}, s,
               note='; no re-tuning (selected primary configuration), one seed (D-C3)')
        cls_runs = ({m: n_var for m in CONTENT_AWARE - set(NEURAL)} if key == 'encoder'
                    else dict({m: n_var for m in LEARNED_CLASSICAL}, position_control=n_var))
        classical_pool(f'sens_{key}_classical', f'sensitivity: {item}, refit -- classical', 'OPTIONAL', cls_runs, s)
    classical_pool('sens_timing_free', 'sensitivity: timing-free telemetry config (HPO 20)', 'OPTIONAL',
                   {'telemetry_xgb_notime': nt['telemetry_xgb_notime']}, 1.0)
    single('sens_split_local_labels', 'split-local calibration label job (labels workstream)', 'OPTIONAL',
           'split_local_labels_hours', '1 job per manifest')
    neural('opt_split_seeds', 'repeated split seeds 1 and 2 (primary protocol without ablations)', 'OPTIONAL',
           {m: [(2, False), (2 * (nt[m] - 1), True), (2 * seeds, True)] for m in NEURAL}, 1.0)
    classical_pool('opt_split_seeds_classical', 'repeated split seeds 1 and 2 -- classical', 'OPTIONAL',
                   {m: 2 * (cl_setting[m] + (seeds if m in SEEDED_CLASSICAL else 0)) for m in cl_setting}, 1.0)
    add('embed_fallback', 'embedding, encoder sensitivity (gte-modernbert-base)', 'OPTIONAL', 'GPU-h',
        'same texts; ~0.25x the FLOPs', 0.25 * tl / rh / 3600 + ml, 0.25 * th / rl / 3600 * slow + mh,
        0.25 * tl / rh / 3600 + ml, 0.25 * th / rl / 3600 * slow + mh, 'ghx4')
    return rows


#: totals groups: (name, row filter)
TOTAL_GROUPS: Tuple[Tuple[str, Callable[[Mapping[str, Any]], bool]], ...] = (
    ('ESSENTIAL', lambda r: r['class'] == 'ESSENTIAL'),
    ('OPTIONAL, recommended', lambda r: r['class'] == 'OPTIONAL' and r['recommended']),
    ('OPTIONAL, other', lambda r: r['class'] == 'OPTIONAL' and not r['recommended']),
    ('ESSENTIAL + recommended', lambda r: r['class'] == 'ESSENTIAL' or r['recommended']),
    ('ALL', lambda r: True),
)


def totals(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """GPU-h, CPU-h and SU per group (three separate sums: CPU-h is never added to GPU-h), plus the
    share of the account balance."""
    out: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for name, keep in TOTAL_GROUPS:
        sel = [r for r in rows if keep(r)]
        d = {k: (sum(r[k][0] for r in sel), sum(r[k][1] for r in sel)) for k in ('gpu_h', 'cpu_h', 'su')}
        out[name] = {'GPU-h': d['gpu_h'], 'CPU-h': d['cpu_h'], 'SU': d['su'],
                     'share of balance': (d['su'][0] / DELTA['balance_su'], d['su'][1] / DELTA['balance_su'])}
    return out


# ============================================================================ projection: measured units
def _index_by_uid(P: Pilot) -> Dict[str, Tuple[int, str]]:
    from forecasting.data.index import load_index, make_uid, resolve
    rows, _ = resolve(load_index(P.C.get(P.cfg, 'corpus.index')))
    salt = str(P.C.get(P.cfg, 'uid_salt'))
    return {make_uid(t, salt): (int(r.get('n_events') or 0), _condition(r)) for t, r in rows.items()}


_SETTING_KEY = {('heldout_family', None): 'heldout_family', ('heldout_topology', 'strict'): 'heldout_topology_strict',
                ('heldout_lep', 'strict'): 'heldout_lep_strict', ('heldout_lep', 'coverage'): 'heldout_lep_coverage',
                ('within_campaign', None): 'campaign_settings', ('heldout_campaign', None): 'campaign_settings'}


def exact_size_factors(P: Pilot, ev_by_uid: Mapping[str, int]) -> Dict[str, Tuple[float, str]]:
    """Training events of every generated seed-0 manifest relative to the in-distribution one."""
    if not P.manifest_path().exists():
        return {}
    train = lambda m: sum(ev_by_uid.get(u, 0) for u, s in m['assignment'].items() if s == 'train')  # noqa: E731
    base = float(train(read_json(P.manifest_path()))) or 1.0
    acc: Dict[str, float] = defaultdict(float)
    n: Dict[str, int] = defaultdict(int)
    for p in sorted((P.out / 'splits').glob('*__seed0.json')):
        m = read_json(p)
        st, var = m.get('setting'), m.get('variant')
        key = _SETTING_KEY.get((st, var)) or _SETTING_KEY.get((st, None))
        if key is None:
            continue
        acc[key] += train(m) / base
        n[key] += 1
    return {k: (v, f'exact: {n[k]} seed-0 manifests of the full index') for k, v in acc.items()}


REMAINING_ASSUMPTIONS = (
    'epochs per run to early stopping: 15-30 (patience 5, max 30); the pilot runs 3 epochs on ~6% of the data',
    'HPO draws / selected configurations cost between the default and the widest point (high end: their mean)',
    'linear scaling in events from the sample to the full split (R-GCN also grows with sum T^2: the sample '
    'holds 5.8% of events and 6.6% of sum T^2, so per-event scaling over-estimates R-GCN by <= ~15%)',
    'host RSS scales linearly in loaded events above the process baseline (conservative: the pilot process '
    'baseline includes CUDA libraries and earlier stages)',
    'benign executions cost the same per event as perturbed ones when the pilot cache lacks the benign export',
    'number of campaigns (3) for the campaign settings until the strata table exists',
    'pool makespan by list scheduling (upper bound sum/k + max); allocation start-up and queue waits '
    '(about 7 days on ghx4) are not charged and not modelled',
    '1 SU per allocation-hour on ghx4 for <= 72 CPUs and <= 110 GB (MAX_TRES); interactive 2 SU/h',
)


def measured_units(P: Pilot) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Unit costs from the pilot measurements (each falls back to the assumption when missing)."""
    units = copy.deepcopy(ASSUMED_UNITS)
    units['source'] = 'pilot measurement where available (see provenance); assumption otherwise'
    units['run_overhead_hours'] = dict(units['run_overhead_hours'])
    prov: Dict[str, Any] = {}
    sample = read_json(P.meas / 'sample.json')
    full = sample['corpus_stats']
    n_sample_ev = max(1, int(sample['sample_stats']['n_events']))
    k_all = full['n_events'] / n_sample_ev
    man = read_json(P.manifest_path()) if P.manifest_path().exists() else None
    fe: Optional[Dict[str, int]] = None
    if man is not None:
        idx = _index_by_uid(P)
        prov['size_factors_exact'] = exact_size_factors(P, {u: v[0] for u, v in idx.items()})
        fe = defaultdict(int)
        for u, s in man['assignment'].items():
            n, cond = idx.get(u, (0, 'benign'))
            fe[s] += n
            if s == 'val' and cond == 'perturbed':
                fe['val_sel'] += n
        prov['full_split_events'] = dict(fe)
    for m in NEURAL:
        d = P.get(f'neural_default:{m}')
        x = (d or {}).get('metrics') or {}
        fits = ((d or {}).get('probe') or {}).get('fits') or []
        if not d or d.get('status') not in ('done', 'partial') or not fits or fe is None or not x.get('train_events_per_s'):
            prov[f'epoch_hours:{m}'] = 'assumed'
            continue
        f0 = fits[0]
        k_tr = fe['train'] / max(f0['train']['events'], 1)
        k_va = (fe['val_sel'] or fe['val']) / max(f0['val']['events'], 1)
        tr_s = x.get('train_seconds_per_epoch') or (f0['train']['prefix_events'] / x['train_events_per_s'])
        va_s = x.get('val_seconds_per_epoch') or 0.0
        ck_s = x.get('ckpt_seconds_per_epoch') or 0.0
        epoch_full = (tr_s * k_tr + va_s * k_va + ck_s) / 3600
        units['epoch_hours'][m] = (epoch_full, epoch_full)
        inf = d.get('inference') or {}
        k_te = fe['test'] / max(int(inf.get('n_events_processed') or 0), 1)
        vinf = inf.get('val_inference') or {}
        k_vall = fe['val'] / max(int(vinf.get('n_events_processed') or 0), 1)
        parts = {'startup': (x.get('startup_seconds') or 0.0) * k_all,
                 'featurization': (x.get('first_epoch_extra_seconds') or 0.0) * k_tr,
                 'post_fit_validation': (x.get('post_fit_seconds') or 0.0) * k_va,
                 'selection_inference_x2': 2 * ((inf.get('inference_seconds') or 0.0) * k_te
                                                + (vinf.get('inference_seconds') or 0.0) * k_vall)}
        ov = sum(parts.values()) / 3600
        units['run_overhead_hours'][m] = (ov, ov)
        prov[f'epoch_hours:{m}'] = {'status': d.get('status'), 'steady_state': x.get('steady_state'),
                                    'pilot_train_events': f0['train']['events'], 'pilot_val_events': f0['val']['events'],
                                    'scale_train': k_tr, 'scale_val': k_va, 'train_s': tr_s, 'val_s': va_s,
                                    'ckpt_s': ck_s, 'epoch_hours_full': epoch_full}
        prov[f'run_overhead_hours:{m}'] = {k: v / 3600 for k, v in parts.items()}
        w = P.get(f'neural_widest:{m}')
        if w and w.get('status') in ('done', 'partial'):
            wx = w.get('metrics') or {}
            weps = [e for e in (w.get('probe') or {}).get('epochs', []) if e.get('train_seconds')]
            dstep = (d.get('probe') or {}).get('step_seconds_median')
            wstep = (w.get('probe') or {}).get('step_seconds_median')
            f = None
            if weps and x.get('train_seconds_per_epoch'):
                feat = x.get('first_epoch_extra_seconds') or 0.0
                f = max(weps[0]['train_seconds'] - feat, 1e-9) / x['train_seconds_per_epoch']
                how = 'widest epoch-0 train seconds minus the default featurization / default steady epoch'
            elif dstep and wstep:
                f = wstep / dstep
                how = 'median optimizer-step ratio'
            if f:
                f = max(f, 1.0)
                units['widest_factor'][m] = (f, f)
                prov[f'widest_factor:{m}'] = {'factor': f, 'how': how,
                                              'widest_peak_reserved_bytes': wx.get('train_peak_reserved_bytes')}
    for m in CLASSICAL:
        d = P.get(f'classical:{m}')
        fits = ((d or {}).get('probe') or {}).get('fits') or []
        if not d or d.get('status') != 'done' or not fits or fe is None:
            prov[f'fit_hours:{m}'] = 'assumed'
            continue
        f0 = fits[0]
        tr = f0['train']['events'] or 1
        h = f0['seconds'] * fe['train'] / tr / 3600
        units['fit_hours'][m] = (h, h)
        res = (d.get('probe') or {}).get('resources') or {}
        rss0, rss1 = res.get('rss_start_bytes'), res.get('rss_peak_bytes')
        rss_full = (rss0 + (rss1 - rss0) * k_all) / 1e9 if rss0 and rss1 else None
        inf = d.get('inference') or {}
        vinf = inf.get('val_inference') or {}
        frac = ((inf.get('inference_seconds') or 0.0) + (vinf.get('inference_seconds') or 0.0)) / max(f0['seconds'], 1e-9)
        prov[f'fit_hours:{m}'] = {'pilot_fit_seconds': f0['seconds'], 'pilot_cpu_seconds': f0.get('cpu_seconds'),
                                  'effective_cores': (f0.get('cpu_seconds') or 0) / max(f0['seconds'], 1e-9),
                                  'pilot_train_events': tr, 'fit_hours_full': h, 'rss_gb_full': rss_full,
                                  'inference_fraction': frac}
    if isinstance(prov.get('fit_hours:telemetry_xgb'), dict):      # same classifier, fewer features
        units['fit_hours']['telemetry_xgb_notime'] = units['fit_hours']['telemetry_xgb']
    cl = [v for k, v in prov.items() if k.startswith('fit_hours:') and isinstance(v, dict)]
    rss = [v['rss_gb_full'] for v in cl if v.get('rss_gb_full')]
    if rss:
        units['fit_rss_gb'] = (max(rss), max(rss))
        prov['fit_rss_gb'] = {'max_over_configs': max(rss)}
    fr = [v['inference_fraction'] for v in cl if v.get('inference_fraction') is not None]
    if fr:
        units['infer_fraction'] = (max(fr), max(fr))
        prov['infer_fraction'] = max(fr)
    e = P.get('embed')
    if e and e.get('tokens_per_s'):
        units['embed_tokens_per_s'] = (e['tokens_per_s'], e['tokens_per_s'])
        prov['embed_tokens_per_s'] = e['tokens_per_s']
        lr = [g.get('tokens_per_s') for k, g in (e.get('long_texts') or {}).items()
              if isinstance(g, dict) and k in ('longest_sample', 'at_token_limit') and g.get('tokens_per_s')]
        if lr:
            units['embed_tokens_per_s_long'] = (min(lr), min(lr))
            prov['embed_tokens_per_s_long'] = min(lr)
        lt = e.get('long_texts') or {}
        tot = (lt.get('length_distribution') or {}).get('tokens_total')
        if tot and (lt.get('longest_sample') or {}).get('tokens'):
            sh = lt['longest_sample']['tokens'] / tot
            units['embed_long_token_share'] = (sh, sh)
            prov['embed_long_token_share'] = {'share': sh, 'n_texts': lt['longest_sample'].get('n_texts')}
        if e.get('model_load_seconds'):
            units['embed_model_load_hours'] = (e['model_load_seconds'] / 3600,) * 2
        if P.a.full_collect_manifest and e.get('chars_per_token'):
            col = read_json(P.a.full_collect_manifest)
            chars = sum(s.get('chars', 0) for s in col['shards'])
            u = chars / e['chars_per_token']
            units['unique_tokens'] = (u, u)
            prov['unique_tokens'] = {'full_unique_chars': chars, 'pilot_chars_per_token': e['chars_per_token']}
        if e.get('collect_seconds') and e.get('n_traces'):
            per = e['collect_seconds'] / e['n_traces'] * full['n_executions'] / 3600
            units['embed_collect_hours'] = (per, per)
            prov['embed_collect_hours'] = per
    c = P.get('cache')
    if c and c.get('build_seconds') and c.get('n_traces_requested'):
        h = c['build_seconds'] / c['n_traces_requested'] * full['n_executions'] / 3600
        units['cache_build_hours'] = (h, h)
        prov['cache_build_hours'] = h
    s = P.get('splits')
    if s and s.get('seconds'):
        units['splits_hours'] = (s['seconds'] / 3600,) * 2
        prov['splits_hours'] = 'measured on the full index (exact)'
    ev = P.get('evaluate')
    if ev and ev.get('status') == 'done' and fe is not None:
        k = fe['test'] / max(1, ev.get('test_prefix_events') or 1)
        h = ev['seconds'] * k / 3600
        units['eval_report_hours'] = (h, h)
        res = ev.get('resources') or {}
        if res.get('cpu_utilization'):
            units['eval_cores'] = max(1, int(math.ceil(res['cpu_utilization'] - 0.25)))
        if res.get('rss_start_bytes') and res.get('rss_peak_bytes'):
            g = (res['rss_start_bytes'] + (res['rss_peak_bytes'] - res['rss_start_bytes']) * k_all) / 1e9
            units['eval_rss_gb'] = (g, g)
        prov['eval_report_hours'] = {'pilot_seconds': ev['seconds'], 'pilot_test_instances': ev['n_test_instances'],
                                     'pilot_test_prefix_events': ev.get('test_prefix_events'), 'scale': k,
                                     'hours_full': h, 'cpu_utilization': res.get('cpu_utilization'),
                                     'note': 'full test split: all events (upper bound on instances)'}
    units['pilot_hours'] = ASSUMED_UNITS['pilot_hours']
    return units, prov


def measurement_summary(P: Pilot) -> Dict[str, Any]:
    """What the pilot measured, per method (sample scale): throughput, memory, epoch cost, batching,
    checkpoint and time-guard figures; plus the full-scale time-guard check."""
    out: Dict[str, Any] = {'neural': {}, 'classical': {}}
    for m in NEURAL:
        d, w = P.get(f'neural_default:{m}'), P.get(f'neural_widest:{m}')
        ck = P.get(f'checkpoint:{m}')
        r = {'default': (d or {}).get('metrics'), 'default_status': (d or {}).get('status'),
             'widest': (w or {}).get('metrics'), 'widest_status': (w or {}).get('status'),
             'widest_point': WIDEST[m], 'batching': batching_table(P, m)}
        if ck:
            r['checkpoint'] = {k: ck.get(k) for k in ('loads', 'signal_to_checkpoint_seconds',
                                                      'interrupt_checkpoint_seconds', 'interrupt_checkpoint_bytes',
                                                      'fresh_first_step_seconds', 'resume_first_step_seconds',
                                                      'resume_startup_seconds', 'status')}
        out['neural'][m] = r
    for m in CLASSICAL:
        d = P.get(f'classical:{m}')
        if d:
            f0 = (((d.get('probe') or {}).get('fits')) or [{}])[0]
            res = (d.get('probe') or {}).get('resources') or {}
            out['classical'][m] = {'status': d.get('status'), 'fit_seconds': f0.get('seconds'),
                                   'cpu_seconds': f0.get('cpu_seconds'), 'rss_peak_bytes': res.get('rss_peak_bytes'),
                                   'inference': d.get('inference')}
    for k in ('cache', 'splits', 'evaluate'):
        d = P.get(k)
        if d:
            out[k] = {'seconds': d.get('seconds'), 'resources': d.get('resources')}
    e = P.get('embed')
    if e:
        out['embed'] = {k: e.get(k) for k in ('tokens_per_s', 'padded_tokens_per_s', 'texts_per_s', 'padding_factor',
                                              'peak_gpu_mem_bytes', 'model_load_seconds', 'token_limit', 'gpu_name')}
        out['embed']['long_texts'] = {k: v for k, v in (e.get('long_texts') or {}).items()}
    return out


def guard_check(units: Mapping[str, Any], prov: Mapping[str, Any], summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Worst-case time-guard latency at full scale = one validation pass + one optimizer step + the
    checkpoint, against the 240 s the USR1@300 signal guarantees (Slurm may signal up to 60 s early)."""
    out = {}
    for m in NEURAL:
        p = prov.get(f'epoch_hours:{m}')
        if not isinstance(p, dict):
            continue
        x = (summary['neural'].get(m) or {}).get('default') or {}
        step = (x.get('train_seconds_per_epoch') or 0) / max(1, (x.get('train_executions') or 16) / 16)
        ck = x.get('ckpt_last_save_seconds') or 0.0
        lat = p['val_s'] * p['scale_val'] + step + ck
        out[m] = {'worst_case_seconds': lat, 'ok_within_240s': lat <= 240.0}
    return out


# ============================================================================ projection: output
def _f(x) -> str:
    if x is None:
        return '--'
    return f'{x:,.1f}' if abs(x) >= 10 else f'{x:,.2f}'


def _rng(lo, hi) -> str:
    return _f(lo) if abs(hi - lo) < 1e-12 else f'{_f(lo)}–{_f(hi)}'


def matrix_markdown(plan: Mapping[str, Any]) -> str:
    PM = plan['methods']
    s = N_REFIT_SEEDS
    ea = plan['essential_ablations']
    out = ['| method | resource | HPO trials | training seeds (selected + refits) | essential ablations (1 seed) |',
           '|---|---|---|---|---|']
    for m in NEURAL:
        out.append(f'| {m} | GPU | {PM[m]["n_trials"]} (trial 0 = default + {PM[m]["n_trials"] - 1} draws) | '
                   f'1 + {s} | {len(ea.get(m, []))}: {", ".join(ea.get(m, []))} |')
    for m in LEARNED_CLASSICAL + ('position_control',):
        out.append(f'| {m} | CPU | {PM[m]["n_trials"]} | ' + (f'1 + {s}' if m in SEEDED_CLASSICAL else '1 (deterministic)')
                   + f' | {len(ea[m]) if m in ea else 0}' + (' feature-group ablations' if m in ea else '') + ' |')
    return '\n'.join(out) + '\n'


def render_markdown(rows: Sequence[Mapping[str, Any]], tot, units, title: str, plan=None, extra: str = '') -> str:
    out = [f'# {title}', '', f'Unit costs: {units.get("source")}.  GPU-h = GPU-hours of work that needs a GPU; '
           'CPU-h = CPU core-hours reserved (wall x cores per task); SU = DeltaAI charge under the packing plan '
           f'(balance {DELTA["balance_su"]:,.0f} SU on {DELTA["balance_date"]}).', '']
    if plan is not None:
        out += ['## Essential matrix (run counts from the method configs)', '', matrix_markdown(plan)]
        if plan.get('warnings'):
            out += ['**Config / protocol mismatch:** ' + '; '.join(plan['warnings']), '']
    out += ['## Rows', '', '| id | item | class | resource | count | GPU-h | CPU-h | SU | packing |',
            '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        cls = r['class'] + (' (recommended)' if r['recommended'] else '')
        out.append(f"| `{r['id']}` | {r['item']} | {cls} | {r['resource']} | {r['count']} | "
                   f"{_rng(*r['gpu_h']) if r['resource'] == 'GPU-h' else ''} | "
                   f"{_rng(*r['cpu_h']) if r['resource'] == 'CPU-h' else ''} | {_rng(*r['su'])} | {r['packing']} |")
    out += ['', '## Totals', '', '| group | GPU-h | CPU-h | SU | share of the balance |', '|---|---|---|---|---|']
    for name, _ in TOTAL_GROUPS:
        t = tot[name]
        out.append(f'| {name} | {_rng(*t["GPU-h"])} | {_rng(*t["CPU-h"])} | {_rng(*t["SU"])} | '
                   f'{100 * t["share of balance"][0]:.0f}–{100 * t["share of balance"][1]:.0f}% |')
    out += ['', '## Arithmetic', '']
    out += [f"* `{r['id']}`: {r['arithmetic']}" for r in rows if r.get('arithmetic')]
    return '\n'.join(out) + '\n' + extra


def _gb(x) -> str:
    return '--' if x is None else f'{x / 1e9:.2f}'


def measurements_markdown(summary: Mapping[str, Any], guard: Optional[Mapping[str, Any]] = None) -> str:
    """The pilot's measurements at SAMPLE scale (the projection scales them), as markdown tables."""
    out = ['', '## Measurements (sample scale)', '',
           '| method | config | status | train events/s | train executions/s | epoch train / val / ckpt s | '
           'first-epoch extra s | start-up s | inference events/s | peak alloc / reserved GB | RSS GB | GPU util % |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for m, r in (summary.get('neural') or {}).items():
        for v in ('default', 'widest'):
            x = r.get(v) or {}
            if not x:
                continue
            out.append(f"| {m} | {v} | {r.get(v + '_status')} | {_f(x.get('train_events_per_s'))} | "
                       f"{_f(x.get('train_executions_per_s'))} | {_f(x.get('train_seconds_per_epoch'))} / "
                       f"{_f(x.get('val_seconds_per_epoch'))} / {_f(x.get('ckpt_seconds_per_epoch'))} | "
                       f"{_f(x.get('first_epoch_extra_seconds'))} | {_f(x.get('startup_seconds'))} | "
                       f"{_f(x.get('inference_events_per_s'))} | {_gb(x.get('train_peak_allocated_bytes'))} / "
                       f"{_gb(x.get('train_peak_reserved_bytes'))} | {_gb(x.get('rss_peak_bytes'))} | "
                       f"{_f(x.get('gpu_util_mean_pct'))} |")
    out += ['', '| method | batch_executions | status | train events/s | throughput vs default | scaling efficiency | '
            'peak alloc GB | memory vs default |', '|---|---|---|---|---|---|---|---|']
    for m, r in (summary.get('neural') or {}).items():
        for b in r.get('batching') or []:
            out.append(f"| {m} | {b['batch_executions']}{' (default)' if b.get('is_default') else ''} | {b['status']} | "
                       f"{_f(b.get('train_events_per_s'))} | {_f(b.get('throughput_vs_default'))} | "
                       f"{_f(b.get('scaling_efficiency'))} | {_gb(b.get('peak_allocated_bytes'))} | "
                       f"{_f(b.get('memory_vs_default'))} |")
    out += ['', '| method | ckpt_last save s / MB | load s (ckpt_last) | signal -> checkpoint s | first step: fresh / resumed s | '
            'full-scale guard worst case s |', '|---|---|---|---|---|---|']
    for m, r in (summary.get('neural') or {}).items():
        x, c = r.get('default') or {}, r.get('checkpoint') or {}
        ld = ((c.get('loads') or {}).get('ckpt_last.pt') or {}).get('load_seconds')
        g = (guard or {}).get(m) or {}
        out.append(f"| {m} | {_f(x.get('ckpt_last_save_seconds'))} / {_f((x.get('ckpt_last_bytes') or 0) / 1e6)} | "
                   f"{_f(ld)} | {_f(c.get('signal_to_checkpoint_seconds'))} | {_f(c.get('fresh_first_step_seconds'))} / "
                   f"{_f(c.get('resume_first_step_seconds'))} | {_f(g.get('worst_case_seconds'))} |")
    out += ['', '| classical config | status | fit + validation s | CPU s | effective cores | peak RSS GB |',
            '|---|---|---|---|---|---|']
    for m, r in (summary.get('classical') or {}).items():
        eff = (r['cpu_seconds'] / r['fit_seconds']) if r.get('cpu_seconds') and r.get('fit_seconds') else None
        out.append(f"| {m} | {r.get('status')} | {_f(r.get('fit_seconds'))} | {_f(r.get('cpu_seconds'))} | {_f(eff)} | "
                   f"{_gb(r.get('rss_peak_bytes'))} |")
    out += ['', '| CPU stage | wall s | CPU s | peak RSS GB |', '|---|---|---|---|']
    for k in ('cache', 'splits', 'evaluate'):
        res = (summary.get(k) or {}).get('resources') or {}
        if res:
            out.append(f"| {k} | {_f(res.get('wall_seconds'))} | {_f(res.get('cpu_seconds'))} | {_gb(res.get('rss_peak_bytes'))} |")
    e = summary.get('embed') or {}
    if e:
        lt = e.get('long_texts') or {}
        out += ['', f"Embedding: {_f(e.get('tokens_per_s'))} tokens/s ({_f(e.get('padded_tokens_per_s'))} padded), padding "
                f"factor {_f(e.get('padding_factor'))}, model load {_f(e.get('model_load_seconds'))} s, peak "
                f"{_gb(e.get('peak_gpu_mem_bytes'))} GB, token limit {e.get('token_limit')}.  Long texts: "
                + '; '.join(f"{k} {_f((lt.get(k) or {}).get('tokens_per_s'))} tokens/s, peak reserved "
                            f"{_gb((lt.get(k) or {}).get('cuda_peak_reserved_bytes'))} GB"
                            for k in ('longest_sample', 'at_token_limit') if lt.get(k)) + '.']
    return '\n'.join(out) + '\n'


def stage_project(P: Pilot) -> None:
    plan = run_plan()
    if P.a.assumed:
        from forecasting.data.index import load_index, resolve
        rows_idx, _ = resolve(load_index(P.C.get(P.cfg, 'corpus.index')))
        stats = corpus_stats(rows_idx)
        units, prov = copy.deepcopy(ASSUMED_UNITS), {'all': 'assumed'}
        summary, guard = None, None
        name = 'projection_assumed'
    else:
        stats = read_json(P.meas / 'sample.json')['corpus_stats']
        units, prov = measured_units(P)
        summary = measurement_summary(P)
        guard = guard_check(units, prov, summary)
        name = 'projection'
    sizes = dict(size_factors(stats))
    sizes.update(prov.get('size_factors_exact') or {})
    rows = budget_rows(units, stats, sizes, plan)
    tot = totals(rows)
    measured = sorted(k for k, v in prov.items() if v not in ('assumed',) and not str(v).startswith('assumed'))
    still = sorted(k for k, v in prov.items() if str(v).startswith('assumed'))
    P.out.mkdir(parents=True, exist_ok=True)
    write_json(P.out / f'{name}.json', {'units': units, 'provenance': prov, 'corpus_stats': stats,
                                         'size_factors': sizes, 'plan': plan, 'rows': rows, 'totals': tot,
                                         'delta': DELTA, 'measurements': summary, 'time_guard_check': guard,
                                         'measured_units': measured, 'assumed_units': still,
                                         'provisional': P.a.provisional, 'profile': P.a.profile,
                                         'corpus_name': P.C.get(P.cfg, 'corpus.name'),
                                         'remaining_assumptions': list(REMAINING_ASSUMPTIONS),
                                         'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'host': platform.node()})
    extra = '\n## Assumptions that remain\n\n' + '\n'.join(f'* {x}' for x in REMAINING_ASSUMPTIONS) + '\n'
    if still:
        extra += '\nUnits without a measurement (assumed): ' + ', '.join(f'`{k}`' for k in still) + '\n'
    if guard:
        extra += '\nTime-guard worst case at full scale (validation pass + step + checkpoint): ' + ', '.join(
            f'{m} {_f(g["worst_case_seconds"])} s ({"ok" if g["ok_within_240s"] else "EXCEEDS 240 s"})'
            for m, g in guard.items()) + '\n'
    if summary:
        extra += measurements_markdown(summary, guard)
    md = render_markdown(
        rows, tot, units, 'Full-corpus cost projection' + (' (ASSUMED units)' if P.a.assumed else ''), plan, extra)
    if P.a.provisional:
        md = provisional_banner(P) + md
    (P.out / f'{name}.md').write_text(md)
    _log(event='projection', file=str(P.out / f'{name}.md'),
         totals={c: {k: [round(v[0], 1), round(v[1], 1)] for k, v in d.items()} for c, d in tot.items()})


def provisional_banner(P: Pilot) -> str:
    return (f'> **PROVISIONAL** -- {P.a.provisional}\n> Profile `{P.a.profile}`, corpus '
            f'`{P.C.get(P.cfg, "corpus.name")}`.  Pilot measurements and any metric in this directory are '
            f'not results.\n\n')


# ============================================================================ main
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-config', default=None)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--embed-config', default=str(PKG / 'configs' / 'embed' / 'qwen3_embedding_0.6b.yaml'))
    ap.add_argument('--content-config', default=str(PKG / 'configs' / 'content' / 'qwen3_cached.yaml'))
    ap.add_argument('--per-cell', type=int, default=80)
    ap.add_argument('--n-longest', type=int, default=40)
    ap.add_argument('--seed', type=int, default=20261202)
    ap.add_argument('--stages', default='all', help="'all' or a comma list of stages")
    ap.add_argument('--methods', default=None, help='comma-separated subset of method config names')
    ap.add_argument('--default-epochs', type=int, default=3)
    ap.add_argument('--widest-epochs', type=int, default=1)
    ap.add_argument('--batch-sizes', default='8,16,32,64', help='values of the batching knob (batch_executions)')
    ap.add_argument('--small-train', type=int, default=512, help='training executions of the batching / guard subset')
    ap.add_argument('--small-val', type=int, default=64)
    ap.add_argument('--embed-long-n', type=int, default=256, help='longest texts in the long-text benchmark')
    ap.add_argument('--budget-default', type=float, default=600.0, help='seconds per neural default stage')
    ap.add_argument('--budget-widest', type=float, default=300.0, help='seconds per neural widest stage')
    ap.add_argument('--budget-batching', type=float, default=60.0, help='seconds per (method, batch size) run')
    ap.add_argument('--budget-checkpoint', type=float, default=150.0, help='seconds per method (guard + resume)')
    ap.add_argument('--min-classical-seconds', type=float, default=300.0)
    ap.add_argument('--stop-before-end', type=float, default=420.0)
    ap.add_argument('--redo', nargs='*', default=[])
    ap.add_argument('--assumed', action='store_true', help='project with the ASSUMED unit costs (COMPUTE.md)')
    ap.add_argument('--full-collect-manifest', default=None,
                    help='collect_manifest.json of the production embedding job (exact unique characters)')
    ap.add_argument('--model-overrides', default=None, help='JSON/YAML {method: {key: value}} (tests only)')
    ap.add_argument('--allow-cpu', action='store_true', help='CPU encoder / trainer (tests / dry runs only)')
    ap.add_argument('--allow-outside-slurm', action='store_true', help='tests with a tiny synthetic corpus only')
    ap.add_argument('--fail-fast', action='store_true')
    ap.add_argument('--provisional', default=None, metavar='NOTE',
                    help='mark every output as provisional: PROVISIONAL.md in --out, a banner in projection.md, '
                         '"provisional" in projection.json')
    a = ap.parse_args(argv)
    if a.model_overrides:
        p = Path(a.model_overrides)
        a.model_overrides = _load_yaml(p) if p.exists() else json.loads(a.model_overrides)
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    stages = list(STAGES) if a.stages == 'all' else [s.strip() for s in a.stages.split(',') if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        print(f'unknown stages {bad}; known {STAGES}', file=sys.stderr)
        return EXIT_USAGE
    if not os.environ.get('SLURM_JOB_ID') and not a.allow_outside_slurm and not set(stages) <= set(LOGIN_SAFE_STAGES):
        print('refusing to run pilot stages outside a Slurm job (login-node policy); '
              'use slurm/pilot_interactive.sbatch, or --stages preflight / project', file=sys.stderr)
        return EXIT_USAGE
    P = Pilot(a)
    if a.provisional:
        P.out.mkdir(parents=True, exist_ok=True)
        (P.out / 'PROVISIONAL.md').write_text('# PROVISIONAL\n\n' + provisional_banner(P).replace('> ', ''))
    _STOP['flag'], _STOP['signal'] = False, None
    _install_handlers()
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    _log(event='start', out=str(P.out), stages=stages, host=socket.gethostname(),
         seconds_left=P.seconds_left(), time_plan=time_plan(a))
    runners = {'preflight': stage_preflight, 'sample': stage_sample, 'cache': stage_cache, 'splits': stage_splits,
               'embed': stage_embed, 'neural_default': lambda p: stage_neural(p, 'default'),
               'classical': stage_classical, 'evaluate': stage_evaluate,
               'neural_widest': lambda p: stage_neural(p, 'widest'), 'checkpoint': stage_checkpoint,
               'batching': stage_batching, 'project': stage_project}
    required = {'preflight', 'sample', 'cache', 'splits', 'embed'}
    rc = EXIT_OK
    for s in stages:
        try:
            runners[s](P)
        except Interrupted as exc:
            _log(event='interrupted', stage=s, reason=str(exc))
            return EXIT_INTERRUPTED
        except Exception as exc:  # noqa: BLE001
            _log(event='stage_failed', stage=s, error=repr(exc))
            write_json(P.meas / f'{s}.error.json', {'stage': s, 'error': repr(exc), 'traceback': traceback.format_exc()})
            if a.fail_fast or s in required:
                return EXIT_FAIL
            rc = EXIT_FAIL
    return rc


if __name__ == '__main__':
    sys.exit(main())
