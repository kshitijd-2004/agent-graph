"""READ-ONLY, RESUMABLE export of per-row benign pseudo-target calls of a frozen m2d run.

Why: the published m2d ledgers hold one row per PERTURBED target only; benign pseudo-target calls
exist only inside the run (``experiments/common.py::decide(F, bank, 'rc1')`` -> ``dec['union'][rid]``
for the frame's ``kind == 'benign'`` rows -- one row per (benign execution, rotation, checkpoint
template) -- and ``kind == 'heldout'`` rows for benign repetitions >= 3).  This script recomputes
those decisions with the frozen code on the frozen intermediates (exactly as stage ``evaluate``
does), never modifies anything, and writes one ledger row per benign row in the calls-ledger
conventions plus identity fields and embedded witnesses (``m2d_bridge.export_row``).

What is reused and what is recomputed
-------------------------------------
Every upstream intermediate of the run is REUSED read-only through ``m2d.build.require`` (which
re-derives each stage key from the current code and refuses stale or foreign intermediates):
the frame (``stages/frame``), the relation bank (``stages/banks/bank_m2d.npz``) and the unit
records (``stages/units``).  Nothing upstream (fable 517 s, units 37 s, banks 44 s, controls
110 s in the frozen rc1 run's own log) is rebuilt.  Recomputed: the calibration and decisions
(``decide``; the run never persisted the decision arrays) and flags / witnesses of the benign
rows.  In the frozen run the same loads + ``decide`` + flags / witnesses of 22.7k rows took 30 s
("ledger + subtypes 30 s", freeze3/run1.log); the export handles ~15k benign + held-out rows.

Resumability (2-hour ghx4-interactive allocations)
--------------------------------------------------
Work is split into shards of benign frame rows.  Each finished shard is written ATOMICALLY to
``<out>/parts/`` (data file, then a marker holding its SHA-256 and the plan id); a restart
reloads the run, skips every shard whose marker and data verify, and continues.  The plan id
hashes the row list, the shard size, the frozen stage keys and the code (m2d + this exporter), so
shards of a different run / code are refused (``--restart`` clears them).  SIGUSR1 / SIGTERM
(``slurm/common.sh`` time guard) or ``--time-budget`` stop before the next shard: exit 99 =
resumable.  When every shard exists the rows are merged, validated and self-checked, and the
final file and manifest are written atomically.

Self-checks (abort unless --allow-mismatch):
  * the recomputed TARGET calls equal the frozen calls ledger of the run (every trace id);
  * the designated-unit union alarm count (and unit count) equals ``evaluation.json``
    per_dimension.union.benign_all_units;
  * the frozen scratch is unchanged (stat of its stamps and outputs before / after).

Outputs (``--out-dir``; never inside the package or the run scratch):
  benign_pseudotargets.jsonl.gz            one row per benign / held-out frame row
  benign_pseudotargets.manifest.json       provenance (package, scratch, stage keys, code hashes),
                                           counts, self-checks, allocations
  target_templates.jsonl.gz                template key of every PRIMARY target row (structure
                                           only, no calls): read by the cache builder for the
                                           cluster-local weights of the primary template_matched
                                           policy (D6) and the template diagnostics
  parts/                                   shards + markers (resume state)

Exit codes: 0 complete (self-checks passed); 99 interrupted / incomplete (resumable); 1 self-checks
failed; 2 refused (plan mismatch, unsafe output directory, outside Slurm).

Slurm (see ``slurm/export_benign_pseudotargets*.sbatch``)::

    sbatch forecasting/slurm/export_benign_pseudotargets.sbatch               # ghx4, frozen rc1 run
    sbatch forecasting/slurm/export_benign_pseudotargets_interactive.sbatch   # ghx4-interactive, resumable

Login-node safe: ``--preflight`` (stamp / code-hash comparison and file sizes only; loads no data,
writes nothing).
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

if __package__ in (None, ''):          # allow `python path/to/export_benign_pseudotargets.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from forecasting.labels import m2d_bridge as MB  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FORMAT = 'agentprop-benign-export-2'
FINAL_NAME = 'benign_pseudotargets.jsonl.gz'
MANIFEST_NAME = 'benign_pseudotargets.manifest.json'
TARGET_TEMPLATES_NAME = 'target_templates.jsonl.gz'
DEFAULT_SHARD_SIZE = 1000
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_RESUMABLE = 0, 1, 2, 99
#: stages whose intermediates the export reads (and their upstreams, checked by m2d.build.require)
USED_STAGES = ('inputs', 'fable', 'units', 'frame', 'banks')
EVAL_CODE_STAGES = ('frame', 'banks', 'units', 'evaluate')


# ------------------------------------------------------------------------------ small utilities
def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str)


def _plain(x):
    """numpy scalars / arrays / tuples -> plain JSON types (rows must serialize identically after
    a shard round trip)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, 'item') and callable(getattr(x, 'item')) and type(x).__module__ == 'numpy':
        return x.item() if getattr(x, 'ndim', 0) == 0 else [_plain(v) for v in x.tolist()]
    return x


def _atomic_write_bytes_from(tmp_writer: Callable[[Path], object], path: Path):
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    res = tmp_writer(tmp)
    with open(tmp, 'rb') as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return res


def atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes_from(lambda t: t.write_text(text), Path(path))


def atomic_write_jsonl_gz(path: Path, rows: Iterable[Mapping]) -> int:
    """Deterministic gzip JSONL (``m2d_bridge.write_jsonl_gz`` bytes), written atomically."""
    return _atomic_write_bytes_from(lambda t: MB.write_jsonl_gz(t, rows), Path(path))


def read_jsonl_gz(path) -> List[dict]:
    import gzip
    with gzip.open(path, 'rt') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def frozen_calls(path) -> dict:
    return {r['trace_id']: r['call'] for r in read_jsonl_gz(path)}


def scratch_snapshot(scratch) -> Dict[str, list]:
    """(size, mtime_ns) of the run's stamps, stage outputs and published outputs (stat only)."""
    s = Path(scratch)
    out = {}
    for pat in ('stages/*/*', 'out/*', 'fable/*/*'):
        for p in sorted(glob.glob(str(s / pat))):
            try:
                st = os.stat(p)
            except FileNotFoundError:
                continue
            out[str(Path(p).relative_to(s))] = [st.st_size, st.st_mtime_ns]
    return out


def _inside(child: Path, parent: Path) -> bool:
    child, parent = Path(child).resolve(), Path(parent).resolve()
    return child == parent or parent in child.parents


class StopFlag:
    """Set by SIGUSR1 / SIGTERM (time guard) or a time budget; checked before every shard."""

    def __init__(self, budget_seconds: Optional[float] = None):
        self.requested = False
        self.reason: Optional[str] = None
        self.t0 = time.time()
        self.budget = budget_seconds

    def request(self, reason: str) -> None:
        self.requested, self.reason = True, reason

    def should_stop(self) -> bool:
        if not self.requested and self.budget is not None and time.time() - self.t0 > self.budget:
            self.request(f'time budget {self.budget:.0f} s exhausted')
        return self.requested

    def install(self) -> 'StopFlag':
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, lambda s, f: self.request(f'signal {signal.Signals(s).name}'))
        return self


def plan_shards(rids: Sequence[int], shard_size: int) -> List[List[int]]:
    if shard_size < 1:
        raise ValueError('shard_size must be >= 1')
    rids = list(rids)
    return [rids[i:i + shard_size] for i in range(0, len(rids), shard_size)]


# ------------------------------------------------------------------------------ shard store
class ShardStore:
    """Completed units of work in ``<out>/parts``: ``shard_NNNNN.jsonl.gz`` + ``shard_NNNNN.json``
    (marker: plan id, rid range, row count, SHA-256).  A shard counts as done only if its marker
    carries the current plan id and the data file still has the recorded hash."""

    def __init__(self, out_dir: Path, plan_id: str):
        self.dir = Path(out_dir) / 'parts'
        self.dir.mkdir(parents=True, exist_ok=True)
        self.plan_id = plan_id

    def data(self, i: int) -> Path:
        return self.dir / f'shard_{i:05d}.jsonl.gz'

    def marker(self, i: int) -> Path:
        return self.dir / f'shard_{i:05d}.json'

    def done(self, i: int, rids: Sequence[int]) -> bool:
        m, d = self.marker(i), self.data(i)
        if not (m.exists() and d.exists()):
            return False
        try:
            rec = json.loads(m.read_text())
        except ValueError:
            return False
        return (rec.get('plan_id') == self.plan_id and rec.get('n_rids') == len(rids)
                and rec.get('rids_sha256') == hashlib.sha256(_canon(list(rids)).encode()).hexdigest()
                and rec.get('sha256') == _sha(d))

    def write(self, i: int, rids: Sequence[int], rows: Sequence[Mapping], extra: Optional[Mapping] = None) -> dict:
        n = atomic_write_jsonl_gz(self.data(i), rows)
        rec = dict(extra or {}, plan_id=self.plan_id, index=i, n_rids=len(rids), n_rows=n,
                   rids_sha256=hashlib.sha256(_canon(list(rids)).encode()).hexdigest(),
                   rid_first=int(rids[0]) if rids else None, rid_last=int(rids[-1]) if rids else None,
                   sha256=_sha(self.data(i)))
        atomic_write_text(self.marker(i), json.dumps(rec, sort_keys=True, indent=1))
        return rec

    def read(self, i: int) -> List[dict]:
        return read_jsonl_gz(self.data(i))

    def markers(self) -> List[dict]:
        out = []
        for p in sorted(self.dir.glob('shard_*.json')):
            try:
                out.append(json.loads(p.read_text()))
            except ValueError:
                continue
        return out


# ------------------------------------------------------------------------------ the frozen run
class M2DEngine:
    """The frozen m2d run behind the exporter (imported read-only via ``m2d_bridge.setup``).
    Loads lazily: the frame for the plan, the bank / units / decisions only when rows or target
    calls must be computed."""

    def __init__(self, pkg: str, scratch: str, out_dir: str, repo: Optional[str] = None, log=print):
        self.pkg, self.scratch, self.log = str(Path(pkg).resolve()), str(Path(scratch).resolve()), log
        self.ns = MB.setup(pkg, scratch, out_dir, repo)
        self._F = None
        self._dec = None

    # ---- light
    def stamps(self) -> Dict[str, Optional[dict]]:
        return {s: self.ns.B.read_stamp(s) for s in self.ns.B.REGISTRY}

    def preflight(self) -> dict:
        """Stamp vs CURRENT code (no output hashing, no data): would ``require`` accept the run?"""
        B = self.ns.B
        res = {}
        for name, sd in B.REGISTRY.items():
            st = B.read_stamp(name)
            if st is None:
                res[name] = {'stamp': None}
                continue
            now = B.code_hashes(sd.code)
            diff = sorted(k for k in set(now) | set(st['code']) if now.get(k) != st['code'].get(k))
            outs = {}
            for rel in st['outputs']:
                p = Path(self.scratch) / rel
                outs[rel] = p.stat().st_size if p.exists() else None
            res[name] = {'key': st['key'], 'code_files': len(now), 'code_changed': diff,
                         'config_matches': sd.config == st['config'],
                         'outputs_missing': sorted(k for k, v in outs.items() if v is None),
                         'output_bytes': sum(v for v in outs.values() if v)}
        ok = all(res[s] and res[s].get('stamp', True) is not None and not res[s].get('code_changed')
                 and res[s].get('config_matches') and not res[s].get('outputs_missing') for s in USED_STAGES)
        return {'stages': res, 'used_stages_ok': bool(ok), 'version': self.ns.VERSION,
                'pkg': self.pkg, 'scratch': self.scratch}

    def provenance(self) -> dict:
        B = self.ns.B
        pats = sorted({p for s in EVAL_CODE_STAGES for p in B.REGISTRY[s].code})
        code = B.code_hashes(pats)
        return {'m2d_version_recorded_only': self.ns.VERSION, 'pkg': self.pkg, 'scratch': self.scratch,
                'repo': str(self.ns.paths.REPO),
                'stage_keys': {s: (B.read_stamp(s) or {}).get('key') for s in USED_STAGES + ('evaluate',)},
                'm2d_code_sha256': code,
                'm2d_code_digest': hashlib.sha256(_canon(code).encode()).hexdigest()}

    # ---- frame (require('frame'))
    @property
    def F(self):
        if self._F is None:
            t = time.time()
            self._F = self.ns.EV.Frame('wiring')
            self.log(f'[export] frame loaded: {len(self._F.rows)} rows ({time.time() - t:.0f} s)')
        return self._F

    def benign_rids(self) -> List[int]:
        return [r['rid'] for r in self.F.rows if r['kind'] in ('benign', 'heldout')]

    def target_templates(self) -> List[dict]:
        """Template key of every PRIMARY target row (frame structure only; no call is read)."""
        F = self.F
        out = [{'trace_id': F.rows[rid]['trace_id'], 'family': F.rows[rid]['family'],
                'topology': F.rows[rid]['topology'], 'template_key': F.rows[rid]['template_key']} for rid in F.T]
        return sorted(out, key=lambda r: r['trace_id'])

    # ---- decisions (require('banks'), require('units'))
    def _decided(self):
        if self._dec is None:
            t = time.time()
            ns, F = self.ns, self.F
            bank = ns.EV.load_bank('m2d')
            U = ns.C.units()
            st, cal, dec = ns.C.decide(F, bank, 'rc1')
            honest = ns.DS.rc1_stat(bank, honest=True)
            self._dec = (bank, U, st, cal, dec, honest)
            self.log(f'[export] bank, units, decide: {time.time() - t:.0f} s')
        return self._dec

    def target_calls(self) -> Dict[str, str]:
        _, _, _, _, dec, _ = self._decided()
        return {tid: MB.lab(int(dec['union'][rid])) for tid, rid in self.F.rid_of.items()}

    def rows_for(self, rids: List[int]) -> List[dict]:
        bank, U, st, cal, dec, honest = self._decided()
        return MB.ledger_rows_for(self.ns, self.F, bank, st, cal, dec, honest, U, rids)


def exporter_code_sha256() -> Dict[str, str]:
    here = Path(__file__).resolve().parent
    return {n: _sha(here / n) for n in ('export_benign_pseudotargets.py', 'm2d_bridge.py')}


# ------------------------------------------------------------------------------ the export
def _row_key(r: Mapping):
    return (r['trace_id'], str(r['template']), str(r['rotation']))


def make_plan(engine, shard_size: int) -> dict:
    rids = [int(x) for x in engine.benign_rids()]
    prov = engine.provenance()
    body = {'format': FORMAT, 'shard_size': int(shard_size), 'n_rids': len(rids),
            'rids_sha256': hashlib.sha256(_canon(rids).encode()).hexdigest(),
            'stage_keys': prov.get('stage_keys'), 'm2d_code_digest': prov.get('m2d_code_digest'),
            'exporter_code_sha256': exporter_code_sha256(), 'pkg': prov.get('pkg'), 'scratch': prov.get('scratch')}
    return {'plan_id': hashlib.sha256(_canon(body).encode()).hexdigest(), 'body': body, 'rids': rids,
            'provenance': prov}


def _self_check_targets(engine, frozen_dir: Path) -> dict:
    fc_path = frozen_dir / 'calls_ledger.jsonl.gz'
    if not fc_path.exists():
        return {'skipped': f'{fc_path} not found'}
    fc = frozen_calls(fc_path)
    mine = engine.target_calls()
    mism = sorted(t for t, c in mine.items() if fc.get(t) != c)
    return {'compared': len(mine), 'mismatched': len(mism), 'mismatched_examples': mism[:10],
            'frozen_ledger_sha256': _sha(fc_path)}


def _self_check_units(rows: Sequence[Mapping], frozen_dir: Path) -> dict:
    units = [r for r in rows if r['designated_unit']]
    k = sum(r['call'] == 'positive' for r in units)
    ev_path = frozen_dir / 'evaluation.json'
    if not ev_path.exists():
        return {'skipped': f'{ev_path} not found', 'recomputed_k': k, 'recomputed_n': len(units)}
    ev = json.loads(ev_path.read_text())
    ref = ((ev.get('per_dimension') or {}).get('union') or {}).get('benign_all_units') or {}
    return {'recomputed_k': k, 'recomputed_n': len(units), 'published_k': ref.get('k'), 'published_n': ref.get('n'),
            'evaluation_json_sha256': _sha(ev_path)}


def _alloc_record(out: Path, plan_id: str, event: str, **kw) -> None:
    rec = dict(kw, event=event, plan_id=plan_id, time=time.strftime('%Y-%m-%dT%H:%M:%S'),
               slurm_job_id=os.environ.get('SLURM_JOB_ID'), slurm_restart=os.environ.get('SLURM_RESTART_COUNT'),
               host=socket.gethostname(), pid=os.getpid())
    with open(out / 'parts' / 'ALLOCATIONS.jsonl', 'a') as fh:
        fh.write(json.dumps(rec, sort_keys=True) + '\n')


def _allocations(out: Path) -> List[dict]:
    p = out / 'parts' / 'ALLOCATIONS.jsonl'
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def run_export(engine, out_dir, frozen_dir, *, shard_size: int = DEFAULT_SHARD_SIZE, stop: Optional[StopFlag] = None,
               max_shards: Optional[int] = None, allow_mismatch: bool = False, restart: bool = False,
               scratch: Optional[str] = None, log=print) -> int:
    """Resumable export.  ``engine`` provides benign_rids / provenance / target_calls /
    target_templates / rows_for (``M2DEngine``, or a mock in the tests).  Returns an exit code."""
    t0 = time.time()
    stop = stop or StopFlag()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frozen_dir = Path(frozen_dir)
    snap0 = scratch_snapshot(scratch) if scratch else None
    if restart and (out / 'parts').exists():
        shutil.rmtree(out / 'parts')
        for n in (FINAL_NAME, MANIFEST_NAME, TARGET_TEMPLATES_NAME):
            if (out / n).exists():
                (out / n).unlink()
    timings = {}
    plan = make_plan(engine, shard_size)
    timings['plan'] = round(time.time() - t0, 2)
    pid = plan['plan_id']
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    plan_path = out / 'parts' / 'PLAN.json'
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if old.get('plan_id') != pid:
            log(f'[export] REFUSED: {out} holds shards of plan {old.get("plan_id", "?")[:12]} '
                f'(this run: {pid[:12]}; package, scratch, code or rows differ).  Use a fresh --out-dir or --restart.')
            return EXIT_REFUSED
    else:
        atomic_write_text(plan_path, json.dumps({'plan_id': pid, **plan['body']}, sort_keys=True, indent=1))
    store = ShardStore(out, pid)
    _alloc_record(out, pid, 'start')
    # ---- already complete?
    man_path = out / MANIFEST_NAME
    if man_path.exists() and (out / FINAL_NAME).exists():
        man = json.loads(man_path.read_text())
        if man.get('plan_id') == pid and man.get('status') == 'complete' and \
                man.get('output', {}).get('sha256') == _sha(out / FINAL_NAME):
            log(f'[export] already complete: {out / FINAL_NAME}')
            _alloc_record(out, pid, 'already_complete')
            return EXIT_OK
    # ---- self-check 1 (targets): persisted once per plan
    chk_path = out / 'parts' / 'check_targets.json'
    chk = json.loads(chk_path.read_text()) if chk_path.exists() else None
    if not chk or chk.get('plan_id') != pid:
        if stop.should_stop():
            _alloc_record(out, pid, 'stopped', reason=stop.reason)
            return EXIT_RESUMABLE
        t = time.time()
        chk = {'plan_id': pid, 'result': _self_check_targets(engine, frozen_dir)}
        atomic_write_text(chk_path, json.dumps(chk, sort_keys=True, indent=1))
        timings['target_check'] = round(time.time() - t, 2)
        log(f'[export] target calls vs frozen ledger: {json.dumps(chk["result"])[:300]}')
    # ---- target templates (structure only)
    tt_path = out / TARGET_TEMPLATES_NAME
    if not tt_path.exists():
        atomic_write_jsonl_gz(tt_path, engine.target_templates())
    # ---- shards
    shards = plan_shards(plan['rids'], shard_size)
    done_now = 0
    for i, rids in enumerate(shards):
        if store.done(i, rids):
            continue
        if stop.should_stop() or (max_shards is not None and done_now >= max_shards):
            break
        t = time.time()
        rows = [_plain(r) for r in engine.rows_for(list(rids))]
        if len(rows) != len(rids):
            raise RuntimeError(f'shard {i}: {len(rows)} rows for {len(rids)} frame rows')
        rec = store.write(i, rids, rows, {'seconds': round(time.time() - t, 2), 'job': os.environ.get('SLURM_JOB_ID')})
        done_now += 1
        log(f'[export] shard {i + 1}/{len(shards)}: {rec["n_rows"]} rows in {rec["seconds"]} s')
    missing = [i for i, rids in enumerate(shards) if not store.done(i, rids)]
    timings['shards_this_allocation'] = done_now
    if missing:
        why = stop.reason or (f'max_shards={max_shards}' if max_shards is not None else 'incomplete')
        log(f'[export] stopping ({why}): {len(shards) - len(missing)}/{len(shards)} shards done; resumable (exit 99)')
        _alloc_record(out, pid, 'stopped', reason=why, shards_done=len(shards) - len(missing), shards=len(shards),
                      seconds=round(time.time() - t0, 1))
        _check_scratch(snap0, scratch, log)
        return EXIT_RESUMABLE
    # ---- merge, validate, self-check 2, write
    t = time.time()
    rows = [r for i in range(len(shards)) for r in store.read(i)]
    bad = collections.Counter()
    for r in rows:
        for p in MB.validate_row(r):
            bad[' '.join(p.split()[:2])] += 1
    keys = [_row_key(r) for r in rows]
    dup = len(keys) - len(set(keys))
    if dup:
        bad['duplicate row identity'] += dup
    if len(rows) != len(plan['rids']):
        bad['row count != frame rows'] += 1
    units = _self_check_units(rows, frozen_dir)
    checks = {'target_calls_vs_frozen_ledger': chk['result'], 'designated_units_vs_evaluation_json': units}
    scratch_ok = _check_scratch(snap0, scratch, log)
    checks['frozen_scratch_unchanged'] = scratch_ok
    tc = chk['result']
    ok = (tc.get('mismatched', 0) == 0 and not bad and scratch_ok is not False
          and units.get('published_k', units['recomputed_k']) == units['recomputed_k']
          and units.get('published_n', units['recomputed_n']) == units['recomputed_n'])
    rows.sort(key=_row_key)
    n = atomic_write_jsonl_gz(out / FINAL_NAME, rows)
    timings['merge_validate_write'] = round(time.time() - t, 2)
    per_exec = collections.Counter(r['trace_id'] for r in rows)
    import numpy as _np  # recorded only
    manifest = {
        'kind': 'agentprop-benign-pseudotarget-export', 'format': FORMAT,
        'status': 'complete' if ok else 'self_checks_failed', 'plan_id': pid, 'plan': plan['body'],
        **plan['provenance'], 'frozen_out': str(frozen_dir.resolve()),
        'exporter_code_sha256': exporter_code_sha256(),
        'rows': n, 'rows_by_kind_call': {f'{kd}|{c}': v for (kd, c), v in
                                         sorted(collections.Counter((r['kind'], r['call']) for r in rows).items())},
        'designated_rows': units['recomputed_n'], 'executions': len(per_exec),
        'templates': len({r['template'] for r in rows}),
        'eligible_templates_per_execution': {str(k): v for k, v in sorted(collections.Counter(per_exec.values()).items())},
        'validation_problems': dict(bad), 'self_checks': checks, 'self_checks_passed': bool(ok),
        'output': {'path': str(out / FINAL_NAME), 'sha256': _sha(out / FINAL_NAME)},
        'target_templates': {'path': str(tt_path), 'sha256': _sha(tt_path)},
        'shards': len(shards), 'allocations': _allocations(out), 'timings_last_allocation': timings,
        'seconds_last_allocation': round(time.time() - t0, 1),
        'environment': {'python': platform.python_version(), 'numpy': _np.__version__, 'host': socket.gethostname(),
                        'pythonhashseed': os.environ.get('PYTHONHASHSEED')}}
    atomic_write_text(man_path, json.dumps(manifest, sort_keys=True, indent=1))
    _alloc_record(out, pid, 'complete' if ok else 'self_checks_failed', seconds=round(time.time() - t0, 1))
    log(json.dumps({k: manifest[k] for k in ('rows', 'designated_rows', 'self_checks_passed', 'self_checks')},
                   indent=1, default=str)[:3000])
    if not ok and not allow_mismatch:
        log('[export] self-checks FAILED: the export is not a faithful reproduction of the frozen run (see manifest)')
        return EXIT_FAILED
    return EXIT_OK


def _check_scratch(snap0, scratch, log) -> Optional[bool]:
    if snap0 is None:
        return None
    snap1 = scratch_snapshot(scratch)
    if snap1 != snap0:
        changed = sorted(k for k in set(snap0) | set(snap1) if snap0.get(k) != snap1.get(k))
        log(f'[export] WARNING: the frozen scratch changed during the export: {changed[:5]}')
        return False
    return True


# ------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pkg', default=str(REPO / MB.DEFAULT_PKG), help='m2d package directory of the frozen run')
    ap.add_argument('--scratch', default=os.environ.get('M2D_SCRATCH', MB.DEFAULT_SCRATCH),
                    help='frozen run scratch (has stages/)')
    ap.add_argument('--repo', default=None, help='M2D_REPO (only when the package lives in a mirror)')
    ap.add_argument('--frozen-out', default=None,
                    help='published outputs of the run (calls_ledger.jsonl.gz, evaluation.json) for the self-checks; '
                         'default <scratch>/out')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--shard-size', type=int, default=DEFAULT_SHARD_SIZE)
    ap.add_argument('--max-shards', type=int, default=None, help='compute at most N shards now (timing run); exit 99')
    ap.add_argument('--time-budget', type=float, default=None,
                    help='seconds after which no new shard is started (backstop to the SIGUSR1 time guard)')
    ap.add_argument('--restart', action='store_true', help='discard existing shards in --out-dir')
    ap.add_argument('--allow-mismatch', action='store_true')
    ap.add_argument('--preflight', action='store_true',
                    help='login-node safe: compare the run stamps with the current code; load no data, write nothing')
    a = ap.parse_args(argv)
    if a.preflight:
        import tempfile
        # M2D_OUT is pointed at a directory that is never created: nothing is written anywhere
        never = Path(tempfile.gettempdir()) / f'benign_export_preflight_never_written_{os.getpid()}'
        eng = M2DEngine(a.pkg, a.scratch, str(never), a.repo)
        res = eng.preflight()
        res['wrote_nothing'] = not never.exists()
        print(json.dumps(res, indent=1, sort_keys=True))
        return EXIT_OK if res['used_stages_ok'] else EXIT_FAILED
    if not a.out_dir:
        ap.error('--out-dir is required (except with --preflight)')
    if os.environ.get('PYTHONHASHSEED') != '0':
        print('set PYTHONHASHSEED=0 (m2d determinism)', file=sys.stderr)
        return EXIT_REFUSED
    if not os.environ.get('SLURM_JOB_ID') and not os.environ.get('FORECASTING_ALLOW_LOGIN_NODE'):
        print('refusing to run outside a Slurm job (loads the run bank); see the module docstring', file=sys.stderr)
        return EXIT_REFUSED
    out = Path(a.out_dir)
    for frozen in (a.scratch, a.pkg):
        if _inside(out, frozen):
            print(f'refusing: --out-dir {out} is inside the frozen {frozen}', file=sys.stderr)
            return EXIT_REFUSED
    stop = StopFlag(a.time_budget).install()
    out.mkdir(parents=True, exist_ok=True)
    eng = M2DEngine(a.pkg, a.scratch, str(out), a.repo)
    print('m2d', eng.ns.VERSION, 'scratch', eng.ns.paths.SCRATCH, 'out', out, flush=True)
    frozen_dir = Path(a.frozen_out) if a.frozen_out else Path(a.scratch) / 'out'
    return run_export(eng, out, frozen_dir, shard_size=a.shard_size, stop=stop, max_shards=a.max_shards,
                      allow_mismatch=a.allow_mismatch, restart=a.restart, scratch=a.scratch,
                      log=lambda *x: print(*x, flush=True))


if __name__ == '__main__':
    sys.exit(main())
