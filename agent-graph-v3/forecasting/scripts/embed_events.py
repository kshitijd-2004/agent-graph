"""Config-driven, shardable, resumable per-event embedding job.

Stages
------
collect   read every trace ONCE (``core.observe.observe_trace`` under each configured content-
          policy flag setting), compute ``sha256(content)`` for every event, and write the UNIQUE
          (hash, text) pairs to ``texts_dir/texts-sXXXX-of-NNNN.jsonl`` routed by
          ``int(hash[:8], 16) % num_shards``.  Writes ``texts_dir/collect_manifest.json``
          (trace-list digest, observe.py digest, flags, per-shard counts and file sha256).
          CPU / I-O bound; run it once (it is the only stage that touches /projects).
embed     for one shard: load its texts, skip hashes already in the store (resume), encode the
          rest in chunks of ``flush_rows`` and commit each chunk as one store part.  SIGUSR1 /
          SIGTERM (Slurm time guard) or ``--max-seconds`` stop cleanly after the current chunk
          with exit code 99 (= resumable, re-run the same command).
all       collect (unless already complete) + embed every shard sequentially + verify.  For a
          single ghx4-interactive allocation.
verify    integrity of the store (file sha256 vs manifest, finite, unit norm) and coverage of
          every collected hash; writes ``coverage-<collect digest>.json``; exit 1 if incomplete.
          Also reports the TRUNCATION summary (below).
status    per-shard counts (collected vs stored) and the truncation summary so far.

Truncation accounting (author decision D4: shared limit 8,192 tokens, head+tail beyond it).  Every
embed chunk records, in the manifest line of the store part it commits (the commit point, so the
record survives crashes and requeues), the number of texts whose body exceeded the encoder's
budget, the tokens dropped, the longest body and the ``[sha256, body_tokens]`` of every truncated
text (``features.encoders.truncation_record``).  ``verify`` / ``status`` sum them over the store
(``EmbeddingStore.truncation_summary``): ``truncation.n_truncated`` is the number of truncated
unique texts; ``truncation.complete`` is false if some part has no record.

Examples
--------
  python -m forecasting.scripts.embed_events --config forecasting/configs/embed/qwen3_embedding_0.6b.yaml --stage collect
  python -m forecasting.scripts.embed_events --config ... --stage embed --shard-index 3
  python -m forecasting.scripts.embed_events --config ... --stage verify
  # 3-trace CPU dry run with the dummy encoder (no model download):
  python -m forecasting.scripts.embed_events --config forecasting/configs/embed/dryrun_dummy.yaml --stage all --allow-cpu

Trace selection: ``trace_index`` (every row) or ``trace_paths`` (explicit files); ``trace_ids``
(a list, or a file with one logical trace id per line) restricts the index to those ids
(duplicate index lines: last wins, as in data/index.py).  Used by scripts/pilot.py.

Time budget: ``--max-seconds S`` or ``--stop-before-end S`` (inside a Slurm job: stop S seconds
before ``SLURM_JOB_END_TIME``) stop cleanly BEFORE a chunk that would not finish in time (predicted
as 1.5 x the previous chunk), independent of the SIGUSR1 time guard.

Measurements: every embed run writes ``<store>/runs/run-<writer>-<t>.json`` with per-chunk rows,
seconds, real and padded tokens, tokens/s, the model load time and the peak GPU memory.

Exit codes: 0 done, 1 verification / coverage failure, 2 usage error, 99 interrupted (resumable).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from forecasting.core import observe as OBS  # noqa: E402
from forecasting.core.content import content_key  # noqa: E402
from forecasting.features.encoders import (EmbeddingStore, build_text_encoder,  # noqa: E402
                                           get_spec, truncation_record)

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 99
COLLECT_MANIFEST = 'collect_manifest.json'

_STOP = {'flag': False, 'signal': None}


def _on_signal(signum, _frame):
    _STOP['flag'] = True
    _STOP['signal'] = signal.Signals(signum).name
    print(json.dumps({'event': 'signal', 'signal': _STOP['signal'], 't': time.time()}), flush=True)


def _log(**kw) -> None:
    kw.setdefault('t', round(time.time(), 3))
    print(json.dumps(kw, sort_keys=True, default=str), flush=True)


# ============================================================================ config
DEFAULTS: Dict[str, Any] = {
    'encoder': 'qwen3-embedding-0.6b',
    'overrides': {},
    'store_root': '/work/nvme/biha/kdhande_forecasting/emb_store',
    'storage_dtype': 'float32',
    'texts_dir': '/work/nvme/biha/kdhande_forecasting/emb_texts/corpus_20261121',
    'trace_index': 'analysis/measurement_validation/.cache/trace_index.jsonl',
    'trace_paths': None,
    'trace_ids': None,               # list of logical trace ids, or a path to a file (one per line)
    # list of core.observe.FLAGS settings; each entry is applied on top of the current defaults
    # (None / [{}] = the primary observational setting only).  The resolved settings are
    # recorded in the collect manifest.
    'content_flags': None,
    'num_shards': 8,
    'device': 'cuda',
    'batch_size': 128,
    'max_batch_tokens': 131072,
    'flush_rows': 20000,
    'hf_cache': '/work/nvme/biha/kdhande_forecasting/hf_cache',
    'limit_traces': None,
}


def load_config(path: Optional[str]) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    if path:
        text = Path(path).read_text()
        if path.endswith('.json'):
            user = json.loads(text)
        else:
            import yaml
            user = yaml.safe_load(text) or {}
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise SystemExit(f'unknown config keys: {sorted(unknown)}')
        cfg.update(user)
    return cfg


def _resolve(p: Optional[str]) -> Optional[Path]:
    if p is None:
        return None
    q = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return q if q.is_absolute() else REPO / q


# ============================================================================ traces
def _trace_id_filter(spec: Any) -> Optional[set]:
    if not spec:
        return None
    if isinstance(spec, (list, tuple)):
        return {str(x) for x in spec}
    p = _resolve(str(spec))
    return {x.strip() for x in p.read_text().split() if x.strip()}


def trace_list(cfg: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """[(uid, path)] in a deterministic order (index order, or sorted explicit paths)."""
    out: List[Tuple[str, str]] = []
    if cfg.get('trace_paths'):
        for p in sorted(str(_resolve(x)) for x in cfg['trace_paths']):
            out.append((Path(p).stem, p))
    else:
        want = _trace_id_filter(cfg.get('trace_ids'))
        idx = _resolve(cfg['trace_index'])
        with open(idx) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    out.append((str(r.get('trace_id') or Path(r['path']).stem), str(r['path'])))
        if want is not None:
            last: Dict[str, int] = {}
            for i, (u, _) in enumerate(out):
                if u in want:
                    last[u] = i                                  # duplicate index lines: last wins
            missing = sorted(want - set(last))
            if missing:
                raise SystemExit(f'{len(missing)} requested trace ids not in the index, e.g. {missing[:3]}')
            out = [out[i] for i in sorted(last.values())]
    if cfg.get('limit_traces'):
        out = out[: int(cfg['limit_traces'])]
    return out


@contextlib.contextmanager
def observe_flags(flags: Mapping[str, Any]) -> Iterator[None]:
    """Temporarily set ``core.observe.FLAGS`` (the documented content-policy switches)."""
    bad = set(flags) - set(OBS.FLAGS)
    if bad:
        raise SystemExit(f'unknown observe FLAGS {sorted(bad)}; known: {sorted(OBS.FLAGS)}')
    old = dict(OBS.FLAGS)
    OBS.FLAGS.update(flags)
    try:
        yield
    finally:
        OBS.FLAGS.clear()
        OBS.FLAGS.update(old)


def shard_of(key: str, num_shards: int) -> int:
    return int(key[:8], 16) % int(num_shards)


def _shard_file(texts_dir: Path, i: int, n: int) -> Path:
    return texts_dir / f'texts-s{i:04d}-of-{n:04d}.jsonl'


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def _observe_digest() -> str:
    return hashlib.sha256(Path(OBS.__file__).read_bytes()).hexdigest()


# ============================================================================ collect
def stage_collect(cfg: Mapping[str, Any], force: bool = False) -> int:
    texts_dir = _resolve(cfg['texts_dir'])
    n = int(cfg['num_shards'])
    traces = trace_list(cfg)
    tl_digest = hashlib.sha256('\n'.join(f'{u}\t{p}' for u, p in traces).encode()).hexdigest()
    flags = [dict(OBS.FLAGS, **(f or {})) for f in (cfg['content_flags'] or [{}])]
    ident = {'num_shards': n, 'trace_list_sha256': tl_digest, 'n_traces': len(traces),
             'content_flags': flags, 'observe_py_sha256': _observe_digest()}
    man_path = texts_dir / COLLECT_MANIFEST
    if man_path.exists() and not force:
        old = json.loads(man_path.read_text())
        if all(old.get(k) == v for k, v in ident.items()):
            _log(event='collect_skip', reason='already complete', texts_dir=str(texts_dir))
            return EXIT_OK
        raise SystemExit(f'{man_path} exists with different parameters; use a new texts_dir or --force')
    texts_dir.mkdir(parents=True, exist_ok=True)
    tmp = [texts_dir / f'.tmp-{os.getpid()}-{_shard_file(texts_dir, i, n).name}' for i in range(n)]
    fh = [open(p, 'w', encoding='utf-8') for p in tmp]
    seen = set()
    counts = [0] * n
    chars = [0] * n
    by_type: Dict[str, List[int]] = {}
    n_events = 0
    t0 = time.time()
    t_read = 0.0
    try:
        for ti, (uid, path) in enumerate(traces):
            ta = time.time()
            with open(path, 'rb') as f:
                tr = json.loads(f.read())
            t_read += time.time() - ta
            for fl in flags:
                with observe_flags(fl):
                    ex = OBS.observe_trace(tr, uid)
                for e in ex.events:
                    n_events += 1
                    k = content_key(e.content)
                    bt = by_type.setdefault(e.event_type, [0, 0])
                    bt[0] += 1
                    if k in seen:
                        continue
                    seen.add(k)
                    bt[1] += 1
                    s = shard_of(k, n)
                    fh[s].write(json.dumps({'k': k, 't': e.content}, ensure_ascii=False) + '\n')
                    counts[s] += 1
                    chars[s] += len(e.content)
            if (ti + 1) % 1000 == 0:
                _log(event='collect_progress', traces=ti + 1, of=len(traces), unique=len(seen),
                     events=n_events, elapsed_s=round(time.time() - t0, 1))
    finally:
        for f in fh:
            f.close()
    shards = []
    for i in range(n):
        final = _shard_file(texts_dir, i, n)
        os.replace(tmp[i], final)
        shards.append({'file': final.name, 'n': counts[i], 'chars': chars[i], 'sha256': _sha256_file(final)})
    man = dict(ident, n_events_observed=n_events, n_unique=len(seen), shards=shards,
               unique_by_event_type={k: {'events': v[0], 'unique_new': v[1]} for k, v in sorted(by_type.items())},
               seconds=round(time.time() - t0, 2), read_seconds=round(t_read, 2), host=socket.gethostname(),
               created=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    man['collect_digest'] = hashlib.sha256(json.dumps([ident, shards], sort_keys=True).encode()).hexdigest()
    tmpm = texts_dir / f'.tmp-{os.getpid()}-{COLLECT_MANIFEST}'
    tmpm.write_text(json.dumps(man, indent=1, sort_keys=True))
    os.replace(tmpm, man_path)
    _log(event='collect_done', traces=len(traces), events=n_events, unique=len(seen), seconds=man['seconds'])
    return EXIT_OK


def _load_collect(cfg: Mapping[str, Any]) -> Tuple[Path, Dict[str, Any]]:
    texts_dir = _resolve(cfg['texts_dir'])
    p = texts_dir / COLLECT_MANIFEST
    if not p.exists():
        raise SystemExit(f'{p} missing: run --stage collect first')
    man = json.loads(p.read_text())
    if int(man['num_shards']) != int(cfg['num_shards']):
        raise SystemExit(f'num_shards {cfg["num_shards"]} != collected {man["num_shards"]}')
    if man['observe_py_sha256'] != _observe_digest():
        _log(event='warning', msg='core/observe.py changed since collect; contents may differ from the '
                                  'current observation policy -- re-run collect into a new texts_dir')
    return texts_dir, man


def _read_shard(texts_dir: Path, i: int, n: int) -> Iterator[Tuple[str, str]]:
    with open(_shard_file(texts_dir, i, n), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            yield r['k'], r['t']


# ============================================================================ embed
def _spec(cfg: Mapping[str, Any]):
    return get_spec(cfg['encoder'], **dict(cfg.get('overrides') or {}))


def _encoder(cfg: Mapping[str, Any], allow_cpu: bool):
    spec = _spec(cfg)
    if spec.model_id.startswith('dummy:'):
        return build_text_encoder(spec)
    return build_text_encoder(spec, device=cfg['device'], batch_size=int(cfg['batch_size']),
                              max_batch_tokens=int(cfg['max_batch_tokens']), allow_cpu=allow_cpu,
                              cache_dir=None)


def stage_embed(cfg: Mapping[str, Any], shards: Sequence[int], allow_cpu: bool,
                max_seconds: Optional[float], t_start: float) -> int:
    texts_dir, man = _load_collect(cfg)
    n = int(cfg['num_shards'])
    spec = _spec(cfg)
    store = EmbeddingStore.create(_resolve(cfg['store_root']), spec, storage_dtype=cfg['storage_dtype'])
    enc = None
    load_s = None
    flush = int(cfg['flush_rows'])
    job = os.environ.get('SLURM_JOB_ID')
    for i in shards:
        if not 0 <= i < n:
            raise SystemExit(f'shard index {i} outside [0, {n})')
        todo = [(k, t) for k, t in _read_shard(texts_dir, i, n)]
        _, found = store.lookup_index([k for k, _ in todo])
        todo = [kt for kt, f in zip(todo, found) if not f]
        todo.sort(key=lambda kt: kt[0])
        _log(event='shard_start', shard=i, num_shards=n, collected=man['shards'][i]['n'],
             remaining=len(todo), store=str(store.path), encoder_id=store.encoder_id)
        if not todo:
            continue
        if enc is None:
            enc = _encoder(cfg, allow_cpu)
            tl = time.time()
            if hasattr(enc, 'load_model'):
                enc.load_model()
            load_s = round(time.time() - tl, 2)
            _log(event='encoder_loaded', encoder_id=enc.encoder_id, seconds=load_s,
                 device=getattr(enc, 'device', 'cpu'))
            _cuda_reset_peak(enc)
            if enc.encoder_id != store.encoder_id:
                raise SystemExit(f'encoder id {enc.encoder_id} != store id {store.encoder_id}')
        wid = f's{i:04d}of{n:04d}' + (f'-j{job}' if job else '')
        run = {'writer': wid, 'shard': i, 'host': socket.gethostname(), 'started': time.time(),
               'chunks': [], 'encoder_id': store.encoder_id, 'slurm_job_id': job,
               'device': str(getattr(enc, 'device', 'cpu')), 'gpu_name': _gpu_name(enc),
               'model_load_seconds': load_s,
               'batch_size': cfg.get('batch_size'), 'max_batch_tokens': cfg.get('max_batch_tokens')}
        w = store.writer(wid, flush_rows=10 ** 12)          # explicit flush per chunk
        last_chunk_s = 0.0
        for c0 in range(0, len(todo), flush):
            if _STOP['flag']:
                break
            if max_seconds is not None and (time.time() - t_start) + 1.5 * last_chunk_s > max_seconds:
                _STOP['flag'], _STOP['signal'] = True, 'max_seconds'
                break
            chunk = todo[c0:c0 + flush]
            tc = time.time()
            keys = [k for k, _ in chunk]
            vecs = enc.encode_texts([t for _, t in chunk])
            w.add(keys, vecs)
            trunc = truncation_record(enc, keys, w.pending_keys())     # committed with the part
            part = w.flush(meta={'truncation': trunc})
            last_chunk_s = time.time() - tc
            st = dict(getattr(enc, 'last_stats', {}) or {})
            rec = {'part': part, 'rows': len(chunk), 'seconds': round(last_chunk_s, 3),
                   'tokens': st.get('n_tokens'), 'padded_tokens': st.get('n_padded_tokens'),
                   'tokens_per_s': (round(st['n_tokens'] / last_chunk_s, 1)
                                    if st.get('n_tokens') and last_chunk_s > 0 else None),
                   'n_truncated': trunc['n_truncated'], 'n_body_tokens_dropped': trunc['n_body_tokens_dropped'],
                   'max_body_tokens': trunc['max_body_tokens']}
            run['chunks'].append(rec)
            _log(event='chunk', shard=i, done=min(c0 + flush, len(todo)), of=len(todo), **rec)
            if trunc['n_truncated']:
                _log(event='truncated', shard=i, part=part, kept_body_tokens=trunc['kept_body_tokens'],
                     texts=trunc['truncated'])
        run['finished'] = time.time()
        run['interrupted'] = _STOP['signal']
        run['peak_gpu_mem_bytes'] = _cuda_peak(enc)
        (store.path / 'runs').mkdir(exist_ok=True)
        (store.path / 'runs' / f'run-{wid}-{int(run["started"])}.json').write_text(json.dumps(run, indent=1))
        if _STOP['flag']:
            _log(event='interrupted', shard=i, reason=_STOP['signal'])
            return EXIT_INTERRUPTED
    return EXIT_OK


def _uses_cuda(enc) -> bool:
    return str(getattr(enc, 'device', 'cpu')).startswith('cuda')


def _cuda_reset_peak(enc) -> None:
    if _uses_cuda(enc):
        import torch
        torch.cuda.reset_peak_memory_stats()


def _cuda_peak(enc) -> Optional[int]:
    if _uses_cuda(enc):
        import torch
        return int(torch.cuda.max_memory_allocated())
    return None


def _gpu_name(enc) -> Optional[str]:
    if _uses_cuda(enc):
        import torch
        return torch.cuda.get_device_name()
    return None


def deadline_seconds(max_seconds: Optional[float], stop_before_end: Optional[float], t_start: float) -> Optional[float]:
    """Effective run budget: ``--max-seconds`` and/or ``SLURM_JOB_END_TIME - stop_before_end``."""
    out = max_seconds
    end = os.environ.get('SLURM_JOB_END_TIME')
    if stop_before_end is not None and end:
        try:
            b = float(end) - float(stop_before_end) - t_start
        except ValueError:
            b = None
        if b is not None:
            out = b if out is None else min(out, b)
    return out


# ============================================================================ verify / status
def stage_verify(cfg: Mapping[str, Any]) -> int:
    texts_dir, man = _load_collect(cfg)
    n = int(cfg['num_shards'])
    try:
        store = EmbeddingStore.open(_resolve(cfg['store_root']), _spec(cfg).encoder_id())
    except FileNotFoundError as exc:
        _log(event='verify', complete=False, error=str(exc))
        return EXIT_FAIL
    rep = store.verify()
    missing = []
    total = 0
    for i in range(n):
        keys = [k for k, _ in _read_shard(texts_dir, i, n)]
        total += len(keys)
        _, found = store.lookup_index(keys)
        missing.append(int((~found).sum()))
    rep.update(collect_digest=man['collect_digest'], collected=total, missing_by_shard=missing,
               complete=sum(missing) == 0, checked=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    (store.path / f'coverage-{man["collect_digest"][:12]}.json').write_text(json.dumps(rep, indent=1))
    _log(event='verify', **{k: v for k, v in rep.items() if k not in ('orphans', 'truncation')},
         n_orphans=len(rep['orphans']), truncation=_trunc_brief(rep['truncation']))
    return EXIT_OK if rep['complete'] else EXIT_FAIL


def _trunc_brief(t: Mapping[str, Any]) -> Dict[str, Any]:
    """Truncation summary for the log (the full list of truncated texts is in the coverage file)."""
    return {k: v for k, v in t.items() if k != 'truncated'}


def stage_status(cfg: Mapping[str, Any]) -> int:
    texts_dir, man = _load_collect(cfg)
    n = int(cfg['num_shards'])
    try:
        store = EmbeddingStore.open(_resolve(cfg['store_root']), _spec(cfg).encoder_id())
    except FileNotFoundError:
        store = None
    for i in range(n):
        keys = [k for k, _ in _read_shard(texts_dir, i, n)]
        have = int(store.lookup_index(keys)[1].sum()) if store is not None else 0
        _log(event='status', shard=i, collected=len(keys), stored=have)
    if store is not None:
        _log(event='truncation', **_trunc_brief(store.truncation_summary()))
    return EXIT_OK


# ============================================================================ main
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', help='YAML/JSON config (keys: see DEFAULTS)')
    ap.add_argument('--stage', required=True, choices=['collect', 'embed', 'all', 'verify', 'status'])
    ap.add_argument('--shard-index', type=int)
    ap.add_argument('--num-shards', type=int)
    ap.add_argument('--encoder')
    ap.add_argument('--store-root')
    ap.add_argument('--texts-dir')
    ap.add_argument('--trace-index')
    ap.add_argument('--limit-traces', type=int)
    ap.add_argument('--device')
    ap.add_argument('--batch-size', type=int)
    ap.add_argument('--max-batch-tokens', type=int)
    ap.add_argument('--flush-rows', type=int)
    ap.add_argument('--allow-cpu', action='store_true', help='permit a CPU encoder (dry runs only)')
    ap.add_argument('--max-seconds', type=float, help='stop cleanly (exit 99) before this budget')
    ap.add_argument('--stop-before-end', type=float, default=None,
                    help='inside Slurm: stop cleanly this many seconds before SLURM_JOB_END_TIME (exit 99)')
    ap.add_argument('--trace-ids', default=None, help='file with one logical trace id per line (restricts the index)')
    ap.add_argument('--force', action='store_true', help='redo collect even if a manifest exists')
    a = ap.parse_args(argv)
    t_start = time.time()
    cfg = load_config(a.config)
    for k in ('encoder', 'store_root', 'texts_dir', 'trace_index', 'limit_traces', 'device', 'batch_size',
              'max_batch_tokens', 'flush_rows', 'num_shards', 'trace_ids'):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    if cfg.get('hf_cache'):
        os.environ.setdefault('HF_HOME', str(cfg['hf_cache']))
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    _STOP['flag'], _STOP['signal'] = False, None
    max_seconds = deadline_seconds(a.max_seconds, a.stop_before_end, t_start)
    old = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM)}
    for s in old:
        signal.signal(s, _on_signal)
    try:
        _log(event='start', stage=a.stage, encoder=cfg['encoder'], num_shards=cfg['num_shards'],
             shard_index=a.shard_index, host=socket.gethostname())
        if a.stage == 'collect':
            return stage_collect(cfg, force=a.force)
        if a.stage == 'embed':
            if a.shard_index is None:
                ap.error('--stage embed needs --shard-index (or use --stage all)')
            return stage_embed(cfg, [a.shard_index], a.allow_cpu, max_seconds, t_start)
        if a.stage == 'all':
            rc = stage_collect(cfg, force=a.force)
            if rc != EXIT_OK:
                return rc
            rc = stage_embed(cfg, list(range(int(cfg['num_shards']))), a.allow_cpu, max_seconds, t_start)
            if rc != EXIT_OK:
                return rc
            return stage_verify(cfg)
        if a.stage == 'verify':
            return stage_verify(cfg)
        return stage_status(cfg)
    finally:
        for s, h in old.items():
            signal.signal(s, h)


if __name__ == '__main__':
    sys.exit(main())
