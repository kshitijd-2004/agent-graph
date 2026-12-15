"""Stage cache with content-addressed invalidation (audit finding M1).

Every pipeline stage declares
  code      the source files it executes (this package, and read-only prior code),
  config    its parameters,
  upstream  the stages whose outputs it reads (the ``inputs`` stage hashes every
            raw input: trace index, all trace files, fixture manifests, frozen
            ledgers and frozen extractor code),
  outputs   the files it writes (relative to the scratch root).

Its key is SHA-256 over (stage name, package version, code hashes, canonical
configuration, and for every upstream stage its key and output hashes).  A stage
is skipped only when a stamp with the same key exists AND every recorded output
still has its recorded hash; otherwise its outputs are deleted and rebuilt.

Consumers never open an intermediate directly: ``require(name)`` recomputes the
expected key from the CURRENT code and configuration and raises
``StaleIntermediate`` when the stamp was written by other code, other inputs or
other upstream outputs, or when an output file changed.  An intermediate
produced by an earlier implementation therefore cannot silently enter the
pipeline (the failure mode of m2d-0.9.0's unit cache).  ``verify_all`` re-checks
every stage at the end of a run.
"""
from __future__ import annotations

import glob
import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import VERSION
from . import detio
from . import paths


class StaleIntermediate(RuntimeError):
    pass


@dataclass
class StageDef:
    name: str
    code: List[str]                        # glob patterns: relative to the package, or absolute
    upstream: List[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    outputs: List[str] = field(default_factory=list)   # relative to SCRATCH (globs allowed)
    always: bool = False                   # recompute every time (the input manifest)


REGISTRY: Dict[str, StageDef] = {}


def register(sd: StageDef) -> StageDef:
    REGISTRY[sd.name] = sd
    return sd


def _code_files(patterns: List[str]) -> List[Path]:
    out = set()
    for p in patterns:
        pat = p if p.startswith('/') else str(paths.PKG / p)
        hits = glob.glob(pat)
        if not hits:
            raise FileNotFoundError(f'code pattern matched nothing: {p}')
        out.update(Path(h) for h in hits)
    return sorted(out)


def code_hashes(patterns: List[str]) -> Dict[str, str]:
    res = {}
    for f in _code_files(patterns):
        try:
            rel = str(f.relative_to(paths.REPO))
        except ValueError:
            rel = str(f)
        res[rel] = paths.sha256_file(f)
    return res


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str)


def stamp_path(name: str) -> Path:
    return paths.stage(name) / 'STAMP.json'


def read_stamp(name: str) -> Optional[dict]:
    p = stamp_path(name)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _output_files(sd: StageDef) -> List[Path]:
    out = set()
    for pat in sd.outputs:
        hits = glob.glob(str(paths.SCRATCH / pat))
        out.update(Path(h) for h in hits)
    return sorted(out)


def content_hash(f: Path) -> str:
    """SHA-256 of a file's content; for gzip files of the DECOMPRESSED content, because the
    regenerated prior packages write gzip headers carrying the current time (their code is never
    modified).  rc1's own outputs are additionally compared raw, byte for byte, by the freeze gate."""
    if f.name.endswith('.gz'):
        import gzip
        h = hashlib.sha256()
        with gzip.open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        return 'gz:' + h.hexdigest()
    return paths.sha256_file(f)


def _hash_outputs(sd: StageDef) -> Dict[str, str]:
    return {str(f.relative_to(paths.SCRATCH)): content_hash(f) for f in _output_files(sd)}


def expected_key(name: str, _seen=None) -> str:
    """Key of a stage from the current code / configuration and the (verified) upstream stamps."""
    sd = REGISTRY[name]
    ups = {}
    for u in sd.upstream:
        st = require(u)
        ups[u] = {'key': st['key'], 'outputs': st['outputs']}
    body = {'stage': name, 'version': VERSION, 'code': code_hashes(sd.code), 'config': sd.config, 'upstream': ups}
    return hashlib.sha256(_canon(body).encode()).hexdigest()


def require(name: str) -> dict:
    """The stamp of a stage whose outputs are current; raises StaleIntermediate otherwise."""
    sd = REGISTRY[name]
    st = read_stamp(name)
    if st is None:
        raise StaleIntermediate(f'{name}: no stamp (stage never built in {paths.SCRATCH})')
    if sd.always:
        key = st['key']                       # the input manifest is its own key (content hash)
    else:
        key = expected_key(name)
    if st['key'] != key:
        raise StaleIntermediate(f'{name}: stamp key {st["key"][:12]} != expected {key[:12]} '
                                f'(code, configuration or upstream outputs changed since it was built)')
    now = _hash_outputs(sd)
    if now != st['outputs']:
        diff = sorted(set(now) ^ set(st['outputs'])) + sorted(k for k in set(now) & set(st['outputs'])
                                                              if now[k] != st['outputs'][k])
        raise StaleIntermediate(f'{name}: outputs changed after the stamp was written: {diff[:5]}')
    return st


def run(name: str, fn: Callable[[Path], None], log=print) -> dict:
    """Build a stage unless a valid stamp with the current key exists."""
    sd = REGISTRY[name]
    d = paths.stage(name)
    if not sd.always:
        key = expected_key(name)
        st = read_stamp(name)
        if st is not None and st['key'] == key:
            try:
                require(name)
                log(f'[build] {name}: cache hit {key[:12]}')
                return st
            except StaleIntermediate as exc:
                log(f'[build] {name}: stamp present but invalid ({exc}); rebuilding')
    # clear the stage's previous outputs and stamp
    for f in _output_files(sd):
        f.unlink()
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fn(d)
    outputs = _hash_outputs(sd)
    if not outputs and sd.outputs:
        raise RuntimeError(f'{name}: declared outputs {sd.outputs} were not written')
    if sd.always:
        key = hashlib.sha256(_canon(outputs).encode()).hexdigest()
    st = {'stage': name, 'key': key, 'version': VERSION, 'code': code_hashes(sd.code), 'config': sd.config,
          'upstream': {u: read_stamp(u)['key'] for u in sd.upstream}, 'outputs': outputs}
    detio.write_json(stamp_path(name), st)
    (d / 'build_seconds.txt').write_text(f'{time.time() - t0:.1f}\n')        # timing: not a hashed output
    log(f'[build] {name}: built {key[:12]} in {time.time() - t0:.0f}s ({len(outputs)} outputs)')
    return st


def verify_all() -> dict:
    """Re-check every registered stage that has a stamp; returns {stage: key}."""
    res = {}
    for name in REGISTRY:
        if read_stamp(name) is None:
            continue
        res[name] = require(name)['key']
    return res
