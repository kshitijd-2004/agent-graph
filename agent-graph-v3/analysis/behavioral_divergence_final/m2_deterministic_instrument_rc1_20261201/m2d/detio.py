"""Deterministic serialization.

Every file written by the pipeline is a pure function of its content:

* JSON: ``sort_keys=True``, fixed separators and indentation, a trailing newline;
  NumPy scalars are converted to Python scalars (repr is deterministic).
* gzip: header ``mtime=0`` and an empty file name (``gzip.open`` would embed the
  current time and the file name), fixed compression level.
* NumPy archives: a zip whose entries carry a fixed date (1980-01-01) and fixed
  permissions, written in sorted name order (``np.savez`` embeds the current
  time).  ``np.load`` reads them unchanged.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f'not JSON serializable: {type(o)}')


def dumps(obj, indent=1) -> str:
    return json.dumps(obj, indent=indent, sort_keys=True, default=_default, ensure_ascii=True) + '\n'


def line(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=_default, ensure_ascii=True, separators=(',', ':')) + '\n'


def write_json(path, obj, indent=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(dumps(obj, indent))
    os.replace(tmp, path)
    return path


class GzText:
    """Deterministic text gzip writer (context manager)."""

    def __init__(self, path, level=6):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.name + '.tmp')
        self._raw = open(self.tmp, 'wb')
        self._gz = gzip.GzipFile(filename='', mode='wb', fileobj=self._raw, compresslevel=level, mtime=0)
        self._txt = io.TextIOWrapper(self._gz, encoding='utf-8', newline='\n')

    def write(self, s: str):
        self._txt.write(s)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._txt.flush()
        self._txt.detach()
        self._gz.close()
        self._raw.close()
        if exc[0] is None:
            os.replace(self.tmp, self.path)
        else:
            self.tmp.unlink(missing_ok=True)
        return False


def write_jsonl_gz(path, rows):
    with GzText(path) as fh:
        for r in rows:
            fh.write(line(r))
    return Path(path)


def read_jsonl_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def savez(path, **arrays):
    """Deterministic replacement for np.savez (uncompressed .npy entries, fixed metadata)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name in sorted(arrays):
            arr = np.asarray(arrays[name])
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(name + '.npy', date_time=_ZIP_DATE)
            zi.external_attr = 0o600 << 16
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())
    os.replace(tmp, path)
    return path


def load_npz(path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}
