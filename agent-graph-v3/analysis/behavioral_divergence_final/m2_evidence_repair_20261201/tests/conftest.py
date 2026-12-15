import copy
import json
import sys
from functools import lru_cache
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from m2r import identity, paths  # noqa: E402


@lru_cache(maxsize=1)
def _identity():
    return identity.build_identity()


@lru_cache(maxsize=1)
def _by_trace():
    out = {}
    for k, v in _identity().items():
        if v['last_wins']:
            out[v['trace_id']] = v
    return out


@lru_cache(maxsize=64)
def _load(trace_id):
    return json.load(open(_by_trace()[trace_id]['path']))


def load_trace(trace_id):
    return copy.deepcopy(_load(trace_id))


def spec_of(trace_id):
    return paths.load_specs()[trace_id.split('.')[0]]


@pytest.fixture
def trace():
    return load_trace


@pytest.fixture
def spec():
    return spec_of
