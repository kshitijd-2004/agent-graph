"""The comparison frame (built by experiments/s20_frame.py).

targets   16,767 logical perturbed IDs of the frozen ledger; 16,680 have an early benign
          triple (reps 0-2 of the same fixture x topology) and three rows (reference pairs
          01 / 02 / 12); the PRIMARY row of each ID depends on the reference-pair policy:
          'shape' (m2r's pre-scoring rule, m2d-0.9.0) or 'wiring' (rc1: same-wiring pair
          preferred, score-independent).  87 IDs have no early pair (unknown by construction).
benign    every rotation of an early triple under every checkpoint template of its family x
          topology whose keys exist in all three runs (calibration candidates)
heldout   benign repetitions >= 3 scored like targets (never references or calibration units)
"""
from __future__ import annotations

import collections
import gzip
import json
from functools import lru_cache

import numpy as np

from . import build as B
from . import detio, paths


@lru_cache(maxsize=1)
def load():
    B.require('frame')
    rows = list(detio.read_jsonl_gz(paths.stage('frame') / 'frame.json.gz'))
    masks = detio.load_npz(paths.stage('frame') / 'masks.npz')
    return {'rows': rows, 'masks': masks}


def primary_targets(fr, policy='wiring'):
    m = fr['masks']['primary_wiring' if policy == 'wiring' else 'primary_shape']
    return [r for r in fr['rows'] if r['kind'] == 'target' and m[r['rid']] and not r.get('collision_extra')]


def frame_ids():
    """The 16,767 logical perturbed IDs of the frozen ledger (paired frame)."""
    ids = set()
    with gzip.open(paths.FABLE_SCR / 'orig_out' / 'calls.jsonl.gz', 'rt') as fh:
        for line in fh:
            ids.add(json.loads(line)['trace_id'])
    return ids


def by_group(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[r['fixture'] + '__' + r['topology']].append(r)
    return g
