"""Content-representation interface shared by every content-aware method.

A ``ContentEmbeddings`` object maps each observed event to a fixed vector computed from that
event's ``content`` string ALONE (no execution-level context, no other events), so an event's
embedding is identical in every prefix that contains it.  All content-aware methods receive the
same object, i.e. the same encoder, the same truncation and the same cache.

Implementations
---------------
HashingContentEncoder   deterministic, dependency-free feature hashing of word uni/bi-grams;
                        used by unit tests and as a cheap content baseline.
NullContent             content-free configuration (zero-width).
features.encoders       pretrained transformer encoders with an on-disk per-event cache
                        (keyed by encoder id + SHA-256 of the content text).
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol, runtime_checkable

import numpy as np

from .schema import ObservedExecution


@runtime_checkable
class ContentEmbeddings(Protocol):
    dim: int
    encoder_id: str

    def event_matrix(self, ex: ObservedExecution) -> np.ndarray:
        """float32 array [len(ex.events), dim]; row i depends only on ex.events[i].content."""
        ...


def content_key(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


class NullContent:
    dim = 0
    encoder_id = 'null'

    def event_matrix(self, ex: ObservedExecution) -> np.ndarray:
        return np.zeros((len(ex.events), 0), np.float32)


_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|\d+(?:[.,]\d+)*|[^\sA-Za-z0-9]")


class HashingContentEncoder:
    """Signed feature hashing of lower-cased unigrams and bigrams, L2-normalized."""

    def __init__(self, dim: int = 64, max_chars: int = 20000):
        self.dim = int(dim)
        self.max_chars = int(max_chars)
        self.encoder_id = f'hashing-v1-d{self.dim}-c{self.max_chars}'
        self._cache: dict = {}

    def encode_text(self, text: str) -> np.ndarray:
        k = content_key(text)
        v = self._cache.get(k)
        if v is not None:
            return v
        v = np.zeros(self.dim, np.float32)
        toks = _TOK.findall(text[: self.max_chars].lower())
        grams = toks + [a + ' ' + b for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), 'little')
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = float(np.linalg.norm(v))
        if n > 0:
            v /= n
        self._cache[k] = v
        return v

    def event_matrix(self, ex: ObservedExecution) -> np.ndarray:
        if not ex.events:
            return np.zeros((0, self.dim), np.float32)
        return np.stack([self.encode_text(e.content) for e in ex.events]).astype(np.float32)
