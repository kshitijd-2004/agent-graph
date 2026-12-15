"""Shared semantic content encoders and the on-disk per-event embedding store.

Every content-aware forecaster (XGBoost content features, R-GCN, DyGFormer, PropHunter) receives
ONE :class:`~forecasting.core.content.ContentEmbeddings` object built by :func:`build_content`
from the experiment config: the same encoder, the same truncation and the same cache.  The
content-free configuration is :class:`~forecasting.core.content.NullContent` (``kind: null``).
See ``docs/ENCODERS.md`` for the model comparison and the choice of the default.

Contract
--------
* The embedding of an event is a function of that event's ``content`` string ALONE
  (``ObservedEvent.content`` as produced by ``core.observe``).  No execution-level context, no
  neighbouring or future events, no prompt that mentions the task family.  Hence an event's
  vector is identical in every prefix and in every execution that contains the same text.
* Vectors are keyed by ``(encoder_id, sha256(content))``.  ``encoder_id`` pins the model
  repository, the full 40-hex revision, the token budget, the truncation rule, the pooling,
  normalization, compute dtype, output dimension and any text prefix (see
  :meth:`EncoderSpec.encoder_id`).  Changing any of them produces a different store directory.
* Production embeddings are computed ONCE per unique content by ``scripts/embed_events.py`` on
  a GPU and served by :class:`CachedContentEmbeddings`, which never computes silently: a cache
  miss raises :class:`CacheMissError` unless the caller opted in to on-the-fly computation.
  The store is the single source of truth, so floating-point effects of batch composition
  (padding length, GEMM shapes) cannot make the same text map to different vectors.

Truncation (deterministic; author decision D4, 2026-12-03)
---------------------------------------------------------
The shared token limit is ``max_tokens = 8192`` (:data:`SHARED_MAX_TOKENS`) for the default
encoder and the encoder-sensitivity encoder, set in the registry AND explicitly (``overrides``) in
both the embed and the content configs.  Texts are tokenized without special tokens; if the body
exceeds the budget ``max_tokens - n_special - n_prefix`` it is cut to ``head + tail``: the first
``round(budget * head_frac)`` tokens and the last ``budget - head`` tokens (default
``head_frac = 0.5``).  Rationale: observed contents put identifying material at the start (tool
name and arguments, file path and imports, the received message) and the agent's own output or
a document's conclusion at the end (``core.observe`` reasoning content = received delta, then
output).  In an 86-trace stratified sample the longest content has 6,402 Qwen3 tokens, so NO
content of the sample is truncated at 8,192 (at the former 4,096: 3 of 1,984 unique contents,
all code_review source files returned by ``read_text_file``; docs/ENCODERS.md sec. 3 and 6).
This is a sample measurement, not a corpus guarantee: every truncated text is counted by
:class:`PretrainedContentEncoder` (``last_stats`` / ``last_truncated``), recorded per committed
store part by ``scripts/embed_events.py`` and reported by ``EmbeddingStore.truncation_summary``
(``--stage verify`` / ``status``).  Special tokens are re-attached exactly as the model's
tokenizer would (template probed from the tokenizer, see ``_special_template``).

Long-event OPTION (off; not chosen by D4, docs/ENCODERS.md sec. 3):
``truncation='chunk_mean'`` splits an over-budget body into ``ceil(n / budget)`` contiguous,
near-equal chunks (at most ``max_chunks``; a longer body is first cut head+tail to
``max_chunks * budget`` tokens), encodes every chunk as its own sequence with the model's special
tokens, pools and L2-normalizes each chunk, averages the chunk vectors weighted by their token
counts and normalizes again.  A body within budget gives exactly the default single-sequence
vector.  The mode and ``max_chunks`` are part of the encoder id (a different store).

Store layout (``EmbeddingStore``)
---------------------------------
``<root>/<slug(encoder_id)>/``
    encoder.json                   format, encoder_id, dim, storage dtype, full spec, versions
    part-<writer>-<seq>.npy        float32/float16 [n, dim] rows (few large files)
    part-<writer>-<seq>.keys.npy   |S64 hex sha256 of the content, row-aligned
    manifest-<writer>.jsonl        append-only; one committed part per line with n, dim and the
                                   sha256 of both files (plus, from the embedding job, the
                                   ``truncation`` record of the part's texts).  A part is visible
                                   only once its line exists (files are written to temporary
                                   names, fsync'ed and renamed first), so a crash leaves at most
                                   an ignored orphan.
Each writer (one per embedding shard / Slurm array task) owns its manifest file, so concurrent
writers never append to the same file.  Readers take the union; if the same key was committed
twice, the first part in sorted part-name order wins and the duplicate is reported.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.content import ContentEmbeddings, HashingContentEncoder, NullContent, content_key
from ..core.schema import ObservedExecution

STORE_FORMAT = 'agentprop-embstore-v1'
KEY_DTYPE = np.dtype('S64')            # hex sha256
_HEX40 = re.compile(r'^[0-9a-f]{40}$')
_SAFE = re.compile(r'[^A-Za-z0-9._-]+')


class CacheMissError(KeyError):
    """An event content has no vector in the embedding store (and computing it was not allowed)."""


# ============================================================================ specification
@dataclass(frozen=True)
class EncoderSpec:
    """Everything that determines an event vector.  ``encoder_id()`` is the cache key prefix."""
    name: str
    model_id: str
    revision: Optional[str]
    dim: int                                  # native hidden size of the pooled vector
    max_tokens: int                           # total sequence budget incl. special tokens
    pooling: str                              # 'last' | 'cls' | 'mean'
    normalize: bool = True
    dtype: str = 'bfloat16'                   # compute dtype of the transformer
    truncation: str = 'head_tail'             # 'head' | 'tail' | 'head_tail' | 'chunk_mean' (option)
    head_frac: float = 0.5
    max_chunks: int = 4                       # chunk_mean only: chunks per text (id only in that mode)
    prefix: str = ''                          # constant text prefix (never task-specific)
    output_dim: Optional[int] = None          # Matryoshka truncation before normalization
    trust_remote_code: bool = False
    # documentation-only fields (not part of the id)
    license: str = ''
    params: Optional[int] = None
    notes: str = ''

    @property
    def out_dim(self) -> int:
        return int(self.output_dim or self.dim)

    def encoder_id(self) -> str:
        if self.model_id.startswith('dummy:'):
            return f'{self.model_id}|d{self.out_dim}'
        pfx = hashlib.sha256(self.prefix.encode()).hexdigest()[:8] if self.prefix else '-'
        trunc = self.truncation + (f'{self.head_frac:.2f}' if self.truncation == 'head_tail' else '')
        if self.truncation == 'chunk_mean':
            trunc = f'chunk_mean{int(self.max_chunks)}x{self.head_frac:.2f}'
        return (f'hf:{self.model_id}@{self.revision}|t{self.max_tokens}:{trunc}|pool={self.pooling}'
                f'|norm={int(self.normalize)}|{self.dtype}|d{self.out_dim}|pfx={pfx}')

    def replace(self, **kw) -> 'EncoderSpec':
        return dataclasses.replace(self, **kw)

    def to_json(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d['encoder_id'] = self.encoder_id()
        return d


#: Shared token limit of the content encoders (author decision D4, 2026-12-03): total sequence
#: budget incl. special tokens.  Longer bodies are cut head+tail (``head_frac`` 0.5) and counted.
SHARED_MAX_TOKENS = 8192

#: Registered encoders.  Revisions are the HF commit SHAs read from the Hub API on 2026-12-02
#: (``https://huggingface.co/api/models/<id>``); parameter counts from the same API
#: (safetensors metadata).  Benchmarks, licenses and the selection rationale: docs/ENCODERS.md.
REGISTRY: Dict[str, EncoderSpec] = {
    # DEFAULT: one shared encoder for every content-aware method.  Context 32k (model card); the
    # shared limit SHARED_MAX_TOKENS applies (D4).
    'qwen3-embedding-0.6b': EncoderSpec(
        name='qwen3-embedding-0.6b', model_id='Qwen/Qwen3-Embedding-0.6B',
        revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', dim=1024, max_tokens=SHARED_MAX_TOKENS,
        pooling='last', normalize=True, dtype='bfloat16', license='Apache-2.0', params=595776512,
        notes='decoder-only (Qwen3); EOS appended by the tokenizer post-processor; documents are '
              'embedded without an instruction (model card: no instruction on the document side)'),
    # ENCODER SENSITIVITY: 4x fewer parameters, native transformers (ModernBERT); its native
    # 8192-token context equals the shared limit, same head+tail policy (D4).
    'gte-modernbert-base': EncoderSpec(
        name='gte-modernbert-base', model_id='Alibaba-NLP/gte-modernbert-base',
        revision='e7f32e3c00f91d699e8c43b53106206bcc72bb22', dim=768, max_tokens=SHARED_MAX_TOKENS,
        pooling='cls', normalize=True, dtype='float32', license='Apache-2.0', params=149014272,
        notes='encoder-only; CLS pooling per 1_Pooling/config.json; weights stored as fp16'),
    # Alternatives kept for sensitivity analyses (not defaults; no config uses them; see
    # docs/ENCODERS.md).  bge-m3 (8192 native) follows the shared limit; e5 / MiniLM keep their
    # native 512 / 256-token limits.
    'bge-m3': EncoderSpec(
        name='bge-m3', model_id='BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181',
        dim=1024, max_tokens=SHARED_MAX_TOKENS, pooling='cls', normalize=True, dtype='float32', license='MIT',
        params=None, notes='XLM-R large backbone (~568M per model card); dense vector only; '
                           'weights only as pytorch_model.bin (no safetensors) at this revision'),
    'e5-base-v2': EncoderSpec(
        name='e5-base-v2', model_id='intfloat/e5-base-v2',
        revision='f52bf8ec8c7124536f0efb74aca902b2995e5bcd', dim=768, max_tokens=512,
        pooling='mean', normalize=True, dtype='float32', prefix='query: ', license='MIT',
        params=109482752, notes="512-token limit; model card prescribes the 'query: ' prefix for "
                                'symmetric / feature use'),
    'all-minilm-l6-v2': EncoderSpec(
        name='all-minilm-l6-v2', model_id='sentence-transformers/all-MiniLM-L6-v2',
        revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', dim=384, max_tokens=256,
        pooling='mean', normalize=True, dtype='float32', license='Apache-2.0', params=22713728,
        notes='trained at 256 tokens (sentence_bert_config max_seq_length); drops ~45 % of '
              'unique-content tokens on the corpus sample'),
    # Test / dry-run encoder: no model, no download.  Not a content baseline.
    'dummy': EncoderSpec(
        name='dummy', model_id='dummy:sha256-gauss', revision=None, dim=16, max_tokens=0,
        pooling='none', normalize=True, dtype='float32', notes='tests and CPU dry runs only'),
}
DEFAULT_ENCODER = 'qwen3-embedding-0.6b'
FALLBACK_ENCODER = 'gte-modernbert-base'


def get_spec(name_or_spec: Union[str, EncoderSpec, Mapping[str, Any]], **overrides) -> EncoderSpec:
    """Registry lookup (by name) with field overrides, or pass-through of a spec / spec dict."""
    if isinstance(name_or_spec, EncoderSpec):
        spec = name_or_spec
    elif isinstance(name_or_spec, Mapping):
        d = {k: v for k, v in name_or_spec.items() if k != 'encoder_id'}
        spec = EncoderSpec(**d)
    else:
        if name_or_spec not in REGISTRY:
            raise KeyError(f'unknown encoder {name_or_spec!r}; registered: {sorted(REGISTRY)}')
        spec = REGISTRY[name_or_spec]
    overrides = {k: v for k, v in overrides.items() if v is not None}
    return spec.replace(**overrides) if overrides else spec


# ============================================================================ truncation
TRUNCATION_MODES = ('head', 'tail', 'head_tail', 'chunk_mean')


def split_chunks(ids: Sequence[int], budget: int, max_chunks: int = 4, head_frac: float = 0.5) -> List[List[int]]:
    """``chunk_mean`` option: contiguous, near-equal chunks of at most ``budget`` tokens.

    A body within budget is one chunk (identical to no truncation).  A body longer than
    ``max_chunks * budget`` is first cut head+tail to that length (``head_frac``).  Chunk sizes
    differ by at most one token (no tiny trailing chunk)."""
    ids = list(ids)
    if budget <= 0:
        raise ValueError(f'non-positive token budget {budget}')
    if max_chunks < 1:
        raise ValueError(f'max_chunks must be >= 1, got {max_chunks}')
    if len(ids) <= budget:
        return [ids]
    ids = truncate_ids(ids, budget * int(max_chunks), 'head_tail', head_frac)
    n = -(-len(ids) // budget)
    q, r = divmod(len(ids), n)
    out, i = [], 0
    for c in range(n):
        size = q + (1 if c < r else 0)
        out.append(ids[i:i + size])
        i += size
    return out


def truncate_ids(ids: Sequence[int], budget: int, mode: str = 'head_tail',
                 head_frac: float = 0.5) -> List[int]:
    """Deterministic token-level truncation of a body to ``budget`` tokens."""
    ids = list(ids)
    if budget < 0:
        raise ValueError(f'negative token budget {budget}')
    if len(ids) <= budget:
        return ids
    if budget == 0:
        return []
    if mode == 'head':
        return ids[:budget]
    if mode == 'tail':
        return ids[len(ids) - budget:]
    if mode == 'head_tail':
        h = int(round(budget * float(head_frac)))
        h = min(max(h, 0), budget)
        return ids[:h] + ids[len(ids) - (budget - h):]
    raise ValueError(f'unknown truncation mode {mode!r}')


# ============================================================================ encoders
class _TextEncoderBase:
    """``encode_texts`` + an in-process memo -> ``event_matrix`` (ContentEmbeddings protocol).

    The memo guarantees that, within one process, every occurrence of a text receives the
    bit-identical vector even if it was first encoded inside a different batch."""
    dim: int
    encoder_id: str
    spec: EncoderSpec

    def __init__(self):
        self._memo: Dict[str, np.ndarray] = {}
        self.memoize = True
        #: body length (tokens without special tokens / prefix) of every text of the last
        #: ``encode_texts`` call, aligned with its input (truncation accounting, D4)
        self.last_body_tokens: List[int] = []

    def kept_body_tokens(self) -> Optional[int]:
        """Most body tokens of one text that reach the model (``None`` = no limit).  A text with a
        longer body is truncated (tokens dropped).  Subclasses with a token limit override this."""
        return None

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def encode_unique(self, texts: Sequence[str]) -> np.ndarray:
        """Encode with memoization by content hash (each distinct text computed once)."""
        keys = [content_key(t) for t in texts]
        todo: Dict[str, str] = {}
        for k, t in zip(keys, texts):
            if k not in self._memo and k not in todo:
                todo[k] = t
        if todo:
            ks = list(todo)
            vecs = self.encode_texts([todo[k] for k in ks])
            for k, v in zip(ks, vecs):
                v = np.array(v, np.float32)
                v.setflags(write=False)
                self._memo[k] = v
        if not texts:
            return np.zeros((0, max(int(self.dim), 0)), np.float32)
        return np.stack([self._memo[k] for k in keys]).astype(np.float32, copy=False)

    def event_matrix(self, ex: ObservedExecution) -> np.ndarray:
        return self.encode_unique([e.content for e in ex.events])


class DummyTextEncoder(_TextEncoderBase):
    """Deterministic pseudo-embedding seeded by sha256(text).  Tests and dry runs only.

    Unit-norm Gaussian vectors: equal texts -> equal vectors, distinct texts -> (almost surely)
    distinct vectors.  Carries no semantics; never use it as a content baseline."""

    def __init__(self, dim: int = 16, spec: Optional[EncoderSpec] = None):
        super().__init__()
        self.spec = (spec or REGISTRY['dummy']).replace(dim=int(dim), output_dim=None)
        self.dim = self.spec.out_dim
        self.encoder_id = self.spec.encoder_id()
        self.n_calls = 0
        self.last_stats: Dict[str, float] = {}

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.n_calls += 1
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(t.encode('utf-8', 'surrogatepass')).digest()[:8], 'little')
            v = np.random.default_rng(seed).standard_normal(self.dim)
            out[i] = (v / np.linalg.norm(v)).astype(np.float32)
        self.last_body_tokens = [len(t) for t in texts]          # "tokens" = characters; no limit
        self.last_stats = {'n_texts': len(texts), 'n_tokens': float(sum(len(t) for t in texts)),
                           'n_padded_tokens': float(sum(len(t) for t in texts)), 'n_truncated': 0}
        return out

    def count_tokens(self, texts: Sequence[str]) -> List[int]:
        return [len(t) for t in texts]


_DTYPES = ('float32', 'bfloat16', 'float16')


def _local_revision(path: Path) -> str:
    """Digest of a local model directory (config + weights + tokenizer files), for ids."""
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob('*') if p.is_file()):
        h.update(f.relative_to(path).as_posix().encode())
        with open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
    return 'local-' + h.hexdigest()[:16]


class PretrainedContentEncoder(_TextEncoderBase):
    """A pinned Hugging Face transformer used as a per-event text encoder.

    Parameters mirror :class:`EncoderSpec`.  ``revision`` must be a full 40-hex commit SHA
    unless ``allow_unpinned`` (tests with local directories).  ``device='cpu'`` requires
    ``allow_cpu=True``: corpus embedding on a login-node CPU is a mistake we refuse to make by
    default.  ``max_batch_tokens`` caps padded tokens per forward pass (length-sorted batches).

    The tokenizer and model load lazily, so a spec-only object is cheap (``load_tokenizer``
    alone suffices for token counting / truncation checks without downloading weights).
    """

    def __init__(self, model_id: str, revision: Optional[str], max_tokens: int, pooling: str,
                 normalize: bool = True, dtype: str = 'bfloat16', batch_size: int = 64,
                 device: str = 'cuda', *, truncation: str = 'head_tail', head_frac: float = 0.5,
                 prefix: str = '', output_dim: Optional[int] = None, trust_remote_code: bool = False,
                 max_chunks: int = 4,
                 max_batch_tokens: Optional[int] = 65536, cache_dir: Optional[str] = None,
                 local_files_only: bool = False, allow_unpinned: bool = False, allow_cpu: bool = False,
                 attn_implementation: Optional[str] = 'sdpa', dim: Optional[int] = None,
                 name: Optional[str] = None):
        super().__init__()
        if pooling not in ('last', 'cls', 'mean'):
            raise ValueError(f'pooling must be last|cls|mean, got {pooling!r}')
        if dtype not in _DTYPES:
            raise ValueError(f'dtype must be one of {_DTYPES}, got {dtype!r}')
        if truncation not in TRUNCATION_MODES:
            raise ValueError(f'unknown truncation {truncation!r}')
        if int(max_chunks) < 1:
            raise ValueError(f'max_chunks must be >= 1, got {max_chunks}')
        local = Path(model_id).is_dir()
        if local and not revision:
            revision = _local_revision(Path(model_id))
        if not local and not (isinstance(revision, str) and _HEX40.match(revision)) and not allow_unpinned:
            raise ValueError(f'revision of {model_id} must be a full 40-hex commit SHA (got {revision!r}); '
                             'pass allow_unpinned=True only for experiments that are not cached')
        if str(device).startswith('cpu') and not allow_cpu:
            raise RuntimeError('PretrainedContentEncoder on CPU is disabled (pass allow_cpu=True for '
                               'tests / tiny dry runs; corpus embedding runs on a GPU node)')
        self.model_id, self.revision = model_id, revision
        self.max_tokens, self.pooling, self.normalize = int(max_tokens), pooling, bool(normalize)
        self.dtype, self.batch_size, self.device = dtype, int(batch_size), str(device)
        self.truncation, self.head_frac, self.prefix = truncation, float(head_frac), prefix
        self.max_chunks = int(max_chunks)
        self.output_dim = int(output_dim) if output_dim else None
        self.trust_remote_code = bool(trust_remote_code)
        self.max_batch_tokens = int(max_batch_tokens) if max_batch_tokens else None
        self.cache_dir, self.local_files_only = cache_dir, bool(local_files_only)
        self.attn_implementation = attn_implementation
        self._declared_dim = int(dim) if dim else None
        self._name = name or model_id
        self.tokenizer = None
        self.model = None
        self._pre: List[int] = []
        self._suf: List[int] = []
        self._prefix_ids: List[int] = []
        self._pad_id = 0
        self.last_stats: Dict[str, float] = {}
        # dim is known from the declared spec; verified against the model config on load
        self.dim = self._output_dim_from(self._declared_dim) if self._declared_dim else -1
        self.spec = self._spec()
        self.encoder_id = self.spec.encoder_id()

    # ------------------------------------------------------------------ construction helpers
    @classmethod
    def from_spec(cls, spec: Union[str, EncoderSpec], **kw) -> 'PretrainedContentEncoder':
        """Build from a registry name / spec; keyword arguments override spec fields (and thereby
        the encoder id, e.g. ``dtype='float32'``) or set runtime options (device, batch_size)."""
        s = get_spec(spec) if isinstance(spec, str) else spec
        if s.model_id.startswith('dummy:'):
            raise ValueError('use DummyTextEncoder for the dummy spec')
        args = dict(model_id=s.model_id, revision=s.revision, max_tokens=s.max_tokens, pooling=s.pooling,
                    normalize=s.normalize, dtype=s.dtype, truncation=s.truncation, head_frac=s.head_frac,
                    prefix=s.prefix, output_dim=s.output_dim, trust_remote_code=s.trust_remote_code,
                    max_chunks=s.max_chunks, dim=s.dim, name=s.name)
        args.update(kw)
        return cls(**args)

    def _output_dim_from(self, hidden: int) -> int:
        return int(self.output_dim or hidden)

    def _spec(self) -> EncoderSpec:
        return EncoderSpec(name=self._name, model_id=self.model_id, revision=self.revision,
                           dim=int(self._declared_dim or max(self.dim, 0)), max_tokens=self.max_tokens,
                           pooling=self.pooling, normalize=self.normalize, dtype=self.dtype,
                           truncation=self.truncation, head_frac=self.head_frac, prefix=self.prefix,
                           output_dim=self.output_dim, trust_remote_code=self.trust_remote_code,
                           max_chunks=self.max_chunks)

    # ------------------------------------------------------------------ loading
    def load_tokenizer(self):
        if self.tokenizer is not None:
            return self.tokenizer
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision if not Path(self.model_id).is_dir() else None,
                                            cache_dir=self.cache_dir, local_files_only=self.local_files_only,
                                            trust_remote_code=self.trust_remote_code)
        tok.model_max_length = int(1e12)        # we truncate ourselves; silence length warnings
        self.tokenizer = tok
        self._pre, self._suf = _special_template(tok)
        self._prefix_ids = list(tok(self.prefix, add_special_tokens=False)['input_ids']) if self.prefix else []
        pad = tok.pad_token_id
        if pad is None:
            pad = tok.eos_token_id if tok.eos_token_id is not None else 0
        self._pad_id = int(pad)
        if self.body_budget() <= 0:
            raise ValueError(f'max_tokens={self.max_tokens} leaves no room for content '
                             f'(special={len(self._pre) + len(self._suf)}, prefix={len(self._prefix_ids)})')
        return tok

    def load_model(self):
        if self.model is not None:
            return self.model
        import torch
        from transformers import AutoModel
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError(f'device {self.device!r} requested but CUDA is not available')
        self.load_tokenizer()
        kw: Dict[str, Any] = dict(dtype=getattr(torch, self.dtype), cache_dir=self.cache_dir,
                                  local_files_only=self.local_files_only,
                                  trust_remote_code=self.trust_remote_code)
        if not Path(self.model_id).is_dir():
            kw['revision'] = self.revision
        if self.attn_implementation:
            kw['attn_implementation'] = self.attn_implementation
        model = AutoModel.from_pretrained(self.model_id, **kw)
        model.eval().to(self.device)
        hidden = int(getattr(model.config, 'hidden_size'))
        if self._declared_dim and hidden != self._declared_dim:
            raise ValueError(f'{self.model_id}: hidden size {hidden} != declared dim {self._declared_dim}')
        self.model = model
        self.dim = self._output_dim_from(hidden)
        if not self._declared_dim:                  # local model without a declared dim
            self._declared_dim = hidden
            self.spec = self._spec()
            self.encoder_id = self.spec.encoder_id()
        return model

    def body_budget(self) -> int:
        return self.max_tokens - len(self._pre) - len(self._suf) - len(self._prefix_ids)

    def kept_body_tokens(self) -> int:
        """Body tokens of one text that reach the model: the single-sequence budget (head / tail /
        head_tail), or ``max_chunks`` budgets (``chunk_mean``).  Longer bodies lose tokens."""
        self.load_tokenizer()
        b = self.body_budget()
        return b * self.max_chunks if self.truncation == 'chunk_mean' else b

    # ------------------------------------------------------------------ tokenization
    def tokenize(self, texts: Sequence[str]) -> List[List[int]]:
        """Final input ids (special tokens + prefix + truncated body) for each text.
        (``chunk_mean``: the first chunk only; use :meth:`tokenize_chunks`.)"""
        return [ch[0] for ch in self.tokenize_chunks(texts)]

    def tokenize_chunks(self, texts: Sequence[str]) -> List[List[List[int]]]:
        """Per text, the list of model input sequences: one sequence (truncation modes) or one per
        chunk (``chunk_mean``), each with the special tokens and prefix attached.  Records the
        body length of every text in ``last_body_tokens`` (truncation accounting)."""
        tok = self.load_tokenizer()
        if not texts:
            self.last_body_tokens = []
            return []
        body = tok(list(texts), add_special_tokens=False)['input_ids']
        self.last_body_tokens = [len(ids) for ids in body]
        b = self.body_budget()
        wrap = lambda ids: self._pre + self._prefix_ids + list(ids) + self._suf  # noqa: E731
        if self.truncation == 'chunk_mean':
            return [[wrap(c) for c in split_chunks(ids, b, self.max_chunks, self.head_frac)] for ids in body]
        return [[wrap(truncate_ids(ids, b, self.truncation, self.head_frac))] for ids in body]

    def count_tokens(self, texts: Sequence[str]) -> List[int]:
        return [sum(len(c) for c in chs) for chs in self.tokenize_chunks(texts)]

    # ------------------------------------------------------------------ encoding
    def _batches(self, lengths: Sequence[int]) -> List[List[int]]:
        """Length-sorted (descending, ties by index) batches under batch_size / max_batch_tokens."""
        order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
        out: List[List[int]] = []
        cur: List[int] = []
        for i in order:
            longest = lengths[cur[0]] if cur else lengths[i]
            if cur and (len(cur) >= self.batch_size or
                        (self.max_batch_tokens and longest * (len(cur) + 1) > self.max_batch_tokens)):
                out.append(cur)
                cur = []
            cur.append(i)
        if cur:
            out.append(cur)
        return out

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Vectors of ``texts``.  ``last_stats`` additionally reports the truncation of this call
        (``n_truncated`` texts whose body exceeds :meth:`kept_body_tokens`, ``n_over_budget`` bodies
        longer than one sequence, ``n_body_tokens_dropped``, ``max_body_tokens``)."""
        if self.truncation == 'chunk_mean':
            out = self._encode_chunk_mean(texts)
        else:
            out = self._encode_sequences(self.tokenize(texts), normalize=self.normalize)
        keep, b = self.kept_body_tokens(), self.body_budget()
        lens = self.last_body_tokens
        self.last_stats.update(n_truncated=sum(n > keep for n in lens), n_over_budget=sum(n > b for n in lens),
                               n_body_tokens_dropped=float(sum(max(n - keep, 0) for n in lens)),
                               max_body_tokens=max(lens, default=0), kept_body_tokens=keep)
        return out

    def _encode_chunk_mean(self, texts: Sequence[str]) -> np.ndarray:
        """Long-event option: token-weighted mean of the normalized chunk vectors, renormalized."""
        chunks = self.tokenize_chunks(texts)
        flat = [c for chs in chunks for c in chs]
        owner = np.repeat(np.arange(len(chunks)), [len(chs) for chs in chunks])
        n_body = len(self._pre) + len(self._suf) + len(self._prefix_ids)
        w = np.asarray([max(len(c) - n_body, 1) for c in flat], np.float64)
        vec = self._encode_sequences(flat, normalize=self.normalize)
        stats_n = dict(self.last_stats)
        out = np.zeros((len(chunks), vec.shape[1] if len(flat) else max(self.dim, 0)), np.float64)
        np.add.at(out, owner, vec.astype(np.float64) * w[:, None])
        if self.normalize:
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        else:
            tot = np.zeros(len(chunks))
            np.add.at(tot, owner, w)
            out /= np.maximum(tot, 1e-12)[:, None]
        self.last_stats = dict(stats_n, n_texts=len(chunks), n_chunks=len(flat))
        return out.astype(np.float32)

    def _encode_sequences(self, ids: List[List[int]], normalize: bool) -> np.ndarray:
        import torch
        model = self.load_model()
        lengths = [len(x) for x in ids]
        out = np.zeros((len(ids), self.dim), np.float32)
        n_tok = n_pad = 0
        with torch.inference_mode():
            for batch in self._batches(lengths):
                L = max(lengths[i] for i in batch)
                inp = torch.full((len(batch), L), self._pad_id, dtype=torch.long)
                att = torch.zeros((len(batch), L), dtype=torch.long)
                for r, i in enumerate(batch):            # right padding: real positions unchanged
                    inp[r, :lengths[i]] = torch.tensor(ids[i], dtype=torch.long)
                    att[r, :lengths[i]] = 1
                inp, att = inp.to(self.device), att.to(self.device)
                hs = model(input_ids=inp, attention_mask=att).last_hidden_state.float()
                vec = _pool(hs, att, self.pooling)
                if self.output_dim:
                    vec = vec[:, :self.output_dim]
                if normalize:
                    vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
                out[batch] = vec.cpu().numpy()
                n_tok += sum(lengths[i] for i in batch)
                n_pad += L * len(batch)
        self.last_stats = {'n_texts': len(ids), 'n_tokens': float(n_tok), 'n_padded_tokens': float(n_pad)}
        return out


def _pool(hs, att, mode: str):
    """Pool [B, L, H] hidden states with a right-padded attention mask [B, L]."""
    import torch
    if mode == 'cls':
        return hs[:, 0]
    if mode == 'last':
        last = att.sum(dim=1) - 1
        return hs[torch.arange(hs.shape[0], device=hs.device), last]
    m = att.unsqueeze(-1).to(hs.dtype)
    return (hs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def _special_template(tok) -> Tuple[List[int], List[int]]:
    """(prefix ids, suffix ids) the tokenizer adds around a single sequence."""
    probe = 'alpha beta gamma 12345'
    w = list(tok(probe, add_special_tokens=True)['input_ids'])
    b = list(tok(probe, add_special_tokens=False)['input_ids'])
    for i in range(len(w) - len(b) + 1):
        if w[i:i + len(b)] == b:
            return w[:i], w[i + len(b):]
    raise ValueError('could not locate the body inside the special-token template of the tokenizer')


def truncation_record(enc: _TextEncoderBase, keys: Sequence[str],
                      committed: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Truncation record of the texts of ``enc``'s last ``encode_texts`` call (``keys`` aligned with
    them), restricted to ``committed`` keys (default: all).  Stored in the manifest line of the
    store part holding these vectors (``StoreWriter.flush(meta={'truncation': ...})``) and summed
    by :meth:`EmbeddingStore.truncation_summary`.  ``truncated`` lists ``[key, body_tokens]`` of
    every text whose body exceeded ``kept_body_tokens`` (tokens were dropped)."""
    lens = list(getattr(enc, 'last_body_tokens', []) or [])
    if len(lens) != len(keys):
        raise ValueError(f'{len(keys)} keys but the encoder recorded {len(lens)} body lengths')
    want = None if committed is None else set(committed)
    rows = [(k, int(n)) for k, n in zip(keys, lens) if want is None or k in want]
    keep = enc.kept_body_tokens()
    spec = getattr(enc, 'spec', None)
    budget = enc.body_budget() if hasattr(enc, 'body_budget') else None
    trunc = [[k, n] for k, n in rows if keep is not None and n > keep]
    return {'max_tokens': getattr(spec, 'max_tokens', None), 'mode': getattr(spec, 'truncation', None),
            'head_frac': getattr(spec, 'head_frac', None), 'body_budget': budget, 'kept_body_tokens': keep,
            'n_texts': len(rows), 'n_truncated': len(trunc),
            'n_over_budget': sum(budget is not None and n > budget for _, n in rows),
            'n_body_tokens': int(sum(n for _, n in rows)),
            'n_body_tokens_dropped': int(sum(n - keep for _, n in trunc)),
            'max_body_tokens': max((n for _, n in rows), default=0), 'truncated': trunc}


# ============================================================================ store
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def store_dirname(encoder_id: str) -> str:
    """Readable, filesystem-safe and collision-free directory name for an encoder id."""
    head = _SAFE.sub('_', encoder_id.split('|')[0].replace('hf:', ''))[:80].strip('_')
    return f'{head}--{hashlib.sha256(encoder_id.encode()).hexdigest()[:12]}'


def _versions() -> Dict[str, str]:
    import importlib.metadata as md
    out = {'python': platform.python_version()}
    for p in ('numpy', 'torch', 'transformers', 'tokenizers'):
        try:
            out[p] = md.version(p)
        except Exception:
            pass
    return out


def _write_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f'.tmp-{os.getpid()}-{path.name}')
    with open(tmp, 'wb') as f:
        np.save(f, arr, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class EmbeddingStore:
    """Append-only, sharded on-disk map  sha256(content) -> vector  for ONE encoder id."""

    def __init__(self, path: Path, info: Dict[str, Any], mmap: bool = True, in_memory: bool = False):
        self.path = Path(path)
        self.info = info
        self.encoder_id: str = info['encoder_id']
        self.dim: int = int(info['dim'])
        self.storage_dtype = np.dtype(info.get('storage_dtype', 'float32'))
        self.normalized = bool(info.get('spec', {}).get('normalize', False))
        self._mmap = mmap
        self._in_memory = in_memory
        self.refresh()

    # ------------------------------------------------------------------ open / create
    @classmethod
    def open(cls, root: Union[str, Path], encoder_id: str, **kw) -> 'EmbeddingStore':
        p = Path(root) / store_dirname(encoder_id)
        f = p / 'encoder.json'
        if not f.exists():
            raise FileNotFoundError(f'no embedding store for encoder {encoder_id!r} under {root} '
                                    f'(expected {p}); run forecasting/scripts/embed_events.py')
        info = json.loads(f.read_text())
        if info.get('encoder_id') != encoder_id or info.get('format') != STORE_FORMAT:
            raise ValueError(f'{f}: encoder id / format mismatch ({info.get("encoder_id")!r})')
        return cls(p, info, **kw)

    @classmethod
    def create(cls, root: Union[str, Path], spec: EncoderSpec, dim: Optional[int] = None,
               storage_dtype: str = 'float32', **kw) -> 'EmbeddingStore':
        """Open the store of ``spec``, creating ``encoder.json`` if absent (idempotent)."""
        eid = spec.encoder_id()
        p = Path(root) / store_dirname(eid)
        p.mkdir(parents=True, exist_ok=True)
        f = p / 'encoder.json'
        d = int(dim or spec.out_dim)
        if not f.exists():
            info = {'format': STORE_FORMAT, 'encoder_id': eid, 'dim': d, 'storage_dtype': storage_dtype,
                    'spec': spec.to_json(), 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                    'versions': _versions()}
            tmp = p / f'.tmp-{os.getpid()}-encoder.json'
            tmp.write_text(json.dumps(info, indent=1, sort_keys=True))
            try:
                os.link(tmp, f)                 # atomic create-if-absent (races with other shards)
            except FileExistsError:
                pass
            finally:
                tmp.unlink()
        st = cls.open(root, eid, **kw)
        if st.dim != d or st.storage_dtype != np.dtype(storage_dtype):
            raise ValueError(f'{f}: existing store has dim={st.dim}, dtype={st.storage_dtype}; '
                             f'requested dim={d}, dtype={storage_dtype}')
        return st

    # ------------------------------------------------------------------ index
    def manifest_lines(self) -> List[Dict[str, Any]]:
        out = []
        for mf in sorted(self.path.glob('manifest-*.jsonl')):
            for line in mf.read_text().splitlines():
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return sorted(out, key=lambda r: r['part'])

    def refresh(self) -> None:
        """(Re)load the manifests and build the sorted key index."""
        self.parts = self.manifest_lines()
        foreign = sorted({str(r.get('encoder_id')) for r in self.parts
                          if r.get('encoder_id') not in (None, self.encoder_id)})
        if foreign:                       # e.g. parts of a t4096 store copied into a t8192 store
            raise ValueError(f'{self.path}: manifest lists parts of other encoder ids {foreign[:3]}; '
                             f'this store serves only {self.encoder_id!r}')
        arrays, keys, src_part, src_row = [], [], [], []
        for pi, rec in enumerate(self.parts):
            k = np.load(self.path / rec['keys'], allow_pickle=False)
            a = np.load(self.path / rec['file'], mmap_mode='r' if self._mmap else None, allow_pickle=False)
            if a.shape != (rec['n'], self.dim) or k.shape != (rec['n'],):
                raise ValueError(f'{rec["file"]}: shape {a.shape} / keys {k.shape} disagree with manifest')
            arrays.append(a)
            keys.append(k.astype(KEY_DTYPE, copy=False))
            src_part.append(np.full(len(k), pi, np.int32))
            src_row.append(np.arange(len(k), dtype=np.int64))
        self._arrays = arrays
        if keys:
            K = np.concatenate(keys)
            P = np.concatenate(src_part)
            R = np.concatenate(src_row)
            order = np.lexsort((R, P, K))            # by key, then part order, then row
            K, P, R = K[order], P[order], R[order]
            first = np.ones(len(K), bool)
            first[1:] = K[1:] != K[:-1]
            self.n_duplicates = int((~first).sum())
            self._keys, self._part, self._row = K[first], P[first], R[first]
        else:
            self.n_duplicates = 0
            self._keys = np.zeros(0, KEY_DTYPE)
            self._part = np.zeros(0, np.int32)
            self._row = np.zeros(0, np.int64)
        self._dense = None
        if self._in_memory and len(self._keys):
            self._dense = self._gather(np.arange(len(self._keys)))

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: str) -> bool:
        return bool(self.lookup_index([key])[1][0])

    def keys(self) -> np.ndarray:
        return self._keys

    def lookup_index(self, keys: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        q = np.asarray(list(keys), dtype=KEY_DTYPE)
        if len(self._keys) == 0 or len(q) == 0:
            return np.zeros(len(q), np.int64), np.zeros(len(q), bool)
        idx = np.searchsorted(self._keys, q)
        idx = np.minimum(idx, len(self._keys) - 1)
        found = self._keys[idx] == q
        return idx, found

    def _gather(self, idx: np.ndarray) -> np.ndarray:
        out = np.zeros((len(idx), self.dim), np.float32)
        if len(idx) == 0:
            return out
        if self._dense is not None:
            return self._dense[idx].astype(np.float32, copy=False)
        parts = self._part[idx]
        rows = self._row[idx]
        for p in np.unique(parts):
            m = parts == p
            out[m] = np.asarray(self._arrays[p][rows[m]], np.float32)
        return out

    def get(self, keys: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """(float32 [n, dim] with zero rows for misses, found mask)."""
        idx, found = self.lookup_index(keys)
        out = np.zeros((len(found), self.dim), np.float32)
        if found.any():
            out[found] = self._gather(idx[found])
        return out, found

    # ------------------------------------------------------------------ writing
    def writer(self, writer_id: str, flush_rows: int = 50000) -> 'StoreWriter':
        return StoreWriter(self, writer_id, flush_rows)

    # ------------------------------------------------------------------ integrity
    def verify(self, check_hashes: bool = True, check_values: bool = True) -> Dict[str, Any]:
        """Integrity report; raises ``ValueError`` on any failure."""
        errors: List[str] = []
        for rec in self.parts:
            for fk, hk in (('file', 'sha256'), ('keys', 'keys_sha256')):
                f = self.path / rec[fk]
                if not f.exists():
                    errors.append(f'missing {f.name}')
                elif check_hashes and _sha256_file(f) != rec[hk]:
                    errors.append(f'sha256 mismatch {f.name}')
        if check_values and len(self):
            for pi, a in enumerate(self._arrays):
                x = np.asarray(a, np.float32)
                if not np.isfinite(x).all():
                    errors.append(f'non-finite values in {self.parts[pi]["file"]}')
                if self.normalized and len(x):
                    nrm = np.linalg.norm(x, axis=1)
                    tol = 1e-2 if self.storage_dtype == np.float16 else 1e-4
                    if np.abs(nrm - 1).max() > tol:
                        errors.append(f'non-unit rows in {self.parts[pi]["file"]} (max |norm-1|='
                                      f'{np.abs(nrm - 1).max():.2e})')
        orphans = sorted({p.name for p in self.path.glob('part-*.npy')} -
                         {r['file'] for r in self.parts} - {r['keys'] for r in self.parts})
        rep = {'encoder_id': self.encoder_id, 'path': str(self.path), 'n_parts': len(self.parts),
               'n_keys': len(self), 'n_duplicates': self.n_duplicates, 'orphans': orphans,
               'digest': self.digest(), 'truncation': self.truncation_summary(), 'errors': errors}
        if errors:
            raise ValueError(f'embedding store {self.path} failed verification: {errors[:5]}')
        return rep

    def truncation_summary(self) -> Dict[str, Any]:
        """Sum of the ``truncation`` records of the committed parts (written by the embedding job).
        ``n_rows_unrecorded`` counts rows of parts without a record (written by other writers);
        ``complete`` is True when every committed row is covered.  ``truncated`` lists
        ``[key, body_tokens]`` of every truncated text (first record per key)."""
        out: Dict[str, Any] = {'n_parts': len(self.parts), 'n_rows_recorded': 0, 'n_rows_unrecorded': 0,
                               'n_truncated': 0, 'n_over_budget': 0, 'n_body_tokens': 0,
                               'n_body_tokens_dropped': 0, 'max_body_tokens': 0, 'policies': []}
        seen: Dict[str, int] = {}
        pol = set()
        for rec in self.parts:
            t = rec.get('truncation')
            if not isinstance(t, Mapping):
                out['n_rows_unrecorded'] += int(rec['n'])
                continue
            out['n_rows_recorded'] += int(t.get('n_texts', rec['n']))
            for k in ('n_over_budget', 'n_body_tokens'):
                out[k] += int(t.get(k) or 0)
            out['max_body_tokens'] = max(out['max_body_tokens'], int(t.get('max_body_tokens') or 0))
            pol.add(json.dumps({k: t.get(k) for k in ('max_tokens', 'mode', 'head_frac', 'kept_body_tokens')},
                               sort_keys=True))
            for k, n in t.get('truncated') or []:
                seen.setdefault(k, int(n))
        # one store = one encoder id = one truncation policy; several would mean mixed records
        out['policies'] = [json.loads(p) for p in sorted(pol)]
        keep = [p.get('kept_body_tokens') for p in out['policies']]
        out['n_truncated'] = len(seen)
        out['n_body_tokens_dropped'] = (int(sum(n - int(keep[0] or 0) for n in seen.values()))
                                        if len(keep) == 1 else None)
        out['share_truncated'] = out['n_truncated'] / out['n_rows_recorded'] if out['n_rows_recorded'] else None
        out['complete'] = out['n_rows_unrecorded'] == 0
        out['truncated'] = sorted([k, n] for k, n in seen.items())
        return out

    def digest(self) -> str:
        """Order-independent digest of the committed contents (for experiment manifests)."""
        h = hashlib.sha256(self.encoder_id.encode())
        for rec in self.parts:
            h.update(f"{rec['part']}:{rec['sha256']}:{rec['keys_sha256']}".encode())
        return h.hexdigest()

    def describe(self) -> Dict[str, Any]:
        return {'encoder_id': self.encoder_id, 'dim': self.dim, 'path': str(self.path),
                'n_keys': len(self), 'n_parts': len(self.parts), 'digest': self.digest(),
                'storage_dtype': str(self.storage_dtype)}


class StoreWriter:
    """Buffered writer owning ``manifest-<writer_id>.jsonl``.  One writer per process/shard."""

    def __init__(self, store: EmbeddingStore, writer_id: str, flush_rows: int = 50000):
        if not re.match(r'^[A-Za-z0-9._-]+$', writer_id):
            raise ValueError(f'writer id must be filesystem-safe, got {writer_id!r}')
        self.store = store
        self.writer_id = writer_id
        self.flush_rows = int(flush_rows)
        self._keys: List[str] = []
        self._vecs: List[np.ndarray] = []
        self._pending: set = set()
        self.n_written = 0
        self.manifest = store.path / f'manifest-{writer_id}.jsonl'
        seqs = [int(m.group(1)) for p in store.path.glob(f'part-{writer_id}-*.npy')
                for m in [re.match(rf'^part-{re.escape(writer_id)}-(\d+)(?:\.keys)?\.npy$', p.name)] if m]
        self._seq = (max(seqs) + 1) if seqs else 0

    def add(self, keys: Sequence[str], vecs: np.ndarray) -> int:
        """Buffer new (key, vector) rows; keys already stored or buffered are skipped."""
        vecs = np.asarray(vecs, np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.store.dim or len(keys) != len(vecs):
            raise ValueError(f'expected [{len(keys)}, {self.store.dim}] vectors, got {vecs.shape}')
        if not np.isfinite(vecs).all():
            raise ValueError('refusing to store non-finite embedding values')
        _, found = self.store.lookup_index(keys)
        n = 0
        for k, v, f in zip(keys, vecs, found):
            if f or k in self._pending:
                continue
            if len(k) != 64:
                raise ValueError(f'keys must be hex sha256, got {k!r}')
            self._keys.append(k)
            self._vecs.append(v)
            self._pending.add(k)
            n += 1
            if len(self._keys) >= self.flush_rows:
                self.flush()
        return n

    def pending_keys(self) -> List[str]:
        """Keys buffered for the next part (in insertion order)."""
        return list(self._keys)

    def flush(self, meta: Optional[Mapping[str, Any]] = None) -> Optional[str]:
        """Commit the buffered rows as one part.  ``meta`` (e.g. ``{'truncation': ...}``) is stored in
        the part's manifest line; it may not replace a reserved field."""
        if not self._keys:
            return None
        st = self.store
        name = f'part-{self.writer_id}-{self._seq:05d}'
        arr = np.stack(self._vecs).astype(st.storage_dtype)
        keys = np.asarray(self._keys, KEY_DTYPE)
        f_arr, f_keys = st.path / f'{name}.npy', st.path / f'{name}.keys.npy'
        rec = {'part': name, 'file': f_arr.name, 'keys': f_keys.name, 'n': int(len(keys)), 'dim': st.dim,
               'dtype': str(arr.dtype), 'encoder_id': st.encoder_id, 'writer': self.writer_id}
        clash = set(meta or {}) & (set(rec) | {'sha256', 'keys_sha256', 'created', 'host'})
        if clash:
            raise ValueError(f'part metadata may not replace reserved manifest fields {sorted(clash)}')
        _write_npy_atomic(f_keys, keys)
        _write_npy_atomic(f_arr, arr)
        rec.update(sha256=_sha256_file(f_arr), keys_sha256=_sha256_file(f_keys),
                   created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), host=socket.gethostname(), **dict(meta or {}))
        with open(self.manifest, 'a') as mf:            # the commit point
            mf.write(json.dumps(rec, sort_keys=True) + '\n')
            mf.flush()
            os.fsync(mf.fileno())
        self._seq += 1
        self.n_written += len(keys)
        self._keys, self._vecs, self._pending = [], [], set()
        st.refresh()
        return name

    def close(self) -> None:
        self.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ============================================================================ serving
class CachedContentEmbeddings:
    """ContentEmbeddings served from an :class:`EmbeddingStore`.

    on_miss='raise'    (default) any event content absent from the store raises CacheMissError.
    on_miss='compute'  compute missing vectors with ``encoder`` (must have the same encoder_id);
                       a CPU encoder additionally requires ``allow_cpu_compute=True``.  Computed
                       vectors are memoized in-process (not written to the store).
    """

    def __init__(self, store: EmbeddingStore, on_miss: str = 'raise',
                 encoder: Optional[_TextEncoderBase] = None, allow_cpu_compute: bool = False):
        if on_miss not in ('raise', 'compute'):
            raise ValueError(f"on_miss must be 'raise' or 'compute', got {on_miss!r}")
        self.store = store
        self.dim = store.dim
        self.encoder_id = store.encoder_id
        self.on_miss = on_miss
        self.encoder = encoder
        self.allow_cpu_compute = allow_cpu_compute
        if on_miss == 'compute':
            if encoder is None:
                raise ValueError("on_miss='compute' needs an encoder")
            if encoder.encoder_id != store.encoder_id:
                raise ValueError(f'encoder id {encoder.encoder_id!r} != store id {store.encoder_id!r}')
        self.hits = 0
        self.misses = 0

    def event_matrix(self, ex: ObservedExecution) -> np.ndarray:
        texts = [e.content for e in ex.events]
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        keys = [content_key(t) for t in texts]
        out, found = self.store.get(keys)
        self.hits += int(found.sum())
        if not found.all():
            miss = np.where(~found)[0]
            self.misses += len(miss)
            if self.on_miss == 'raise':
                raise CacheMissError(
                    f'{len(miss)} of {len(keys)} event contents of execution {ex.uid!r} are not in the '
                    f'embedding store {self.store.path} (encoder {self.encoder_id}); first missing '
                    f'event idx {int(miss[0])}, sha256 {keys[miss[0]]}.  Run forecasting/scripts/'
                    f'embed_events.py for this dataset, or pass on_miss="compute" explicitly.')
            enc = self.encoder
            dev = str(getattr(enc, 'device', 'cpu'))
            if not isinstance(enc, DummyTextEncoder) and dev.startswith('cpu') and not self.allow_cpu_compute:
                raise CacheMissError('cache miss and the fallback encoder is on CPU; refusing to embed on '
                                     'CPU silently (set allow_cpu_compute=True to override)')
            out[miss] = enc.encode_unique([texts[i] for i in miss])
        return out

    def describe(self) -> Dict[str, Any]:
        d = self.store.describe()
        d.update(on_miss=self.on_miss, hits=self.hits, misses=self.misses)
        return d


# ============================================================================ factory
def build_text_encoder(spec: Union[str, EncoderSpec], **kw) -> _TextEncoderBase:
    s = get_spec(spec) if isinstance(spec, str) else spec
    if s.model_id.startswith('dummy:'):
        return DummyTextEncoder(dim=s.dim, spec=s)
    return PretrainedContentEncoder.from_spec(s, **kw)


def build_content(cfg: Optional[Mapping[str, Any]]) -> ContentEmbeddings:
    """Content representation from an experiment config block, e.g.::

        content: {kind: cached, encoder: qwen3-embedding-0.6b,
                  store: /work/nvme/biha/kdhande_forecasting/emb_store}
        content: {kind: null}                         # content-free configuration
        content: {kind: hashing, dim: 64}             # dependency-free lexical baseline

    ``overrides`` (dict) changes spec fields (and therefore the encoder id / store directory).
    """
    cfg = dict(cfg or {'kind': 'null'})
    kind = cfg.get('kind', 'null')
    if kind in ('null', 'none', None):
        return NullContent()
    if kind == 'hashing':
        return HashingContentEncoder(dim=int(cfg.get('dim', 64)), max_chars=int(cfg.get('max_chars', 20000)))
    spec = get_spec(cfg.get('encoder', DEFAULT_ENCODER), **dict(cfg.get('overrides') or {}))
    if kind == 'cached':
        store = EmbeddingStore.open(cfg['store'], spec.encoder_id(), in_memory=bool(cfg.get('in_memory', False)))
        enc = None
        if cfg.get('on_miss', 'raise') == 'compute':
            enc = build_text_encoder(spec, **dict(cfg.get('encoder_kwargs') or {}))
        return CachedContentEmbeddings(store, on_miss=cfg.get('on_miss', 'raise'), encoder=enc,
                                       allow_cpu_compute=bool(cfg.get('allow_cpu_compute', False)))
    if kind in ('pretrained', 'dummy'):
        return build_text_encoder(spec, **dict(cfg.get('encoder_kwargs') or {}))
    raise ValueError(f'unknown content kind {kind!r}')


def content_manifest(content: ContentEmbeddings) -> Dict[str, Any]:
    """JSON-serializable description of a content representation (for experiment manifests)."""
    d: Dict[str, Any] = {'encoder_id': getattr(content, 'encoder_id', None), 'dim': getattr(content, 'dim', None),
                         'class': type(content).__name__}
    if isinstance(content, CachedContentEmbeddings):
        d.update(content.store.describe())
    spec = getattr(content, 'spec', None)
    if isinstance(spec, EncoderSpec):
        d['spec'] = spec.to_json()
    return d
