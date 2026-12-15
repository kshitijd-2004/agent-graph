"""Shared content encoders, embedding store and the embedding job (no downloads, CPU only)."""
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

from forecasting.core.content import NullContent, content_key
from forecasting.core.leakage import check_prefix_invariance, mutate_future
from forecasting.core.observe import observe_trace
from forecasting.core.schema import ObservedExecution
from forecasting.features import encoders as E
from forecasting.synthetic import synthetic_corpus


@pytest.fixture(scope='module')
def executions():
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=11)
    return [observe_trace(tr, f'u{i}') for i, tr in enumerate(corpus[:12])]


def _fill_store(root, executions, writer='w0', flush_rows=50):
    enc = E.DummyTextEncoder(dim=16)
    st = E.EmbeddingStore.create(root, enc.spec)
    texts = {}
    for ex in executions:
        for e in ex.events:
            texts.setdefault(content_key(e.content), e.content)
    keys = sorted(texts)
    with st.writer(writer, flush_rows=flush_rows) as w:
        w.add(keys, enc.encode_texts([texts[k] for k in keys]))
    st.refresh()
    return st, enc, texts


# ------------------------------------------------------------------ truncation / spec
def test_truncate_ids_policies():
    ids = list(range(10))
    assert E.truncate_ids(ids, 20) == ids
    assert E.truncate_ids(ids, 4, 'head') == [0, 1, 2, 3]
    assert E.truncate_ids(ids, 4, 'tail') == [6, 7, 8, 9]
    assert E.truncate_ids(ids, 4, 'head_tail', 0.5) == [0, 1, 8, 9]
    assert E.truncate_ids(ids, 5, 'head_tail', 0.5) == [0, 1, 7, 8, 9]   # round(2.5) = 2 (banker's)
    assert E.truncate_ids(ids, 0) == []
    with pytest.raises(ValueError):
        E.truncate_ids(ids, 3, 'middle')


def test_encoder_id_pins_everything():
    s = E.REGISTRY[E.DEFAULT_ENCODER]
    assert len(s.revision) == 40 and s.revision in s.encoder_id()
    ids = {s.encoder_id()}
    for kw in (dict(max_tokens=2048), dict(head_frac=0.25), dict(truncation='head'), dict(pooling='mean'),
               dict(normalize=False), dict(dtype='float32'), dict(output_dim=256), dict(prefix='x: '),
               dict(revision='0' * 40)):
        ids.add(s.replace(**kw).encoder_id())
    assert len(ids) == 10
    # documentation-only fields do not change the id
    assert s.replace(notes='changed', license='?').encoder_id() == s.encoder_id()
    assert len({E.store_dirname(i) for i in ids}) == len(ids)


def test_registry_revisions_are_pinned():
    for name, s in E.REGISTRY.items():
        if not s.model_id.startswith('dummy:'):
            assert s.revision and len(s.revision) == 40, name


def test_unpinned_revision_and_cpu_are_refused():
    with pytest.raises(ValueError):
        E.PretrainedContentEncoder('Qwen/Qwen3-Embedding-0.6B', 'main', 512, 'last')
    with pytest.raises(RuntimeError):
        E.PretrainedContentEncoder.from_spec(E.DEFAULT_ENCODER, device='cpu')


# ------------------------------------------------------------------ dummy encoder
def test_dummy_encoder_deterministic_and_content_only(executions):
    a, b = E.DummyTextEncoder(16), E.DummyTextEncoder(16)
    texts = ['', 'x', 'x ', 'read_text_file {"path": "a.md"}']
    va, vb = a.encode_texts(texts), b.encode_texts(texts)
    assert np.array_equal(va, vb)
    assert np.allclose(np.linalg.norm(va, axis=1), 1, atol=1e-6)
    assert len({r.tobytes() for r in va}) == len(texts)
    ex = executions[0]
    m = a.event_matrix(ex)
    assert m.shape == (len(ex.events), 16) and m.dtype == np.float32
    # row i is a function of events[i].content only: change every OTHER event
    i = len(ex.events) // 2
    other = ObservedExecution(ex.uid, tuple(dataclasses.replace(e, content=e.content + f' #{j}') if j != i else e
                                            for j, e in enumerate(ex.events)), ex.context)
    assert np.array_equal(a.event_matrix(other)[i], m[i])


# ------------------------------------------------------------------ store
def test_store_round_trip_and_integrity(tmp_path, executions):
    st, enc, texts = _fill_store(tmp_path, executions, flush_rows=7)
    assert len(st) == len(texts) and len(st.parts) >= 2       # several parts, one manifest
    assert len(list(st.path.glob('manifest-*.jsonl'))) == 1
    keys = list(texts)
    got, found = st.get(keys)
    assert found.all()
    assert np.array_equal(got, enc.encode_texts([texts[k] for k in keys]))
    rep = st.verify()
    assert rep['n_keys'] == len(texts) and not rep['errors'] and rep['n_duplicates'] == 0
    # reopen from disk (mmap and in-memory) -> identical
    for kw in ({}, {'in_memory': True}, {'mmap': False}):
        st2 = E.EmbeddingStore.open(tmp_path, enc.encoder_id, **kw)
        assert np.array_equal(st2.get(keys)[0], got) and st2.digest() == st.digest()
    # corruption is detected
    f = st.path / st.parts[0]['file']
    raw = bytearray(f.read_bytes())
    raw[-1] ^= 0xFF
    f.write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        E.EmbeddingStore.open(tmp_path, enc.encoder_id).verify()


def test_store_dedup_by_content_hash(tmp_path, executions):
    enc = E.DummyTextEncoder(16)
    st = E.EmbeddingStore.create(tmp_path, enc.spec)
    t = ['same text', 'same text', 'other']
    k = [content_key(x) for x in t]
    w = st.writer('a')
    assert w.add(k, enc.encode_texts(t)) == 2                 # duplicate within a batch skipped
    w.flush()
    assert w.add(k, enc.encode_texts(t)) == 0                 # already stored -> skipped
    assert w.flush() is None
    assert len(st) == 2
    # two independent writers committing the same key: first part (sorted name) wins
    other = E.EmbeddingStore.open(tmp_path, enc.encoder_id)
    w2 = other.writer('b')
    other._keys = np.zeros(0, E.KEY_DTYPE)                    # simulate a writer that did not see 'a'
    other._part = np.zeros(0, np.int32)
    other._row = np.zeros(0, np.int64)
    w2.add([k[0]], np.ones((1, 16), np.float32) / 4.0)
    w2.flush()
    st.refresh()
    assert len(st) == 2 and st.n_duplicates == 1
    assert np.array_equal(st.get([k[0]])[0][0], enc.encode_texts(['same text'])[0])


def test_store_append_only_resume_and_orphans(tmp_path):
    enc = E.DummyTextEncoder(16)
    st = E.EmbeddingStore.create(tmp_path, enc.spec)
    w = st.writer('s0000of0002')
    w.add([content_key('a')], enc.encode_texts(['a']))
    w.flush()
    first = sorted(p.name for p in st.path.iterdir())
    # orphan part (crash before the manifest commit) is ignored but reported
    np.save(st.path / 'part-s0000of0002-00001.npy', np.zeros((1, 16), np.float32))
    st.refresh()
    assert len(st) == 1 and st.verify()['orphans'] == ['part-s0000of0002-00001.npy']
    # a new writer with the same id never overwrites an existing part name
    w = st.writer('s0000of0002')
    w.add([content_key('b')], enc.encode_texts(['b']))
    name = w.flush()
    assert name == 'part-s0000of0002-00002' and len(st) == 2
    assert set(first) <= {p.name for p in st.path.iterdir()}
    # create() is idempotent but refuses a different storage dtype
    E.EmbeddingStore.create(tmp_path, enc.spec)
    with pytest.raises(ValueError):
        E.EmbeddingStore.create(tmp_path, enc.spec, storage_dtype='float16')


def test_float16_storage(tmp_path):
    enc = E.DummyTextEncoder(16)
    st = E.EmbeddingStore.create(tmp_path, enc.spec, storage_dtype='float16')
    with st.writer('w') as w:
        w.add([content_key('a')], enc.encode_texts(['a']))
    v = st.get([content_key('a')])[0]
    assert v.dtype == np.float32 and np.allclose(v, enc.encode_texts(['a']), atol=1e-3)
    st.verify()


# ------------------------------------------------------------------ cached serving
def test_cached_identical_across_executions(tmp_path, executions):
    st, enc, _ = _fill_store(tmp_path, executions)
    cc = E.CachedContentEmbeddings(st)
    rows = {}
    n_shared = 0
    for ex in executions:
        m = cc.event_matrix(ex)
        assert m.shape == (len(ex.events), 16)
        for e, r in zip(ex.events, m):
            k = content_key(e.content)
            if k in rows:
                n_shared += 1
                assert rows[k].tobytes() == r.tobytes()
            rows[k] = r
    assert n_shared > 0                                        # synthetic corpus repeats contents
    assert cc.misses == 0 and cc.hits == sum(len(x.events) for x in executions)


def test_cached_prefix_invariance(tmp_path, executions):
    st, enc, _ = _fill_store(tmp_path, executions)
    # future mutations introduce unseen content -> serve misses with the (CPU-safe) dummy encoder
    cc = E.CachedContentEmbeddings(st, on_miss='compute', encoder=E.DummyTextEncoder(16))

    def rows(ex, cs):
        return cc.event_matrix(ex)[list(cs)]

    def running_mean(ex, cs):                                  # a cumulative prefix feature
        m = cc.event_matrix(ex)
        return np.stack([m[: c + 1].mean(0) for c in cs])

    for ex in executions[:4]:
        cs = list(range(0, len(ex.events), 3))
        check_prefix_invariance(rows, ex, cs, atol=0.0)
        check_prefix_invariance(running_mean, ex, cs, atol=1e-7)
    # the cache rows equal the encoder rows for the unmutated prefix
    ex = executions[0]
    t = len(ex.events) // 2
    assert np.array_equal(cc.event_matrix(mutate_future(ex, t))[: t + 1], cc.event_matrix(ex)[: t + 1])


def test_cache_miss_behaviour(tmp_path, executions):
    st, enc, _ = _fill_store(tmp_path, executions[:2])
    cc = E.CachedContentEmbeddings(st)
    ex = mutate_future(executions[0], 2)                       # unseen future contents
    with pytest.raises(E.CacheMissError):
        cc.event_matrix(ex)
    with pytest.raises(ValueError):                            # compute without an encoder
        E.CachedContentEmbeddings(st, on_miss='compute')
    with pytest.raises(ValueError):                            # encoder of a different id
        E.CachedContentEmbeddings(st, on_miss='compute', encoder=E.DummyTextEncoder(8))

    class CpuEncoder(E._TextEncoderBase):                      # stands in for a CPU transformer
        def __init__(self):
            super().__init__()
            self.spec, self.dim, self.encoder_id, self.device = enc.spec, 16, enc.encoder_id, 'cpu'

        def encode_texts(self, texts):
            return enc.encode_texts(texts)

    with pytest.raises(E.CacheMissError):                      # never silently on CPU
        E.CachedContentEmbeddings(st, on_miss='compute', encoder=CpuEncoder()).event_matrix(ex)
    ok = E.CachedContentEmbeddings(st, on_miss='compute', encoder=CpuEncoder(), allow_cpu_compute=True)
    assert ok.event_matrix(ex).shape == (len(ex.events), 16) and ok.misses > 0
    assert len(st) == len(E.EmbeddingStore.open(tmp_path, enc.encoder_id))   # nothing written


def test_build_content_factory(tmp_path, executions):
    assert isinstance(E.build_content({'kind': 'null'}), NullContent)
    assert E.build_content(None).dim == 0
    assert E.build_content({'kind': 'hashing', 'dim': 32}).dim == 32
    assert isinstance(E.build_content({'kind': 'dummy', 'encoder': 'dummy'}), E.DummyTextEncoder)
    st, enc, _ = _fill_store(tmp_path, executions)
    cc = E.build_content({'kind': 'cached', 'encoder': 'dummy', 'store': str(tmp_path)})
    assert isinstance(cc, E.CachedContentEmbeddings) and cc.encoder_id == enc.encoder_id
    man = E.content_manifest(cc)
    assert man['digest'] == st.digest() and man['n_keys'] == len(st)
    with pytest.raises(FileNotFoundError):                     # other encoder -> other directory
        E.build_content({'kind': 'cached', 'encoder': 'dummy', 'overrides': {'dim': 8}, 'store': str(tmp_path)})
    with pytest.raises(ValueError):
        E.build_content({'kind': 'magic'})


@pytest.mark.parametrize('content_cfg', ['qwen3_cached.yaml', 'gte_modernbert_cached.yaml'])
def test_t4096_store_is_never_served_under_the_8192_config(tmp_path, content_cfg):
    """D4 cache identity: max_tokens is part of the encoder id, the store directory is keyed by the id,
    encoder.json and every manifest line carry it.  A store written at 4,096 tokens is refused under
    the 8,192 content config: not found (other directory), refused when its directory is renamed to
    the 8,192 name, and refused when its parts are listed in a genuine 8,192 store."""
    import shutil
    import yaml
    cfg_dir = Path(E.__file__).resolve().parents[1] / 'configs' / 'content'
    blk = dict(yaml.safe_load((cfg_dir / content_cfg).read_text())['content'], store=str(tmp_path), in_memory=False)
    s8 = E.get_spec(blk['encoder'], **blk['overrides'])
    s4 = s8.replace(max_tokens=4096)
    assert s8.max_tokens == 8192 and s4.encoder_id() != s8.encoder_id()
    assert E.store_dirname(s4.encoder_id()) != E.store_dirname(s8.encoder_id())
    st4 = E.EmbeddingStore.create(tmp_path, s4)
    v = np.zeros((1, s4.out_dim), np.float32)
    v[0, 0] = 1.0
    with st4.writer('w') as w:
        w.add([content_key('a')], v)
    with pytest.raises(FileNotFoundError):                     # the 8,192 config looks elsewhere
        E.build_content(blk)
    d8 = tmp_path / E.store_dirname(s8.encoder_id())
    shutil.copytree(st4.path, d8)                              # a t4096 store renamed to the t8192 name
    with pytest.raises(ValueError, match='encoder id'):
        E.build_content(blk)
    shutil.rmtree(d8)
    st8 = E.EmbeddingStore.create(tmp_path, s8)
    for p in st4.path.glob('part-*'):                          # t4096 parts smuggled into the t8192 store
        shutil.copy(p, st8.path / p.name)
    shutil.copy(st4.path / 'manifest-w.jsonl', st8.path / 'manifest-w.jsonl')
    with pytest.raises(ValueError, match='other encoder ids'):
        E.build_content(blk)
    (st8.path / 'manifest-w.jsonl').unlink()
    assert len(E.build_content(blk).store) == 0                # the genuine (empty) t8192 store opens


def test_truncation_policy_and_counting(tiny_model_dir):
    """Head+tail beyond the limit (50/50), and every truncated text is counted (D4)."""
    enc = E.PretrainedContentEncoder(str(tiny_model_dir), None, max_tokens=12, pooling='mean', dtype='float32',
                                     device='cpu', allow_cpu=True, attn_implementation='eager')
    long30 = ' '.join(f'w{i % 40}' for i in range(30))
    texts = ['w1 w2 w3', long30, 'w5 ' * 10, '']                  # body 3, 30, 10 (= budget), 0
    enc.encode_texts(texts)
    assert enc.body_budget() == 10 and enc.kept_body_tokens() == 10
    assert enc.last_body_tokens == [3, 30, 10, 0]
    st = enc.last_stats
    assert (st['n_truncated'], st['n_over_budget'], st['n_body_tokens_dropped'], st['max_body_tokens']) == (1, 1, 20, 30)
    keys = [content_key(t) for t in texts]
    rec = E.truncation_record(enc, keys)
    assert rec['truncated'] == [[keys[1], 30]] and rec['n_truncated'] == 1 and rec['n_body_tokens_dropped'] == 20
    assert (rec['max_tokens'], rec['mode'], rec['head_frac'], rec['body_budget']) == (12, 'head_tail', 0.5, 10)
    assert E.truncation_record(enc, keys, committed=keys[:1])['n_texts'] == 1
    assert E.truncation_record(enc, keys, committed=keys[:1])['n_truncated'] == 0
    with pytest.raises(ValueError):
        E.truncation_record(enc, keys[:2])                       # misaligned keys
    # chunk_mean keeps max_chunks budgets: 30 body tokens fit 3 chunks -> over budget, not truncated
    cm = E.PretrainedContentEncoder(str(tiny_model_dir), None, max_tokens=12, pooling='mean', dtype='float32',
                                    device='cpu', allow_cpu=True, attn_implementation='eager',
                                    truncation='chunk_mean', max_chunks=3)
    cm.encode_texts(texts)
    assert (cm.last_stats['n_truncated'], cm.last_stats['n_over_budget']) == (0, 1)
    # the dummy encoder has no limit
    d = E.DummyTextEncoder(8)
    d.encode_texts(texts)
    assert E.truncation_record(d, keys)['n_truncated'] == 0 and d.kept_body_tokens() is None


# ------------------------------------------------------------------ real HF code path, tiny local model
def _tiny_model(path: Path):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    tokenizers = pytest.importorskip('tokenizers')
    from tokenizers import models, pre_tokenizers, processors
    words = ['[PAD]', '[UNK]', '[CLS]', '[SEP]'] + [f'w{i}' for i in range(40)]
    vocab = {w: i for i, w in enumerate(words)}
    tk = tokenizers.Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.post_processor = processors.TemplateProcessing(single='[CLS] $A [SEP]', special_tokens=[('[CLS]', 2), ('[SEP]', 3)])
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token='[UNK]', pad_token='[PAD]',
                                                cls_token='[CLS]', sep_token='[SEP]')
    fast.save_pretrained(path)
    cfg = transformers.BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                  intermediate_size=64, max_position_embeddings=64)
    torch.manual_seed(0)
    transformers.BertModel(cfg).save_pretrained(path)
    return path


@pytest.fixture(scope='module')
def tiny_model_dir(tmp_path_factory):
    return _tiny_model(tmp_path_factory.mktemp('tiny_bert'))


@pytest.mark.parametrize('pooling', ['mean', 'cls', 'last'])
def test_pretrained_encoder_tiny_local_model(tiny_model_dir, pooling):
    enc = E.PretrainedContentEncoder(str(tiny_model_dir), None, max_tokens=12, pooling=pooling, dtype='float32',
                                     device='cpu', allow_cpu=True, batch_size=3, attn_implementation='eager')
    assert enc.revision.startswith('local-') and enc.revision in enc.encoder_id
    texts = ['w1 w2 w3', 'w4', '', ' '.join(f'w{i % 40}' for i in range(30)), 'w1 w2 w3']
    ids = enc.tokenize(texts)
    assert ids[0] == [2, 5, 6, 7, 3] and ids[2] == [2, 3] and len(ids[3]) == 12
    # head_tail: 10 body tokens = first 5 + last 5
    assert ids[3][1:6] == [4 + i for i in range(5)] and ids[3][6:11] == [4 + (i % 40) for i in range(25, 30)]
    m = enc.encode_texts(texts)
    assert m.shape == (5, 32) and np.allclose(np.linalg.norm(m, axis=1), 1, atol=1e-5)
    assert np.array_equal(m[0], m[4])
    # batch composition does not matter beyond fp32 round-off (right padding + attention mask)
    single = np.stack([enc.encode_texts([t])[0] for t in texts])
    np.testing.assert_allclose(single, m, atol=1e-5)
    # middle tokens beyond the head/tail window do not change the vector
    long2 = ' '.join(f'w{i % 40}' if not 8 <= i <= 20 else 'w39' for i in range(30))
    np.testing.assert_allclose(enc.encode_texts([long2])[0], m[3], atol=1e-6)
    # memoized event_matrix: identical rows for identical texts, independent of batch
    ex = ObservedExecution('u', tuple(
        dataclasses.replace(_ev(i), content=t) for i, t in enumerate(texts)), {})
    mm = enc.event_matrix(ex)
    assert mm[0].tobytes() == mm[4].tobytes()


def test_pretrained_encoder_with_store(tmp_path, tiny_model_dir):
    enc = E.PretrainedContentEncoder(str(tiny_model_dir), None, max_tokens=12, pooling='mean', dtype='float32',
                                     device='cpu', allow_cpu=True, attn_implementation='eager', name='tiny')
    enc.load_model()
    st = E.EmbeddingStore.create(tmp_path, enc.spec, dim=enc.dim)
    texts = ['w1 w2', 'w3']
    with st.writer('w') as w:
        w.add([content_key(t) for t in texts], enc.encode_texts(texts))
    cc = E.CachedContentEmbeddings(st)
    ex = ObservedExecution('u', tuple(dataclasses.replace(_ev(i), content=t) for i, t in enumerate(texts)), {})
    assert np.array_equal(cc.event_matrix(ex), st.get([content_key(t) for t in texts])[0])


def _ev(i):
    from forecasting.core.schema import ObservedEvent
    return ObservedEvent(idx=i, event_id=str(i), event_type='reasoning', t_rel=float(i), role='analyst')


# ------------------------------------------------------------------ embedding job (dry run)
def test_embed_events_job_end_to_end(tmp_path, executions):
    from forecasting.scripts import embed_events as J
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=5)[:3]
    idx = tmp_path / 'index.jsonl'
    with open(idx, 'w') as f:
        for i, tr in enumerate(corpus):
            p = tmp_path / f'tr{i}.json'
            p.write_text(json.dumps(tr))
            f.write(json.dumps({'trace_id': tr['trace_id'], 'path': str(p)}) + '\n')
    cfg = {'encoder': 'dummy', 'store_root': str(tmp_path / 'store'), 'texts_dir': str(tmp_path / 'texts'),
           'trace_index': str(idx), 'num_shards': 2, 'device': 'cpu', 'flush_rows': 25,
           'content_flags': [{'handoff_sender_view': 'sender_and_delivered'},
                             {'handoff_sender_view': 'delivered_only'}]}
    cp = tmp_path / 'cfg.json'
    cp.write_text(json.dumps(cfg))
    base = ['--config', str(cp)]
    assert J.main(base + ['--stage', 'collect']) == 0
    man = json.loads((tmp_path / 'texts' / J.COLLECT_MANIFEST).read_text())
    assert man['n_traces'] == 3 and sum(s['n'] for s in man['shards']) == man['n_unique']
    assert J.main(base + ['--stage', 'verify']) == 1                    # nothing embedded yet
    assert J.main(base + ['--stage', 'embed', '--shard-index', '0', '--allow-cpu']) == 0
    assert J.main(base + ['--stage', 'verify']) == 1                    # shard 1 missing
    os.environ['SLURM_JOB_ID'] = '4242'
    try:
        assert J.main(base + ['--stage', 'embed', '--shard-index', '1', '--allow-cpu']) == 0
    finally:
        del os.environ['SLURM_JOB_ID']
    assert J.main(base + ['--stage', 'verify']) == 0
    st = E.EmbeddingStore.open(tmp_path / 'store', E.REGISTRY['dummy'].encoder_id())
    n_parts = len(st.parts)
    assert any('-j4242-' in p['part'] for p in st.parts)
    # resumable: re-running embeds nothing new
    assert J.main(base + ['--stage', 'embed', '--shard-index', '1', '--allow-cpu']) == 0
    assert len(E.EmbeddingStore.open(tmp_path / 'store', st.encoder_id).parts) == n_parts
    # the store serves every event of every collected trace under both content policies
    from forecasting.core import observe as OBS
    default = dict(OBS.FLAGS)
    cc = E.CachedContentEmbeddings(st)
    for flags in cfg['content_flags']:
        with J.observe_flags(flags):
            for i, tr in enumerate(corpus):
                ex = OBS.observe_trace(tr, f'u{i}')
                assert cc.event_matrix(ex).shape == (len(ex.events), 16)
    assert OBS.FLAGS == default                                          # flags restored
    assert {f['handoff_sender_view'] for f in man['content_flags']} == {'sender_and_delivered', 'delivered_only'}
    assert cc.misses == 0
    # every committed part carries its truncation record (dummy encoder: no limit, nothing truncated)
    assert all('truncation' in p for p in st.parts)
    ts = st.truncation_summary()
    assert ts['complete'] and ts['n_rows_recorded'] == len(st) and ts['n_truncated'] == 0
    cov = json.loads(next(st.path.glob('coverage-*.json')).read_text())
    assert cov['truncation']['complete'] and cov['truncation']['n_truncated'] == 0
    # collect refuses to silently overwrite with different parameters
    cfg2 = dict(cfg, num_shards=3)
    cp.write_text(json.dumps(cfg2))
    with pytest.raises(SystemExit):
        J.main(base + ['--stage', 'collect'])


def test_embed_job_records_and_reports_every_truncated_text(tmp_path, tiny_model_dir, capsys):
    """The embedding job with a real (tiny, local) tokenizer and model: every text whose body exceeds
    the budget is recorded in its part's manifest line and summed by verify / status (D4)."""
    from forecasting.scripts import embed_events as J
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=8)[:2]
    paths = []
    for i, tr in enumerate(corpus):
        p = tmp_path / f'tr{i}.json'
        p.write_text(json.dumps(tr))
        paths.append(str(p))
    spec = {'name': 'tiny', 'model_id': str(tiny_model_dir), 'revision': E._local_revision(tiny_model_dir),
            'dim': 32, 'max_tokens': 12, 'pooling': 'mean', 'dtype': 'float32'}
    cfg = {'encoder': spec, 'store_root': str(tmp_path / 'store'), 'texts_dir': str(tmp_path / 'texts'),
           'trace_paths': paths, 'num_shards': 2, 'device': 'cpu', 'flush_rows': 40, 'batch_size': 16}
    cp = tmp_path / 'cfg.json'
    cp.write_text(json.dumps(cfg))
    base = ['--config', str(cp), '--allow-cpu']
    assert J.main(base + ['--stage', 'all']) == 0
    # independent count: tokenize every collected text, body > budget (10 = 12 - [CLS] - [SEP])
    enc = E.PretrainedContentEncoder(str(tiny_model_dir), spec['revision'], max_tokens=12, pooling='mean',
                                     dtype='float32', device='cpu', allow_cpu=True, dim=32)
    texts = {k: t for i in range(2) for k, t in J._read_shard(tmp_path / 'texts', i, 2)}
    body = enc.load_tokenizer()(list(texts.values()), add_special_tokens=False)['input_ids']
    expect = sorted([k, len(b)] for k, b in zip(texts, body) if len(b) > 10)
    assert expect, 'the synthetic texts must exceed the tiny budget'
    st = E.EmbeddingStore.open(tmp_path / 'store', enc.encoder_id)
    ts = st.truncation_summary()
    assert ts['complete'] and ts['n_rows_recorded'] == len(texts) == len(st)
    assert ts['truncated'] == expect and ts['n_truncated'] == len(expect)
    assert ts['n_body_tokens_dropped'] == sum(n - 10 for _, n in expect)
    assert ts['policies'] == [{'head_frac': 0.5, 'kept_body_tokens': 10, 'max_tokens': 12, 'mode': 'head_tail'}]
    cov = json.loads(next(st.path.glob('coverage-*.json')).read_text())
    assert cov['truncation']['truncated'] == expect
    runs = [json.loads(p.read_text()) for p in (st.path / 'runs').glob('run-*.json')]
    assert sum(c['n_truncated'] for r in runs for c in r['chunks']) == len(expect)
    capsys.readouterr()
    assert J.main(base + ['--stage', 'status']) == 0
    logged = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith('{')]
    assert [x['n_truncated'] for x in logged if x.get('event') == 'truncation'] == [len(expect)]


def test_embed_events_interrupt_is_resumable(tmp_path):
    from forecasting.scripts import embed_events as J
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=6)[:2]
    paths = []
    for i, tr in enumerate(corpus):
        p = tmp_path / f'tr{i}.json'
        p.write_text(json.dumps(tr))
        paths.append(str(p))
    cfg = {'encoder': 'dummy', 'store_root': str(tmp_path / 'store'), 'texts_dir': str(tmp_path / 'texts'),
           'trace_paths': paths, 'num_shards': 1, 'device': 'cpu', 'flush_rows': 5}
    cp = tmp_path / 'cfg.json'
    cp.write_text(json.dumps(cfg))
    base = ['--config', str(cp)]
    assert J.main(base + ['--stage', 'collect']) == 0
    # a budget that is exhausted immediately -> clean stop with the resumable exit code
    assert J.main(base + ['--stage', 'embed', '--shard-index', '0', '--allow-cpu', '--max-seconds', '1e-9']) == 99
    assert J.main(base + ['--stage', 'all', '--allow-cpu']) == 0


# ------------------------------------------------------------------ long-event option (chunk_mean, off by default)
def test_split_chunks_policy():
    assert E.split_chunks(list(range(5)), 8) == [list(range(5))]                  # within budget: one chunk
    ch = E.split_chunks(list(range(10)), 4)                                         # ceil(10/4) = 3 chunks
    assert [len(c) for c in ch] == [4, 3, 3] and sum(ch, []) == list(range(10))
    ch = E.split_chunks(list(range(100)), 4, max_chunks=2)                         # cut head+tail to 8 first
    assert sum(ch, []) == [0, 1, 2, 3, 96, 97, 98, 99] and len(ch) == 2
    with pytest.raises(ValueError):
        E.split_chunks([1, 2], 0)
    s = E.REGISTRY[E.DEFAULT_ENCODER]
    assert s.truncation == 'head_tail'                                              # default unchanged
    ids = {s.encoder_id(), s.replace(truncation='chunk_mean').encoder_id(),
           s.replace(truncation='chunk_mean', max_chunks=8).encoder_id()}
    assert len(ids) == 3 and s.replace(max_chunks=8).encoder_id() == s.encoder_id()  # max_chunks: chunk mode only
    assert 'chunk_mean4' in s.replace(truncation='chunk_mean').encoder_id()


def test_chunk_mean_tiny_local_model(tiny_model_dir):
    kw = dict(max_tokens=12, pooling='mean', dtype='float32', device='cpu', allow_cpu=True,
              attn_implementation='eager')
    base = E.PretrainedContentEncoder(str(tiny_model_dir), None, **kw)
    cm = E.PretrainedContentEncoder(str(tiny_model_dir), None, truncation='chunk_mean', max_chunks=3, **kw)
    assert cm.encoder_id != base.encoder_id and 'chunk_mean3' in cm.encoder_id
    short = ['w1 w2 w3', 'w4', '']
    np.testing.assert_allclose(cm.encode_texts(short), base.encode_texts(short), atol=1e-6)
    long_text = ' '.join(f'w{i % 40}' for i in range(25))                          # 25 body tokens, budget 10
    chunks = cm.tokenize_chunks([long_text])[0]
    assert [len(c) - 2 for c in chunks] == [9, 8, 8] and all(c[0] == 2 and c[-1] == 3 for c in chunks)
    assert cm.count_tokens([long_text]) == [sum(len(c) for c in chunks)]
    v = cm.encode_texts([long_text])[0]
    parts = [' '.join(f'w{i % 40}' for i in range(a, b)) for a, b in ((0, 9), (9, 17), (17, 25))]
    pv = base.encode_texts(parts)                                                   # each part fits the budget
    ref = (pv * np.array([9, 8, 8])[:, None]).sum(0)
    np.testing.assert_allclose(v, ref / np.linalg.norm(ref), atol=1e-5)
    assert cm.last_stats['n_chunks'] == 3 and abs(np.linalg.norm(v) - 1) < 1e-5
    # head_tail would have dropped the middle chunk; chunk_mean sees all tokens
    assert not np.allclose(v, base.encode_texts([long_text])[0], atol=1e-3)


def test_embed_events_trace_ids_deadline_and_run_record(tmp_path):
    from forecasting.scripts import embed_events as J
    corpus = synthetic_corpus(n_fixtures_per_family=1, seed=7)[:4]
    idx = tmp_path / 'index.jsonl'
    with open(idx, 'w') as f:
        for i, tr in enumerate(corpus):
            p = tmp_path / f'tr{i}.json'
            p.write_text(json.dumps(tr))
            f.write(json.dumps({'trace_id': tr['trace_id'], 'path': str(p)}) + '\n')
    ids = tmp_path / 'ids.txt'
    ids.write_text(f"{corpus[2]['trace_id']}\n{corpus[0]['trace_id']}\n")
    cfg = {'encoder': 'dummy', 'store_root': str(tmp_path / 'store'), 'texts_dir': str(tmp_path / 'texts'),
           'trace_index': str(idx), 'trace_ids': str(ids), 'num_shards': 1, 'device': 'cpu', 'flush_rows': 7}
    assert [u for u, _ in J.trace_list(cfg)] == [corpus[0]['trace_id'], corpus[2]['trace_id']]   # index order
    with pytest.raises(SystemExit):
        J.trace_list(dict(cfg, trace_ids=['no-such-trace']))
    cp = tmp_path / 'cfg.json'
    cp.write_text(json.dumps(cfg))
    base = ['--config', str(cp), '--allow-cpu']
    assert J.main(base + ['--stage', 'collect']) == 0
    assert json.loads((tmp_path / 'texts' / J.COLLECT_MANIFEST).read_text())['n_traces'] == 2
    # a Slurm end time already (almost) reached -> clean stop before the first chunk, exit 99
    import time as _t
    os.environ['SLURM_JOB_END_TIME'] = str(int(_t.time()) + 100)
    try:
        assert J.deadline_seconds(None, 300, _t.time()) < 0
        assert J.deadline_seconds(50.0, None, _t.time()) == 50.0
        assert J.main(base + ['--stage', 'embed', '--shard-index', '0', '--stop-before-end', '300']) == 99
    finally:
        del os.environ['SLURM_JOB_END_TIME']
    assert J.main(base + ['--stage', 'all']) == 0
    runs = [json.loads(p.read_text()) for p in sorted((next((tmp_path / 'store').iterdir()) / 'runs').glob('run-*.json'))]
    done = [r for r in runs if r['chunks']]
    assert done and all(k in done[-1] for k in ('model_load_seconds', 'peak_gpu_mem_bytes', 'device', 'gpu_name'))
    assert all(c['tokens'] and c['seconds'] >= 0 for c in done[-1]['chunks'])
