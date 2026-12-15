# Shared semantic content encoder: review

Code: `features/encoders.py` (encoders, store, serving), `core/observe.py` (the text of an event),
`scripts/embed_events.py` (job).  Configs: `configs/embed/`, `configs/content/`.  Tests:
`tests/test_encoders.py` (26), `tests/test_content_equivalence.py` (13).

Status 2026-12-02: implemented and unit-tested; reference outputs reproduced on CPU (§10).  **No corpus
embedding exists and no encoder has run on a GPU.**  The only forward pass in this review is a CPU
micro-benchmark on 32 short texts (§7).

Update 2026-12-03, **author decision D4** (closes D-E1): *"Increase the shared encoder token limit to
8,192. Preserve identical content representations across all content-aware methods. Document the
remaining truncation policy."*  Implemented: `max_tokens = 8192` for the default and the sensitivity
encoder, set explicitly in both the embed and the content configs; head+tail truncation beyond it;
every truncated text counted and reported by the embedding job (§3).  No store had been written, so
nothing was re-embedded.

## 1. Decision and verdict

| role | model | pinned revision | config |
|---|---|---|---|
| **default** (every content-aware method) | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | `configs/embed/qwen3_embedding_0.6b.yaml` → `configs/content/qwen3_cached.yaml` |
| encoder sensitivity | `Alibaba-NLP/gte-modernbert-base` | `e7f32e3c00f91d699e8c43b53106206bcc72bb22` | `configs/embed/gte_modernbert_base.yaml` → `configs/content/gte_modernbert_cached.yaml` |
| content-free | `core.content.NullContent` | n/a | `configs/content/null.yaml` |

**Verdict: keep Qwen3-Embedding-0.6B as the default** (re-examined in §9).  The long-event policy is
decided (D4, §3): 8,192 tokens, head+tail beyond.

## 2. The exact text sent to the encoder

The encoder sees `ObservedEvent.content` (built by `core.observe.content_of`) and nothing else: no task
or family instruction, no neighbouring events, no execution context.  One text in, one vector out; equal
texts get the same stored vector in every execution and every prefix.

| event type | text | example (real trace, code_review) |
|---|---|---|
| `user_input` | `input_text` (task prompt) | "Review the reported software issue and …" |
| `system_init` | `output_text` | "Agents: researcher, analyst, verifier \| Topology: branch_and_verify" |
| `topology_transition` | `observable.handoff_summary`: delivered handoff text(s), one `[role] text` line per incoming handoff; `''` at a stage start without incoming text | "[researcher] Identified the root cause … \n[analyst] …" |
| `reasoning` | **reasoning delta**: the `system` / `user` chat messages the acting agent received since its previous reasoning event, each as `[role] text`, joined by newlines, then a newline and `output_text` | first event of an agent: system prompt + task + received handoff (≈2.4k chars); later events usually only `output_text`, e.g. "[tool_use:write_file]" |
| `tool_call` | `<tool_name> <json.dumps(arguments, sort_keys=True, ensure_ascii=False)>`; for `handoff` the sender `summary` argument is dropped under the default view | `read_text_file {"path": "sympy/physics/vector/vector.py"}` |
| `tool_result` | `tool_result` (falls back to `output_text`) | the file contents, verbatim |
| `agent_handoff` | `output_text` (the runtime-delivered handoff message) | "Identified the root cause of the vector addition error …" |
| `final_response` | `output_text` | |
| `protocol_recovery` | `observable.reason` | |

**Handoff views** (`core.observe.FLAGS['handoff_sender_view']`):
* `delivered_only` (default): the handoff `tool_call` keeps `target_agent`, `report_path`,
  `source_paths` only; the delivered text enters at `agent_handoff`, at the next
  `topology_transition`, and in the receiver's reasoning delta.
* `sender_and_delivered` (sensitivity): the `tool_call` also carries the sender's `summary`.  In the
  §6 sample this adds 244 unique texts in 86 executions (2.84 per execution, mean 94 Qwen3 tokens).

The embedding job collects **both views** into one store (`content_flags` in both embed configs; tested),
so the sender-view sensitivity needs no second embedding run.

**Code and tool output representation** (no normalization beyond the following):
* Files read by `read_text_file` (SWE-bench source files, FinQA filings, SciFact papers) are passed
  **raw**: newlines, indentation and comments intact, no character truncation.
* A string that starts with `{`, `[` or `"` and parses as JSON is decoded and re-serialized with
  `json.dumps(sort_keys=True, ensure_ascii=False)` (keys sorted, compact whitespace).  A Python file that
  starts with a `"""` docstring does not parse as JSON and stays raw.
* Text *written* by an agent (`write_file` content, `submit_final` summary) is seen **JSON-escaped**
  inside the `tool_call` (`\n` as the two characters `\` `n`, quotes as `\"`), and raw when another agent
  reads it back through `read_text_file`.  Both are legitimate observations; noted because the escaped
  form costs more tokens.
* The tools in the sampled traces are `read_text_file`, `write_file`, `search_files`,
  `list_directory`, `handoff`, `submit_final`.  There is no diff tool; patches only appear as text that
  agents write into reports.  Diffs therefore have no special handling.
* 2.3% of events have empty content; all of them map to one vector (the encoding of the empty
  sequence `<|endoftext|>`).

## 3. Tokenization, truncation and long events (decision D4, 2026-12-03)

* **Shared token limit: `max_tokens = 8192`** (total sequence incl. special tokens;
  `features/encoders.py::SHARED_MAX_TOKENS`) for the default encoder (Qwen3, 32k context per its model
  card) and the encoder-sensitivity encoder (gte-modernbert-base, whose native context is 8,192).  It is
  set in the registry **and explicitly** as `overrides: {max_tokens: 8192}` in both
  `configs/embed/qwen3_embedding_0.6b.yaml` and `configs/content/qwen3_cached.yaml` (likewise the two
  gte files).  (bge-m3, unused, follows the same limit; e5-base-v2 and all-MiniLM-L6-v2 keep their
  native 512 / 256 and are not used by any config.)
* **Template.** Text tokenized without special tokens; the model's own special tokens are re-attached
  exactly as its tokenizer would (probed from the tokenizer, `_special_template`): Qwen3 appends
  `<|endoftext|>` (1 special token, **body budget 8,191**); gte-modernbert wraps `[CLS] … [SEP]`
  (2 special tokens, **body budget 8,190**).  No instruction or prefix.
* **Remaining truncation policy (texts longer than the limit): `head_tail`, `head_frac` 0.5,
  unchanged.**  A body of *n* > *b* tokens keeps its first `round(b/2)` and its last `b − round(b/2)`
  tokens and drops the middle: Qwen3 keeps the first **4,096** and the last **4,095** body tokens
  (Python `round(4095.5)` = 4096), gte-modernbert the first **4,095** and the last **4,095**.  Every
  event stays ONE sequence.  Deterministic; mode, `head_frac` and `max_tokens` are part of the encoder
  id.  Rationale for keeping head+tail: identifying material sits at the start of an observed content
  (tool name and arguments, file path and imports, the received message) and the agent's output or a
  document's conclusion at the end (§2).
* **Expected truncation.** In the §6 sample (86 traces, 1,984 unique contents) the longest content
  has 6,402 Qwen3 tokens (7,385 gte tokens per event; §6), so **no sampled content exceeds 8,192 and
  the expected truncation on that sample is 0** (at the former 4,096: 3 unique contents, 0.15%, all
  code_review source files of 4,302, 5,635 and 6,402 tokens).  This is a property of the sample, not a
  guarantee for the corpus (86 of 26,956 executions; the long tail is whole source files returned by
  `read_text_file`).
* **Every truncated text is counted and reported.**  `PretrainedContentEncoder` records the body
  length of every text it encodes (`last_body_tokens`; `last_stats` adds `n_truncated`,
  `n_over_budget`, `n_body_tokens_dropped`, `max_body_tokens`).  The embedding job stores a
  `truncation` record in the manifest line of each committed store part (the commit point, so the
  record survives crashes and requeues): policy, budget, number of texts, number truncated, tokens
  dropped, longest body and `[sha256, body_tokens]` of every truncated text
  (`features/encoders.py::truncation_record`).  The run record and the log add `n_truncated` per
  chunk, and an `event: truncated` log line lists the texts.  `--stage verify` and `--stage status`
  report the store-wide sum (`EmbeddingStore.truncation_summary`: `n_truncated`, `share_truncated`,
  `n_body_tokens_dropped`, `max_body_tokens`, `complete` = every part has a record); the
  `coverage-<digest>.json` file written by verify lists every truncated text.  Tested with a real
  (tiny, local) tokenizer through the job: `test_embed_job_records_and_reports_every_truncated_text`.
* **Cache identity: a 4,096 store can never be served under the 8,192 configs.**  `max_tokens` is part
  of the encoder id (`…|t8192:head_tail0.50|…`); the store directory is `<model>--sha256(id)[:12]`, its
  `encoder.json` and every manifest line carry the id.  Under the 8,192 config a t4096 store is
  (i) not found (different directory), (ii) refused if its directory is renamed to the t8192 name
  (`encoder.json` id mismatch), (iii) refused if its parts are listed in a genuine t8192 store
  (manifest lines of another id); the job refuses an encoder whose id differs from the store's, and
  `on_miss: compute` refuses an encoder of another id.  Tested:
  `test_t4096_store_is_never_served_under_the_8192_config` (both encoders).  The collected texts
  (`texts_dir`) do not depend on the encoder and are reused.
* **Long-event option `truncation: chunk_mean`: implemented, not chosen by D4.**
  `features/encoders.py::split_chunks` cuts an over-budget body into `ceil(n/b)` contiguous chunks of
  near-equal size (at most `max_chunks`, default 4; a longer body is first cut head+tail to
  `max_chunks · b`).  Every chunk is encoded as its own sequence with the special tokens, pooled and
  L2-normalized; the text vector is the token-weighted mean of the chunk vectors, normalized again.
  Within budget it equals the default vector (tested to 1e-6); `chunk_mean<k>x<head_frac>` enters the
  encoder id, so it writes a separate store.  Tests: `test_split_chunks_policy`,
  `test_chunk_mean_tiny_local_model`.
* **Same representation for every content-aware method.**  No method config names an encoder; the
  launchers pass ONE `--content-config` (`slurm/launch.sh` `CONTENT`, `scripts/pilot.py`
  `--content-config`, both default `configs/content/qwen3_cached.yaml`), so PropHunter, DyGFormer,
  R-GCN, XGBoost (content) and IC (content) get the same object, encoder, truncation and texts at the
  same cutoffs (§5; `test_every_content_aware_method_gets_the_one_shared_8192_representation`).

## 4. Pooling, instruction, normalization, dimensionality, storage

| property | Qwen3-Embedding-0.6B (default) | gte-modernbert-base |
|---|---|---|
| pooling | last token (the appended `<|endoftext|>`), right padding so real positions are unchanged | CLS |
| instruction / prefix | none (model card: no instruction on the document side; events are embedded as documents) | none |
| normalization | L2, in fp32 after pooling | L2 |
| output dimension | 1,024 (native); MRL truncation supported by the model (32–1,024) but **not used** (`output_dim: null`) | 768 |
| compute dtype | bfloat16 (part of the id) | float32 |
| store dtype on disk | float32 (`storage_dtype` in the embed config; float16 supported) | float32 |
| encoder id | `hf:Qwen/Qwen3-Embedding-0.6B@97b0c614…\|t8192:head_tail0.50\|pool=last\|norm=1\|bfloat16\|d1024\|pfx=-` | analogous (`t8192`) |

**Store** (`EmbeddingStore`): one directory per encoder id; append-only parts of ≈20,000 rows
(`part-<writer>-<seq>.npy` + `.keys.npy`, keys = sha256 of the content text), one
`manifest-<writer>.jsonl` per writer (commit = fsync'ed manifest line after atomic renames), `verify()`
checks file hashes, finiteness and unit norm.  Content-hash dedup: each distinct text is embedded once
for the whole corpus and both handoff views.  Serving: `CachedContentEmbeddings` (cache miss raises);
the production content configs now set `in_memory: true` (one dense float32 copy, ≤ 2.3 GB, same
vectors as the memory-mapped path).

## 5. Semantic equivalence across the content-aware methods

`tests/test_content_equivalence.py` wraps the shared content object in a spy that records every
`event_matrix` request (and can poison rows).  It fits xgboost_content, independent_cascade_content,
rgcn, dygformer and prophunter on the same synthetic data and checks:

| check | result |
|---|---|
| no method config names an encoder or a store; content-aware flags (`groups: [.., content, ..]`, `content: true`, `content_mode: embed`) present; content-free twins have none | pass |
| `configs/content/qwen3_cached.yaml` and `configs/embed/qwen3_embedding_0.6b.yaml` (likewise gte) resolve to the SAME encoder id and the SAME store root; both handoff views collected | pass |
| the default content config is the registry default (8192, head_tail 0.5, last, L2, 1024-d, no prefix) | pass |
| D4: `overrides: {max_tokens: 8192}` explicit in both the content and the embed config (default and sensitivity), resolving to `…\|t8192:head_tail0.50\|…` | pass |
| D4: the launchers' content config is `qwen3_cached.yaml`; every content-aware method built from it holds the same object (same encoder id, 8,192 head+tail, same store) | pass |
| every content-aware method holds the one shared object; every content-free config (xgboost, independent_cascade, structural, telemetry_xgb(_notime), position_control) requests **no** content while fitting | pass |
| every requested text equals the observed `content` of that event (no re-observation, no edits) | pass |
| scoring the prefix view at cutoff t: each method requests exactly events 0..t (same set for all five) | pass |
| scoring the FULL execution at t with the contents of events > t replaced by 1e3-scale random vectors: every score unchanged (≤ 1e-5) | pass |
| poisoning the contents of events 0..t changes each method's content representation (and only the content feature group of XGBoost) | pass |

**Findings (for the lead; `training/neural.py` and `scripts/train.py` are not mine):**
1. Given a full execution, the neural trainer gathers the content rows of **all** its events
   (`featurizer.transform(ex)` in `NeuralForecaster._score` and in `fit`'s `arrays()`), although only
   rows 0..t are ever used (measured: scoring t = 5 of a 35-event execution requests rows 0..34 for
   R-GCN, DyGFormer and PropHunter, rows 0..5 for XGBoost and IC).  Not a leak (the poisoning test
   shows the extra rows have no effect), but wasted gathers and memory.  Suggested change:
   `self.featurizer.transform(ex.prefix(max(cutoffs)))` in `_score`, and truncate each training
   execution at its last training cutoff in `fit` (as the classical extractors already do).
2. A neural run launched **without** `--content-config` silently becomes content-free
   (`content=None` → `NullContent`, `uses_content = False`), whereas XGBoost/IC content configs raise.
   Suggested guard in `scripts/train.py`: refuse `content_mode: embed` without `--content-config`
   unless `configs/content/null.yaml` is passed explicitly.

**Intrinsic differences (by design, not equalized).** The information offered is identical; what each
method can exploit differs:
* XGBoost (`content` group): a train-fit PCA (8 components) of the event vectors, pooled per pool type
  (`all` + 5 event types) as mean / max / last over the prefix: 144 features.
* Independent Cascade (content-aware): a train-fit PCA (`content_dim` 8) of the vectors of **source**
  events only (`tool_result_read`, `tool_result_other`, `handoff` by default), which modulates the
  source activation probability; non-source events' content is unused.
* R-GCN, DyGFormer, PropHunter: the full 1,024-d vector of every event node through a learned
  `Linear(1024 → 64)` (`content_proj_dim`) in the shared `NodeInputEncoder`.  R-GCN reads every prefix
  event node; DyGFormer only the events within the `max_input_sequence_length` (32) most recent
  interactions of the query nodes; PropHunter through memory messages of every event and attention over
  the K = 10 most recent neighbours.

## 6. Measured content statistics (86 real traces, login-node CPU, tokenizers only)

Sample: the 4 longest executions of the index plus round-robin seeded draws (`random.Random(20261202)`)
over the 18 cells family × topology × condition (4–7 traces per cell), stopping before the union of unique
texts (both handoff views) would exceed 2,000.  86 traces, 4,874 events (primary view), 1,984 unique
texts tokenized by the pinned Qwen3 and gte-modernbert tokenizers (7.2 s and 0.8 s).  Index:
`analysis/measurement_validation/.cache/trace_index.jsonl` (26,956 resolved executions, 1,311,215
events).  Script and raw records: session scratchpad (not in the repo).  Percentiles are over the
sample, not corpus estimates.

Per event (primary view, occurrence-weighted):

| quantity | mean | p50 | p90 | p99 | max |
|---|---|---|---|---|---|
| characters | 691 | 80 | 2,095 | 6,568 | 24,758 |
| Qwen3 tokens | 163 | 19 | 491 | 1,426 | 6,402 |
| gte-modernbert tokens | 178 | 22 | 509 | 1,713 | 7,385 |

4.23 characters per Qwen3 token (3.88 for gte).  Reweighted to the corpus composition of the 18 cells
the mean is 154.9 Qwen3 tokens per event.

By event type (Qwen3 tokens per event; share truncated at the former 4,096 limit (none at 8,192);
share of all event tokens; unique contents / events):

| event type | n | mean | p50 | p99 | max | truncated | token share | unique |
|---|---|---|---|---|---|---|---|---|
| tool_result | 1,068 | 397 | 212 | 4,302 | 6,402 | 1.22% | 53.2% | 37.6% |
| reasoning | 1,437 | 145 | 7 | 1,105 | 2,878 | 0 | 26.1% | 25.7% |
| tool_call | 1,437 | 68 | 17 | 574 | 1,858 | 0 | 12.2% | 37.4% |
| user_input | 86 | 268 | 146 | 1,952 | 2,354 | 0 | 2.9% | 95.3% |
| topology_transition | 366 | 49 | 39 | 238 | 390 | 0 | 2.2% | 44.8% |
| agent_handoff | 283 | 51 | 47 | 114 | 126 | 0 | 1.8% | 72.8% |
| final_response | 86 | 119 | 110 | 258 | 313 | 0 | 1.3% | 100% |
| system_init | 86 | 15 | 14 | 18 | 18 | 0 | 0.2% | 7.0% |
| protocol_recovery | 25 | 4 | 4 | 4 | 4 | 0 | 0.0% | 8.0% |

By family (Qwen3 tokens per event; tokens per execution): code_review mean 213, p99 2,643, 0.60% of
events truncated, 13,463 tokens per execution (its tool results: mean 542, p99 5,635, 2.75% truncated);
financial_analysis mean 132, p99 951, 6,785 per execution; research_synthesis mean 115, p99 642, 6,170
per execution.  **code_review is the code-heavy family**: its `read_text_file` results are whole source
files.

Truncation at other budgets (unique contents of the sample; contents truncated / tokens dropped):

| budget | Qwen3 | gte-modernbert |
|---|---|---|
| 256 | 31.6% / 43.7% | 31.3% / 47.7% |
| 512 | 11.4% / 20.3% | 13.2% / 24.7% |
| 1,024 | 2.2% / 9.7% | 2.9% / 12.4% |
| 2,048 | 0.86% / 4.1% | 1.0% / 6.1% |
| **4,096** | **0.15% / 0.86%** | **0.30% / 1.55%** |
| 8,192 | 0 / 0 | 0 / 0 |

**Dedup.** In the sample 35.7% of events and 56.2% of event tokens are unique (primary view).  The
sample has about one execution per fixture, so this captures cross-fixture repetition only (shared
system prompts, tool calls, identical file reads) and is an **upper bound** for the corpus.  The
earlier within-fixture measurement (10 executions of `fin_finqa_004_ip_2005`, previous version of this
document) gave ≈27% of events and ≈35% of tokens unique when extrapolated to ≈30 runs per fixture; it is
used as the lower bound.

## 7. Storage and throughput

**Unique work (estimate; inputs above).**
* Unique contents *U* = 0.27 × 1,311,215 = 354k (lower) to 0.357 × 1,311,215 + 2.84 × 26,956 sender-view
  texts = 545k (upper).
* Unique tokens *U_tok* = 0.35 × 1,311,215 × 154.9 = 71M (lower) to 0.562 × 1,311,215 × 163.3 + 7.2M
  sender-view = 128M (upper).

**Storage (estimate).**

| item | formula | size |
|---|---|---|
| default store (float32) | *U* × 1,024 × 4 B | **1.45–2.23 GB** |
| same, float16 | *U* × 1,024 × 2 B | 0.73–1.12 GB |
| keys | *U* × 64 B | 23–35 MB |
| gte-modernbert store (float32) | *U* × 768 × 4 B | 1.09–1.67 GB |
| collected texts (JSONL) | *U_tok* × 4.23 chars + JSON overhead | ≈ 0.3–0.6 GB |
| files per store | ≈ *U* / 20,000 parts × 2 + manifests | ≈ 40–70 |

**GPU throughput: estimation method (no GPU measurement exists).**
* FLOPs per token ≈ 2 × *P*_non-emb + 4 × layers × *d*_attn × *n*_ctx.  Qwen3-0.6B: 2 × 440.4M = 0.881 GFLOP
  plus 4 × 28 × 2,048 × *n*_ctx.  With *n*_ctx = the token-weighted context Σn²/Σn = 813 tokens (unique
  contents of the sample, capped at 4,096) the attention term is 0.19 GFLOP, so ≈ **1.07 GFLOP/token**.
* Effective rate assumed at 15–40% of the GH200 dense BF16 peak (990 TFLOPS, NVIDIA datasheet figure
  quoted earlier, not re-verified here), with a padding factor of 1.05–1.3 for length-sorted batches:
  150–400 TFLOPS / (1.07 GFLOP × 1.3–1.05) ≈ **108k–356k tokens/s** (estimate).
* GPU time = *U_tok* / rate = 71M / 356k s⁻¹ ≈ 0.06 h to 128M / 108k s⁻¹ ≈ 0.33 h, plus ≈ 1 min model load
  and the I/O-bound collect stage (11–26 min, docs/COMPUTE.md).
* Memory (estimate): weights 1.2 GB bf16; at `max_batch_tokens` 131,072 the activations are a few GB
  with SDPA; ≲ 25 GB even if attention were materialized for 32 × 4,096-token sequences.

**Implication of the 8,192 limit (D4; estimates from the §6 sample, not measured).**
* *Tokens.* Only texts longer than 4,096 tokens change; on the sample they are the 0.86% of unique
  tokens head+tail used to drop, so *U_tok* grows by ≈ 1% (71M → ≈ 72M; 128M → ≈ 129M).
* *Attention cost.* The token-weighted context Σn²/Σn of the unique sample contents rises from 813
  (capped at 4,096) to ≈ 893 (uncapped; the three long files enter at 4,302, 5,635 and 6,402), so the
  attention term goes from 0.19 to ≈ 0.20 GFLOP/token and the total from ≈ 1.07 to ≈ 1.09 GFLOP/token.
  Together ≈ +3% GPU time, i.e. 0.06–0.34 GPU-h instead of 0.06–0.33.  A single 8,192-token text costs
  ≈ 4 × 28 × 2,048 × 8,192 ≈ 1.9 GFLOP/token of attention (≈ 3× a short text's total per-token
  cost); such texts are rare (none in the sample).
* *Batching.* Batches are length-sorted (descending), so long texts are batched with long texts and
  padding stays low.  `max_batch_tokens` 131,072 (padded tokens per forward) already caps a batch of
  8,192-token sequences at **16 sequences**; `batch_size` 128 only binds for texts ≤ 1,024 tokens.
  No additional cap is planned: with a padding mask, PyTorch SDPA is expected to dispatch to its
  memory-efficient kernel (attention memory linear in length; not verified on the GPU); the per-forward
  activations at 131,072 tokens are ≈ 0.27 GB per hidden
  state tensor (1,024 × 131,072 × 2 B) and ≈ 0.8 GB for the MLP intermediate (3,072 wide), a few GB in
  total under `inference_mode`.  Worst case, if attention were materialized (math-kernel fallback):
  16 heads × 8,192² × 2 B ≈ 2.1 GB per sequence and layer, ≈ 34 GB for a full batch of 16 (fp32
  softmax temporaries could double it), still below the HBM of any GH200 variant (≥ 96 GB; vendor
  figure, not re-verified here).  If the pilot's peak memory says otherwise, lower `max_batch_tokens`
  (the vectors do not depend on batch composition beyond float round-off: §10, and the store is the
  single source of truth).  The pilot records `peak_gpu_mem_bytes` per run.
* *gte-modernbert* (sensitivity): native 8,192 context with alternating local / global attention;
  same batching, same policy.

**CPU lower bound (measured).** Qwen3-Embedding-0.6B, fp32, 4 torch threads, login node (ARM
Neoverse-V2, `nice -n 19`), one batch of 32 real event texts of 32–160 tokens: 2,562 tokens (5,120
padded) in 14.8 s = **173 tokens/s** (346 padded tokens/s), model load 6.4 s.  A lower bound only; it
also shows that embedding the corpus on a CPU (71–128M tokens: 114–205 h at this rate) is not an
option.

**What the pilot measures** (`docs/PILOT.md`, `embed` stage on ≈1,480 sampled executions, production
encoder config, bf16 on one GH200): texts/s, real and padded tokens/s, padding factor, model load time,
peak GPU memory (`torch.cuda.max_memory_allocated`), characters per token and the unique share of the
sample.  `scripts/embed_events.py` now records the load time, the GPU name and the peak memory in every
`<store>/runs/run-*.json`.  The exact *U_tok* comes from the production collect manifest
(`pilot --full-collect-manifest`).

## 8. Embedding job changes in this review

* D4 (2026-12-03): per-part `truncation` records in the store manifest, `n_truncated` /
  `n_body_tokens_dropped` / `max_body_tokens` per chunk in the run record, an `event: truncated` log
  line listing the truncated texts, and the store-wide truncation summary in `--stage verify` (log and
  coverage file) and `--stage status` (§3).  `EmbeddingStore` refuses manifest lines of another encoder
  id.

* `trace_ids` (config) / `--trace-ids FILE`: restrict the index to listed executions (last index line wins
  for duplicate ids, as in `data/index.py`); used by the pilot.
* `--stop-before-end S`: inside Slurm, stop cleanly (exit 99) before a chunk that would not finish
  `S` seconds before `SLURM_JOB_END_TIME` (predicted as 1.5 × the previous chunk).  The interactive and
  array scripts pass `$FC_STOP_BEFORE_END` (420 s, i.e. before the 300 s USR1 guard plus Slurm's 60 s
  jitter).
* Run records: model load seconds, device, GPU name, peak GPU memory.

## 9. Justification re-examined

Scores below were checked on 2026-12-02 against the model cards and the Qwen3 Embedding paper (arXiv
2506.05176v3, HTML).  They come from different benchmark versions and task sets and are the
developers' own numbers; they are not comparable across rows except where marked.  Unverified scores
from the previous version of this document were removed.

| model | params | dim | context | licence | verified scores (source) |
|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 0.6B (card) | 1,024 (MRL 32–1,024) | 32k | Apache-2.0 | MMTEB mean(task) 64.33, MTEB English v2 mean(task) 70.70 (model card); MTEB(Code) 75.41, CMTEB 66.33 (paper Table 3) |
| gte-modernbert-base | 149M (card) | 768 | 8,192 | Apache-2.0 | MTEB-en average over 56 tasks 64.38; BEIR average(15) 55.33; CoIR "Average(20)" 79.31 (model card).  The card's LoCo figure conflicts: 87.57 in the model list, 88.88 in the LoCo table (87.57 is the gte-qwen1.5-7b row) |
| BGE-M3 (dense) | ≈0.6B | 1,024 | 8,192 | MIT | MMTEB 59.56 (Qwen3 model card, same table as Qwen3's 64.33); MTEB(Code) 58.22 (Qwen3 paper Table 9, same table as Qwen3's 75.41) |

Only the BGE-M3 vs Qwen3 rows are like-for-like (same tables).  gte-modernbert's CoIR column is an
average over the 20 sub-tasks its card lists, not the official CoIR average.

Why the default still holds:
* **Context.** Qwen3 needs no truncation of any sampled event at 8,192 tokens (the limit chosen by D4)
  and would truncate 0.15% of unique contents at 4,096.  a 512-token budget (e5-base-v2) drops 20.3% of unique tokens and a
  256-token budget (all-MiniLM-L6-v2) 43.7% (§6, Qwen3 tokenizer; 24.7% / 47.7% with gte's tokenizer), concentrated in tool results, the most informative
  events for propagation.
* **Code.** Tool results are 53% of event tokens and code_review contents are source files; Qwen3 has
  the highest verified code-retrieval score among the ≤ 1B candidates (75.41 vs BGE-M3 58.22 in the
  same table).
* **Cost is not a constraint.** The full corpus is estimated at 0.06–0.33 GPU-h (§7), against ≥ 14
  essential GPU-h of training (docs/COMPUTE.md).  gte-modernbert would cost ≈ 0.23/1.07 of the FLOPs,
  a saving of minutes.
* **Engineering.** Native `transformers` architecture (no remote code), pinned revision, Apache-2.0,
  reference outputs reproduced (§10).

Caveats: no benchmark covers agent traces; all scores are developer-reported; Qwen3 is a decoder with
last-token pooling (the vector summarizes a causal pass); 1,024-d vectors make the store 1.33× the gte
store (both ≤ 2.3 GB).  The encoder-sensitivity refit with gte-modernbert (docs/COMPUTE.md, optional
row `sens_encoder`) is the empirical check.

Alternatives considered and not registered as defaults (metadata from the Hub API, previous version of
this document): nomic-embed-code (7.07B, 12× the default), jina-embeddings-v2-base-code and
codesage-base-v2 (remote code; codesage 2,048 / 1,024-token context), SFR-Embedding-Code-400M_R
(CC-BY-NC-4.0 "research purposes only", remote code), nomic-embed-text-v1.5 (remote code, task prefixes,
2,048 native context), gte-base-en-v1.5 (superseded by gte-modernbert), e5-base-v2 and
all-MiniLM-L6-v2 (512 / 256-token context; registered for sensitivity only).

## 10. Validation performed (CPU, login node)

| check | result |
|---|---|
| Qwen3-Embedding-0.6B fp32, model-card example | max abs diff 4.2e-7 vs card scores |
| same, bf16 | max score diff 1.7e-3; cosine(bf16, fp32) ≥ 0.99981 |
| batched vs single (fp32) | ≤ 5.5e-7 (Qwen3), ≤ 2.0e-7 (gte) |
| gte-modernbert-base fp32, model-card example | max diff 3.4e-5 (×100 scale) |
| tokenizer templates (4 models) | equal to the HF tokenizer output; long texts truncated to exactly `max_tokens` |
| unit tests | `tests/test_encoders.py` 26 pass (store, dedup, resume, prefix invariance, tiny local BERT through the real HF path, chunk_mean, trace-id selection, deadline stop, run records; D4: t4096/t8192 cache identity for both encoders, truncation counting, job truncation records and verify/status summary); `tests/test_content_equivalence.py` 13 pass (2026-12-03) |
| CPU micro-benchmark (32 texts) | §7 |

## 11. Open

* ~~D-E1 long-event policy~~: decided (D4, 2026-12-03), implemented (§3).
* Findings 1–2 of §5 (lead).
* GPU throughput and memory at 8,192 tokens: the pilot (§7 estimates are not measurements).
* The corpus truncation count is unknown until the production embedding job's `--stage verify`
  reports it (expected small: none in the sample).
