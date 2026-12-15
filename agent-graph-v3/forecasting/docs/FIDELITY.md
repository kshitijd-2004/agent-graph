# Literature-to-implementation fidelity report

One page per method lives in the detailed documents; this report consolidates them and records
what was verified against original publications and official code. Pinned revisions, licences and
bibliographic verification: `REFERENCES.md`. Detailed derivations: `BASELINES_CLASSICAL.md` (A–D),
`BASELINES_NEURAL.md` (E–F), `PROPHUNTER_SPEC.md` (PropHunter), `ENCODERS.md` (content).

## 1. Summary

| Method | Source (verified) | Official code @ pinned revision, licence | Status | Core computations verified against |
|---|---|---|---|---|
| (A) Structural reachability heuristic | Task-specific construction; grounded in Katz (1953) distance-decayed path counting and information-flow / taint reachability | none (original code) | **Not a published algorithm**; labelled as such | hand-computed path counts; prefix / privileged tests |
| (B) Operational telemetry | Conventional runtime telemetry + XGBoost (Chen & Guestrin, KDD 2016) | xgboost 3.2.0 wheel (Apache-2.0); clone dmlc/xgboost @7adb274 for reading only | Library used unmodified; feature set restricted to telemetry | library; feature extractor vs independent from-scratch implementation |
| (C) Independent Cascade-based | Kempe, Kleinberg, Tardos, KDD 2003 (doi 10.1145/956750.956769) | none exists | **"Independent Cascade-based forecasting baseline"** (adapted: learned transmission and seed probabilities, outcome event, estimator) | exact live-edge enumeration (polytrees: equal to 1e-12; DAGs: upper bound), Monte Carlo, literal step-wise IC simulator, finite-difference gradients |
| (D) XGBoost | Chen & Guestrin, KDD 2016 (arXiv 1603.02754) | xgboost 3.2.0 (Apache-2.0) | Library used unmodified (regularized logistic loss, second-order boosting, shrinkage, column subsampling, sparsity-aware `hist`) | library |
| (E) R-GCN | Schlichtkrull et al., ESWC 2018 (arXiv 1703.06103) | PyG 2.8.0.post1 `RGCNConv` (MIT); reference code tkipf/relational-gcn @4bec134, MichSchli/RelationPrediction @98dcdf4 (MIT) | Faithful layer (eq. 2, basis eq. 3 / block eq. 4 decomposition, inverse relations, self-loop); task head replaced | **trained path** (2-layer `forward_execution`, basis and block) vs dense paper eq. 2 on every prefix graph: logits ≤ 4.8e-7, gradients ≤ 1.5e-5 (§5); PyG fast-path defect found and bypassed |
| (F) DyGFormer | Yu et al., NeurIPS 2023 (**arXiv 2303.13047**; the brief's 2307.01026 is TGB) | yule-BUAA/DyGLib @3aacc36 (MIT; notice retained in the ported module) | Faithful: first-hop histories, co-occurrence encoding, time encoding, patching, Transformer, mean over outputs; link head replaced by a prefix query | **trained path** (`forward_execution`, 57 cutoffs, 4 official batches) vs official DyGLib: forward bitwise equal, gradients rtol 1e-4 (§5); isolated modules exact / ≤ 1e-5 |
| PropHunter (TGN-based) | Rossi et al. 2020, arXiv 2006.10637 (ICML 2020 GRL+ workshop, not the main conference) | twitter-research/tgn @d55bbe6 (Apache-2.0) | **Faithful TGN adaptation; no new architectural component** → no separate vanilla-TGN control | **trained path** (`PropHunterNet.forward_plans` on a 58-event execution, 57 batches) vs the full official `TGN` class: memory, embeddings, logits ≤ 9.5e-7, all parameter gradients ≤ 1.9e-6 (§5); isolated modules bitwise identical. Paper vs official message/aggregation order differs only for `mean`+`mlp`, dropped by author decision D5 (2026-12-03; excluded from the HPO space and refused at construction); the three remaining cells are order-invariant and each is compared end to end (`PROPHUNTER_SPEC.md` §2.2, §14) |
| DeepCas (discussed) | Li et al., WWW 2017 (doi 10.1145/3038912.3052643) | chengli-um/DeepCas @2ee5015 — **no licence**, official status partially verified | **Not implemented**: predicts cascade size from random walks over recurring node identities in a global network, which execution-local graphs do not have; no approximate version labelled DeepCas | — |
| Position-only control (reference row, not a competitor) | — | original | Reference for the prefix-position confound (LEAKAGE_AUDIT §3.7) | prefix / privileged tests |

## 2. Adaptations common to all methods (AgentProp-specific, not published components)

1. **Target**: prefix-level probability of a *future* calibrated M2 alarm (secondary: M3), not link
   prediction, node classification, influence maximization or cascade size.
2. **Input**: the observation boundary (`core/observe.py`) and the prefix-bounded heterogeneous
   execution graph with star-expanded multi-entity events (`core/graph.py`, `docs/GRAPH.md`).
3. **Objective**: execution-balanced weighted BCE (learned methods) or likelihood with the same
   weights (IC); model selection by execution-balanced validation AUPRC with seeded random search,
   trial 0 = the method's literature / official default, and an equal budget within each class
   (requirement 6, 2026-12-03: 8 trials for each neural method, 20 for each classical CPU method;
   final comparisons with 5 training seeds at the selected configuration; `training/hpo.py`).
4. **Shared inputs**: identical event/entity features for the three graph networks
   (`features/event_features.py`, `models/graph_inputs.py`), one shared content encoder for every
   content-aware method.

## 3. Per-method component ledger

### (C) Independent Cascade
* Preserved: one-shot independent activation attempts along edges, progressive activation,
  live-edge equivalence (Kempe et al. Claim 2.3), random initial activation.
* Modified: probabilities learned (relation × within/cross-role) by maximum likelihood; seeds are
  observable candidate sources (tool results, delivered handoffs, optionally received transitions)
  with learned type-specific (optionally content-conditioned) probabilities; a noisy-OR leak; the
  forecast is P(an event of a role other than a seed's role becomes active) on the time-respecting
  event graph of the prefix.
* Omitted: influence maximization (greedy seed selection) — not the task.
* Consequence documented: only within-origin spread and the first role crossing affect the
  forecast, so the baseline largely tracks source density.

### (E) R-GCN
* Preserved: per-relation normalized message sum with self-connection, inverse relations, basis /
  block decomposition, ReLU, 2 layers.
* Modified: learned typed node inputs (instead of featureless one-hot); graph-level readout
  (mean+max pooling, latest event, context) and BCE instead of the softmax node classifier /
  DistMult decoder; PyG bias kept.
* Omitted: edge dropout (link-prediction regularizer), DistMult decoder, negative sampling.

### (F) DyGFormer
* Preserved: all five mechanisms of §4.1 of the paper; DyGLib's *trainable* time-encoder
  frequencies (the paper text says fixed; the official DyGFormer trains them; `time_encoder_trainable:
  false` gives the frozen variant).
* Modified: query pair at cutoff t = (actor of the latest event, the latest event node) plus a
  running mean of event inputs; interactions of events ≤ t are visible to the query at t (DyGLib's
  strict "before t" hides the target edge, which has no counterpart here); fixed padding to the
  maximum length (DyGLib's batch-dependent padding without a mask would break prefix invariance).
* Omitted: link-prediction decoder and negative sampling.

### PropHunter (TGN)
* Original TGN components: per-node memory, message function (identity / MLP), last / mean
  aggregation, GRU memory updater, learnable time encoding, graph-attention temporal embedding
  with most-recent neighbour sampling, identity embedding (ablation).
* Heterogeneous-graph adaptations: star-expanded typed interaction stream with prefix-graph node
  ids; interaction feature = directed relation embedding + creating event's encoding; shared
  node input encoder.
* Forecasting adaptations: one batch = interactions of one event; memory read *after* event t's
  batch (official TGN lags one batch because those interactions are link-prediction targets —
  re-derived and tested); execution-local memory with full in-execution backpropagation; readout
  over entity embeddings + latest event + context; supervised end-to-end BCE.
* New components: **none**. Hence no duplicate "vanilla TGN" model: PropHunter *is* the TGN entry of
  the manuscript's baseline list (manuscript Section 6 lists TGN and PropHunter separately — to be
  reconciled by the author).

## 4. Reference corrections for the author (manuscript not edited)
See `REFERENCES.md` §4–5: DyGFormer is arXiv 2303.13047; TGN is an arXiv preprint presented at the
ICML 2020 GRL+ workshop; TGB title "…for Machine Learning on Temporal Graphs"; the manuscript bib
has no outright errors but lacks some DOIs, the full R-GCN booktitle, and DyGFormer volume/pages.

## 5. Equivalence-test coverage

Every comparison with official code (or, for R-GCN, with the paper formula) classified by what it
actually exercises. **Isolated** = one utility or one layer on random tensors. **Architectural** =
a multi-step computation of the model. **Trained path** = the test runs the forecaster's own
forward code — the code the trainer calls (`PropHunterNet.forward_plans` via `PropHunter.plan`,
`DyGFormerForecaster.forward_execution`, `RGCNForecaster.forward_execution`), fed by
`core/graph.py` and `models/graph_inputs.py` on a synthetic execution in the real schema — rather
than re-implemented pieces. Official code is imported from the pinned clones (tgn @ d55bbe6,
DyGLib @ 3aacc36); the revision is asserted. Observed deviations were measured on the login node
(CPU, float32) when the tests were added (2026-12-02).

| test | official module(s) | our code path | computation covered | class | tolerance (observed max) |
|---|---|---|---|---|---|
| `test_prophunter.py::test_official_time_encoding` | `model/time_encoding.TimeEncode` | `prophunter.TimeEncode` | init + cos(Δω+b) | isolated | init exact; 1e-6 |
| `test_prophunter.py::test_official_message_aggregation[last,mean]` | `modules/message_aggregator` Last/Mean | `interaction_entries`, `message_schedule`, `aggregate_messages` | storage order (sources, then destinations) and aggregation of one batch | isolated | 1e-6 |
| `test_prophunter.py::test_official_mlp_message_function` | `modules/message_function` MLP / identity | `MLPMessageFunction`, `IdentityMessageFunction` | message MLP | isolated | 1e-6 |
| `test_prophunter.py::test_official_gru_memory_update` | `modules/memory.Memory`, `GRUMemoryUpdater.update_memory` | `memory_step` | one GRU memory update + `last_update` | isolated | 1e-6 |
| `test_prophunter.py::test_official_temporal_attention_layer` | `model/temporal_attention.TemporalAttentionLayer` | `prophunter.TemporalAttentionLayer` | one attention layer incl. masked and empty neighbourhoods | isolated | 1e-6 |
| `test_prophunter.py::test_official_tgn_end_to_end_memory_and_embedding[last,mean]` | full `model/tgn.TGN` (+ `NeighborFinder`) | our recurrence / embedding functions on a random 8-batch stream, under the official one-batch lag | multi-batch memory (identity message, GRU), 1-layer attention over sampled neighbours | architectural, **not** the trained path (no plan from `interaction_stream`, no edge-feature construction, no input encoder, no readout, no gradients) | 1e-5 (≤ 2.4e-7) |
| `test_official_equivalence_prophunter.py::test_prophunter_module_equals_official_tgn_on_execution_stream[mean_identity_L1]` | full `model/tgn.TGN`: `Memory`, `MeanMessageAggregator`, identity message, `GRUMemoryUpdater`, `GraphAttentionEmbedding`, `NeighborFinder` (K = 3, uniform=False) | `PropHunter.plan` + `PropHunterNet.forward_plans` on a 58-event execution (57 batches, 10 cutoffs) | messages from both endpoints + time encoding, mean aggregation per batch, GRU update and its ordering over 57 consecutive batches, memory after every cutoff batch, attention over most-recent neighbours with nonempty memory, readout embeddings, logits; **gradients** of every parameter and of dL/d(memory snapshot) after one backward pass | architectural, trained path | fwd rtol 1e-5 / atol 2e-5 (memory 2.7e-7, embeddings 6.0e-7, logits 1.3e-7); grads rtol 1e-4 / atol 1e-5 (TGN parameters 1.1e-6, snapshots 3.0e-8) |
| `…[last_identity_L1]` (added 2026-12-03) | as above with `LastMessageAggregator` (official CLI default cell) | as above | as above, last aggregation | architectural, trained path | as above (passes; deviations not re-tabulated) |
| `…[last_mlp_L2]` | as above with `LastMessageAggregator`, `MLPMessageFunction`, 2 recursive attention layers | as above | as above, with the MLP message function and 2-hop recursive attention | architectural, trained path | as above (memory 1.2e-7, embeddings 9.5e-7, logits 2.4e-7; TGN-parameter grads 1.9e-6) |
| `test_official_equivalence_prophunter.py::test_configs_cover_every_allowed_cell` | — | `CONFIGS` vs `prophunter.ALLOWED_CELLS`; `PropHunter` construction | the three end-to-end configurations are exactly the cells allowed after D5; (`mean`, `mlp`) is refused | coverage | exact |
| `test_official_equivalence_prophunter.py::test_mean_aggregator_with_mlp_message_follows_paper_order` | `MeanMessageAggregator`/`LastMessageAggregator` + `MLPMessageFunction` | `MLPMessageFunction` + `aggregate_messages` | order of message function and aggregation (see note 2): documents why D5 dropped (`mean`, `mlp`) | isolated (documents a difference) | 1e-6 |
| `test_prophunter.py::test_remaining_cells_are_order_invariant` | — (both orders computed with our modules) | `aggregate_messages` ∘ msg vs msg ∘ `aggregate_messages` | paper order = official order for (`last`, identity), (`last`, `mlp`), (`mean`, identity); differs for (`mean`, `mlp`) | isolated | 1e-6 |
| `test_dygformer.py::test_official_time_encoder` | `models/modules.TimeEncoder` | `dygformer.TimeEncoder` | init, trainability, forward | isolated | exact |
| `test_dygformer.py::test_official_cooccurrence` | `NeighborCooccurrenceEncoder` | `NeighborCooccurrenceEncoder` | appearance counts; encoder | isolated | counts exact; 1e-6 |
| `test_dygformer.py::test_official_transformer_encoder` | `TransformerEncoder` | `TransformerEncoder` | one pre-LN layer | isolated | 1e-5 |
| `test_dygformer.py::test_official_patching` | `DyGFormer.get_patches` | `DyGFormerCore.patches` | patching | isolated | exact |
| `test_dygformer.py::test_official_retrieval_and_end_to_end` | `NeighborSampler` ('recent'), `pad_sequences`, `compute_src_dst_node_temporal_embeddings` | `TemporalHistories.sequences` + `DyGFormerCore` | retrieval + padding; core on one query batch (random raw features, timestamps = event index) | architectural core, **not** the trained path (no input encoder, link embedding, real clock or readout; no gradients) | retrieval exact; 1e-5 |
| `test_official_equivalence_dygformer.py::test_dygformer_forward_execution_equals_official_dyglib[default_L8_P2_2layers]` | full `DyGFormer.compute_src_dst_node_temporal_embeddings` with its `NeighborSampler`, `pad_sequences`, co-occurrence encoder, `TimeEncoder`, `get_patches`, 2 `TransformerEncoder`s, output pooling | `DyGFormerForecaster.forward_execution` on a 58-event execution (57 cutoffs, 4 consecutive official query batches) | first-hop retrieval truncated to L − 1, co-occurrence encoding, time encoding on the real clock, patching, Transformer stack, mean pooling, readout; **gradients** of every parameter | architectural, trained path | fwd 1e-5 (bitwise equal); grads rtol 1e-4 / atol 1e-5 (≤ 3.1e-5 abs, within the relative tolerance) |
| `…[untyped_P4_1layer]` | as above, P = 4, 1 layer | as above, `relation_mode: untyped` | as above | architectural, trained path | as above (bitwise; grads ≤ 2.4e-6) |
| `test_rgcn.py::test_pyg_rgcnconv_equals_paper_formula[none,basis,block]` | none (paper eq. 2–4, hand-written) | PyG `RGCNConv` | one layer | isolated | 1e-5 |
| `test_rgcn.py::test_segment_matmul_path_is_bypassed`, `::test_fast_rgcnconv_also_matches_formula` | none (paper eq. 2) | `per_relation_loop`, `FastRGCNConv` | per-relation normalization guard | isolated | 1e-5 |
| `test_official_equivalence_rgcn.py::test_rgcn_forward_execution_equals_paper_formula_on_prefix_graphs[basis,block]` | none runnable (Keras/Theano and TF1 code, REFERENCES C2–C3): an independent dense eq. 2 with eq. 3 / eq. 4 weights, written from the paper | `RGCNForecaster.forward_execution` (block-diagonal batch of 19 prefix graphs) | full 2-layer forward on every prefix graph `G_t` built from `events[0..t]` alone: basis / block decomposition, per-relation normalization over 13 canonical + 13 inverse relations, self-loop `W_0`, bias, ReLU, readout; **gradients** of every parameter | architectural, trained path | fwd 1e-5 (≤ 4.8e-7); grads rtol 1e-4 / atol 1e-5 (≤ 1.5e-5 abs) |

**How conventions are mapped in the trained-path tests** (all are documented adaptations; none is
patched in our code):

1. *Inclusive visibility.* Our models see the interactions of events ≤ t at cutoff t; the official
   samplers return interactions strictly before the query time. The official query time is the next
   float64 after t_rel(e_t), and event times are multiples of 0.25 s, so every time difference
   rounds to the same float32 value on both sides. A mutation check (official query strictly before
   t) changes the DyGFormer logits by 0.52.
2. *TGN memory ordering.* PropHunter reads memory after event t's batch; the official model stores
   batch-t messages (`memory_update_at_start=True`) and they are applied with the official
   `TGN.update_memory` before the cutoff-t query. Memory is never detached, as in PropHunter's
   in-execution backpropagation (official training detaches after every backward). Running our
   module with the official lag instead changes memory by 0.4–1.1 and logits by 0.06–0.35, so the
   comparison detects an off-by-one batch.
3. *Direction-specific edge features.* TGN and DyGLib use one feature row per interaction for both
   endpoints; PropHunter's `[ρ(r, direction); v_event]` and DyGFormer's (relation, direction) link
   embedding depend on the direction. The tests tie the two direction rows, which makes the
   conventions coincide. The untied lookups are covered by
   `test_prophunter.py::test_incremental_memory_equals_naive_rebuild` and
   `test_dygformer.py::test_retrieval_cutoff_bounded_and_matches_bruteforce`.
4. *Fixed padding (DyGFormer).* Each official batch gets one extra query on a node whose history is
   saturated, so DyGLib's batch-maximum padding equals L; its output is discarded. `padding: masked`
   has no official counterpart (it differs from DyGLib by design).
5. *Inputs and readout.* The official models take fixed numpy features. Their tables are replaced
   by tensors computed by a copy of our input encoder and relation / link embedding, and a copy of
   our head is applied to the official embeddings. Gradients of the copies are compared with ours.

**Findings.** No bug was found in `models/prophunter.py`, `models/dygformer.py` or
`models/rgcn.py`; no model code was changed. One paper-versus-official-code difference was found:

* **TGN message function and aggregation order.** The paper computes messages and then aggregates
  them (Rossi et al. 2020, eqs. 1 and 3; Algorithm 1 lines 5–6: `m ← msg(m_raw)`, `m̄ ← agg(m)`).
  The official code aggregates the raw messages and then applies the message function
  (`model/tgn.py::TGN.update_memory` / `get_updated_memory`). PropHunter follows the paper. The two
  orders coincide for the identity message function (the paper's choice in all its experiments and
  PropHunter's default) and for the `last` aggregator; they differ only for `mean` + `mlp`, one
  cell of the HPO space (`aggregator` × `message_function`). **Author decision D5 (2026-12-03): the
  cell is dropped** — excluded from the HPO space (`hpo.space.exclude`) and refused by `PropHunter`
  at construction — so in every cell PropHunter can run the paper and the official orders coincide.
  Documented in `PROPHUNTER_SPEC.md` §2.2 and §14.

**Not covered by any official comparison:** PropHunter's `embedding_module: identity` and
`use_memory: false` variants (covered by the naive-rebuild and ablation tests only), bf16 autocast,
GPU kernels; DyGFormer's `padding: masked` and `time_encoder_trainable: false`; R-GCN's
`decomposition: none` in the full model (the layer is covered), and any comparison with the authors'
own R-GCN code (not runnable here).
