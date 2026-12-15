# Neural graph baselines: (E) R-GCN and (F) DyGFormer

The two neural graph baselines of the AgentProp forecasting benchmark. The task: from the observed
prefix `events[0..t]` of one execution, output the probability of a future calibrated M2 alarm
(`y_t`). Both subclass `training.neural.NeuralForecaster` (shared loss, optimizer, AMP, early
stopping, checkpoint/resume) and are registered in `models.base.REGISTRY`.

| name | file | config | tests |
|---|---|---|---|
| `rgcn` | `models/rgcn.py` | `configs/rgcn.yaml` (+ `ablations:` section) | `tests/test_rgcn.py` |
| `dygformer` | `models/dygformer.py` | `configs/dygformer.yaml` (+ `ablations:` section) | `tests/test_dygformer.py` |

Shared module: `models/graph_inputs.py`. It turns `EventFeaturizer` arrays into one input vector
per prefix-graph node. PropHunter imports the same module, so all three neural models get
identical node inputs.

Papers, code pins, and licences are in `docs/REFERENCES.md` (P3 / C2–C4 for R-GCN, P6 / C6 for
DyGFormer). **Note:** the brief cited arXiv 2307.01026 for DyGFormer. That ID is the TGB paper;
DyGFormer is arXiv 2303.13047.

## 0. Common contract (both models)

* **Inputs.**
  * Model inputs are only `ObservedExecution` plus the `EventFeaturizer` arrays: event type,
    role, tool, and artifact-kind vocab ids; 7 standardized telemetry scalars; 2 standardized time
    scalars; content embeddings; raw `t_rel`; context ids.
  * Entity nodes use `EventFeaturizer.entity_ids`.
  * `graph_inputs.NodeInputEncoder` gives:
    * event nodes: `ReLU(W_ev [E_type; E_role; E_tool; E_art; scalars; time; W_c content])`;
    * entity nodes: `ReLU(W_ent [E_ntype; E_kind(vocab)])`.
    * The role, tool, and artifact tables are shared between event and entity nodes. Context is
      `[E_family; E_topology]`.
* **Prefix bound.**
  * `forward_execution` truncates the execution at `max(cutoffs)` before building anything.
  * The logit at cutoff `t` reads only events `0..t` and the context.
  * No state is kept across calls or executions.
* **Shared graph.** Both models use `core.graph`:
  * R-GCN uses the prefix graph `G_t` (`build_graph`, `num_nodes_at`, `num_edges_at`).
  * DyGFormer uses `interaction_stream`, i.e. the same nodes, edges, and 13 relations as
    temporal interactions.
* **Fairness.**
  * Same featurizer, trainer, loss and selection metric as every method.
  * **Search budget (requirement 6, 2026-12-03; `training/hpo.py`).** The three neural methods
    (PropHunter, DyGFormer, R-GCN) get the SAME modest budget: `hpo.n_trials = 8`
    (`NEURAL_N_TRIALS`) = trial 0, the literature / official default below, plus 7 seeded random
    draws from the method's space; the same `max_epochs` (30) and early-stopping patience (5);
    selection on perturbed-only validation. Final comparisons refit the selected trial with seeds 1–4
    (5 training seeds). No exhaustive neural search. (The classical CPU baselines get 20 trials each,
    `BASELINES_CLASSICAL.md` §0.)
  * HPO spaces are of similar size (6–8 dimensions), with widths in the same range as PropHunter
    (hidden 64–256).
* **Defaults (trial 0), cited in the configs.**
  * R-GCN (`configs/rgcn.yaml`): Schlichtkrull et al. 2018 entity classification (§5.1 and
    supplementary, arXiv v4): 2 layers, basis decomposition, `c_{i,r} = |N_i^r|`. Deviations: hidden
    128 (paper 16 on featureless one-hot inputs; ours take the 128-d learned inputs of the shared
    `NodeInputEncoder`), 8 bases (the paper selects B ∈ {0, 10, 20, 30, 40} per dataset on validation;
    26 relation types here, space {4, 8, 16}), dropout 0.1 (the paper uses none; 0.0 is searched),
    lr 1e-3 / weight decay 1e-4 (paper: Adam lr 0.01 for 50 full-batch epochs, i.e. 50 updates, and an
    L2 penalty on first-layer weights ∈ {0, 5·10⁻⁴} chosen per dataset).
  * DyGFormer (`configs/dygformer.yaml`): DyGLib @ 3aacc36 `utils/load_configs.py` defaults and its
    best-config rule for datasets without a special case: 2 layers, 2 heads, channel embedding 50,
    time feature 100, sequence length 32 with patch size 1, dropout 0.1. Deviations: node feature
    width 128 (DyGLib pads raw features to 172; ours are learned by the shared encoder), lr 1e-3 /
    weight decay 1e-4 (DyGLib Adam lr 1e-4, weight decay 0).
  * PropHunter (`configs/prophunter.yaml`, `PROPHUNTER_SPEC.md` §10, §12): official TGN CLI defaults
    (1 layer, 10 most-recent neighbours, 2 heads, dropout 0.1, identity message) with the `mean`
    aggregator (§2.3 there), width 128, lr 1e-3 / weight decay 1e-4.
  * The optimizer deviation is the same for all three: lr 1e-3 and weight decay 1e-4 are the shared
    trainer defaults (`training/neural.py`), so trial 0 is equal across the competitors; the official
    1e-4 of TGN and DyGLib lies inside the searched lr range [1e-4, 3e-3], R-GCN's full-batch 0.01
    does not (it is a rate for 50 full-batch updates, not for mini-batch training).
* **Parameter counts at defaults** (measured with `build_module()`; content dim 64 / 1024):
  * R-GCN: 373,889 / 435,329.
  * DyGFormer: 1,088,647 / 1,150,087 (DyGLib default widths).
  * PropHunter (for reference): 734,337 / 795,777.
* **Config convention.**
  * Files hold `method`, `model`, `trainer`, `hpo`, `ablations`. `models.classical_common.load_method_config`
    flattens them to `{**trainer, **model}`.
  * Trials from `hpo.space` override the flat config.
  * Ablations are overrides applied at the selected trial.
* **Capacity-preserving ablations.**
  * Every input ablation keeps all parameter tensors, so parameter counts are identical (tested).
  * Inputs are zeroed (featurizer `content_mode`, `telemetry_mode`, `time_mode`), or relation ids
    are collapsed.
  * For the relation ablation, the allocated parameters are unchanged but the *effective* number
    of relation-specific transforms or link types drops from 26 to 2.

## 1. (E) R-GCN

### Original formulation (Schlichtkrull et al., ESWC 2018, eqs. 2–4)
* **Layer (eq. 2):**
  `h_i^{(l+1)} = σ( Σ_{r∈R} Σ_{j∈N_i^r} (1/c_{i,r}) W_r^{(l)} h_j^{(l)} + W_0^{(l)} h_i^{(l)} )`.
  * The paper's example normalization is `c_{i,r} = |N_i^r|`.
  * R contains every relation in its canonical and its inverse direction (footnote 1).
  * The self-connection `W_0` is a separate, special relation.
* **Basis decomposition (eq. 3):** `W_r = Σ_b a_{rb} V_b`.
* **Block-diagonal decomposition (eq. 4):** `W_r = diag(Q_{1r}, …, Q_{Br})`.
* **Entity classification:**
  * Architecture: stacked layers, then a per-node softmax.
  * Loss: cross-entropy on labelled nodes (eq. 5).
  * Settings: 2 layers, 16 hidden, basis decomposition, Adam lr 0.01, 50 epochs, full batch.
* **Link prediction:**
  * Architecture: R-GCN encoder + DistMult decoder `f(s,r,o) = e_s^T R_r e_o` (eq. 6).
  * Loss: BCE over positive triples plus ω corrupted ones (eq. 7).
  * Regularization: edge dropout of 0.2 on self-loops and 0.4 on other edges.
  * Normalization: `c_i = Σ_r |N_i^r|` was found best for this task.

### Official implementations
* `tkipf/relational-gcn`: Keras/Theano, entity classification, MIT.
* `MichSchli/RelationPrediction`: TensorFlow 1.4, link prediction, MIT.
* Pins are in REFERENCES.md C2/C3. Both are impractical to execute here (Theano / TF1).
* We use **PyG `RGCNConv`** (torch_geometric 2.8.0.post1, MIT) with `aggr='mean'` (= `1/|N_i^r|`
  per relation), `root_weight=True` (`W_0`), `num_bases` or `num_blocks`, and 26 relations
  (13 canonical + 13 inverse; the self-loop is the root weight, giving 27 transforms in total).

### Fidelity checks (tests/test_rgcn.py)
* **RGCNConv vs eq. 2:** RGCNConv equals a hand-written eq. 2 for `none`, `basis` (eq. 3), and
  `block` (eq. 4). The test graph has multi-edges and a node without in-edges.
* **PyG `segment_matmul` path (fidelity problem found):**
  * This path is taken when **pyg_lib** is installed and a size heuristic fires.
  * PyG's own TODO says it averages over *all* in-edges (`c_i = Σ_r|N_i^r|`), not per relation.
  * `rgcn.per_relation_loop()` forces the per-relation loop. A test monkeypatches the backend
    flags to request segment_matmul and checks that the output still equals eq. 2.
  * This matters on the GPU nodes if pyg_lib is installed there.
* **`FastRGCNConv`:** also faithful (tested). It is not used because it materializes one weight
  matrix per edge (`O(|E| d²)` memory).

### Adaptation
* **Graph and inputs.**
  * Graph = prefix graph `G_t`: event and entity nodes, 13 directed relations plus their inverses.
  * Node inputs = §0.
  * The model is **static**: it carries no temporal state. It does receive the temporal scalars
    (log t_rel, log dt) as event-node inputs.
* **Readout and objective.**
  * Readout: `[mean-pool ; max-pool over all nodes of G_t ; h(e_t) ; context] → MLP(h) → logit`.
  * This is graph-level binary classification at every cutoff. It replaces entity classification
    and the DistMult link-prediction decoder (both omitted).
  * Objective: the shared execution-balanced BCE.
* **Layers and regularization.**
  * Layers: ReLU after every layer, then dropout.
  * PyG's bias term is kept (the paper has none).
  * Edge dropout (a link-prediction regularizer) is omitted.
* **Efficiency.** One block-diagonal batch holds the prefix subgraphs of all requested cutoffs:
  * nodes `0..num_nodes_at(t)-1` (node ids are first-reference ordered);
  * edges `0..num_edges_at(t)-1`, each plus its inverse.
  * `c_{i,r}` is computed by the mean inside each block, i.e. **on the prefix subgraph only**.
  * Tests:
    * per-block in-degrees per (node, relation) equal those of `build_graph(prefix(t)).snapshot(t)`, and differ from the full-graph degrees, so the test is not vacuous;
    * batched node states equal standalone prefix states;
    * chunking (`max_batch_nodes`) does not change scores.

| component | status |
|---|---|
| eq. 2 per-relation normalized sum, self-connection, inverse relations as separate types | preserved (PyG, verified) |
| basis (eq. 3) / block (eq. 4) decomposition | preserved (config `decomposition`; basis is the default, as in the entity-classification experiments) |
| ReLU activation, 2 layers (default) | preserved |
| featureless one-hot inputs | modified: learned typed node inputs (§0) |
| softmax node classifier / DistMult decoder, negative sampling | replaced by graph readout + BCE on prefix instances |
| edge dropout | omitted (feature dropout instead) |
| bias | added (PyG default) |

**Ablations** (`configs/rgcn.yaml: ablations`):
* `no_relation_types`: all 13 relations become one, so there are 2 used relation ids
  (canonical/inverse).
* `no_dependency_edges`: `depends_on` edges are removed in both directions.
* `no_content`, `no_telemetry`, `no_temporal_scalars`: featurizer zeroing.
* Tests show each switch changes only its intended inputs or edges, and parameter counts stay
  equal.

## 2. (F) DyGFormer

### Original formulation (Yu et al., NeurIPS 2023, §4.1)
For an interaction query `(u, v, t)`:
1. **History sequences.** `S_u^t` and `S_v^t` are the first-hop historical interactions before `t`.
2. **Encodings and co-occurrence (eq. 1).**
   * Each sequence gets neighbor, link, and time encodings.
   * Co-occurrence: `X_{*,C} = f(C[:,0]) + f(C[:,1])`, where `C` counts each neighbor's
     occurrences in `S_u` and in `S_v`, and `f` is a 2-layer ReLU MLP.
3. **Patching (eq. 2).** Sequences are cut into patches of size `P`, and each of the 4 channels is
   linearly projected to `d`.
4. **Transformer (eqs. 3–7).** An L-layer pre-LN Transformer (MSA + GELU FFN) runs over `[Z_u ; Z_v]`.
5. **Readout (eq. 8).** `h_u`, `h_v` are the mean over each node's patches, followed by `W_out`.
6. **Objective.** Dynamic link prediction with `MergeLayer(h_u, h_v)` → sigmoid, BCE with one
   random negative destination per positive.

### Official implementation
* DyGLib (`yule-BUAA/DyGLib`, MIT), pinned at `3aacc36b94b8d2d8293d70a74fdf6d39089b4163`; clone at
  `/work/nvme/biha/kdhande_forecasting/official/DyGLib`.
* `models/dygformer.py` ports `TimeEncoder`, `NeighborCooccurrenceEncoder`, `TransformerEncoder`,
  and `compute_src_dst_node_temporal_embeddings` (after retrieval) **with identical module names**.
  Official state dicts therefore load into `DyGFormerCore` with `strict=True`.
* The MIT notice is reproduced in the module docstring.
* **Code vs paper:**
  * Time encoding: the paper text gives a TGAT-style `sqrt(1/d)[cos, sin]` with trainable
    frequencies. The code uses `cos(w·dt + b)` with `w` initialized to `1/10^linspace(0,9,d)`,
    `b = 0`, both trainable (`TimeEncoder(parameter_requires_grad=True)` in `DyGFormer.__init__`;
    only GraphMixer freezes it). **We follow the code.** `time_encoder_trainable: false` gives the
    frozen variant.
  * Defaults: `channel_embedding_dim` 50, `time_feat_dim` 100, 2 layers, 2 heads, and
    `max_input_sequence_length` / `patch_size` 32/1 (up to 2048/64 depending on dataset).

### Numerical comparison against the official code (tests/test_dygformer.py)
The official modules are imported from the clone via `importlib`. `sys.path` points at the clone
only during the import, and the colliding `models` / `utils` entries are restored afterwards. The
tests skip if the clone is absent or not at the pinned revision. Checks:

* **`TimeEncoder`.**
  * Initialization is identical.
  * Outputs match exactly with copied random weights.
  * Both versions are trainable by default.
* **Co-occurrence.**
  * `count_nodes_appearances` matches exactly on padded random ids.
  * The encoder output matches to 1e-6.
* **`TransformerEncoder`.** Outputs match to 1e-5 (eval mode).
* **`get_patches`.** Matches exactly for P = 4.
* **Retrieval and padding.**
  * Setup: the official `NeighborSampler` (`get_neighbor_sampler`, 'recent') runs on a synthetic
    execution's interaction stream, with timestamp = event index and query time `t + 0.5`.
  * Our `TemporalHistories.sequences` reproduces `get_all_first_hop_neighbors` +
    `pad_sequences` exactly: ids, edge ids, and times.
* **End-to-end.**
  * Our core reproduces `compute_src_dst_node_temporal_embeddings` (to 1e-5) for a batch of
    (actor, event-node) queries.
  * Our fixed-width-L padding equals DyGLib's output when the batch contains a saturated sequence.
  * DyGLib's output for the same queries in a smaller batch differs, which demonstrates its batch
    dependence.

### Adaptation
* **Interactions.**
  * `interaction_stream` star expansion, with undirected histories as in DyGLib's adjacency.
  * Link feature: a learned embedding of (relation type, direction relative to the history owner),
    26 types. Id 0 means no link (self entry or padding) and is a zero vector, like DyGLib's edge
    row 0.
* **Node features.** `NodeInputEncoder` outputs (§0), learned rather than DyGLib's fixed raw rows;
  row 0 is zero padding.
* **Visibility.**
  * The query at cutoff `t` sees **every interaction created by events 0..t**, including the
    same-timestamp interactions of event `t`.
  * The cut is by event index, so a later event with an equal `t_rel` is invisible.
  * DyGLib's strict `< t` exists to hide the queried interaction itself, which has no analogue here
    (the forecast is issued after event t). The equivalence test maps one convention onto the
    other.
* **Query.**
  * At cutoff `t`: `u` = actor entity of `e_t` (agent / user / system), `v` = event node `e_t`,
    query time = `t_rel(e_t)`.
  * `S_v` is the star of `e_t`: its actor, consumed events, previous events, tool, artifacts, and
    handoff counterpart.
  * `S_u` is the actor's recent history, and co-occurrence measures their overlap.
  * The query is always defined, from the first event onward.
  * The (current agent, most recent cross-agent counterpart) alternative was not chosen, because
    it is undefined before the first handoff.
* **Readout.**
  * `pair_pool` (default): `[h_u ; h_v ; running mean of event-node inputs over e_0..e_t ; context]`
    → `MergeLayer`-form head (fc1 → ReLU → fc2, hidden = `node_feat_dim`) → 1 logit.
  * The pooled term gives the pair encoder a prefix-level summary, analogous to R-GCN's global
    pooling.
  * `pair` drops it (architecture variant, not an input ablation).
* **Padding.**
  * DyGLib pads to the batch maximum and runs attention and the mean without a mask, so its
    outputs depend on the rest of the batch. That is incompatible with batching all cutoffs of an
    execution and keeping prefix invariance.
  * `padding: fixed` (default): every sequence is padded to L. This equals DyGLib's output whenever
    the batch holds one saturated sequence.
  * `padding: masked`: also pads to L, but masks padded patches in attention and in the mean.
* **Efficiency.**
  * Per-node append-only histories are built once per execution, in lexsorted (owner,
    interaction) order.
  * The windows of all (node, cutoff) queries come from one `searchsorted` on the composite
    (owner, event) key: the last `L-1` entries with event `≤ t`.
  * Co-occurrence counting is vectorized with pairwise equality instead of per-row `np.unique`
    (exact-match tested).

| component | status |
|---|---|
| first-hop histories, most recent L−1, self entry first, zero padding | preserved (cutoff by event index, inclusive; see Visibility) |
| neighbor co-occurrence encoding `f(C0)+f(C1)` | preserved (exact) |
| time encoding `cos(w·dt+b)`, DyGLib init, trainable | preserved (code version; paper's cos/sin form not used) |
| patching, 4 channel projections, pre-LN Transformer, mean per node, `W_out` | preserved (exact) |
| node / edge raw features | modified: learned node inputs; (relation, direction) link embedding |
| batch-max padding without mask | modified: fixed-L (default) or masked |
| link-prediction objective, negative sampling, MergeLayer on (src, dst) | replaced by the forecasting query + MergeLayer-form head + BCE on prefix instances |

**Ablations** (`configs/dygformer.yaml: ablations`):
* `no_cooccurrence` / `no_time_encoding`: zero that channel before its projection. A test
  replaces the channel's encoder by noise and checks the output is unchanged when the channel is
  off and changed when on.
* `no_relation_types`: one relation type with the direction bit kept; ids, times, and windows are
  unchanged (tested).
* `no_content`, `no_telemetry`, `no_temporal_scalars`: featurizer zeroing. `time_mode: zero` also
  zeroes `t_rel`, so all `dt` are 0.

## 3. Verification status

* **Verified by tests** (both files: 40 tests): fit on synthetic data; and:
  * `check_prefix_invariance` (truncation + adversarial future mutation) at many cutoffs;
  * privileged-metadata invariance;
  * determinism (same seed gives bit-identical scores);
  * save/load round trip;
  * chunking invariance;
  * ablation switches;
  * HPO space (the 8 planned trials build; 2026-12-03);
  * the official and paper comparisons above.
* **Trained-path equivalence** (`tests/test_official_equivalence_dygformer.py`,
  `tests/test_official_equivalence_rgcn.py`; 4 tests, ≈ 10 s; details in `FIDELITY.md` §5):
  * DyGFormer: `DyGFormerForecaster.forward_execution` itself (shared encoder, link embedding,
    real relative clock, query pair, `pair_pool` readout) against the official
    `DyGFormer.compute_src_dst_node_temporal_embeddings` with its own `NeighborSampler` and
    `pad_sequences`, on a 58-event synthetic execution, all 57 cutoffs in 4 consecutive official
    query batches; two configurations (L 8 / P 2 / 2 layers typed; P 4 / 1 layer untyped). Source and
    destination embeddings and logits are bitwise equal; every parameter gradient after one
    backward pass agrees within rtol 1e-4 / atol 1e-5. Mapping: official query time = next float64
    after t_rel(e_t) (inclusive visibility); one extra saturated query per official batch makes
    DyGLib's batch-maximum padding equal L; the two direction rows of each relation's link
    embedding are tied (DyGLib has one feature row per interaction).
  * R-GCN: `RGCNForecaster.forward_execution` (2 layers, basis and block decomposition, block-
    diagonal batch of 19 prefix graphs) against an independent dense implementation of eq. (2)
    with eq. (3) / (4) weights, per-relation normalization over the 26 relations and the
    self-connection, evaluated on each `G_t` built from `events[0..t]` alone. Final-layer states and
    logits agree to ≤ 4.8e-7, every parameter gradient to ≤ 1.5e-5 (tolerances 1e-5 forward,
    rtol 1e-4 / atol 1e-5 gradients). No runnable official R-GCN exists here (Keras/Theano, TF 1.4).
* **Smoke test on 18 real traces** (one epoch, random labels; no metric is meaningful):
  * both models train and score;
  * prefix invariance holds on the longest real execution (267 events) and on 6 more.
* **Untested:** GPU / bf16 autocast execution, real-label training, HPO runs, and behaviour with
  pyg_lib installed (guarded, but not exercised).

## 4. Efficiency

* **Measured** on the shared aarch64 login node (CPU, `nice 19`, 4 threads, default configs,
  content dim 64). Not representative of GPU.

  | | R-GCN | DyGFormer |
  |---|---|---|
  | forward + backward, all cutoffs, per real training execution (mean of 12) | 1.13 s | 0.54 s |
  | scoring all 266 cutoffs of a 267-event execution | 0.44 s | 0.50 s |

  * R-GCN's backward is dominated by a slow aarch64 BLAS path for `grad @ W^T` inside PyG's
    per-relation loop: about 14× slower than the untransposed product in a micro-benchmark.
* **Prefix-batch sizes on real traces (measured).** `Σ_t |V_t|` / `Σ_t |E_t|` over all cutoffs:
  * T = 23: 410 / 1,116;
  * T = 54: 1,897 / 7,177;
  * T = 267 (corpus maximum): 38,650 / 183,406 (doubled with inverses).
  * Corpus event counts: median 48, p99 89, max 267 (trace index).
* **Complexity per prefix** (the cost of one forecast in a streaming deployment):
  * R-GCN recomputes `G_t`: `O(L_layers · (|E_t| d + |V_t| d²) )`. This grows with the prefix, so
    all cutoffs of an execution cost `O(T²)`.
  * DyGFormer: constant per query, `O(n_layers · ((2L/P)² · 4d_c + (2L/P) · (4d_c)²))`, plus
    `O(log)` retrieval. All cutoffs of an execution cost `O(T)`.
* **GPU estimates** (not measured):
  * Activation memory for the 267-event worst case:
    * R-GCN: about 26 relations × 38.7k nodes × 128 × 4 B per layer, plus `x_j` gathers, so about
      1 GB per layer pair.
    * DyGFormer: 266 queries × 64 tokens × (200 + FFN 800) floats per layer, so about 0.2 GB.
  * At the median (T ≈ 48), both are tens of MB per execution.
  * R-GCN is likely kernel-launch-bound: about 26 relations × ~6 kernels × layers, forward and
    backward.

## 5. Open points for the lead

1. **Time-encoder trainability.** The brief said "fixed (non-trainable) ω". DyGLib's DyGFormer
   trains ω and b (only GraphMixer freezes them). Our default follows the official DyGFormer;
   switch with `time_encoder_trainable: false` if a frozen encoder is preferred.
2. **Capacity.** At defaults, DyGFormer (DyGLib widths) has 1.09M parameters, vs
   R-GCN 0.37M and PropHunter 0.73M. Measured over the 20 HPO trials of the former budget (content
   dim 64; the 8-trial plan of 2026-12-03 is a prefix of the same seeded draws for R-GCN and
   DyGFormer, whose spaces have no exclusions):
   * R-GCN: 49.7k–3.59M (median 324k);
   * DyGFormer: 252k–2.02M (median 621k).

   To equalize capacity more tightly, cap the widest settings (R-GCN `hidden_dim 256` with 3 layers
   and 16 bases; DyGFormer `channel_embedding_dim 64` with `node_feat_dim 256`).
3. **Query pair and `pair_pool` readout.** These are our design choices (documented above). An
   ablation config `readout: pair` is available if reviewers ask.
4. **Neural featurizer preprocessing.** `training/neural.py` fits the featurizer on full training
   executions, while the classical baselines truncate training executions at their largest
   instance cutoff before preprocessing. This is not leakage (train only), but the two families
   differ.

## 6. GRU event-sequence baseline (primary; approved 2026-12-14)

`models/gru.py`, `configs/gru.yaml`, `tests/test_gru.py`.
* **Model:** `nn.GRU` (Cho et al. 2014) over the shared per-event inputs: the `NodeInputEncoder` event encoder with
  the same featurizer rows as every graph model, the two dependency counts included.
* **Readout:** `[h_t ; cumulative mean ; cumulative max ; context]` through the shared head shape.
* **No graph:** events are read in stream order.
* **Search:** the same neural protocol (8 trials; lr ∈ [1e-4, 1e-2]).
* **Ablations:** `no_content`, `no_telemetry`, `no_temporal_information`, `no_dependency_information`
  (`dependency_mode: zero`).
* **Tested:** batched scoring equals per-execution scoring; prefix invariance; identical parameter counts across
  ablations; covered by the LEP-prohibition test.

R-GCN is optional since 2026-12-14 (author section 1).

**PropHunter ablation `no_dependency_information`** (`configs/prophunter_ablations/`):
* `drop_dependency_edges` together with the featurizer's `dependency_mode: zero`, which zeroes `log_n_deps` and
  `n_cross_actor_deps`.
* It removes every explicit dependency record, with the architecture and parameter count unchanged.
* `no_dependency_edges` (edges only) is kept as an exploratory contrast.
