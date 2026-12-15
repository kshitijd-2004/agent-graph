# Classical baselines: structural heuristic, Independent Cascade, telemetry XGBoost, XGBoost

The four classical forecasters of the AgentProp forecasting benchmark. The task: from the
observed prefix `events[0..t]` of one execution, output the probability that a future calibrated
M2 alarm will occur (`y_t`, see `labels/instances.py`). Every method subclasses
`models.base.Forecaster` and is registered under one of these names:

| name | file | config(s) | content |
|---|---|---|---|
| `structural` | `models/structural.py` | `configs/structural.yaml` | content-free by construction |
| `independent_cascade` | `models/independent_cascade.py` | `configs/independent_cascade.yaml`, `configs/independent_cascade_content.yaml` | both |
| `telemetry_xgb` | `models/telemetry_xgb.py` | `configs/telemetry_xgb.yaml`, `configs/telemetry_xgb_notime.yaml` | content-free by definition (lengths only) |
| `xgboost` | `models/xgboost_model.py` + `features/prefix_features.py` | `configs/xgboost.yaml` (content-free), `configs/xgboost_content.yaml` (content-aware, 16 group ablations) | both |

Shared modules:
- `features/flow.py`: the time-respecting information-flow graph, candidate sources, and exposure statistics.
- `features/prefix_features.py`: the incremental feature extractor.
- `models/classical_common.py`: weights, Platt scaling, logistic fit, the shared-HPO runner, and the config loader.
- `scripts/train_classical.py`: RETIRED as a CLI (2026-12-13 audit: it does not follow D3); every method,
  classical included, is trained by `scripts/train.py` (`slurm/launch.sh`).

Tests: `tests/test_classical.py`.

## 0. Common contract and leakage controls (all four methods)

* **Inputs.** The only inputs are `ObservedExecution` (built by `core.observe`) and the training instances' `cutoff`, `y`, and `weight`.
  * `fit` immediately reduces both datasets to `model_view()`.
  * The uid is used only to join an execution with its own instances.
  * No `EvalMeta`, trace id, path, LEP, condition, grade, or measurement output is read.
* **Prefix bound.** Every scorer first truncates the execution at `max(cutoffs)`. It then walks the prefix once, emitting the score or feature row of cutoff `t` after processing event `t`. Nothing derived from the completed execution is used: not its length, final response, duration, or remaining events. A fresh state is created per execution.
* **Preprocessing uses training executions only.** Examples: vocabularies of tools, roles, and handoff role pairs; families and topologies; content PCA; structural standardization; IC parameters. Training executions are truncated at their largest instance cutoff, so preprocessing sees exactly the inputs the model is trained on. Validation is used only for early stopping (XGBoost), Platt scaling, and model selection.
* **Weights.**
  * Each instance carries its execution-balancing weight: an execution's instances sum to 1.
  * For training, weights are rescaled to mean 1 (`classical_common.training_weights`). Optional class re-balancing is available: `none`, `sqrt`, or `balanced`.
  * Validation metrics use `training.hpo.execution_balanced_weights` and `selection_metric`, which is execution-balanced AUPRC.
* **HPO (training/hpo.py).**
  * Every classical method declares `hpo.space` and uses `hpo.n_trials = 20`
    (`CLASSICAL_N_TRIALS`, explicit in each config), the same for all of them.
  * Rationale (requirement 6, 2026-12-03): the neural methods get an equal, modest 8 trials each
    (`BASELINES_NEURAL.md` §0); the classical methods are CPU-only and cheap, and tuning the
    baselines more than the proposed model is conservative for PropHunter. Equality is required
    within each class (`tests/test_hpo.py`).
  * Trials are seeded random search, and trial 0 is the space's `default`.
  * Each trial is fit on train and selected by validation execution-balanced AUPRC (`classical_common.run_shared_hpo`).
  * Ablations are overrides applied at the selected trial, then refit. This follows the convention of `configs/rgcn.yaml`.
  * The decision threshold is chosen on validation by `scripts/evaluate.py`.
* **Calibration.** Optional Platt scaling, fitted on validation with execution-balanced weights. It is monotone (`a > 0` is enforced), so AUROC and AUPRC are unaffected.
* **Verified by tests** (synthetic data; see section 7):
  * prefix invariance (`core.leakage.check_prefix_invariance`) for every model configuration, and for the feature extractor at every cutoff;
  * privileged-metadata invariance (`synthetic.privileged_variant`, plus a uid rename);
  * training-only preprocessing;
  * no cross-execution state;
  * determinism;
  * save/load round trip.

## 1. Time-respecting information-flow graph and candidate sources (`features/flow.py`)

`core.graph` is a star-expanded heterogeneous graph. In it, persistent entity nodes (agent, tool, artifact) are touched at many times. A propagation score computed on a static snapshot could therefore move information backward in time: an artifact written at s=40 would "reach" a read at s=10. The propagation-style methods (A and C) and the exposure features of (D) use the **time-respecting projection** of the same relations onto event nodes instead. Each edge u→v has u<v and is created when v is observed:

| flow relation | rule | core relation(s) |
|---|---|---|
| `depends_on` | u ∈ v.depends_on | `depends_on` |
| `same_actor` | u = previous event of the same agent role | `next_same_actor` |
| `artifact` | v = tool_result of a read tool on path p; u = latest earlier write tool_call on p | `writes` + `reads` |
| `handoff_route` | u = agent_handoff with `handoff_to = role(v)`; v = first later event of that role | `handoff_from` / `handoff_to` |

* Parallel relations between the same pair are merged into one bitmask.
* Global stream order (`next`) is **not** a flow relation.
* Runtime (system) and user events have no agent role. They are never sources and never downstream targets.

**Candidate risk sources are defined by observable event types only.** The injection origin and the hidden or provenance annotations are never used. A test asserts that an injected TRC or IPI tool result is a source of exactly the same type as any other retrieved document.

| source type | definition | origin agent |
|---|---|---|
| `tool_result_read` | tool_result of a read tool whose path was **not** written earlier in the prefix (retrieved external content) | acting role |
| `tool_result_other` | tool_result of a tool that is neither a read nor a write tool | acting role |
| `handoff` | `agent_handoff` (the delivered handoff message) | sender role |
| `transition` (optional) | `topology_transition` carrying a received handoff (content or deps) | receiving role |

Downstream of a source means event nodes of a *different* agent role. This mirrors M2's downstream-eligible roles ("a role other than the origin's") without using the origin.

## 2. (A) Structural reachability heuristic: a task-specific construction

**Original formulation.** None. This is **a task-specific construction, not a published algorithm**. Its components are grounded in:
* distance-decayed path counting: the Katz (1953) index, `K = Σ_{k≥1} β^k A^k`;
* reachability and exposure ideas from taint and information-flow tracking;
* the cascade literature.

Official implementation: **none: task-specific construction**.

**Score.** With `S_A` the sources of origin role `A`, the components at cutoff t are (computed incrementally):
* `katz_downstream = log(1 + K_t)`, where `K_t = Σ_{v≤t, role(v)≠∅} Σ_{A≠role(v)} Σ_{s∈S_A} Σ_{walks s→v} β^{len}`. This is the Katz index between the source set and downstream event nodes. A per-node, per-origin running sum `K_A(v) = [v∈S_A] + β Σ_{u∈pa(v)} K_A(u)` makes it O(#parents × #roles) per event.
* `reached_agents`: the number of roles with an event reached from another role's source.
* `proximity = β^{d_min}`: `d_min` is the shortest flow distance from a source to a downstream node. Its value is 0 when nothing downstream is reached.
* `fanout_pairs`: the number of distinct (origin role, reached role) pairs.
* `dep_depth`: the longest `depends_on` chain.
* `artifact_exposure`: the number of cross-role artifact flows whose writing event is source-reached.
* `n_sources = log(1 + #sources)`.

There are two ways to combine the components:
* `combine: katz`: `p_t = 1 − exp(−K_t)`. The only parameter is β.
* `combine: logistic`: `p_t = σ(b + Σ_k w_k z_k)`. Here z is the components standardized with **training** mean and std, and `(w, b)` come from weighted L2 logistic regression on training instances. The fit report lists the weights, which is what keeps this variant transparent.

**HPO space** (20 trials):
* β ∈ {0.3, 0.5, 0.7, 0.9}
* combine ∈ {logistic, katz}
* l2 ~ logU[1e-4, 10]
* class_balance ∈ {none, balanced}
* the source set, one of 4 variants

**Ablations:** `katz_only`, `no_artifact_edges`, `dependency_edges_only`.

**License/attribution:** original code; no third-party code.

## 3. (C) An Independent Cascade-based forecasting baseline

**Original formulation.** Kempe, Kleinberg, Tardos (KDD 2003, doi 10.1145/956750.956769), §1. Start from an initial active set `A_0`. "When node v first becomes active in step t, it is given a single chance to activate each currently inactive neighbor w; it succeeds with a probability `p_{v,w}` … independently of the history thus far". The process runs "until no more activations are possible".
* Claim 2.3 (the live-edge view): flip each edge's coin in advance. A node ends up active iff a path of live edges reaches it from `A_0`.
* Original objective: influence maximization, `max_{|A|=k} σ(A)`, where `σ(A)` is the expected number of active nodes. This is NP-hard; greedy hill-climbing gives a (1−1/e−ε) approximation, with σ estimated by simulation.
* There is no parameter learning in the original; the `p_{v,w}` are given.
* Official implementation: **none** (the paper has no code release).

**What is preserved.** The stochastic mechanism is unchanged:
* independent one-shot activation attempts along edges;
* progressive activation;
* the live-edge equivalence (used by the MC and exact estimators);
* random initial activation.

A literal step-wise simulator (`simulate_ic_process`) is kept for verification.

**Adaptations, listed in full:**
1. **Graph.** The time-respecting flow graph of the prefix at t (§1): nodes are events and edges are u→v with u<v. Entity-mediated relations are projected onto event→event edges, so activation never flows backward in time. System and user events take no part. Propagation uses only the prefix graph at t, with no future structure.
2. **Multigraph.** Parallel relations between u and v are independent attempts: `p_uv = 1 − Π_{r∈R(u,v)} (1 − p_{r,x})`.
3. **Transmission probabilities** `p_{r,x}` are specific to the relation r and to x ∈ {within-role, cross-role}. This is the `relation_x_cross` option; `relation` ties x. They are **learned** (item 6), not given. Role-pair-specific probabilities were not implemented: role names differ by topology, and the cross/within split already separates intra-agent persistence from inter-agent transmission.
4. **Random seeds.** Each candidate source s (observable type only, §1) is initially active independently, with a learned type-specific probability `q_type`.
   * The content-aware configuration uses `q(s) = σ(θ_type + w·z(s))`, where z(s) is a train-fit, standardized PCA of the source's embedding from the shared `ContentEmbeddings` object.
   * A **leak**, an always-present virtual source that activates a downstream node with a learned probability, makes the likelihood finite for prefixes without sources (for example t=0). It is the standard noisy-OR leak.
5. **Outcome.** `E_t` = "some event node of a role *other than a seed's own role* is active". This is the IC analogue of a downstream-eligible role. It is an event of the live-edge probability space (Claim 2.3). The following decomposition is exact: `E_t` holds iff, for some origin role A, the cascade seeded by A's active sources and spreading through A's own nodes has a live edge into a node of another role. The events `E_{A,t}` for different A depend on disjoint coin sets, so `P(E_t) = 1 − (1−leak) Π_A (1 − P(E_{A,t}))`. Consequence: only within-origin propagation and the first role crossing affect `P(E_t)`. Multi-hop spread beyond the first crossing does not.
6. **Fitting** (absent from the original). Maximum likelihood of the training labels with `P(y_t=1) = P(E_t)`, using execution-balanced weights and L2 on the logit parameters (around their initial values). Optimization is L-BFGS-B with **exact analytic gradients**: forward-mode differentiation of the estimator in item 7, vectorized over length-bucketed batches of executions. Logits are bounded to [−12, 12]. The method has no early stopping; regularization is chosen by HPO.
7. **Estimator of `P(E_t)`.**
   * `mp` (used for fitting and default scoring) is the independent-parents message-passing approximation:
     `m(v) = 1 − (1 − q(v)[v∈S]) Π_{u∈pa_within(v)} (1 − m(u) p_uv)`,
     `log(1 − P(E_t)) = log(1 − leak) + Σ_{v≤t} Σ_{u∈pa_cross(v)} log(1 − m(u) p_uv)`.
   * It is **exact** when the parents' activation events are independent: polytree within-role subgraphs with independent crossing tails.
   * Otherwise it is an **upper bound**. The factors are decreasing events of independent coins, so by the Harris–FKG inequality `P(no activation) ≥ Π P(each fails)`.
   * Cost: O(#edges), incremental and prefix-safe.
   * Alternatives:
     * `mc`: Monte Carlo over live-edge graphs with a **fixed seed**. The seed is identical for every execution, so it depends on no uid. Coins are drawn in node order, so the result is prefix-safe.
     * Exact enumeration of the live-edge representation, for tiny graphs (tests).
   * **Why mp for fitting:** the likelihood ranges over ~10^5–10^6 prefix instances. mp gives a smooth, exactly differentiable objective in one pass. MC estimates are noisy step functions of the parameters and cost O(samples) more.
8. **Execution-level forecast:** `P(E_t)`, optionally Platt-scaled on validation.

**Verified (tests):**
* mp equals exact enumeration on 3 hand-built polytrees (outcome and node marginals, 5 parameter draws each, atol 1e-12).
* mp ≥ exact on 2 non-polytree DAGs, and strictly greater for some parameter draws.
* MC (20,000 samples) and the literal step-wise IC process agree with exact within 4.5σ.
* MC is prefix-safe and seed-fixed.
* Analytic gradients equal central finite differences (rtol 1e-5) on synthetic traces with content features.
* The batched objective equals the per-execution estimator.

**HPO space** (20 trials):
* l2 ~ logU[1e-4, 1]
* transmission ∈ {relation_x_cross, relation}
* class_balance ∈ {none, balanced}
* the source set, one of 4 variants
* relations ∈ {all four, without same_actor}
* content_dim ∈ {4, 8, 16} (content config only)

**Ablations:** `shared_transmission`, `no_artifact_edges`, `mc_estimator`.

**License/attribution:** model by Kempe et al. (2003). Original code; no third-party code.

## 4. (D) XGBoost on prefix features (`models/xgboost_model.py`, `features/prefix_features.py`)

**Original formulation.** Chen & Guestrin, KDD 2016 (arXiv:1603.02754, doi 10.1145/2939672.2939785). An additive ensemble of K regression trees, `ŷ_i = Σ_k f_k(x_i)`, with regularized objective `L = Σ_i l(y_i, ŷ_i) + Σ_k [γ T_k + ½ λ ||w_k||²]`. The library adds `α||w||₁`. It is minimized by second-order (gradient g, Hessian h) greedy tree growth with leaf weights `w* = −G/(H+λ)` and split gain `½[G_L²/(H_L+λ) + G_R²/(H_R+λ) − (G_L+G_R)²/(H_L+H_R+λ)] − γ`. Further elements:
* shrinkage `eta`;
* row subsampling and column subsampling (`colsample_bytree`, `_bynode`);
* weighted-quantile / histogram split finding (`tree_method=hist`, `max_bin`);
* **sparsity-aware split finding**, a learned default direction for missing values. Undefined features are therefore NaN, never imputed.
* Objective here: `binary:logistic`, the regularized logistic loss with instance weights.

**Official implementation.** The library is used unchanged: xgboost **3.2.0** (PyPI wheel, the binary actually used). The reference clone `dmlc/xgboost` @ `7adb2746bfd05d31056568a1325ae0f2f151dc01` is 3.5.0-dev master (see docs/REFERENCES.md). The installed 3.2.0 release is the provenance pin; the clone is for reading only. License: **Apache-2.0**.

**Adaptations.**
* Features are prefix features computed incrementally.
* Instance weights are execution-balanced, rescaled to mean 1, with optional class balance equivalent to `scale_pos_weight`.
* **Early stopping** (50 rounds, max 2000) on validation **execution-balanced AUPRC**, the benchmark's selection metric. It is passed to xgboost as a custom metric, and the default metric is disabled.
* Optional Platt scaling on validation.

Nothing in the algorithm is modified.

**Feature groups** (ablation units; names are in `PrefixFeatureExtractor.feature_names`; undefined → NaN):

| group | contents |
|---|---|
| `structural` (`g_*`) | <ul><li>node counts by type</li><li>edge counts by relation</li><li>mean and std of total degree</li><li>max in- and out-degree</li><li>max degree of agent, tool, and artifact nodes</li><li>dependency-DAG depth</li><li>max fan-in and fan-out of `depends_on`</li><li>exposure (`g_x_*`, β ∈ {0.5, 0.9}): sources by type, `log1p` Katz downstream exposure, reached agents, (origin, reached) pairs, min source distance, fraction of agent nodes reached from a foreign source, cross-role artifact exposure, flow depth</li></ul> |
| `temporal` (`t_*`) | <ul><li>elapsed relative time</li><li>inter-event gap mean, std, max, and last</li><li>event rate</li><li>per-type gap mean, max, and last for reasoning, tool_call, tool_result, agent_handoff, and topology_transition</li><li>time since the last event of each of those types</li></ul> |
| `telemetry` (`o_*`) | <ul><li>event counts (total and by type)</li><li>tool calls by tool (train vocabulary + other)</li><li>tool errors and error fraction</li><li>per-role event counts (train vocabulary + other)</li><li>active agents</li><li>max events per agent</li><li>events of the current agent</li><li>current-role one-hot</li><li>stage_event_index (last, max)</li><li>content **length** total, mean, max, and last, overall and per main type</li></ul> |
| `roles` (`r_*`) | <ul><li>handoff counts by (sender, receiver) role pair (train vocabulary + other)</li><li>distinct and reciprocal pairs</li><li>activated roles</li><li>role re-activations</li><li>max handoffs per role</li><li>distinct (prior stage, role) transitions</li><li>transition modes</li></ul> |
| `artifacts` (`a_*`) | <ul><li>reads (read tool_results) and writes (write tool_calls)</li><li>distinct artifacts read and written</li><li>max reads per artifact</li><li>overwrites (all and cross-role)</li><li>external and internal reads</li><li>cross-role reads</li><li>shared artifacts (read by a role that did not write them)</li><li>reads after own write</li><li>artifact references</li><li>distinct tools and artifacts</li></ul> |
| `content` (`c_*`) | Train-fit PCA (default 8 dims, standardized) of the **shared** `ContentEmbeddings` vectors, pooled over all events and per main type as mean, max, and last. Projection is row-wise, so an event's projection is bit-identical in every prefix. |
| `dependency` (`d_*`) | <ul><li>dependency edges</li><li>cross-role dependency edges</li><li>handoff→transition links</li><li>fan-in events and fan-in transitions</li><li>events with dependencies from ≥2 roles</li><li>max and last number of upstream roles (transitive)</li><li>max role switches along a dependency path</li><li>mean and max dependency gap</li><li>root events</li><li>dependencies per event</li></ul> |
| `context` (`ctx_*`) | task_family and topology one-hots (`ObservedExecution.context`; train vocabulary + other) |

* The content-free configuration uses all groups except `content`.
* `xgboost_content.yaml` uses all 8 groups.
* Ablations are drop-one-group (8) and only-one-group (8). `drop_content` equals the content-free configuration.
* `ablation_configs()` generates the same sets, and a test checks the YAML against it.

**Incremental extractor.** One pass over the prefix updates the per-event state:
* counters and running max/min;
* Σd and Σd² of degrees;
* per-node dependency depth;
* role bitmasks of dependency ancestors;
* per-node Katz and distance maps for each origin role;
* pooled PCA sums, maxima, and last values.

It emits a row at each requested cutoff. Cost is O(1) amortized per event, plus O(#parents × #roles) for exposure. No per-cutoff recomputation.
* Measured on the login node: about 0.075 ms per row on synthetic traces and 0.17 ms per row on 12 real traces (schema check only, no training), both with a 24–32-dim hashing content encoder.
* A test checks every feature, at every cutoff, against an **independent from-scratch implementation**: graph snapshots, matrix-inverse Katz, BFS distances, a quadratic artifact formulation, and transitive ancestors. It also checks against a fresh extractor run on the truncated prefix.

**HPO space** (20 trials, `max_rounds` 2000, `early_stopping_rounds` 50):
* eta ~ logU[0.01, 0.3]
* max_depth ~ U{2..10}
* min_child_weight ~ logU[0.1, 50]
* subsample ~ U[0.5, 1]
* colsample_bytree ~ U[0.3, 1]
* colsample_bynode ~ U[0.5, 1]
* reg_lambda ~ logU[1e-3, 30]
* reg_alpha ~ logU[1e-4, 3]
* gamma ∈ {0, 0.1, 0.5, 2}
* max_bin ∈ {64, 128, 256}
* class_balance ∈ {none, sqrt, balanced}

Trial 0 = library-style defaults (eta 0.1, depth 6, mcw 1, subsample and colsample 0.8, λ 1, balanced).

## 5. (B) Operational-telemetry baseline (`models/telemetry_xgb.py`)

This baseline uses the same classifier, weights, early stopping, HPO space, and trial count as (D); it is not weakened. Its input is restricted to the conventional runtime telemetry a standard monitor has:
* `telemetry`: counts, LLM calls (= reasoning events), tool calls by tool, errors, protocol recoveries, per-role counts, active agents, stage_event_index, and content lengths;
* `temporal`: relative elapsed time, gap statistics overall and per event type, rate, and time since the last event of each type;
* `context`: the workflow identity.

It reads no graph structure, no dependency records, and no content semantics. The class rejects any other group, and a test checks the feature names.

**Confound, neither exploited nor hidden.** Absolute timestamps are never observed, because they identify collection campaigns. **Relative** timing still carries campaign effects:
* On a real sample (lead audit), LLM-call gaps are ~1.6–1.7 s in November versus ~1.2–1.4 s in October for branch-and-verify and review-loop.
* Benign executions are November-skewed in branch-and-verify and coordinator–workers, partly because coordinator–workers benign repetitions were regenerated in a later campaign than many perturbed runs.

Timing can therefore act as a **partial condition proxy**. Recommendations:
1. Report campaign-stratified results (`EvalMeta.campaign`, reporting only).
2. Report the time-ablated sensitivity configuration `configs/telemetry_xgb_notime.yaml` (groups telemetry and context). The `no_time` ablation in `telemetry_xgb.yaml` is equivalent.
3. Read the `drop_temporal` ablation of (D) together with these.

## 6. Structural confound affecting (A), (C), and (D)

Coordinator–workers routing changed between campaigns (m2d acceptance audit: CW wiring changed on 17 Nov). In the traces inspected for this work, two patterns occur:
* a worker's `topology_transition` depends on the **previous worker's** handoff (a chain);
* it depends on the **coordinator's** handoff (coordinator-first).

Both appear in one shard. Dependency-derived features (exposure, upstream roles, role switches, fan-in) can therefore identify the campaign, and with it part of the benign/perturbed composition. Recommendations:
* report coordinator–workers results stratified by campaign;
* check whether the `dependency` and `structural` ablations change the coordinator–workers gap between campaigns.

## 7. DeepCas: discussed, not implemented

Li, Ma, Guo, Mei (WWW 2017, doi 10.1145/3038912.3052643; arXiv:1611.05373), read from the arXiv PDF.

**What DeepCas does:**
* **Target:** predicts the **increment of cascade size** `Δs_c = |V_c^{t+Δt}| − |V_c^t|`, trained on `log2(Δs+1)` with squared error (MSE).
* **Input:** the input is the cascade graph `g_c` at observation time t, inside a **static global network** G (Twitter retweet/mention graph; AMiner citation graph). `g_c` is sampled into K random-walk node sequences of length T by a Markov chain:
  * start, neighbor, jump, or terminate;
  * transition scores from degree in `g_c`, degree in G, or edge weight;
  * walk count and length set by learned geometric/multinomial attention, with `p_geo` conditioned on `⌊log2(|g_c|+1)⌋`.
* **Node representation:** nodes are **one-hot global identities** (users or authors that recur across cascades), embedded by a shared matrix.
* **Architecture:** a bi-directional GRU encodes each walk; attention over walks and positions feeds an MLP.

**Why it is not a primary baseline here:**
1. **Different target.** Our label is a binary future-alarm event with execution-balanced weighting, not a cascade-size increment. Replacing the regression head changes the method's objective.
2. **No global network and no persistent node identities.** DeepCas's predictive signal comes from embedding *recurring* node identities in a global graph. Our prefix graphs are execution-local: events, and execution-local agent, tool, and artifact nodes. An adaptation would have to substitute roles or event types as "identities", which removes the mechanism the paper credits.
3. **Prefix-safety and granularity.** DeepCas encodes one snapshot per cascade at a fixed time t. Event-level forecasting needs a score after every event. Re-sampling random walks per cutoff is expensive and stochastic, and needs a fixed-seed design that the paper does not specify.
4. **Code.** The DeepCas repository has **no license** (docs/REFERENCES.md, C9), so it may be read but not reused. A from-scratch reimplementation with the changes in items 1–3 would be a different method.

So an approximate version is **not** labelled or reported as DeepCas. The temporal-graph neural baselines (TGN/PropHunter, DyGFormer) cover the "learned representation of the observed propagation graph" role.

## 8. Verification status

**Verified on synthetic data** (`tests/test_classical.py`):
* every property listed in §0;
* IC exactness, bound, and MC/literal-process agreement;
* gradient checks;
* the incremental vs from-scratch extractor at every cutoff;
* injected tool results treated as ordinary sources;
* configs load, follow the shared protocol, and every ablation is constructible;
* the HPO runner is seeded and trial 0 is the default;
* `train_classical.train_and_predict` writes predictions readable by `evaluation.predictions`.

**Not verified:**
* performance on the real corpus: no model was trained on real data;
* runtime and memory at full scale. The event-level setting produces ~10^5–10^6 instances: IC fitting does one forward pass per L-BFGS iteration, and the XGBoost training matrix is about 250 features × #instances × 4 B;
* the pretrained `ContentEmbeddings` path. Tests use `HashingContentEncoder`; the interface is identical.

## 9. References

* Katz, L. (1953). A new status index derived from sociometric analysis. *Psychometrika* 18, 39–43.
* Kempe, D., Kleinberg, J., Tardos, É. (2003). Maximizing the spread of influence through a social network. KDD. doi 10.1145/956750.956769.
* Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD. doi 10.1145/2939672.2939785; arXiv:1603.02754. Library: github.com/dmlc/xgboost, Apache-2.0.
* Li, C., Ma, J., Guo, X., Mei, Q. (2017). DeepCas: An end-to-end predictor of information cascades. WWW. doi 10.1145/3038912.3052643.
* Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
* Harris (1960) / Fortuin–Kasteleyn–Ginibre (1971) correlation inequality for increasing events of product measures.

## 10. 2026-12-14 changes

* **Independent Cascade + position** (`stack_position`; configs `independent_cascade_position`,
  `independent_cascade_content_position`):
  * The cascade's parameters are frozen after fitting.
  * An L2 logistic regression is then fitted on training instances over [logit P(E_t), enhanced position-control
    features], so the cascade can express residual-risk decay.
  * P(E_t) alone is non-decreasing in t (tested).
  * IC and Katz are read on matched-landmark statistics only. Both are diagnostics.
* **Enhanced position control** (`features: enhanced`, `use_t_rel: false`):
  * Adds acting role, last event type, events since the stage started, and the issuing-call flag.
  * `position_control_trel` adds elapsed time back.
  * Context one-hots are kept.
* **`xgboost_content`:** content PCA width ∈ {8, 32, 64} searched. It is the PRIMARY XGBoost; content-free XGBoost is a
  diagnostic.
* **`telemetry_xgb_notime`:** launched as a diagnostic (D-h).
