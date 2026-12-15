# Leakage audit

Scope: every route by which information unavailable to a monitor at cutoff *t* — future events,
completed-execution statistics, perturbation provenance, measurement outputs, labels, or
evaluation-split data — could reach a forecaster's score at *t*. Status column: **tested** = an
automated test fails if the channel opens; **by construction** = no code path exists (argued);
**open** = unresolved, needs a decision or a run.

## 1. Enforcement architecture

1. **Single observation boundary.** Models, feature extractors, graph builders and encoders consume
   only `ObservedExecution` (built by the whitelist in `core/observe.py`). `EvalMeta` (fixture,
   cluster, family, topology, LEP, condition, campaign) is a separate object; `ForecastDataset.
   model_view()` strips it before `fit`.
2. **One scoring contract.** `Forecaster.score_execution(ex, cutoffs)[k]` may depend only on
   `ex.events[:cutoffs[k]+1]` and `ex.context`. `core/leakage.check_prefix_invariance` re-scores
   (a) the truncated execution and (b) executions whose future events were adversarially mutated
   (content, type, actor, tool, paths, dependencies, timestamps, error flags, appended events) and
   requires identical scores. Every method's test file applies it.
3. **Privileged-field invariance.** `synthetic.privileged_variant` changes every privileged raw
   field (hidden, event_labels, provenance_ids, trace/execution ids, variant, labels, metadata
   condition/LEP/mode/evaluation/repetition, hashes, tool-call ids); `observe_trace` output and
   every method's scores must be identical (`tests/test_core.py`, per-method tests).
4. **Training-only fitting.** Vocabularies, standardization (`features/event_features.py`), PCA /
   scalers of feature baselines, and model parameters are fitted on training executions; model
   selection and thresholds use validation only (`training/hpo.py`).
5. **LEP identity is prohibited from every forecasting model (approved requirement 1).** `EvalMeta.lep`,
   `condition`, `propagation_mode` and `repetition_index` exist only in evaluation metadata. The LEP
   training-alarm-rate score is computed only in evaluation, as a PRIVILEGED ORACLE DIAGNOSTIC CONTROL
   (`evaluation/within.py`, `scripts/confound_audit.py`; docs/EVALUATION.md §11), never as a method.
   `tests/test_lep_prohibition.py` enforces the prohibition for every method configuration (rows below).

## 2. Prohibited inputs → enforcement

| Prohibited input | Where it lives in the raw data | Enforcement | Status |
|---|---|---|---|
| Injection identity / oracle location | `hidden.lep_injection`, `hidden.injected`, `event_labels.is_injection_origin`, `metadata.actual_injection_origins` | not whitelisted; privileged-variant test | tested |
| Perturbation configuration | `metadata.lep_codes`, `propagation_mode`, `admission_contract`, trace ids (`…LEP_X.one_to_many…`) | not whitelisted; uids are opaque | tested |
| Mutation records / payload annotations | `hidden.mutation_evidence`, `before/after`, `original_hash/perturbed_hash`, `copy_evidence` | not whitelisted | tested |
| Benign vs perturbed condition | `metadata.condition`, trace-id suffixes, file-name prefixes | not whitelisted; `EvalMeta` only | tested |
| LEP / perturbation identity as evaluation metadata | `EvalMeta.lep`, `condition`, `propagation_mode`, `repetition_index` | observed types carry no such field; context whitelist (`task_family`, `topology`); no model-path module reads EvalMeta (AST scan); every method configuration trained and scored with changed LEP / condition / propagation metadata gives identical scores; the pipeline passes `model_view()` (no EvalMeta) to `fit`; the LEP oracle exists only as an evaluation diagnostic | tested |
| Ground-truth answers / grades | `metadata.evaluation`, `labels.task_success`, fixture manifests | not whitelisted; fixture manifests never read by models | tested |
| Measurement outputs | M1/M2/M3 ledgers | read only by `labels/`; labels enter only as `PredictionInstance.y` | by construction |
| Future events / edges / timestamps / content | events after t | prefix contract; truncation + adversarial-future tests | tested |
| Final execution length, remaining duration | `num_events`, `handoff_count`, `stage_count`, last timestamp | not whitelisted; features computed incrementally | tested |
| Features normalized with val/test data | — | featurizer / preprocessing `fit(train)` only | tested (per method) |
| Memory across executions | temporal models | memory created per `forward_execution` call | tested (PropHunter, DyGFormer) |
| Execution ids / file paths | `trace_id`, `execution_id`, `path` | opaque salted uid; never a feature | tested |
| Absolute wall-clock time | `timestamp` | only relative time `t_rel` exposed | by construction |

## 3. Findings on real traces (sampled, read-only, login-node-safe)

Samples of 12–25 traces per topology × condition (or × LEP) from the canonical index; no
measurement outputs were used.

1. **Handoff sender/delivered duplicate is a perturbation-identity channel.** The handoff
   `tool_call` carries the sender-authored `summary`; the `agent_handoff` event carries the
   delivered text. Over 107 sampled handoff-corruption handoffs the two differed in 43; over 443
   handoffs of benign, TRC, IPI and ID executions they never differed. Exposing both lets a model
   detect in-transit corruption by string comparison, which is the mutation record in another form,
   while adding no information in any other execution. **Resolution:** the default content policy
   drops the sender `summary` (`observe.FLAGS['handoff_sender_view']='delivered_only'`); the
   delivered text remains observable at the handoff, the following transition and the receiver's
   prompt. A sensitivity setting restores it. Tested in `tests/test_core.py`.
2. **Agent identifiers** (`agent_001…agent_011`) have identical sets across conditions within each
   topology — no channel. They are used only to resolve actor roles.
3. **Dependency structure.** Topology-transition dependency counts are identical across conditions
   within a topology (BV {0,0,2}; RL {0,1,1,…}; CW {0,1,1,1,3}); per-event `depends_on` lists have
   one entry except transitions. No harness-inserted perturbation-only edges were seen
   (the benchmark invariant "LEP labels never create graph edges"). `provenance_ids` is empty in
   every sampled event; it is excluded regardless.
4. **Campaign confound in timing (open, cannot be removed by masking).** Definitions, provisional quantification and the within-campaign / campaign-held-out protocols: `docs/CONFOUNDS.md`. Benign executions are
   concentrated in the November campaign for branch-and-verify (7/12 sampled) and
   coordinator–workers (12/12), whereas perturbed executions are mostly October in BV/RL.
   Relative timing differs by campaign (median LLM-turn gap ≈1.6–1.7 s in November vs ≈1.2–1.4 s in
   October for BV/RL). Absolute timestamps are therefore never exposed, but relative timing — a
   legitimate telemetry signal — remains a partial proxy for campaign and hence for condition.
   **Required at evaluation:** report results stratified by campaign and within the perturbed
   population, and run the time-ablated configuration (`time_mode: zero`) as a sensitivity
   analysis for every method that uses timing.
5. **File-name prefixes** (`original_`, `bv_rl_`, `cw_default_`, `v3_gap_`) identify regeneration
   campaigns and occur only in some conditions. Paths are never features; uids are opaque.
6. **Coordinator–workers wiring is visible in dependency targets (open, evaluation design).** Definitions, provisional quantification and the within-campaign / campaign-held-out protocols: `docs/CONFOUNDS.md`. The
   number of dependencies per transition is identical across conditions, but its *target* is not:
   in chain-wired runs (benign and single-origin coordinator–workers runs of the earlier November
   collection window) each worker's opening transition depends on the previous worker's handoff;
   in fan-out runs (later window, all one-to-many targets) on the coordinator's handoff. This is
   genuine runtime structure, but it identifies the wiring campaign, which is confounded with
   condition for coordinator–workers. Report coordinator–workers results stratified by wiring and
   campaign; the M2 instrument itself flags wiring-mismatched comparisons.
7. **Prefix position is a structural confound of the target (open, evaluation design).** Alarmed
   executions contribute only prefixes strictly before the onset boundary, negatives every prefix
   before the final response; any score that grows with the prefix (counts, elapsed time, cascade
   reach) can separate the classes by position alone. Required: report by events / checkpoints
   *remaining to onset* for positives against matched-position negatives, and include the
   position-only control (cutoff index, elapsed time, deployment context) as a reference row.
8. **Perturbed vs benign base rates (open, evaluation design).** Because perturbed executions alarm
   far more often than benign pseudo-targets, any detector of "this execution is perturbed" (e.g.
   an IPI payload visible in a tool result — legitimate observable content) obtains forecasting
   skill without forecasting propagation. This is inherent to the task, not a leak; evaluation
   must report within-perturbed (and per-LEP) metrics next to pooled metrics. Implemented: the
   perturbed-only primary scope, the within-LEP and joint LEP × position metrics of the headline
   summary, and the LEP oracle diagnostic that shows the size of the LEP confound
   (docs/EVALUATION.md §9–11).

9. **Checkpoint acts: an off-by-one at the final answer (fixed, 2026-12-02).** Every checkpoint
   event is issued by the same agent's tool call immediately before it: `handoff` precedes
   `agent_handoff` and `submit_final` precedes `final_response` (485/485 checkpoints in the
   `scripts/audit_observation.py` sample; 1,233/1,233 in a further random 300 traces). The
   `submit_final` call's `summary` is the final answer (113/120 sampled). The earlier windows
   (`t < pos(ℓ)`, `t < F(x)`) therefore admitted the prefix ending on `submit_final`. For the 1,746
   `final`-localized frozen alarms, that is a positive containing the answer; for M3, a prefix
   containing the graded answer. Fixed by `checkpoint_issue` / `instance_end = final_issue`
   (`docs/LABELS.md` §3.1).
10. **Receiver-visible observation model.** Defined in `docs/OBSERVATION_MODEL.md`, including the
   uniformity and no-revelation checks of the handoff rule: identical argument key sets,
   zero-latency delivery in every condition, identical observable keys, and twin-trace equality of
   the masked sender call.

## 4. Graph- and model-level channels

| Channel | Mechanism that could leak | Prevention | Test (forecasting/tests/) |
|---|---|---|---|
| Node set / initialization | nodes of future events or entities first referenced later | node exists from first reference; snapshot(t) = id prefix; TGN memory zero-initialized on first appearance | test_core::test_prefix_graph_independent_of_future; test_rgcn::test_node_inputs_prefix_safe |
| Degree / normalization | R-GCN $c_{i,r}=|N_i^r|$ on the full graph | mean aggregation inside each prefix block | test_rgcn::test_normalization_constants_computed_on_prefix (non-vacuous: differs from full-graph degrees), ::test_batched_states_equal_standalone_prefix_states |
| PyG fast path | `RGCNConv` with pyg_lib may average over all incoming edges instead of per relation | exact per-relation path forced | test_rgcn::test_segment_matmul_path_is_bypassed |
| Neighbourhood sampling | TGN / DyGFormer neighbours after the query time | per-node append-only histories filtered by event index ≤ t | test_dygformer::test_retrieval_cutoff_bounded_and_matches_bruteforce, ::test_retrieval_ignores_future_mutation; test_prophunter::test_neighbour_retrieval_cutoff_bounded |
| Padding / batching | DyGLib pads to the longest sequence in the batch without a mask, so outputs depend on other queries | fixed padding to the maximum length (default) or masked padding | test_dygformer::test_masked_padding_prefix_invariance, ::test_query_chunking_does_not_change_scores; test_rgcn::test_chunking_does_not_change_scores |
| Event-processing order | official TGN lags memory by one batch; an off-by-one would admit event t+1 | memory read after event t's batch, before t+1 | test_prophunter::test_score_at_t_includes_event_t_excludes_event_t_plus_1, ::test_official_previous_batch_convention_lags_one_event |
| Temporal memory across executions | state carried between executions (also within lock-step batches) | per-execution memory; block-diagonal lock-step | test_prophunter::test_memory_isolation_across_executions; test_lockstep_training |
| Positional encoding | positions relative to the final length | only stream position / relative time from the start | by construction; all prefix tests |
| Graph pooling | pooling over nodes not yet present | pooling over $V_t$ | per-method prefix tests; test_all_methods_contract |
| Embedding generation | encoder sees execution context or later events | per-event text only, cache keyed by encoder id + content hash | test_encoders::test_cached_prefix_invariance, ::test_cached_identical_across_executions, ::test_cache_miss_behaviour |
| Feature caching | cache keyed by execution and reused after mutation | embeddings keyed by content hash; featurizer arrays cached only inside `fit` | test_encoders; test_all_methods_contract (scores after mutation) |
| Standardization / vocabularies / PCA | statistics over val/test or over post-instance events | `fit(train)` on training prefixes truncated at the last training cutoff | test_neural_trainer::test_featurizer_fit_on_train_only; test_classical (preprocessing) |
| Identifiers | uid / trace id / path as features | opaque salted uids; never read by models | test_all_methods_contract (uid change); test_classical (uid rename) |
| LEP identity / perturbation metadata (EvalMeta) | a model, featurizer or context key reading `EvalMeta.lep` / `condition` / `propagation_mode` (or the condition-revealing instance `population` tags that reach `fit` with the labels), or a model fitted on data carrying them | `model_view()` strips EvalMeta before `fit`; `CONTEXT_KEYS` whitelist; observed types without such fields; LEP prior only as the evaluation-side PRIVILEGED ORACLE DIAGNOSTIC | test_lep_prohibition::test_lep_identity_invariance_training_and_scoring (all 11 configurations: PropHunter, DyGFormer, R-GCN, XGBoost ± content, telemetry XGBoost ± time, Independent Cascade ± content, structural, position-only control; fitted WITH EvalMeta whose LEP / condition / propagation / repetition differ, and every privileged raw field changed: identical scores), ::test_every_registered_method_is_covered_by_the_lep_prohibition_test, ::test_observed_types_carry_no_lep_or_perturbation_field, ::test_model_path_code_reads_no_privileged_metadata, ::test_training_pipeline_passes_no_privileged_eval_meta; test_eval_populations::test_selection_ignores_benign_validation_instances |
| Label construction | onset prefixes leaking alarm evidence | prefixes at/after the onset boundary excluded; default boundary = the ISSUING call of the alarming checkpoint (`checkpoint_issue`) | test_labels::test_alarm_onset_exclusion, ::test_cutoff_boundary_admits_prefixes_containing_the_alarming_handoff, ::test_unknown_and_missing_calls_are_excluded; test_cutoff_semantics (all) |
| Final answer in the prefix | the `submit_final` call at `F(x)-1` carries the final answer (M2 `final` checkpoint, M3 grade) | every execution's prefixes end before `iss(final)` (`instance_end = final_issue`) | test_cutoff_semantics::test_no_instance_prefix_contains_the_final_answer_act, ::test_final_alarm_under_legacy_settings_would_be_detection, ::test_real_traces_issue_structure_and_final_answer_in_submit_call |
| Handoff visibility rule | masking applied conditionally, or revealing corruption by its own form | one rule by event type / tool name for every execution and method; masked calls identical between corrupted and uncorrupted twins | test_observation_model (all; docs/OBSERVATION_MODEL.md) |
| Split isolation | a cluster / fixture / benign reference in two splits | whole related-document clusters (or company groups) assigned | test_splits::test_split_isolation (all settings and variants) |
| Benchmark calibration | cross-fixture benign calibration couples split labels | split-local recalibration sensitivity (labels/split_local_calibration.py) | logic tested on synthetic data; **requires a run** |

## 5. Cross-method equivalence of observable information

All methods receive the same `ObservedExecution` prefix and the same deployment context. All
neural methods receive identical per-event arrays (`EventFeaturizer`: event type, actor role,
tool, artifact kind, telemetry scalars, time scalars, content embeddings) and identical node /
relation sets (`core/graph.py`); content-aware methods share one `ContentEmbeddings` object.
Feature-based baselines compute their features from the same objects. Remaining differences are
architectural (what a method can extract), not informational.
