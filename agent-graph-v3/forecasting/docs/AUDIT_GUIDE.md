# Independent audit guide — AgentProp forecasting implementation

For an independent auditor. This guide says what to verify, where the evidence is, how to reproduce it, and what
must not be run. The machine-readable inventory is `docs/AUDIT_MANIFEST.json` (rendered as
`docs/AUDIT_MANIFEST.md`), produced by `scripts/audit_manifest.py`. Start by checking that the manifest matches
the tree you are auditing (§4, step 2).

State audited: the author's decisions of 2026-12-02 and D1–D6 plus requirements 1–10 of 2026-12-03, all
implemented (`READINESS.md` §1).

## 1. Scope and non-goals

**In scope.** The implementation of the forecasting framework in `agent-graph-v3/forecasting/`:

* the observation boundary;
* label construction from frozen measurement outputs, including the benign template selection (D6);
* splits;
* the eight registered methods: six competing baselines, PropHunter (the TGN adaptation), and the position-only
  control; the LEP oracle is a diagnostic, not a method;
* the shared training, HPO and evaluation code;
* the compute accounting, timing pilot and Slurm launchers (code only; nothing has run);
* the tests and the documentation of each claim.

**Non-goals.**

* **No results exist.** No model has been trained on benchmark labels, no corpus embeddings exist, no benign
  export has run, and no forecasting number of any kind has been produced. Nothing here supports a claim that any
  method works.
* The measurement instruments (M1/M2/M3), the corpus, the manuscript and `analysis/` are outside the package. The
  package only reads them. Manuscript corrections are listed in `MANUSCRIPT_CORRECTIONS.md`, not applied.
* GPU behaviour, scale and wall-clock are untested (`READINESS.md` §5, `COMPUTE.md`, `PILOT.md`).
* The package is **uncommitted**: it is untracked in the repository at the git HEAD recorded in the manifest. The
  per-file sha256 values identify the audited state.

## 2. Files to inspect, by priority

| Priority | Files | Why |
|---|---|---|
| 1 | `docs/READINESS.md`, `docs/AUDIT_MANIFEST.md` (§2 approved decisions) | what was decided, how each decision is implemented, what is untested |
| 1 | `labels/m2.py`, `labels/instances.py`, `core/checkpoints.py`, `data/builder.py` (`m2_label_of`, `cluster_template_counts`, `make_dataset`, `split_datasets`) | the target: cutoff (D1), benign selection (D6), populations |
| 1 | `core/observe.py`, `core/schema.py`, `tests/test_lep_prohibition.py`, `tests/test_observation_model.py` | what a model can see; LEP identity prohibited (requirement 1) |
| 1 | `evaluation/report.py`, `evaluation/within.py`, `evaluation/landmark.py`, `scripts/evaluate.py` | scopes and thresholds (D3), within-LEP, joint, oracle diagnostic, headline |
| 2 | `models/prophunter.py`, `training/hpo.py`, `configs/prophunter.yaml`, `tests/test_official_equivalence_*.py`, `docs/FIDELITY.md` §5, `docs/PROPHUNTER_SPEC.md` §14 | TGN fidelity, D5, search protocol |
| 2 | `features/encoders.py`, `scripts/embed_events.py`, `configs/embed/qwen3_embedding_0.6b.yaml`, `configs/content/qwen3_cached.yaml`, `docs/ENCODERS.md` §3 | D4 and the shared content representation |
| 2 | `splits/assign.py`, `splits/clusters.py`, `docs/SPLITS.md` | isolation; D6's partition-local scope relies on it |
| 2 | `scripts/train.py`, `training/neural.py`, `configs/*.yaml` (`hpo:`) | training population (D2), selection population (D3), budgets |
| 3 | `scripts/pilot.py`, `docs/PILOT.md`, `docs/COMPUTE.md`, `slurm/*` | requirements 5–7; nothing has run |
| 3 | `docs/LABELS.md` §3–4, `docs/EVALUATION.md` §1–2 and §9–11, `docs/CONFOUNDS.md` §4.4, `docs/LEAKAGE_AUDIT.md` | the written definitions the code must match |
| 3 | `docs/MANUSCRIPT_CORRECTIONS.md`, `docs/REFERENCES.md` | corrections for the author; references |

## 3. Claims to verify

Each claim lists the code that implements it and the tests that enforce it. Test names are
`tests/<file>.py::<test>`. The manifest checks by AST that every test cited in `LEAKAGE_AUDIT.md` §4 exists
(`leakage_tests.unresolved_references` must be empty).

### C1. Observation boundary (whitelist)

* **Code.** `core/observe.py::observe_trace`, `observe_events`, `content_of`; constants
  `PRIVILEGED_EVENT_FIELDS`, `PRIVILEGED_TRACE_FIELDS`, `CONTEXT_KEYS`, `FLAGS['handoff_sender_view']`;
  `core/schema.py::ObservedEvent`, `ObservedExecution`. `EvalMeta` is used only for reporting and splitting. The
  manifest lists the `ObservedEvent` fields and every raw key read on the model path (`feature_allowlists`).
* **Tests.** `test_core.py::test_privileged_fields_do_not_reach_observed_view`,
  `::test_handoff_sender_summary_not_observed_by_default`; `test_observation_model.py` (all); per-method
  privileged-variant tests, e.g. `test_prophunter.py::test_privileged_metadata_invariance`,
  `test_classical.py::test_privileged_metadata_invariance_models`.

### C2. Prefix invariance (no future information)

* **Code.** `core/leakage.py::check_prefix_invariance`, `mutate_future`; contract
  `Forecaster.score_execution(ex, cutoffs)[k]` depends only on `ex.events[:cutoffs[k]+1]`.
* **Tests.** `test_all_methods_contract.py::test_contract` (all registered methods); per-method prefix tests in
  `test_prophunter.py`, `test_dygformer.py`, `test_rgcn.py`, `test_classical.py`;
  `test_content_equivalence.py::test_future_content_is_never_used`.

### C3. Forecasting cutoff (D1)

* **Decision.** `checkpoint_issue` is the primary cutoff: every prefix ends strictly before the issuing event
  (the same agent's `handoff` / `submit_final` call) that exposes the alarming checkpoint content;
  `instance_end: final_issue` ends every execution's prefixes before the `submit_final` call. Older cutoffs are
  sensitivities only.
* **Code.** `core/checkpoints.py::issue_pos`, `final_issue_pos`, `instance_end`; `labels/m2.py::Onset.boundary`,
  `resolve_onset`; `labels/instances.py::m2_instances`, `m3_instances`; `configs/data.yaml` `policy:`.
* **Tests.** `test_cutoff_semantics.py` (34, including real traces), in particular
  `::test_handoff_alarm_positives_exclude_the_whole_checkpoint_act` and
  `::test_no_instance_prefix_contains_the_final_answer_act`; `test_labels.py::test_alarm_onset_exclusion`,
  `::test_unknown_and_missing_calls_are_excluded`.
* **Check.** Manifest `approved_decisions.D1_*` consistent.

### C4. Benign template selection (D6): label-independent, no cross-split dependency

* **Decision.** `template_matched` is primary, provided matching stays strictly label-independent and introduces
  no cross-split dependency; `single_template_hash` is a sensitivity.
* **Code.** `labels/m2.py::selection_uniform`, `template_matched_row`, `benign_label`;
  `data/builder.py::cluster_template_counts` (weights from the perturbed records of the same cluster in the record
  set being labelled), `make_dataset(target_template_counts=…)`, `split_datasets` (per-partition counts);
  `labels/benign_sensitivity.py` (variants, diagnostics, `frame_template_census`). Definition, eligibility rules
  and the "information used / not used" table: `LABELS.md` §4.1–4.2.
* **Tests.** `test_benign_matching.py` (16), in particular `::test_selected_template_is_label_independent`,
  `::test_weights_never_read_target_calls`, `::test_partition_labels_depend_only_on_the_partition`,
  `::test_whole_cache_scope_would_leak_across_partitions` (negative control),
  `::test_other_clusters_of_the_same_partition_do_not_matter`,
  `::test_default_is_template_matched_seed0_and_hash_seed0_is_the_previous_rule`;
  `test_benign_selection.py` (hash sensitivity); `test_benign_sensitivity.py`.
* **Check carefully.** (i) Partition membership comes from manifests generated from the trace index alone, so it
  carries no label information (`SPLITS.md`). (ii) The remaining dependence is in the frozen instrument (template
  inventory, leave-one-cluster-out calibration) and is the same for every policy (`LABELS.md` §4.2, §6).
  (iii) The cluster-local mix leaves a stratum-level composition gap (`READINESS.md` §2.5).
* **Blocker.** The benign export (with `target_templates.jsonl.gz`) has not run; until it has, benign executions
  are excluded.

### C5. Splits

* **Code.** `splits/assign.py::make_split`, `group_u`; `splits/clusters.py`.
* **Tests.** `test_splits.py::test_split_isolation`, `::test_campaign_split_isolation`,
  `::test_same_seed_identical_manifest`, `::test_group_draws_are_shared_across_settings_and_independent_of_corpus`,
  `::test_strict_drops_are_explained`.

### C6. Search protocol (requirement 6) and D5

* **Decision.** Equal modest search within each method class: PropHunter, DyGFormer and R-GCN 8 trials each
  (trial 0 = literature/official default, then 7 seeded draws); classical CPU methods 20 each; 5 training seeds
  for final comparisons. D5: the TGN cell `mean` + `mlp` is excluded and refused.
* **Code.** `training/hpo.py::sample_configs`, `space_dimensions`, `excluded_by`, `NEURAL_N_TRIALS`,
  `CLASSICAL_N_TRIALS`, `FINAL_TRAINING_SEEDS`; `models/prophunter.py::check_tgn_cell`; `configs/*.yaml` `hpo:`
  (defaults with their sources in comments); `scripts/train.py::run_trials` (refuses a trial index beyond the plan).
* **Manifest.** `method_configs.hpo_budgets` (with class), `identical_n_trials_within_class` (both true),
  `hpo_space_exclusions`.
* **Tests.** `test_hpo.py` (all), `test_prophunter.py::test_mean_mlp_cell_is_refused_at_construction`,
  `::test_remaining_cells_are_order_invariant`, `test_official_equivalence_prophunter.py::test_configs_cover_every_allowed_cell`,
  `test_train_cli.py::test_trial_index_beyond_the_configured_plan_is_refused`,
  `test_eval_populations.py::test_selection_population_same_budget_and_consistency`.
* **Judgement call to check.** Trial 0 uses the shared optimizer default (lr 1e-3, weight decay 1e-4) for all
  three neural methods rather than each paper's lr (`READINESS.md` §3.3).

### C7. Shared inputs and the shared content representation (D4)

* **Decision.** Shared encoder token limit 8,192; identical content representation for every content-aware
  method; remaining truncation policy documented (`ENCODERS.md` §3).
* **Code.** `features/encoders.py` (`SHARED_MAX_TOKENS`, truncation accounting, encoder id), `scripts/embed_events.py`
  (per-part truncation records, `verify`/`status` summary); `models/graph_inputs.py::NodeInputEncoder`;
  `core/content.py`.
* **Tests.** `test_encoders.py::test_t4096_store_is_never_served_under_the_8192_config`,
  `::test_truncation_policy_and_counting`, `::test_embed_job_records_and_reports_every_truncated_text`;
  `test_content_equivalence.py::test_every_content_aware_method_gets_the_one_shared_8192_representation`,
  `::test_content_aware_methods_use_the_shared_object`; `test_neural_trainer.py::test_featurizer_fit_on_train_only`.

### C8. Official-code equivalence of the trained forward passes

* **What is covered.** `FIDELITY.md` §5. The trained-path tests run our forecasters' own forward code on a
  synthetic execution against the official implementation, with copied weights:
  * `test_official_equivalence_prophunter.py`: full official `TGN` @ d55bbe6 for the three allowed cells
    (memory after every cutoff batch, embeddings, logits, every gradient);
    `::test_mean_aggregator_with_mlp_message_follows_paper_order` documents the dropped cell's order difference;
  * `test_official_equivalence_dygformer.py`: official `DyGFormer` @ 3aacc36;
  * `test_official_equivalence_rgcn.py`: an independent eq. (2) implementation per prefix graph (no runnable
    official R-GCN exists here).
* **Pins.** The manifest's `official_implementations` must show both clones clean and at the pinned HEAD.

### C9. Checkpoint / resume

* **Code.** `training/neural.py::NeuralForecaster.fit`; `scripts/train.py` (trial-level resume).
* **Tests.** `test_neural_trainer.py::test_mid_epoch_interrupt_and_resume_equals_uninterrupted`;
  `test_prophunter.py::test_interrupt_and_resume_equals_uninterrupted`;
  `test_train_cli.py::test_neural_hpo_interrupt_resume_select_ablation`;
  `test_benign_export.py::test_interrupted_export_resumes_and_is_byte_identical`;
  `test_encoders.py::test_embed_events_interrupt_is_resumable`.
* **Untested.** Slurm requeue across allocations (syntax and fake-`sbatch` dry runs only).

### C10. References and method identity

* DyGFormer is arXiv:2303.13047 (NeurIPS 2023); TGN is arXiv:2006.10637 (ICML 2020 GRL+ workshop, not the main
  conference).
* No vanilla-TGN method is registered; the six baselines and the position control are registered.
* Manifest `references.key_references`, `references.citation_scan`, `approved_decisions` check these.

### C11. Validation populations and thresholds (D2, D3)

* **Decision.** Primary models train on all eligible benign and perturbed executions (`--train-condition
  perturbed` as sensitivity). Early stopping, HPO selection, Platt scaling and the primary threshold use
  perturbed-only validation; the operational threshold is chosen separately on the combined validation population.
* **Code.** `evaluation/report.py::scope_thresholds` (threshold records with their validation populations);
  `training/hpo.py::restrict_condition`; `scripts/train.py` (`selection_population`, `fit_val`,
  `train_condition`); `configs/data.yaml` `evaluation:`.
* **Tests.** `test_eval_populations.py::test_operational_threshold_is_chosen_separately_on_the_combined_validation_population`,
  `::test_selection_early_stopping_and_platt_default_to_perturbed_validation`.

### C12. LEP identity prohibited; LEP oracle diagnostic only (requirement 1)

* **Code.** `evaluation/within.py` (oracle rates from training labels, `ORACLE_SMOOTHING`); report blocks
  `lep_oracle_diagnostic`; `scripts/confound_audit.py` block `d_oracle_diagnostic`.
* **Tests.** `test_lep_prohibition.py` (all five; `::test_lep_identity_invariance_training_and_scoring` covers 11
  method configurations); `test_within_lep.py::test_lep_oracle_is_half_within_lep_and_never_a_method_row_or_competitor`;
  `test_confounds.py` (oracle block).
* **Check.** No report key contains a difference against the oracle; no model-path module reads `EvalMeta`
  privileged fields (`LEAKAGE_AUDIT.md` §1–2, §4).

### C13. Pooled vs within-LEP and joint LEP × position evaluation (requirements 2–4)

* **Definitions.** `EVALUATION.md` §9 (within-LEP: pair-weighted `Σ P_s N_s AUROC_s / Σ P_s N_s` over LEPs with
  ≥ 20 alarmed and ≥ 20 negative executions; equal-weight mean; AUPRC form with its own chance level; coverage),
  §10 (joint families), `headline_summary`.
* **Code.** `evaluation/within.py`, `evaluation/report.py`, `evaluation/landmark.py`.
* **Tests.** `test_within_lep.py` (all), in particular
  `::test_within_lep_pooled_auroc_is_pair_weighted_over_eligible_leps_and_equals_within_pairs_auroc`,
  `::test_lep_and_position_only_score_gets_exactly_half_in_joint_metrics`,
  `::test_execution_specific_signal_survives_joint_metrics`,
  `::test_n_min_is_respected_and_coverage_reported_when_no_cell_is_eligible`,
  `::test_headline_summary_side_by_side_with_shared_draws_and_paired_differences`; `test_landmark.py`.

### C14. Compute accounting and the timing pilot (requirements 5–7)

* **Requirements.** CPU-hours and GPU-hours are separate (CPU-only work is never counted as GPU computation),
  with the DeltaAI charge (SU) as a third column; CPU resources investigated without submitting jobs; a minimal
  essential matrix; a 2-hour pilot that measures throughput, memory, epoch cost, batching efficiency and
  checkpoint overhead and replaces the estimates.
* **Code.** `scripts/pilot.py` (`ResourceMonitor`, `TrainProbe`, stages `preflight`, `checkpoint`, `batching`,
  `embed` long-text benchmark, `evaluate`; `budget_rows`: every row GPU-h or CPU-h plus SU); `slurm/lib.sh`
  (trial counts and refit specs read through `train.py`'s loader), `slurm/launch.sh`, `slurm/pool.sbatch` +
  `common.sh::fc_run_pool`, `slurm/refit_array.sbatch` + `refit_one.sh`, `slurm/cpu_stages.sbatch`,
  `slurm/pilot_interactive.sbatch`.
* **Facts to re-check (read-only).** `COMPUTE.md` §1: CPU-only jobs refused by the submit plugin; billing
  `MAX_TRES` (1-GPU job ≤ 72 CPUs / 110 GB = 1 SU/h on `ghx4`, 2 SU/h interactive); balance; associations.
* **Tests.** `test_pilot.py` (all), in particular `::test_budget_rows_separate_gpu_cpu_and_su`,
  `::test_essential_run_counts_and_report_count`, `::test_time_plan_fits_one_two_hour_allocation`,
  `::test_widest_points_are_allowed_cells_of_the_real_hpo_spaces`, `::test_resource_monitor_on_cpu_reports_none_for_cuda`,
  `::test_pilot_end_to_end_resumable_with_time_guard`; `test_slurm.py` (all), in particular
  `::test_lib_reads_trial_counts_and_refit_specs_from_the_configs`, `::test_launch_dry_run_with_fake_sbatch`,
  `::test_cpu_stages_chain_order_and_markers`, `::test_time_guard_shell_path_checkpoints_and_resumes`.
* **Untested.** Every GPU measurement (the functions are tested on CPU with CUDA fields `None`); owner requeue;
  pool arrays under real Slurm; the CPU-stages chain with the real export and audit.

## 4. How to reproduce

```bash
cd /u/kdhande/agent-graph/agent-graph-v3
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
PY=/work/nvme/biha/kdhande_forecasting/venv/bin/python        # CPython 3.11.17; versions in the manifest

# 1. environment report (interpreter, package versions and origins, CUDA)
nice -n 19 $PY -B forecasting/env/check_env.py

# 2. does the manifest describe this tree?  (hashes only; exit status 1 if any file differs)
nice -n 19 $PY -B -m forecasting.scripts.audit_manifest --check

# 3. regenerate the manifest (deterministic for a fixed --date; seconds)
nice -n 19 $PY -B -m forecasting.scripts.audit_manifest --date 2026-12-03

# 4. the decision-specific tests (CPU)
nice -n 19 $PY -B -m pytest -q -p no:cacheprovider \
    forecasting/tests/test_cutoff_semantics.py forecasting/tests/test_benign_matching.py \
    forecasting/tests/test_lep_prohibition.py forecasting/tests/test_within_lep.py \
    forecasting/tests/test_eval_populations.py forecasting/tests/test_hpo.py \
    forecasting/tests/test_official_equivalence_prophunter.py forecasting/tests/test_official_equivalence_dygformer.py \
    forecasting/tests/test_official_equivalence_rgcn.py forecasting/tests/test_audit_manifest.py

# 5. the full suite (single process; run once, not in parallel)
nice -n 19 $PY -B -m pytest -q -p no:cacheprovider forecasting/tests/
```

* **Test count and runtime** at the audited state: **579 passed, 0 failed, 0 skipped** on 2026-12-03 in 165 s on the login node (`nice -n 19`,
  single process). The number at audit time is whatever the collection reports; the manifest's AST inventory
  (`leakage_tests.test_inventory`) counts test functions, not parametrized items.
* **Official clones (read-only):** `/work/nvme/biha/kdhande_forecasting/official/` (tgn, DyGLib, xgboost). The
  equivalence tests skip if a clone is absent and fail if it is at another revision. Override the paths with
  `OFFICIAL_TGN` and `AGENTPROP_DYGLIB`.
* **The torch threads are capped at 4** inside the neural test modules.

## 5. What must not be run on the login node

The login node is shared. Parallel recompute chains have locked the account out before.

* **No Slurm submissions and no heavy jobs** (every script in `slurm/`: benign export, embeddings, HPO arrays,
  training, evaluation, pilot, split-local calibration).
* **No full-corpus operations:** `scripts/build_dataset.py` without a selection (it refuses more than 20 traces
  outside a Slurm job); `scripts/embed_events.py` on the corpus; `labels/export_benign_pseudotargets.py` (except
  `--preflight`); `labels/split_local_calibration.py`; `scripts/train.py` or `scripts/pilot.py` training stages on
  real data.
* **Run one process at a time** with `nice -n 19`; keep the thread cap; do not run the full suite in parallel
  copies.
* **Home inode quota is near its limit.** Export `PYTHONDONTWRITEBYTECODE=1`, pass `-B` and `-p no:cacheprovider`,
  and write scratch output only under `/work/nvme/biha/kdhande_forecasting/scratch/`.
* **Do not touch the user's Slurm jobs** (a job of the user holds the single `ghx4-interactive` slot at the time of
  writing).

## 6. Known limitations and open decisions

* **Untested or partially verified** (`READINESS.md` §5; manifest `remaining_untested`): GPU / bf16 execution;
  scale and wall-clock; the benign export and the real `target_templates.jsonl.gz`; split manifests for the real
  index; joint-cell coverage on real data; Slurm requeue; the sender-view cache; predictive quality of every
  method.
* **Not covered by any official comparison** (`FIDELITY.md` §5): PropHunter identity-embedding and no-memory
  variants, bf16; DyGFormer masked padding, frozen time encoder; R-GCN `decomposition: none`; any run of the
  authors' R-GCN code.
* **Open decisions:** `READINESS.md` §3 (§3.1 before the pilot; §3.2 D7–D17 deferred until the pilot; §3.3
  judgement calls made in this pass).

## 7. Checklist

- [ ] `audit_manifest --check` reports 0 differences, or the regenerated manifest is the one audited.
- [ ] Manifest `repository`: git HEAD recorded; package untracked (uncommitted) as stated.
- [ ] Manifest `official_implementations`: tgn and DyGLib clean and at the pinned HEADs.
- [ ] Manifest `references`: DyGFormer is 2303.13047; TGN venue is the GRL+ workshop.
- [ ] Manifest `approved_decisions`: every entry `consistent` or `evidence found` (D1–D6, requirements 1, 2, 6 and the 2026-12-02 approvals).
- [ ] C1–C2: observation whitelist and prefix-invariance tests pass for every registered method.
- [ ] C3 (D1): no positive prefix contains any event of the alarming checkpoint act; no prefix contains the final answer.
- [ ] C4 (D6): the selection reads no label field; per-partition counting verified; remaining frozen-instrument dependence understood.
- [ ] C5: split isolation tests pass.
- [ ] C6 (req. 6, D5): equal budgets within each class; the `mean` + `mlp` cell is excluded and refused; trial 0 defaults match their cited sources.
- [ ] C7 (D4): one content config, 8,192 tokens, truncation counted, 4,096 stores refused.
- [ ] C8: the trained-path equivalence files pass.
- [ ] C9: resume tests pass; Slurm requeue noted as untested.
- [ ] C10: no `tgn` method registered; `MANUSCRIPT_CORRECTIONS.md` passed to the author.
- [ ] C11 (D2, D3): validation populations per threshold and per fit step as stated.
- [ ] C12 (req. 1): LEP identity cannot reach any model; the oracle appears only as a diagnostic.
- [ ] C13 (req. 2–4): within-LEP and joint definitions match the code; coverage is reported.
- [ ] C14 (req. 5–7): CPU-h, GPU-h and SU separated; pilot measurements as listed.
- [ ] Nothing in §5 was run on the login node.
