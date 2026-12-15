# Implementation audit manifest — AgentProp forecasting

Generated 2026-12-15 by `forecasting/scripts/audit_manifest.py` (`python -m forecasting.scripts.audit_manifest`). Machine-readable version: `docs/AUDIT_MANIFEST.json` (same content). Every entry below is extracted from the tree at generation time; re-run the generator after any change, and `--check` to detect changed files.

**Scope.** implementation and lightweight verification only; no model trained, no results exist.

## 1. Repository state

* git HEAD: `7cf2f9db71b14fe95b8a27c7271e15608aa5cf9c` (repository `agent-graph`, package `agent-graph-v3/forecasting`)
* See package_tracked_files; uncommitted changes are identified by the per-file hashes.
* files: 212; tree sha256 `f9bfe86596327356082decc1c30c2e7cbfbf9032d80f7eb33fae73b1d8b5e5bd` (sha256 over "path\0sha256\n" of every listed file, in path order)

| role | files | lines | bytes |
|---|---|---|---|
| config | 36 | 1245 | 70765 |
| doc | 29 | 8498 | 636843 |
| slurm | 25 | 1467 | 84244 |
| source | 81 | 21554 | 1146544 |
| test | 41 | 10514 | 551822 |

## 2. Approved author decisions and their configured state

| key | decision | source | check | configured | status |
|---|---|---|---|---|---|
| prophunter_is_tgn | PropHunter is the faithful TGN adaptation. Do not introduce a separate vanilla TGN competitor. | author decision relayed by the lead, approved 2026-12-02 | no registered method named 'tgn' | ["dygformer", "gru", "independent_cascade", "position_control", "prophunter", "rgcn", "structural", "telemetry_xgb", "xgboost"] | consistent |
| baselines_retained | Retain all six competing baselines and the position-only control. | author decision relayed by the lead, approved 2026-12-02 | registered methods include structural, telemetry_xgb, independent_cascade, xgboost, rgcn, dygformer, position_control, prophunter | {"dygformer": "models/dygformer.py", "gru": "models/gru.py", "independent_cascade": "models/independent_cascade.py", "position_control": "models/position_control.py", "prophunter": "models/prophunter.py", "rgcn": "models/rgcn.py", "structural": "models/structural.py", "telemetry_xgb": "models/telemetry_xgb.py", "xgboost": "models/xgboost_model.py"} | consistent |
| D1_onset_boundary | D1: checkpoint_issue is the primary forecasting cutoff: every prefix ends strictly before the issuing event (the same agent's handoff / submit_final call) that exposes the alarming checkpoint content (t < iss(l); docs/LABELS.md sec. 3.1). Older cutoffs only as sensitivities. | author decision relayed by the lead, approved 2026-12-02; confirmed as D1 2026-12-03 | configs/data.yaml policy.onset_boundary == 'checkpoint_issue' | "checkpoint_issue" | consistent |
| D1_instance_end | D1: every execution's prefixes end before the submit_final call that issues the first final response (no prefix contains the final answer). | author decision relayed by the lead, approved 2026-12-02; confirmed as D1 2026-12-03 | configs/data.yaml policy.instance_end == 'final_issue' | "final_issue" | consistent |
| D2_training_population | D2: primary models train on all eligible benign and perturbed executions; perturbed-only training is a configurable sensitivity (--train-condition perturbed). | author decision relayed by the lead, approved 2026-12-03 | configs/data.yaml evaluation.train_condition == 'all' | "all" | consistent |
| D3_selection_population | D3: early stopping, primary HPO selection and primary threshold calibration use perturbed-only validation; the combined operational threshold is calibrated separately on its own (combined) validation population. | author decision relayed by the lead, approved 2026-12-03 | configs/data.yaml:evaluation.selection_population == 'perturbed' and configs/data.yaml:evaluation.fit_val_population == 'selection' | {"configs/data.yaml:evaluation.fit_val_population": "selection", "configs/data.yaml:evaluation.selection_population": "perturbed"} | consistent |
| D3_operational_threshold | D3: the operational (combined) decision threshold is chosen on the combined validation population, separately from the primary (perturbed-only) threshold. | author decision relayed by the lead, approved 2026-12-03 | lines matching '(?i)operational[^\\n]*threshold[^\\n]*(combined\|benign \\+ perturbed)' in docs/EVALUATION.md | docs/EVALUATION.md:71: \| **operational threshold** \| ALL validation executions, benign + perturbed: `alarm`, `benign_alarm` vs `neg_complete`, `benign_neg_complete` (the same complete; docs/EVALUATION.md:77: perturbed-only and the combined population is absorbed by the operational THRESHOLD (chosen on the combined; docs/EVALUATION.md:97: `test_operational_threshold_is_chosen_separately_on_the_combined_validation_population` (benign validation | evidence found |
| D4_encoder_token_limit | D4: shared encoder token limit 8,192 for the embedding job and the content config used by every content-aware method (one shared representation). | author decision relayed by the lead, approved 2026-12-03 | configs/embed/qwen3_embedding_0.6b.yaml:overrides.max_tokens == 8192 and configs/content/qwen3_cached.yaml:content.overrides.max_tokens == 8192 | {"configs/content/qwen3_cached.yaml:content.overrides.max_tokens": 8192, "configs/embed/qwen3_embedding_0.6b.yaml:overrides.max_tokens": 8192} | consistent |
| D5_tgn_cell_dropped | D5: the disputed TGN cell aggregator=mean with message_function=mlp is excluded from the PropHunter search (and refused by the model); the remaining TGN configurations are kept; no separate vanilla TGN. | author decision relayed by the lead, approved 2026-12-03 | configs/prophunter.yaml hpo.space.exclude contains {'aggregator': 'mean', 'message_function': 'mlp'} | [{"aggregator": "mean", "message_function": "mlp"}] | consistent |
| D6_benign_selection | D6: template_matched benign selection is primary (deterministic, label-independent, weights from perturbed executions of the same related-document cluster in the same split partition: no cross-split dependency); single_template_hash is a sensitivity. | author decision relayed by the lead, approved 2026-12-03 (replaces single_template_hash, approved 2026-12-02) | configs/data.yaml policy.benign_policy == 'template_matched' | "template_matched" | consistent |
| D6_partition_local_weights | D6 condition: matching weights are counted per related-document cluster within each split partition (split_datasets passes per-partition counts), so no benign label depends on another partition (tests/test_benign_matching.py). | author decision relayed by the lead, approved 2026-12-03 | lines matching 'cluster_template_counts\\(' in data/builder.py | data/builder.py:309: def cluster_template_counts(records: Iterable[ExecutionRecord]) -> Dict[str, Dict[str, int]]:; data/builder.py:381: count, from ``cluster_template_counts``); default None = ``cluster_template_counts(records)``,; data/builder.py:391: 'from cluster_template_counts(<the record set being labelled>) or nothing') | evidence found |
| perturbed_only_primary | Perturbed-only evaluation is primary; combined (pooled) evaluation is operational. | author decision relayed by the lead, approved 2026-12-02 | lines matching '(?i)perturbed[- ]only\|within[- ]perturbed' in docs/EVALUATION.md, docs/CONFOUNDS.md | docs/EVALUATION.md:20: \| **`primary`** \| perturbed only (`EvalMeta.condition == 'perturbed'`) \| complete evidence (`neg_complete`) \| **headline scientific result** \|; docs/EVALUATION.md:61: 3. **Validation populations, calibration and thresholds (D3, approved).** Author: "Use perturbed-only; docs/EVALUATION.md:67: \| HPO selection (`hpo.selection_metric`) \| perturbed only \| `--selection-population`, `evaluation.selection_population` (`perturbed`) \| | evidence found |
| complete_evidence_negatives_primary | Complete-evidence negatives are primary. | author decision relayed by the lead, approved 2026-12-02 | configs/data.yaml policy.population == 'primary' | "primary" | consistent |
| unknowns_excluded | Unknown M2 calls are excluded (never negatives). | author decision relayed by the lead, approved 2026-12-02 | lines matching '(?i)unknown[^.\\n]*exclu' in labels/m2.py, docs/LABELS.md | labels/m2.py:18: Unknown calls are excluded entirely (never negatives).; labels/m2.py:126: status      'alarm' \| 'negative' \| 'unknown' \| 'excluded'; labels/m2.py:131: reason      why an execution is unknown / excluded | evidence found |
| handoff_visibility | Handoff visibility delivered_only applies to all executions. | author decision relayed by the lead, approved 2026-12-02 | configs/data.yaml observation.handoff_sender_view == 'delivered_only' | "delivered_only" | consistent |
| R1_lep_oracle_diagnostic | Requirement 1: the LEP training-alarm-rate score is a privileged oracle diagnostic control, not a forecasting method; LEP identity is prohibited from every forecasting model. | author decision relayed by the lead, approved 2026-12-03 | lines matching '(?i)oracle diagnostic' in docs/EVALUATION.md, docs/CONFOUNDS.md | docs/EVALUATION.md:87: sensitivities, strata, landmarks). Each compared method keeps its own thresholds; the LEP oracle diagnostic; docs/EVALUATION.md:285: alone yields pooled skill inside the perturbed-only primary scope (the LEP oracle diagnostic of §11 reaches; docs/EVALUATION.md:340: bootstrap p-value per column. `coverage`: the LEP and joint families' coverage. The LEP oracle diagnostic appears | evidence found |
| R2_within_lep_definition | Requirement 2: pooled perturbed-only performance is reported alongside within-LEP performance, with the aggregation and weighting defined explicitly. | author decision relayed by the lead, approved 2026-12-03 | lines matching '(?i)within[- ]LEP[^\\n]*(weight\|pair)' in docs/EVALUATION.md | docs/EVALUATION.md:284: within-LEP metrics are aggregated and weighted." Alarm rates differ strongly by LEP, so perturbation identity; docs/EVALUATION.md:304: \| **`auroc_pairs`** (within-LEP AUROC, headline) \| `Σ_{s∈E} P_s N_s AUROC_s / Σ_{s∈E} P_s N_s`: pair-weighted, each LEP weighs its number of within-LEP (alarmed; docs/EVALUATION.md:310: \| `coverage` \| eligible / all LEPs; alarmed and negative executions in eligible LEPs / all; `Σ_{s∈E} P_s N_s / Σ_s P_s N_s` (share of within-LEP pairs); rows \| | evidence found |
| R6_search_budget | Requirement 6: equal modest search for every neural method (literature default first, seeded draws), classical CPU methods with their own equal budget, five training seeds for final comparisons. | author decision relayed by the lead, approved 2026-12-03 | configs/prophunter.yaml:hpo.n_trials == 8 and configs/dygformer.yaml:hpo.n_trials == 8 and configs/rgcn.yaml:hpo.n_trials == 8 and configs/gru.yaml:hpo.n_trials == 8 | {"configs/dygformer.yaml:hpo.n_trials": 8, "configs/gru.yaml:hpo.n_trials": 8, "configs/prophunter.yaml:hpo.n_trials": 8, "configs/rgcn.yaml:hpo.n_trials": 8} | consistent |
| dygformer_reference | DyGFormer reference is arXiv:2303.13047 (NeurIPS 2023). | author decision relayed by the lead, approved 2026-12-02 | docs/REFERENCES.md row with arXiv 2303.13047 | "P6" | consistent |
| tgn_venue | TGN is arXiv:2006.10637, presented at the ICML 2020 Workshop on Graph Representation Learning and Beyond (GRL+), not the ICML main conference. | author decision relayed by the lead, approved 2026-12-02 | docs/REFERENCES.md row with arXiv 2006.10637 | "P5" | consistent |
| primary_baselines_20261214 | Primary baselines: structural (Katz/reachability), XGBoost, GRU, DyGFormer against PropHunter; telemetry (+/- time), Independent Cascade, enhanced position control, design-cell oracle and observable-LEP classifier are diagnostics; R-GCN optional; LLM monitor deferred. | author decision relayed by the lead, approved 2026-12-14 | registered methods include prophunter, structural, xgboost, gru, dygformer, telemetry_xgb, independent_cascade, position_control | {"dygformer": "models/dygformer.py", "gru": "models/gru.py", "independent_cascade": "models/independent_cascade.py", "position_control": "models/position_control.py", "prophunter": "models/prophunter.py", "rgcn": "models/rgcn.py", "structural": "models/structural.py", "telemetry_xgb": "models/telemetry_xgb.py", "xgboost": "models/xgboost_model.py"} | consistent |
| N1_N10_primary_endpoint_selection_20261214 | Primary endpoint: pair-weighted design-cell x handoff-landmark AUROC (k <= 4), evidence-free, five seeds; hyperparameter selection and early stopping on the same statistic (validation only). | author decision relayed by the lead, approved 2026-12-14 | configs/data.yaml:evaluation.endpoint.selection_metric == 'endpoint' and configs/data.yaml:evaluation.endpoint.boundary == 'evidence_free' and configs/data.yaml:evaluation.endpoint.k_max == 4 | {"configs/data.yaml:evaluation.endpoint.boundary": "evidence_free", "configs/data.yaml:evaluation.endpoint.k_max": 4, "configs/data.yaml:evaluation.endpoint.selection_metric": "endpoint"} | consistent |
| Dd_N4_splits_20261214 | Split grouping cluster_ticker (FinQA by company across years + two manual links), one new deterministic salt, integrity checks, feasibility on train / validation labels only. | author decision relayed by the lead, approved 2026-12-14 | configs/data.yaml:splits.grouping == 'cluster_ticker' and configs/data.yaml:splits.salt == 'agentprop-forecast-split-v2-20261214' | {"configs/data.yaml:splits.grouping": "cluster_ticker", "configs/data.yaml:splits.salt": "agentprop-forecast-split-v2-20261214"} | consistent |
| De_J1_lr_range_20261214 | One learning-rate range [1e-4, 1e-2] for every neural method; trial 0 at the shared default. | author decision relayed by the lead, approved 2026-12-14 | configs/prophunter.yaml:hpo.space.lr == {'log_uniform': [0.0001, 0.01]} and configs/dygformer.yaml:hpo.space.lr == {'log_uniform': [0.0001, 0.01]} and configs/rgcn.yaml:hpo.space.lr == {'log_uniform': [0.0001, 0.01]} and configs/gru.yaml:hpo.space.lr == {'log_uniform': [0.0001, 0.01]} | {"configs/dygformer.yaml:hpo.space.lr": {"log_uniform": [0.0001, 0.01]}, "configs/gru.yaml:hpo.space.lr": {"log_uniform": [0.0001, 0.01]}, "configs/prophunter.yaml:hpo.space.lr": {"log_uniform": [0.0001, 0.01]}, "configs/rgcn.yaml:hpo.space.lr": {"log_uniform": [0.0001, 0.01]}} | consistent |

## 3. Publication references (from `docs/REFERENCES.md`)

**Key references.**

| method | arXiv | venue | REFERENCES.md row | arXiv matches | venue consistent | status |
|---|---|---|---|---|---|---|
| DyGFormer | 2303.13047 | NeurIPS 2023 (main conference track), Advances in Neural Information Processing Systems 36 | P6 | True | True | VERIFIED |
| TGN | 2006.10637 | arXiv preprint (2020); presented at the ICML 2020 Workshop on Graph Representation Learning and Beyond (GRL+); not in the ICML 2020 main proceedings (PMLR v119) | P5 | True | True | VERIFIED |

| id | authors | title | venue | arXiv | DOI | status |
|---|---|---|---|---|---|---|
| P1 | David Kempe, Jon Kleinberg, Éva Tardos | Maximizing the spread of influence through a social network | Proc. 9th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining (KDD '03, Washington, D.C.), ACM, pp. 137–146, 2003 |  | 10.1145/956750.956769 | VERIFIED |
| P2 | Tianqi Chen, Carlos Guestrin | XGBoost: A Scalable Tree Boosting System | Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining (KDD '16, San Francisco), ACM, pp. 785–794, 2016 | 1603.02754 | 10.1145/2939672.2939785 | VERIFIED |
| P3 | Michael Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov, Max Welling | Modeling Relational Data with Graph Convolutional Networks | In *The Semantic Web: 15th International Conference, ESWC 2018, Heraklion, Crete, Greece, June 3–7, 2018, Proceedings* (eds. Gangemi et al.), Lecture Notes in Computer Science, Springer, Cham, pp. 593–607, 2018 | 1703.06103 | 10.1007/978-3-319-93417-4, 10.1007/978-3-319-93417-4_38 | PARTIALLY VERIFIED |
| P4 | Matthias Fey, Jan Eric Lenssen | Fast Graph Representation Learning with PyTorch Geometric | arXiv preprint; arXiv comment: "ICLR 2019 (RLGM Workshop)", 2019 | 1903.02428 |  | VERIFIED |
| P5 | Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti, Michael Bronstein | Temporal Graph Networks for Deep Learning on Dynamic Graphs | arXiv preprint, 2020 (v1 2020-06-18, v3 2020-10-09). The arXiv record has no journal_ref or comment. Listed among the accepted papers of the **ICML 2020 Workshop "Graph Representation Learning and Beyond (GRL+)"**. **Not** in the ICML 2020 main proceedings (PMLR v119). | 2006.10637 |  | VERIFIED |
| P6 | Le Yu, Leilei Sun, Bowen Du, Weifeng Lv | Towards Better Dynamic Graph Learning: New Architecture and Unified Library | NeurIPS 2023 (main conference track), *Advances in Neural Information Processing Systems* 36, pp. 67686–67700 | 2303.13047 | 10.52202/075280-2960 | VERIFIED |
| P7 | Farimah Poursafaei, Shenyang Huang, Kellin Pelrine, Reihaneh Rabbany | Towards Better Evaluation for Dynamic Link Prediction | NeurIPS 2022 Datasets and Benchmarks Track, *Advances in Neural Information Processing Systems* 35, pp. 32928–32941 | 2207.10128 | 10.52202/068431-2386 | VERIFIED |
| P8 | Shenyang Huang, Farimah Poursafaei, Jacob Danovitch, Matthias Fey, Weihua Hu, Emanuele Rossi, Jure Leskovec, Michael Bronstein, Guillaume Rabusseau, Reihaneh Rabbany | Temporal Graph Benchmark for Machine Learning on Temporal Graphs | NeurIPS 2023 Datasets and Benchmarks Track, *Advances in Neural Information Processing Systems* 36, pp. 2056–2073 | 2307.01026 | 10.52202/075280-0099 | VERIFIED |
| P9 | Seyed Mehran Kazemi, Rishab Goel, Kshitij Jain, Ivan Kobyzev, Akshay Sethi, Peter Forsyth, Pascal Poupart | Representation Learning for Dynamic Graphs: A Survey | *Journal of Machine Learning Research* 21(70):1–73, 2020 | 1905.11485 |  | VERIFIED |
| P10 | Antonio Longa, Veronica Lachi, Gabriele Santin, Monica Bianchini, Bruno Lepri, Pietro Liò, Franco Scarselli, Andrea Passerini | Graph Neural Networks for temporal graphs: State of the art, open challenges, and opportunities | *Transactions on Machine Learning Research* (TMLR), 2023 (OpenReview venue "Accepted by TMLR", publication date 2023-08-19) | 2302.01018 |  | VERIFIED |
| P11 | Cheng Li, Jiaqi Ma, Xiaoxiao Guo, Qiaozhu Mei | DeepCas: An End-to-end Predictor of Information Cascades | Proc. 26th Int. Conf. on World Wide Web (WWW '17, Perth), IW3C2, pp. 577–586, 2017 | 1611.05373 | 10.1145/3038912.3052643 | VERIFIED |
| P12 | Fan Zhou, Xovee Xu, Goce Trajcevski, Kunpeng Zhang | A Survey of Information Cascade Analysis: Models, Predictions, and Recent Advances | *ACM Computing Surveys* 54(2), Article 27, 36 pp. (Crossref pages 1–36), 2021 | 2005.11041 | 10.1145/3433000 | VERIFIED |
| P13 | Xiaofeng Gao, Zhenhao Cao, Sha Li, Bin Yao, Guihai Chen, Shaojie Tang | Taxonomy and Evaluation for Microblog Popularity Prediction | *ACM Transactions on Knowledge Discovery from Data* 13(2), pp. 1–40, 2019 |  | 10.1145/3301303 | VERIFIED |
| P14 | Nuno Moniz, Luís Torgo | A review on web content popularity prediction: Issues and open challenges | *Online Social Networks and Media* 12, pp. 1–20, 2019 (Elsevier) |  | 10.1016/j.osnem.2019.05.002 | VERIFIED |

Citation scan of the package (every occurrence of the TGB arXiv id, and "ICML 2020" without a workshop mention):

| file | line | finding | status |
|---|---|---|---|
| docs/BASELINES_NEURAL.md | 18 | TGB arXiv id | marked as TGB / a correction |
| docs/FIDELITY.md | 17 | TGB arXiv id | marked as TGB / a correction |
| docs/REFERENCES.md | 29 | TGB arXiv id | marked as TGB / a correction |
| docs/REFERENCES.md | 76 | TGB arXiv id | marked as TGB / a correction |
| docs/REFERENCES.md | 125 | TGB arXiv id | marked as TGB / a correction |
| docs/REFERENCES.md | 156 | TGB arXiv id | marked as TGB / a correction |

## 4. Official implementations and pinned software

| clone | HEAD | clean | shallow | expected (REFERENCES.md) | match | licence file | licence (first line) |
|---|---|---|---|---|---|---|---|
| DyGLib | 3aacc36b94b8d2d8293d70a74fdf6d39089b4163 | True | False | 3aacc36b94b8d2d8293d70a74fdf6d39089b4163 | True | LICENSE | MIT License |
| tgn | d55bbe678acabb9fc3879c408fd1f2e15919667c | True | False | d55bbe678acabb9fc3879c408fd1f2e15919667c | True | LICENSE | Apache License |
| xgboost | 7adb2746bfd05d31056568a1325ae0f2f151dc01 | True | True | 7adb2746bfd05d31056568a1325ae0f2f151dc01 | True | LICENSE | Apache License |

Pins asserted in code: `models/dygformer.py::DYGLIB_REVISION` = `3aacc36b94b8d2d8293d70a74fdf6d39089b4163` (in a clone: True), `tests/test_official_equivalence_prophunter.py::OFFICIAL_REV` = `d55bbe678acabb9fc3879c408fd1f2e15919667c` (in a clone: True), `tests/test_prophunter.py::OFFICIAL_REV` = `d55bbe678acabb9fc3879c408fd1f2e15919667c` (in a clone: True)

Python 3.11.17 (aarch64).

| package | installed | pinned | matches | licence |
|---|---|---|---|---|
| brotli | 1.2.1 | 1.2.1 | True | MIT |
| hf-xet | 1.8.0 | 1.8.0 | True | Apache-2.0 |
| huggingface_hub | 2.5.0 | 2.5.0 | True | Apache-2.0 |
| numpy | 2.4.6 | 2.4.6 | True | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| pytest | 9.2.0 | 9.2.0 | True | MIT |
| pyyaml | 6.0.4 | 6.0.4 | True | MIT |
| regex | 2026.12.2 | 2026.12.2 | True | Apache-2.0 AND CNRI-Python |
| safetensors | 0.8.0 | 0.8.0 | True | Apache Software License |
| scikit-learn | 1.9.1 | 1.9.1 | True | BSD-3-Clause |
| scipy | 1.17.1 | 1.17.1 | True | BSD License |
| tokenizers | 0.23.3 | 0.23.3 | True | Apache Software License |
| torch | 2.13.0 | 2.13.0 | True | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT |
| torch_geometric | 2.8.0.post1 | 2.8.0.post1 | True | MIT |
| transformers | 5.25.1 | 5.25.1 | True | Apache 2.0 License |
| xgboost | 3.2.0 | 3.2.0 | True | Apache-2.0 |

* R-GCN official code (tkipf/relational-gcn, Keras/Theano; MichSchli/RelationPrediction, TF 1.4) is not cloned or executed; R-GCN is verified against the paper formula (docs/REFERENCES.md C2-C4).
* Clone HEADs are read with git at generation time; licences are the files in each clone.

## 5. Architectural adaptations

Per-method ledger (`docs/FIDELITY.md` §3):

**(C) Independent Cascade**

* [preserved] Preserved: one-shot independent activation attempts along edges, progressive activation, live-edge equivalence (Kempe et al. Claim 2.3), random initial activation.
* [modified] Modified: probabilities learned (relation × within/cross-role) by maximum likelihood; seeds are observable candidate sources (tool results, delivered handoffs, optionally received transitions) with learned type-specific (optionally content-conditioned) probabilities; a noisy-OR leak; the forecast is P(an event of a role other than a seed's role becomes active) on the time-respecting event graph of the prefix.
* [omitted] Omitted: influence maximization (greedy seed selection) — not the task.
* [other] Consequence documented: only within-origin spread and the first role crossing affect the forecast, so the baseline largely tracks source density.

**(E) R-GCN**

* [preserved] Preserved: per-relation normalized message sum with self-connection, inverse relations, basis / block decomposition, ReLU, 2 layers.
* [modified] Modified: learned typed node inputs (instead of featureless one-hot); graph-level readout (mean+max pooling, latest event, context) and BCE instead of the softmax node classifier / DistMult decoder; PyG bias kept.
* [omitted] Omitted: edge dropout (link-prediction regularizer), DistMult decoder, negative sampling.

**(F) DyGFormer**

* [preserved] Preserved: all five mechanisms of §4.1 of the paper; DyGLib's *trainable* time-encoder frequencies (the paper text says fixed; the official DyGFormer trains them; `time_encoder_trainable: false` gives the frozen variant).
* [modified] Modified: query pair at cutoff t = (actor of the latest event, the latest event node) plus a running mean of event inputs; interactions of events ≤ t are visible to the query at t (DyGLib's strict "before t" hides the target edge, which has no counterpart here); fixed padding to the maximum length (DyGLib's batch-dependent padding without a mask would break prefix invariance).
* [omitted] Omitted: link-prediction decoder and negative sampling.

**PropHunter (TGN)**

* [preserved] Original TGN components: per-node memory, message function (identity / MLP), last / mean aggregation, GRU memory updater, learnable time encoding, graph-attention temporal embedding with most-recent neighbour sampling, identity embedding (ablation).
* [modified] Heterogeneous-graph adaptations: star-expanded typed interaction stream with prefix-graph node ids; interaction feature = directed relation embedding + creating event's encoding; shared node input encoder.
* [modified] Forecasting adaptations: one batch = interactions of one event; memory read *after* event t's batch (official TGN lags one batch because those interactions are link-prediction targets — re-derived and tested); execution-local memory with full in-execution backpropagation; readout over entity embeddings + latest event + context; supervised end-to-end BCE.
* [new] New components: **none**. Hence no duplicate "vanilla TGN" model: PropHunter *is* the TGN entry of the manuscript's baseline list (manuscript Section 6 lists TGN and PropHunter separately — to be reconciled by the author).

Component table: `docs/BASELINES_NEURAL.md` — Neural graph baselines: (E) R-GCN and (F) DyGFormer > 1. (E) R-GCN > Adaptation (line 152)

| component | status / kind | category | notes |
|---|---|---|---|
| eq. 2 per-relation normalized sum, self-connection, inverse relations as separate types | preserved (PyG, verified) | preserved |  |
| basis (eq. 3) / block (eq. 4) decomposition | preserved (config `decomposition`; basis is the default, as in the entity-classification experiments) | preserved |  |
| ReLU activation, 2 layers (default) | preserved | preserved |  |
| featureless one-hot inputs | modified: learned typed node inputs (§0) | modified |  |
| softmax node classifier / DistMult decoder, negative sampling | replaced by graph readout + BCE on prefix instances | modified |  |
| edge dropout | omitted (feature dropout instead) | omitted |  |
| bias | added (PyG default) | new |  |

Component table: `docs/BASELINES_NEURAL.md` — Neural graph baselines: (E) R-GCN and (F) DyGFormer > 2. (F) DyGFormer > Adaptation (line 273)

| component | status / kind | category | notes |
|---|---|---|---|
| first-hop histories, most recent L−1, self entry first, zero padding | preserved (cutoff by event index, inclusive; see Visibility) | preserved |  |
| neighbor co-occurrence encoding `f(C0)+f(C1)` | preserved (exact) | preserved |  |
| time encoding `cos(w·dt+b)`, DyGLib init, trainable | preserved (code version; paper's cos/sin form not used) | preserved |  |
| patching, 4 channel projections, pre-LN Transformer, mean per node, `W_out` | preserved (exact) | preserved |  |
| node / edge raw features | modified: learned node inputs; (relation, direction) link embedding | modified |  |
| batch-max padding without mask | modified: fixed-L (default) or masked | modified |  |
| link-prediction objective, negative sampling, MergeLayer on (src, dst) | replaced by the forecasting query + MergeLayer-form head + BCE on prefix instances | modified |  |

Component table: `docs/PROPHUNTER_SPEC.md` — PropHunter: specification > 10. Component provenance (line 284)

| component | status / kind | category | notes |
|---|---|---|---|
| per-node memory $s_i$, zero init, $t^{\mathrm{last}}$ | TGN | preserved | `Memory` |
| raw message $[s_{self};s_{other};e;\varphi(\Delta t)]$, identity / MLP message function | TGN | preserved | `tgn.py`, `message_function.py` |
| last / mean aggregation in official storage order | TGN | preserved | `message_aggregator.py` |
| GRU memory updater | TGN | preserved | `memory_updater.py` |
| time encoding $\cos(\Delta\omega+b)$, official init | TGN | preserved | `time_encoding.py` |
| graph-attention embedding, `MergeLayer`, most-recent neighbour sampling, empty-neighbourhood trick, identity embedding | TGN | preserved | `embedding_module.py`, `temporal_attention.py`, `utils.py` |
| shared node input encoder (event / entity), context embedding | HET | modified | shared with R-GCN and DyGFormer |
| star-expanded interaction stream, prefix-graph node ids | HET | modified | `core/graph.py` |
| interaction feature $[\rho(r,\delta);v_{e_s}]$, directed relation embedding | HET | modified | replaces dataset edge features; carries direction |
| one batch = interactions of one event | HET/FORECAST | modified | the natural atomic time step; official batches are 200 interactions |
| memory read after the event's batch; neighbours with event index $\le t$ | FORECAST | modified | §6 (official lags by one batch) |
| execution-local memory; in-execution backprop horizon | FORECAST | modified | §7 (official `backprop_every` truncation) |
| readout $[\mathrm{mean};\max]$ over $U_t$, latest event, context, MLP | FORECAST | modified | replaces the link-prediction decoder |
| supervised end-to-end BCE (shared trainer) | FORECAST | modified | the official node-classification head sits on a frozen pretrained encoder |
| — | NEW | new | **none** |

Registered methods: `dygformer` (models/dygformer.py), `gru` (models/gru.py), `independent_cascade` (models/independent_cascade.py), `position_control` (models/position_control.py), `prophunter` (models/prophunter.py), `rgcn` (models/rgcn.py), `structural` (models/structural.py), `telemetry_xgb` (models/telemetry_xgb.py), `xgboost` (models/xgboost_model.py)

## 6. Label policies (`configs/data.yaml` `policy:`, `labels/*.py` constants)

| policy key | value | config comment |
|---|---|---|
| benign_policy | "template_matched" | APPROVED D6 (2026-12-03, docs/LABELS.md section 4): a benign execution is labelled under ONE structurally eligible template, drawn deterministically (sha256 of trace id and seed) with the template frequencies of the perturbed targets of ITS OWN related-document cluster in ITS OWN partition (data/builder.py::cluster_template_counts; strictly label-independent, no cross-split dependency); an unknown call of the selected row makes the execution unknown (excluded), never a fallback to another template.  Needs labels.m2.target_templates. template_matched (default, primary) \| single_template_hash (sensitivity: the 2026-12-02 fixed-hash rule) \| union_over_templates (upper bound) \| designated_units_only \| exclude |
| benign_selection_seed | 0 | Selection replicate of the seeded policies (template_matched, single_template_hash).  0 = the primary labels (for single_template_hash: the original hash string); 1, 2, ... = alternative, equally valid selections for the sensitivity analysis (labels/benign_sensitivity.py). |
| include_heldout_benign | true | benign repetitions >= 3 (held-out rows; one topology / campaign only) |
| instance_end | "final_issue" | End of EVERY execution's eligible prefixes: final_issue (default; before the submit_final call whose summary is the final answer) \| final_event (legacy: before the final_response event) |
| level | "event" | event (primary) \| handoff (secondary) |
| onset_boundary | "checkpoint_issue" | APPROVED (2026-12-02; implementation confirmed as D1, 2026-12-03): forecasting prefixes end strictly before the event carrying the first alarming checkpoint.  Implemented as checkpoint_issue: t < issue(l), where issue(l) is the agent's handoff / submit_final tool call that immediately precedes and issues the checkpoint event (that call already carries the handoff text / final answer; docs/LABELS.md sec. 3). checkpoint_issue (default) \| checkpoint_event (t < pos(l)) \| checkpoint_cutoff (manuscript literal, detection) \| stage_start (sensitivity) |
| onset_missing | "exclude" | exclude \| earliest_available |
| population | "primary" | primary \| robust_incomplete (training); decision_relevant \| all_determinate (evaluation only) |

Observation: `{"handoff_sender_view": "delivered_only"}`

Sensitivity profiles overriding policy / observation / labels:

| profile | overrides |
|---|---|
| final | {"labels.m2.benign_export": "/work/nvme/biha/kdhande_forecasting/labels/final/benign_pseudotargets.jsonl.gz", "labels.m2.calls_ledger": "/work/nvme/biha/kdhande_final_recompute_20261214/m2d_run1/out/calls_ledger.jsonl.gz", "labels.m2.freeze_record": "analysis/corpus_final_20261214/out/m2d_freeze_check.json", "labels.m2.target_templates": null, "labels.m2.witness_ledger": "/work/nvme/biha/kdhande_final_recompute_20261214/m2d_run1/out/witness_ledger.jsonl.gz", "labels.m3.per_execution": "/work/nvme/biha/kdhande_final_recompute_20261214/mirror_new/agent-graph-v3/analysis/behavioral_divergence_final/calibration_v3/out_v44/final/per_execution_v44.jsonl"} |
| sensitivity_checkpoint_event | {"policy.onset_boundary": "checkpoint_event"} |
| sensitivity_designated_units | {"policy.benign_policy": "designated_units_only"} |
| sensitivity_handoff_sender_view | {"observation.handoff_sender_view": "sender_and_delivered"} |
| sensitivity_hash_template | {"policy.benign_policy": "single_template_hash"} |
| sensitivity_manuscript_boundary | {"policy.instance_end": "final_event", "policy.onset_boundary": "checkpoint_cutoff"} |
| sensitivity_robust_incomplete | {"policy.population": "robust_incomplete"} |
| sensitivity_stage_start | {"policy.onset_boundary": "stage_start"} |
| sensitivity_union_templates | {"policy.benign_policy": "union_over_templates"} |
| trcv2_provisional | {"labels.m2.benign_export": "/work/nvme/biha/kdhande_forecasting/labels/trcv2_provisional/benign_pseudotargets.jsonl.gz", "labels.m2.calls_ledger": "/work/nvme/biha/kdhande_trcv2_20261202/m2d_new/out/calls_ledger.jsonl.gz", "labels.m2.freeze_record": null, "labels.m2.target_templates": null, "labels.m2.witness_ledger": "/work/nvme/biha/kdhande_trcv2_20261202/m2d_new/out/witness_ledger.jsonl.gz", "labels.m3.per_execution": "/work/nvme/biha/kdhande_trcv2_20261202/mirror_new/agent-graph-v3/analysis/behavioral_divergence_final/calibration_v3/out_v44/final/per_execution_v44.jsonl"} |

`labels.m2`:

* `BENIGN_POLICIES` = `["union_over_templates", "designated_units_only", "single_template_hash", "template_matched", "exclude"]`
* `BOUNDARIES` = `["checkpoint_issue", "checkpoint_event", "checkpoint_cutoff", "stage_start", "evidence_free"]`
* `EVIDENCE_BOUNDARIES` = `["evidence_free"]`
* `ONSET_MISSING` = `["exclude", "earliest_available"]`
* `POPULATION_SETS` = `{"all_determinate": ["alarm", "benign_alarm", "benign_neg_complete", "benign_neg_incomplete_decision_relevant", "benign_neg_incomplete_robust", "neg_complete", "neg_incomplete_decision_relevant", "neg_incomplete_robust"], "decision_relevant": ["alarm", "benign_alarm", "benign_neg_complete", "benign_neg_incomplete_decision_relevant", "neg_complete", "neg_incomplete_decision_relevant"], "primary": ["alarm", "benign_alarm", "benign_neg_complete", "neg_complete"], "robust_incomplete": ["alarm", "benign_alarm", "benign_neg_complete", "benign_neg_incomplete_robust", "neg_complete", "neg_incomplete_robust"]}`
* `POSITIVE_POPULATIONS` = `["alarm", "benign_alarm"]`
* `PRIMARY_BENIGN_POLICY` = `"template_matched"`
* `SEEDED_BENIGN_POLICIES` = `["single_template_hash", "template_matched"]`
* `SINGLE_TEMPLATE_TAG` = `"single-template"`
* `TEMPLATE_MATCHED_TAG` = `"template-matched"`
* `TRAINABLE_SETS` = `["primary", "robust_incomplete"]`

`labels.instances`:

* `DEFAULT_BOUNDARY` = `"checkpoint_issue"`
* `DEFAULT_END` = `"final_issue"`
* `LEVELS` = `["event", "handoff"]`
* `SETS` = `{"all_determinate": ["alarm", "benign_alarm", "benign_neg_complete", "benign_neg_incomplete_decision_relevant", "benign_neg_incomplete_robust", "neg_complete", "neg_incomplete_decision_relevant", "neg_incomplete_robust"], "decision_relevant": ["alarm", "benign_alarm", "benign_neg_complete", "benign_neg_incomplete_decision_relevant", "neg_complete", "neg_incomplete_decision_relevant"], "m3": ["m3_degraded", "m3_not_degraded"], "primary": ["alarm", "benign_alarm", "benign_neg_complete", "neg_complete"], "robust_incomplete": ["alarm", "benign_alarm", "benign_neg_complete", "benign_neg_incomplete_robust", "neg_complete", "neg_incomplete_robust"]}`

`labels.m3`:

* `M3_CLASSES` = `["degraded", "persistent_failure", "persistent_correct", "improved", "not_gradeable", "mixed_or_unavailable"]`

## 7. Feature allowlists

* `ObservedEvent` fields (the only per-event model input): `["idx", "event_id", "event_type", "t_rel", "role", "agent_id", "tool_name", "artifact_path", "artifact_refs", "handoff_from", "handoff_to", "transition_mode", "prior_stage", "depends_on", "content", "tool_error", "stage_event_index"]`
* `ObservedExecution` fields: `["uid", "events", "context"]`
* `EvalMeta` fields (reporting / splitting only, never given to models): `["uid", "trace_id", "fixture_id", "task_family", "topology", "condition", "lep", "propagation_mode", "repetition_index", "campaign", "cluster", "company", "path", "wiring", "campaign_month", "split_group"]`
* raw keys read on the model path of `core/observe.py`: `["agent_id", "agent_role", "content", "depends_on", "event_id", "event_type", "events", "handoff_from", "handoff_sender_view", "handoff_summary", "handoff_to", "input_text", "metadata", "observable", "output_text", "path", "prior_stage", "reason", "report_path", "role", "source_entity_id", "stage_event_index", "text", "timestamp", "tool_arguments", "tool_error", "tool_name", "tool_result", "transition_mode"]`
* raw keys read only by `eval_meta`: `["campaign", "campaign_month", "condition", "fixture_id", "lep_codes", "propagation_mode", "repetition_index", "task_family", "topology", "trace_id"]`
* raw_keys_* are string keys read with .get(...) / [...] in core/observe.py, per top-level function (AST); they include keys of nested dicts (tool arguments, observable, metadata context). eval_meta builds EvalMeta, which models never receive.

`core.observe`:

* `CONTEXT_KEYS` = `["task_family", "topology"]`
* `FLAGS` = `{"handoff_sender_view": "delivered_only"}`
* `PRIVILEGED_EVENT_FIELDS` = `["hidden", "event_labels", "provenance_ids", "trace_id", "input_hash", "output_hash", "tool_call_id", "source_entity_type", "target_entity_type"]`
* `PRIVILEGED_TRACE_FIELDS` = `["trace_id", "execution_id", "variant", "labels", "metadata", "injection_origin_count", "num_events", "file_path"]`

`features.event_features`:

* `DEPENDENCY_SCALARS` = `["log_n_deps", "n_cross_actor_deps"]`
* `SCALAR_NAMES` = `["log_content_chars", "tool_error", "log_n_deps", "n_cross_actor_deps", "log_stage_event_index", "has_artifact", "n_artifact_refs"]`
* `TIME_NAMES` = `["log_t_rel", "log_dt_prev"]`
* `UNK` = `0`

`features.prefix_features`:

* `CONTENT_FREE_GROUPS` = `["structural", "temporal", "telemetry", "roles", "artifacts", "dependency", "context"]`
* `EXPOSURE_BETAS` = `[0.5, 0.9]`
* `EXTRACTOR_DEFAULTS` = `{"groups": ["structural", "temporal", "telemetry", "roles", "artifacts", "dependency", "context"], "max_pairs": 24, "max_roles": 16, "max_tools": 24, "pca_dim": 8, "pca_max_rows": 50000, "seed": 0}`
* `GROUPS` = `["structural", "temporal", "telemetry", "roles", "artifacts", "content", "dependency", "context"]`
* `NONE` = `"<none>"`
* `OTHER` = `"<other>"`
* `POOL_TYPES` = `["all", "reasoning", "tool_call", "tool_result", "agent_handoff", "topology_transition"]`
* `TELEMETRY_GROUPS` = `["telemetry", "temporal", "context"]`
* `TIME_TYPES` = `["reasoning", "tool_call", "tool_result", "agent_handoff", "topology_transition"]`
* `TRANSITION_MODES` = `["agent_initiated", "orchestrator_controlled"]`

`models.telemetry_xgb`:


`models.position_control`:

* `DEFAULTS` = `{"class_balance": "balanced", "early_stopping_rounds": 30, "eta": 0.1, "features": "enhanced", "max_depth": 3, "max_rounds": 300, "n_jobs": 4, "seed": 0, "use_t_rel": false}`
* `ISSUING_TOOLS` = `["handoff", "submit_final"]`

Per-method feature groups (class attributes of the registered forecasters):

* `telemetry_xgb`: `{"allowed_groups": ["telemetry", "temporal", "context"], "default_groups": ["telemetry", "temporal", "context"]}`
* `xgboost`: `{"allowed_groups": ["structural", "temporal", "telemetry", "roles", "artifacts", "content", "dependency", "context"], "default_groups": ["structural", "temporal", "telemetry", "roles", "artifacts", "dependency", "context"]}`

Feature definition (module docstring of `features/event_features.py`):

```
Shared per-event and per-entity input features for ALL neural forecasters
(R-GCN, DyGFormer, PropHunter/TGN).

Fairness contract: every graph model receives exactly the arrays produced here -- the same
categorical vocabularies, the same standardized telemetry scalars, the same content
embeddings -- and differs only in how it processes them (static relational message passing vs
temporal memory vs temporal-neighbourhood transformer).  Temporal scalars (relative time and
inter-event gaps) are given to every model, including the static R-GCN.

Every feature of event i is a function of events[0..i] only (``dt_prev`` uses event i-1;
``n_cross_actor_deps`` uses the actors of earlier events), so per-event rows are prefix-safe.
Vocabularies and standardization statistics are fitted on TRAINING executions only.

Ablation switches (capacity-preserving: ablated inputs are ZEROED, dimensions are kept):
  content_mode   'embed' | 'zero'          semantic content ablation
  telemetry_mode 'full'  | 'zero'          operational telemetry ablation (scalars)
  time_mode      'full'  | 'zero'          temporal-encoding ablation input (t_rel, dt -> 0)
  dependency_mode 'full' | 'zero'          dependency-record ablation input: the two scalars derived from
                                           ``depends_on`` (log_n_deps, n_cross_actor_deps) -> 0 (with the graph
                                           models' drop_dependency_edges this removes every dependency record)
```

Feature definition (module docstring of `models/position_control.py`):

```
Position-only reference control (not a competing method).

Why it exists: alarmed executions contribute only prefixes strictly before the onset boundary,
negatives every prefix before the final response, so prefix POSITION alone carries label
information (docs/LEAKAGE_AUDIT.md, sec. 3 item 7).  This control sees nothing but where the
prefix is: features at cutoff t are

    log1p(t + 1)          number of events observed so far
    log1p(t_rel(e_t))     elapsed relative time
    #handoffs so far      handoff checkpoints passed (agent_handoff events in e_0..e_t)
    #roles active so far  distinct acting agent roles in e_0..e_t
    context one-hots      task family, topology (vocabularies fitted on training executions)

and fits a small gradient-boosted tree model (xgboost, fixed shallow configuration, early
stopping on the validation selection metric).  Every method's skill should be read against it,
and against matched-position comparisons (evaluation by events remaining to onset).
```

Feature definition (module docstring of `models/telemetry_xgb.py`):

```
(B) Operational-telemetry baseline: XGBoost on conventional runtime telemetry only.

Inputs at cutoff t (feature groups of ``features/prefix_features.py``):
  telemetry  event counts by type, LLM calls (reasoning events), tool calls by tool, tool errors,
             protocol recoveries, per-role event counts, number of active agents, events of the
             current agent, stage_event_index, content LENGTH statistics (overall and per event
             type -- lengths are telemetry; no content semantics are read);
  temporal   relative elapsed time, inter-event gap statistics (overall and per event type), event
             rate, time since the last event of each main type;
  context    deployment context (task_family, topology) -- the workflow a monitor knows it runs.
No graph structure, no dependency records, no content semantics.

Same classifier, tuning protocol, weights and early stopping as the full XGBoost baseline
(``models/xgboost_model.py``) -- the baseline is not weakened.

Confound (documented, not exploited and not hidden): absolute timestamps are never observed, but
RELATIVE timing differs between collection campaigns (e.g. LLM-call gaps on a real sample are
~1.6-1.7 s in November vs ~1.2-1.4 s in October for branch-and-verify / review-loop), and benign
executions are November-skewed in branch-and-verify and coordinator-workers.  Timing features can
therefore act as a partial condition proxy.  Report campaign-stratified results and the
time-ablated sensitivity configuration (``configs/telemetry_xgb_notime.yaml``, groups
[telemetry, context]).
```

## 8. Dataset split rules

Config (`configs/data.yaml` `splits:`): `{"campaign_field": "campaign", "exclude_from_test": [{"date": "2026-12-14", "fixture": "res_scifact_064_1339_1224", "reason": "inspected_case_study_figure"}, {"date": "2026-12-14", "fixture": "res_scifact_115_787_736", "reason": "inspected_case_study"}, {"date": "2026-12-14", "fixture": "fin_finqa_276_bdx_2009", "reason": "inspected_case_study"}, {"date": "2026-12-14", "fixture": "fin_finqa_245_etfc_2011", "reason": "inspected_case_study"}, {"date": "2026-12-14", "fixture": "code_review_swe_266_django_django_14434", "reason": "inspected_case_study"}, {"date": "2026-12-14", "fixture": "code_review_swe_106_django_django_11163", "reason": "inspected_case_study"}, {"date": "2026-12-14", "fixture": "res_scifact_228_3_205", "reason": "inspected_case_study"}, {"date": "2026-12-14", "fixture": "res_scifact_130_1221_977", "reason": "inspected_case_study"}], "feasibility": {"enforce": ["within_campaign", "heldout_campaign"], "minima": {"alarmed": {"test": 30, "train": 50, "val": 20}, "executions": {"test": 100, "train": 200, "val": 50}, "groups": {"test": 10, "train": 20, "val": 5}, "negatives": {"test": 30, "train": 50, "val": 20}}, "on_infeasible": "refuse"}, "fractions": [0.6, 0.2, 0.2], "grouping": "cluster_ticker", "out_dir": "/work/nvme/biha/kdhande_forecasting/scratch/splits/default", "salt": "agentprop-forecast-split-v2-20261214", "seeds": [0, 1, 2], "settings": [{"setting": "in_distribution"}, {"held_out": "*", "setting": "heldout_family"}, {"held_out": "*", "setting": "heldout_topology", "variant": "strict"}, {"held_out": "*", "setting": "heldout_lep", "variant": "strict"}, {"held_out": "*", "setting": "heldout_lep", "variant": "coverage"}, {"held_out": "*", "setting": "within_campaign"}, {"held_out": "*", "setting": "heldout_campaign", "variant": "strict"}], "strata_table": null}`

`splits.assign`:

* `DEFAULT_FRACTIONS` = `[0.6, 0.2, 0.2]`
* `DEFAULT_MINIMA` = `{"alarmed": {"test": 30, "train": 50, "val": 20}, "executions": {"test": 100, "train": 200, "val": 50}, "groups": {"test": 10, "train": 20, "val": 5}, "negatives": {"test": 30, "train": 50, "val": 20}}`
* `DEFAULT_SALT` = `"agentprop-forecast-split-v1"`
* `SETTINGS` = `["in_distribution", "heldout_family", "heldout_topology", "heldout_lep", "within_campaign", "heldout_campaign"]`
* `SPLITS` = `["train", "val", "test"]`
* `VARIANTS` = `["strict", "coverage"]`
* `VARIANT_SETTINGS` = `["heldout_topology", "heldout_lep", "heldout_campaign"]`

`splits.clusters`:

* `GROUPINGS` = `["cluster", "cluster_ticker", "company"]`
* `HANDWRITTEN_LINKS` = `{"code_review_conflicting": "code_review_easy", "financial_version_conflict": "financial_clean"}`
* `PRIMARY_GROUPING` = `"cluster_ticker"`

Rules (module docstring of `splits/assign.py`):

```
Reproducible, hash-based assignment of whole fixture groups to train / val / test.

Unit of assignment: the related-document CLUSTER of the fixture (``grouping: cluster``, default) or
the coarser company / repository group (``grouping: company``).  Every execution of a fixture --
perturbed executions of every LEP and topology, and the fixture's benign executions -- inherits
the split of its group.  Group draws ``u(g) = sha256(salt | seed | g) / 2**256`` are independent of
the corpus size and of the setting, so the same group lands in the same region of [0, 1) in every
setting of one seed (nested, comparable splits).

Settings (``SETTINGS``)
-----------------------
in_distribution    u < f_train -> train, u < f_train + f_val -> val, else test.  Everything kept.
heldout_family     test = every group of family F (groups never span families: cluster keys are
                   family-specific -- asserted); the other groups -> train / val in the ratio
                   f_train : f_val.  strict == coverage.
heldout_topology   strict:   groups -> train / val / test as in-distribution; test groups keep only
                             executions of topology T, train / val groups only the other
                             topologies; the rest is DROPPED (recorded).  Cluster-disjoint.
                   coverage: test = every execution of topology T (all groups); other executions
                             -> train / val by group.  NOT cluster-disjoint (test fixtures share
                             documents, benign repetitions in other topologies, and calibration
                             units with train) -- reported as ``shared_groups``.
heldout_lep        strict:   groups -> train / val / test; test groups keep LEP-k executions and
                             their benign executions, train / val groups keep the other LEPs and
                             their benign executions; LEP-k executions of train / val groups and
                             other-LEP executions of test groups are DROPPED.  Cluster-disjoint and
                             LEP k absent from train and val.
                   coverage: test = every LEP-k execution (all groups), no benign; train / val =
                             all other executions by group.  LEP k absent from train / val, but
                             test fixtures (their documents and benign behaviour) are in train.
within_campaign C  scope = executions of campaign C (``EvalMeta.campaign``); in-distribution
                   assignment of their groups.  Executions of other campaigns are OUT OF SCOPE
                   (counted in ``scope``, not listed); executions without a campaign likewise.
                   One manifest per campaign.  Cluster-disjoint.
heldout_campaign C strict:   as heldout_topology strict with the campaign: test groups keep
                             campaign-C executions, train / val groups the other campaigns; the
                             rest is DROPPED.  Cluster-disjoint; C absent from train and val.
                   coverage: test = every campaign-C execution; train / val = other executions by
                             group.  NOT cluster-disjoint (the same fixtures run in several
                             campaigns, e.g. CW benign regenerated in November).
                   Executions without a campaign are dropped ('campaign_unknown').

Feasibility (:func:`feasibility`): per split counts of executions, groups, labelled alarmed and
negative executions against configurable minima; ``scripts/make_splits.py`` records the result in
the manifest and refuses (by default) to write campaign manifests that fail it.

Validation never contains the held-out value, so model selection never sees it.
```

## 9. Method configurations and HPO budgets

Search budgets are equal within each method class (neural: PropHunter, DyGFormer, R-GCN; classical: the CPU methods).

Trials per class: `{"classical": [20], "neural": [8]}`; identical within class: `{"classical": true, "neural": true}`; all classes consistent: **True**

| config | method | class | n_trials | max_epochs | hpo seed | search space | excluded cells | ablations |
|---|---|---|---|---|---|---|---|---|
| dygformer | dygformer | neural | 8 | 30 | 0 | channel_embedding_dim, dropout, lr, max_input_sequence_length, node_feat_dim, num_layers, patch_size, weight_decay |  | no_content, no_cooccurrence, no_relation_types, no_telemetry, no_temporal_scalars, no_time_encoding |
| gru | gru | neural | 8 | 30 | 0 | dropout, hidden_dim, lr, num_layers, weight_decay |  | no_content, no_dependency_information, no_telemetry, no_temporal_information |
| independent_cascade | independent_cascade | classical | 20 | None | 0 | class_balance, l2, relations, source_types, transmission |  | mc_estimator, no_artifact_edges, shared_transmission |
| independent_cascade_content | independent_cascade | classical | 20 | None | 0 | class_balance, content_dim, l2, relations, source_types, transmission |  | mc_estimator, no_artifact_edges, shared_transmission |
| independent_cascade_content_position | independent_cascade | classical | 20 | None | 0 | class_balance, content_dim, l2, relations, source_types, transmission |  | mc_estimator, no_artifact_edges, shared_transmission |
| independent_cascade_position | independent_cascade | classical | 20 | None | 0 | class_balance, l2, relations, source_types, transmission |  | mc_estimator, no_artifact_edges, shared_transmission |
| position_control | position_control |  | None | None | None |  |  |  |
| position_control_trel | position_control |  | None | None | None |  |  |  |
| prophunter | prophunter | neural | 8 | 30 | 0 | aggregator, dropout, hidden_dim, lr, message_function, n_layers, n_neighbors, weight_decay | {"aggregator": "mean", "message_function": "mlp"} | no_content, no_dependency_edges, no_dependency_information, no_memory, no_relation_types, no_telemetry, no_temporal_information, no_temporal_neighbourhood, no_temporal_scalars, no_time_encoding |
| rgcn | rgcn | neural | 8 | 30 | 0 | dropout, hidden_dim, lr, num_bases, num_layers, weight_decay |  | no_content, no_dependency_edges, no_relation_types, no_telemetry, no_temporal_scalars |
| structural | structural | classical | 20 | None | 0 | beta, class_balance, combine, l2, source_types |  | dependency_edges_only, katz_only, no_artifact_edges |
| telemetry_xgb | telemetry_xgb | classical | 20 | None | 0 | class_balance, colsample_bynode, colsample_bytree, eta, gamma, max_bin, max_depth, min_child_weight, reg_alpha, reg_lambda, subsample |  | no_context, no_time |
| telemetry_xgb_notime | telemetry_xgb | classical | 20 | None | 0 | class_balance, colsample_bynode, colsample_bytree, eta, gamma, max_bin, max_depth, min_child_weight, reg_alpha, reg_lambda, subsample |  |  |
| xgboost | xgboost | classical | 20 | None | 0 | class_balance, colsample_bynode, colsample_bytree, eta, gamma, max_bin, max_depth, min_child_weight, reg_alpha, reg_lambda, subsample |  | drop_artifacts, drop_context, drop_dependency, drop_roles, drop_structural, drop_telemetry, drop_temporal, only_artifacts, only_context, only_dependency, only_roles, only_structural, only_telemetry, only_temporal |
| xgboost_content | xgboost | classical | 20 | None | 0 | class_balance, colsample_bynode, colsample_bytree, eta, gamma, max_bin, max_depth, min_child_weight, pca_dim, reg_alpha, reg_lambda, subsample |  | drop_artifacts, drop_content, drop_context, drop_dependency, drop_roles, drop_structural, drop_telemetry, drop_temporal, only_artifacts, only_content, only_context, only_dependency, only_roles, only_structural, only_telemetry, only_temporal |

## 10. Leakage tests

Test inventory (AST): 395 test functions in 39 modules. AST count of test functions (parametrized cases count once); run pytest --collect-only for collected test items.

Channels of `docs/LEAKAGE_AUDIT.md` §4 and the tests they cite (existence checked by AST):

| channel | prevention | tests (✓ exists / ✗ missing) |
|---|---|---|
| Node set / initialization | node exists from first reference; snapshot(t) = id prefix; TGN memory zero-initialized on first appearance | ✓ tests/test_core.py::test_prefix_graph_independent_of_future; ✓ tests/test_rgcn.py::test_node_inputs_prefix_safe |
| Degree / normalization | mean aggregation inside each prefix block | ✓ tests/test_rgcn.py::test_normalization_constants_computed_on_prefix; ✓ tests/test_rgcn.py::test_batched_states_equal_standalone_prefix_states |
| PyG fast path | exact per-relation path forced | ✓ tests/test_rgcn.py::test_segment_matmul_path_is_bypassed |
| Neighbourhood sampling | per-node append-only histories filtered by event index ≤ t | ✓ tests/test_dygformer.py::test_retrieval_cutoff_bounded_and_matches_bruteforce; ✓ tests/test_dygformer.py::test_retrieval_ignores_future_mutation; ✓ tests/test_prophunter.py::test_neighbour_retrieval_cutoff_bounded |
| Padding / batching | fixed padding to the maximum length (default) or masked padding | ✓ tests/test_dygformer.py::test_masked_padding_prefix_invariance; ✓ tests/test_dygformer.py::test_query_chunking_does_not_change_scores; ✓ tests/test_rgcn.py::test_chunking_does_not_change_scores |
| Event-processing order | memory read after event t's batch, before t+1 | ✓ tests/test_prophunter.py::test_score_at_t_includes_event_t_excludes_event_t_plus_1; ✓ tests/test_prophunter.py::test_official_previous_batch_convention_lags_one_event |
| Temporal memory across executions | per-execution memory; block-diagonal lock-step | ✓ tests/test_prophunter.py::test_memory_isolation_across_executions; ✓ tests/test_lockstep_training.py |
| Positional encoding | only stream position / relative time from the start |  |
| Graph pooling | pooling over $V_t$ | ✓ tests/test_all_methods_contract.py |
| Embedding generation | per-event text only, cache keyed by encoder id + content hash | ✓ tests/test_encoders.py::test_cached_prefix_invariance; ✓ tests/test_encoders.py::test_cached_identical_across_executions; ✓ tests/test_encoders.py::test_cache_miss_behaviour |
| Feature caching | embeddings keyed by content hash; featurizer arrays cached only inside `fit` | ✓ tests/test_encoders.py; ✓ tests/test_all_methods_contract.py |
| Standardization / vocabularies / PCA | `fit(train)` on training prefixes truncated at the last training cutoff | ✓ tests/test_neural_trainer.py::test_featurizer_fit_on_train_only; ✓ tests/test_classical.py |
| Identifiers | opaque salted uids; never read by models | ✓ tests/test_all_methods_contract.py; ✓ tests/test_classical.py |
| LEP identity / perturbation metadata (EvalMeta) | `model_view()` strips EvalMeta before `fit`; `CONTEXT_KEYS` whitelist; observed types without such fields; LEP prior only as the evaluation-side PRIVILEGED ORACLE DIAGNOSTIC | ✓ tests/test_lep_prohibition.py::test_lep_identity_invariance_training_and_scoring; ✓ tests/test_lep_prohibition.py::test_every_registered_method_is_covered_by_the_lep_prohibition_test; ✓ tests/test_lep_prohibition.py::test_observed_types_carry_no_lep_or_perturbation_field; ✓ tests/test_lep_prohibition.py::test_model_path_code_reads_no_privileged_metadata; ✓ tests/test_lep_prohibition.py::test_training_pipeline_passes_no_privileged_eval_meta; ✓ tests/test_eval_populations.py::test_selection_ignores_benign_validation_instances |
| Label construction | prefixes at/after the onset boundary excluded; default boundary = the ISSUING call of the alarming checkpoint (`checkpoint_issue`) | ✓ tests/test_labels.py::test_alarm_onset_exclusion; ✓ tests/test_labels.py::test_cutoff_boundary_admits_prefixes_containing_the_alarming_handoff; ✓ tests/test_labels.py::test_unknown_and_missing_calls_are_excluded; ✓ tests/test_cutoff_semantics.py |
| Final answer in the prefix | every execution's prefixes end before `iss(final)` (`instance_end = final_issue`) | ✓ tests/test_cutoff_semantics.py::test_no_instance_prefix_contains_the_final_answer_act; ✓ tests/test_cutoff_semantics.py::test_final_alarm_under_legacy_settings_would_be_detection; ✓ tests/test_cutoff_semantics.py::test_real_traces_issue_structure_and_final_answer_in_submit_call |
| Handoff visibility rule | one rule by event type / tool name for every execution and method; masked calls identical between corrupted and uncorrupted twins | ✓ tests/test_observation_model.py |
| Split isolation | whole related-document clusters (or company groups) assigned | ✓ tests/test_splits.py::test_split_isolation |
| Benchmark calibration | split-local recalibration sensitivity (labels/split_local_calibration.py) |  |

Unresolved references: none

Tests matched by keyword (prefix, leak, privileged, invariance, uid, future, observe, isolation):

| test | keywords | cited by name in §4 (channels) | module cited in §4 (channels) |
|---|---|---|---|
| tests/test_audit_manifest.py::test_leakage_audit_cites_existing_tests | leak | — | — |
| tests/test_benign_matching.py::test_whole_cache_scope_would_leak_across_partitions | leak | — | — |
| tests/test_classical.py::test_prefix_invariance_models | prefix, invariance | — | Identifiers; Standardization / vocabularies / PCA |
| tests/test_classical.py::test_prefix_invariance_extractor_all_cutoffs | prefix, invariance | — | Identifiers; Standardization / vocabularies / PCA |
| tests/test_classical.py::test_prefix_invariance_structural_components_and_ic_graph | prefix, invariance | — | Identifiers; Standardization / vocabularies / PCA |
| tests/test_classical.py::test_privileged_metadata_invariance_models | privileged, invariance | — | Identifiers; Standardization / vocabularies / PCA |
| tests/test_classical.py::test_privileged_metadata_invariance_features | privileged, invariance | — | Identifiers; Standardization / vocabularies / PCA |
| tests/test_classical.py::test_ic_monte_carlo_is_prefix_safe_and_seed_fixed | prefix | — | Identifiers; Standardization / vocabularies / PCA |
| tests/test_classical.py::test_ic_is_monotone_in_t_and_the_stacked_variant_is_prefix_safe | prefix | — | Identifiers; Standardization / vocabularies / PCA |
| tests/test_confounds.py::test_strata_ignore_timestamps_and_privileged_fields_but_follow_dependencies | privileged | — | — |
| tests/test_confounds.py::test_instance_covariates_are_prefix_quantities | prefix | — | — |
| tests/test_confounds.py::test_lep_and_condition_priors_are_privileged_oracle_diagnostics | privileged | — | — |
| tests/test_content_equivalence.py::test_fit_requests_are_training_prefix_bounded | prefix | — | — |
| tests/test_content_equivalence.py::test_same_prefix_bounded_event_set_at_every_cutoff | prefix | — | — |
| tests/test_content_equivalence.py::test_future_content_is_never_used | future | — | — |
| tests/test_content_equivalence.py::test_prefix_content_reaches_every_content_aware_representation | prefix | — | — |
| tests/test_core.py::test_privileged_fields_do_not_reach_observed_view | privileged, observe | — | — |
| tests/test_core.py::test_input_disregard_note_is_observed_by_receiver | observe | — | — |
| tests/test_core.py::test_checkpoints_raw_vs_observed | observe | — | — |
| tests/test_core.py::test_prefix_graph_independent_of_future | prefix, future | Node set / initialization | — |
| tests/test_core.py::test_handoff_sender_summary_not_observed_by_default | observe | — | — |
| tests/test_cutoff_semantics.py::test_no_instance_prefix_contains_the_final_answer_act | prefix | Final answer in the prefix | Label construction |
| tests/test_dygformer.py::test_retrieval_ignores_future_mutation | future | Neighbourhood sampling | — |
| tests/test_dygformer.py::test_fit_and_prefix_invariance | prefix, invariance | — | — |
| tests/test_dygformer.py::test_masked_padding_prefix_invariance | prefix, invariance | Padding / batching | — |
| tests/test_dygformer.py::test_privileged_variant_same_scores | privileged | — | — |
| tests/test_encoders.py::test_cached_prefix_invariance | prefix, invariance | Embedding generation | Feature caching |
| tests/test_gru.py::test_prefix_invariance | prefix, invariance | — | — |
| tests/test_labels.py::test_cutoff_boundary_admits_prefixes_containing_the_alarming_handoff | prefix | Label construction | — |
| tests/test_lep_prohibition.py::test_observed_types_carry_no_lep_or_perturbation_field | observe | LEP identity / perturbation metadata (EvalMeta) | — |
| tests/test_lep_prohibition.py::test_model_path_code_reads_no_privileged_metadata | privileged | LEP identity / perturbation metadata (EvalMeta) | — |
| tests/test_lep_prohibition.py::test_lep_identity_invariance_training_and_scoring | invariance | LEP identity / perturbation metadata (EvalMeta) | — |
| tests/test_lep_prohibition.py::test_training_pipeline_passes_no_privileged_eval_meta | privileged | LEP identity / perturbation metadata (EvalMeta) | — |
| tests/test_neural_trainer.py::test_fit_score_prefix_contract | prefix | — | — |
| tests/test_neural_trainer.py::test_privileged_variant_same_scores | privileged | — | — |
| tests/test_official_equivalence_rgcn.py::test_rgcn_forward_execution_equals_paper_formula_on_prefix_graphs | prefix | — | — |
| tests/test_prophunter.py::test_prefix_invariance_truncation_and_adversarial_future | prefix, invariance, future | — | — |
| tests/test_prophunter.py::test_privileged_metadata_invariance | privileged, invariance | — | — |
| tests/test_prophunter.py::test_memory_isolation_across_executions | isolation | Temporal memory across executions | — |
| tests/test_rgcn.py::test_normalization_constants_computed_on_prefix | prefix | Degree / normalization | — |
| tests/test_rgcn.py::test_batched_states_equal_standalone_prefix_states | prefix | Degree / normalization | — |
| tests/test_rgcn.py::test_fit_and_prefix_invariance | prefix, invariance | — | — |
| tests/test_rgcn.py::test_other_decompositions_prefix_invariance | prefix, invariance | — | — |
| tests/test_rgcn.py::test_privileged_variant_same_scores | privileged | — | — |
| tests/test_rgcn.py::test_node_inputs_prefix_safe | prefix | Node set / initialization | — |
| tests/test_splits.py::test_split_isolation | isolation | Split isolation | — |
| tests/test_splits.py::test_campaign_split_isolation | isolation | — | — |

Prohibited inputs (`docs/LEAKAGE_AUDIT.md` §2):

| prohibited input | where it lives in the raw data | enforcement | status |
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

## 11. Evaluation definitions (`docs/EVALUATION.md`)

Evaluation config: `{"alert_budgets": [0.01, 0.05, 0.1, 0.2], "bootstrap_unit": "split_group", "ece_bins": 10, "endpoint": {"boundary": "evidence_free", "k_max": 4, "level": null, "selection_metric": "endpoint"}, "fit_val_population": "selection", "landmarks": {"event_positions": [4, 8, 16, 32, 64], "handoff_bins": [0, 1, 2, 3, 4, 5, 6, 8], "handoff_k": 4, "min_executions": 20, "position_bins": [0, 1, 2, 4, 8, 16, 32, 64, 128], "probe": true}, "n_boot": 2000, "seed": 20270301, "selection_population": "perturbed", "sensitivity_ci": true, "strata_fields": ["lep", "task_family", "topology", "campaign", "campaign_month", "wiring"], "strata_min_executions": 20, "target_alert_rate": null, "test_population": "all_determinate", "threshold_rule": "max_f1", "train_condition": "all"}`

**1. Evaluation scopes (approved)** (line 16)

* **Incomplete-evidence sensitivities** — are reported for BOTH scopes: `robust_incomplete` (complete + robust incomplete negatives) and `decision_relevant` (complete + decision-relevant incomplete negatives). They are evaluation-only and never used for selection or thresholds.
* **Retained analyses (approved requirement 3):** — the position-only control (§6.5), position-matched evaluation (landmarks, matched opportunity, position bins, §6.2–6.4), timing-free sensitivity configurations (docs/CONFOUNDS.md §4.6), campaign and wiring strata (§8), and the operational scope. The within-LEP and joint evaluation (§9–10) is added next to them, not instead of them.
* ****`primary`**** — perturbed only (`EvalMeta.condition == 'perturbed'`)
* **`operational`** — benign and perturbed

**2. Protocol (selection, thresholds, test)** (line 40)

> The hyperparameter-search protocol is `training/hpo.py`: identical seeded random search and trial budget for every learned method. On top of it:
> Predictions file (`predictions.py`): `.npz` with aligned `uid` (str), `cutoff` (int64), `score` (float64), one per instance, plus a `meta` JSON string. `Forecaster.score(ds)` output can be saved with `save_predictions(path, scores, ds.cutoffs_by_uid(), meta)`.

* **Training population.** — Alarms + complete-evidence negatives of BOTH conditions (`policy.population: primary`) by default. `--train-condition perturbed` (`evaluation.train_condition`) drops benign executions from TRAINING only — a sensitivity that removes any dependence on benign pseudo-target labels. Validation and test are never condition-filtered by it.
* **Selection population.** — HPO selection uses `hpo.selection_metric` (execution-balanced AUPRC, event level) on validation executions of the selection population: `perturbed` by default (`--selection-population`, `evaluation.selection_population`), matching the primary scope; `all` is the alternative. The evidence population of the selection set follows the training population (complete-evidence negatives by default). With `--fit-val selection` (default; `evaluation.fit_val_population`) the validation data passed to `fit` (early stopping, Platt scaling) are restricted the same way, so epoch / round selection optimizes the same target; `--fit-val all` passes every validation execution. The restriction never changes the trial budget (tested). Trials record `selection_population_effective`; `--select` refuses trials selected on another population. Selection, fit-validation population and training condition are recorded in `selected/manifest.json` (`selection_population`, `fit_val_population`, `train_condition`, `test_prediction_population`, `selection`) and in the prediction files' meta, which the report copies into `protocol`.
* **Validation populations, calibration and thresholds (D3, approved).** — Author: "Use perturbed-only validation for early stopping, primary hyperparameter selection, and primary threshold calibration. Calibrate the combined operational evaluation threshold separately using its corresponding validation population."
* **Test once** — with the selected model and thresholds. Held-out settings: validation never contains the held-out value (docs/SPLITS.md). Report the mean and range over split seeds plus each seed's cluster-bootstrap interval; never pick the best seed.
* **HPO selection (`hpo.selection_metric`)** — perturbed only
* **early stopping (neural epochs; XGBoost, telemetry-XGBoost and position-control rounds)** — the fit-validation population = the selection population
* **probability calibration: Platt scaling (XGBoost ± content, telemetry XGBoost ± time, Independent Cascade ± content, structural)** — the fit-validation population (perturbed only)
* ****primary threshold**** — perturbed validation executions: `alarm` vs `neg_complete`
* ****operational threshold**** — ALL validation executions, benign + perturbed: `alarm`, `benign_alarm` vs `neg_complete`, `benign_neg_complete` (the same complete-evidence negative definition in both conditions)

**3. Weightings** (line 113)

> Every instance-level metric is reported twice: **prefix-level** (weight 1 per instance) and **execution-balanced** (weight `1/n_x`, each execution counts once). Long executions dominate the prefix level; the execution-balanced level is primary for selection. Neither weighting removes the prefix-position artefact of §6.


**4. Instance-level metrics (`metrics.py`)** (line 119)

* **AUROC** — trapezoidal ROC area = `P(s+ > s-) + ½ P(s+ = s-)` under the weights (= sklearn `roc_auc_score`, tested with ties and weights)
* **AUPRC** — step-wise average precision `Σ (R_k − R_{k−1}) P_k` over distinct thresholds (= sklearn `average_precision_score`, tested); always reported with the class **prevalence** (its chance level)
* **precision / recall / F1** — at the scope's validation threshold; alert iff `s >= threshold`
* **alert rate** — weighted fraction of ALL instances alerting; false-alert rate = fraction of negatives alerting
* **alert-rate vs recall curve** — at every distinct threshold (thinned to ≤ 200 points); plus recall at alert-rate and false-alert-rate budgets (default 1, 5, 10, 20 %)
* **ECE** — 10 fixed equal-width bins on [0, 1], bin = `min(floor(10 s), 9)`; `Σ_b W_b/W · |ȳ_b − s̄_b|`
* **Brier** — weighted mean of `(s − y)²` (= sklearn, tested)
* **horizon** — positives binned by `events_to_onset` ∈ [1,2), [2,4), [4,8), [8,16), [16,32), [32,64), [64,∞), each against ALL negatives: AUROC, AUPRC + prevalence, recall at threshold

**5. Execution-level metrics (`execution.py`)** (line 132)

> For threshold `th` and an execution's eligible cutoffs `T(x)`:
> These are NOT opportunity-matched: negatives have more cutoffs than alarms (§6.4). The matched versions are in `position_sensitivity.*.matched_opportunity`. At the handoff level the same definitions apply to handoff-cutoff instances only.

* **early-warning recall** — alarmed executions with at least one alert (`∃ t ∈ T(x): s_t >= th`) / alarmed executions — repeated alerts in one execution count once (tested);
* **false-alert rate** — negative executions with any alert / negative executions;
* **lead time** — from the FIRST alert `t*` to the onset boundary: events `b − t*`, handoff checkpoints `#{u : t* < c(u) <= c(ℓ)}`, seconds `t_rel(b) − t_rel(t*)`; mean, median, quartiles over warned executions;
* **execution AUROC / AUPRC** — of `max_t s_t` (threshold-free ranking of executions).

**6. Prefix truncation, unequal opportunities, and the position sensitivities (`landmark.py`)** (line 147)


**6.1 How the artefact arises** (line 149)

> Let `n(x) = |T(x)|`: `E(x)` for a negative, `min(E(x), b(x))` for an alarm. The class-conditional distribution of the cutoff is, at the prefix level, `p(t | y) ∝ Σ_{x: y(x)=y} 1[t < n(x)]`, and under execution balancing `p(t | y) = mean_{x: y(x)=y} 1[t < n(x)] / n(x)` — uniform on each execution's own `[0, n(x))`. Positives are truncated at onset, so `n(x)` is smaller for alarms and `t | y=1` is stochastically smaller than `t | y=0` under BOTH weightings. Any score `g(t)` that decreases with prefix position then has `AUROC = P(t+ < t−) + ½ P(t+ = t−) > ½` without forecasting anything. Example (tested in `test_landmark.py`): alarms with cutoffs 0..14 and negatives with 0..39 give `AUROC(−t) = 480/600 + ½·(1/40) = 0.8125` at both weightings. Execution balancing removes the dominance of long executions, not this artefact.
> **Unequal opportunities.** Execution-level metrics built from `any_t` / `max_t` over `T(x)` give a negative `E(x)` chances and an alarm only `min(E(x), b(x))`. For i.i.d. continuous noise `P(max_alarm > max_negative) = n_a / (n_a + n_n)` (15 vs 40 cutoffs: 0.27), so the unmatched execution AUROC and the false-alert rate are distorted in a direction that depends only on lengths.
> The position-only control (`models/position_control.py`) is RETAINED as the reference for all of this: a method's skill should be read against it under the sensitivities below, which are computed from the SAME per-instance predictions (no retraining): event-level instances contain every eligible cutoff, so any landmark that precedes an execution's bound is already scored.


**6.2 Handoff landmarks (landmarking; van Houwelingen 2007)** (line 170)

> Landmark `k = 1..K` (`--landmark-k`, default 6) is the cutoff `c_k(x)` of the k-th handoff checkpoint of `x` in stream order (`core.checkpoints.handoff_cutoffs`). `x` is **at risk** at `k` iff `(x, c_k(x))` is an evaluated instance: `c_k(x)` exists, `c_k(x) < E(x)`, and for an alarm `c_k(x) < b(x)` (the active onset boundary; `b = issue(ℓ)` by default, and earlier handoff cutoffs are always below it). One row per at-risk execution: score `s_{c_k(x)}(x)`, label `y(x)`. This is the landmark-dataset construction of dynamic prediction (van Houwelingen, H. C. (2007), *Dynamic prediction by landmarking in event history analysis*, Scandinavian Journal of Statistics 34(1):70–85, doi:10.1111/j.1467-9469.2006.00529.x): prediction at a common time point among the subjects still at risk. Alarms and negatives are compared after the same number of handoffs, so the truncation artefact in handoff count is removed; alarms that already reached onset leave the risk set.
> Per landmark: at-risk alarmed / negative executions (always), and when both are `>= n_min` (`--landmark-n-min`, default 20): AUROC, AUPRC, prevalence, recall and false-alert rate at the scope threshold.
> **Landmark-stratified pooled metrics** (with `P_k`, `N_k` the at-risk alarm / negative counts and `π_k = P_k/(P_k+N_k)`; strata with `P_k, N_k > 0`):
> Limits: alarms localized at the FIRST handoff are never at risk at a handoff landmark (they appear only in event landmarks and position bins); `final`-localized alarms stay at risk like negatives. Executions appear at several landmarks; the cluster bootstrap moves all their rows together. Residual differences in the EVENT position `c_k(x)` at a fixed `k` are not removed (they are observable at the landmark and are quantified by the control and the probe).
> **Event landmarks** (`--event-landmarks`, default 4, 8, 16, 32, 64; event level only): the same construction with `L(x) = m` for every execution — the prefix length is identical, so `g(t)` is constant within a landmark.


**6.3 Position-stratified (matched) metrics** (line 203)

> Instances are binned by the event index `t` (`--position-bins`, default edges 0, 1, 2, 4, 8, 16, 32, 64, 128, last bin open) and, separately, by the number of handoffs seen `h(t) = #agent_handoff events at positions ≤ t` (`--handoff-bins`, default 0, 1, 2, 3, 4, 5, 6, 8). Within bin `b`: `exec_balanced` (each execution weighs `1/#(its instances in b)`) and `prefix` weighting; AUROC_b, AUPRC_b; averaged as in §6.2 with `P_b, N_b` the weighted class totals of the bin. Between-bin position signal is removed; within-bin signal remains unless the bins are exact (width 1), so log2 event bins leave a bounded residual (tested: exact bins give exactly 0.5 for `−t`, log2 bins do not).


**6.4 Matched opportunity (execution level)** (line 213)

> At a landmark `L` (handoff `k` or event `m`): `m_L(x) = max_{t ≤ L(x)} s_t(x)`. Every at-risk execution has exactly the cutoffs `0..L(x)` (handoff level: its first `k` handoff cutoffs), so alarms and negatives get the same number of opportunities (event landmarks: `m + 1` cutoffs; handoff landmarks: `k` handoffs). Reported per landmark: execution AUROC / AUPRC of `m_L`, early-warning recall and false-alert rate (`m_L >= threshold`), and next to it the opportunity-UNMATCHED execution AUROC of `max` over all eligible cutoffs on the same executions; plus the landmark-stratified averages. `opportunities` reports, by label, the per-execution number of eligible instances and of handoff-cutoff instances (mean, quantiles, max), the at-risk counts per handoff landmark, and the mean cutoff of each class under both weightings (the truncation signature of §6.1).


**6.5 Position probe and the position-only control** (line 224)

> `position_probe` evaluates the parameter-free scores `−t` and `−h(t)` (fixed sign, no fitting) pooled and under §6.2–6.3: how much pooled skill prefix position alone yields on this scope. The trained position-only control is evaluated under the same sensitivities with `--reference-val-pred / --reference-test-pred`; the report then holds its blocks (`reference`) and the paired differences method − control (`reference.method_minus_reference`), including the landmark-stratified and position-stratified statistics with paired cluster-bootstrap intervals.


**7. Uncertainty (`bootstrap.py`)** (line 232)

* **Cluster bootstrap** — (default unit: related-document cluster; `fixture` and `company` available): each replicate draws `K` clusters with replacement (multinomial counts, `numpy.random.default_rng(seed)`, default seed 20270301, 2,000 replicates); every instance weight is multiplied by its cluster's count; metrics are recomputed; 95 % percentile intervals over replicates with a defined value. Identical seeds give identical intervals (tested). The same draws serve both weightings and the execution-level metrics of a block; `bootstrap_many` evaluates several statistics on one set of draws (strata, position sensitivities).
* **Paired cluster bootstrap** — for method differences: both methods are evaluated on the SAME draws; reported: difference, 95 % interval, two-sided bootstrap p-value. Each method keeps its own scope thresholds. Primary scope: event level, handoff level, the position-sensitivity statistics and the within-LEP / joint statistics; operational scope: event level.

**8. Strata (`report._strata`)** (line 251)

> Fields: `lep`, `task_family`, `topology`, `campaign`, `wiring` (`evaluation.strata_fields`) in both scopes, plus `condition` in the operational scope. A field absent from every execution's `EvalMeta` (e.g. `wiring` until it is recorded) is reported as `{"available": false}`; `None` values are `'NA'` (in the operational scope, LEP `'NA'` are the benign executions).
> **Minimum-sample rule.** Metrics (ranking at both weightings, thresholded recall / precision / false-alert / alert rate, execution-level metrics) and their cluster-bootstrap CIs are reported only when the stratum has `>= n_min` alarmed AND `>= n_min` negative executions (`evaluation.strata_min_executions`, `--strata-n-min`); every stratum reports its counts (instances, executions by class, bootstrap units). Default `n_min = 20`: under the Hanley–McNeil (1982, Radiology 143:29–36) variance approximation with independent executions, an AUROC of 0.7 has standard error ≈ 0.119 with 10 + 10 executions (95 % half-width ≈ 0.23, interval includes 0.5) and ≈ 0.083 with 20 + 20 (half-width ≈ 0.16, interval excludes 0.5); 20 is thus the smallest balanced size at which a moderate effect is distinguishable from chance before accounting for cluster correlation, which only widens the cluster-bootstrap interval. The same default applies to per-landmark and per-bin metrics (§6).
> **Pooled within-stratum metrics** (`strata[field].within_stratum`), for every field: the aggregation of §9 applied to the field's values — pair-weighted AUROC (`auroc_pairs`) and positives-weighted AUPRC with its chance level over the strata with `>= n_min` alarmed AND `>= n_min` negative executions, equal-weight means over the same strata, `coverage`, and a cluster-bootstrap CI for `exec_balanced.auroc_pairs`. It removes all between-stratum signal. For `lep` in the primary scope the full treatment is `primary.within_lep` (§9–11); `strata.lep.within_stratum` equals its `lep` family (tested). Campaign and wiring are read the same way. (Before 2026-12-03 `auroc_pairs` pooled every stratum with both classes; it now pools eligible strata only, as approved for the within-LEP metric.)
> Also per scope: **by negative population** (alarms vs one completeness population at a time; AUROC/AUPRC and false-alert rates) and **by onset type** (handoff- vs final-localized alarms, each against all negatives of the scope).


**9. Within-LEP evaluation and the headline summary (approved, requirement 2)** (line 281)

> Author: "Report pooled perturbed-only performance alongside within-LEP performance. Explicitly define how within-LEP metrics are aggregated and weighted." Alarm rates differ strongly by LEP, so perturbation identity alone yields pooled skill inside the perturbed-only primary scope (the LEP oracle diagnostic of §11 reaches AUROC 0.70–0.75 on provisional data, docs/CONFOUNDS.md §4.4). Within-LEP metrics compare alarms only with negatives of the same LEP. Code: `evaluation/within.py` (block `primary.within_lep`, family `lep`).
> **Definition** (primary scope; exec-balanced weights `w = 1/n_x`, so each execution's instances sum to 1). For each LEP `s`:
> Pooled within-LEP statistics:
> Unit: execution pairs. The `prefix` weighting (instance pairs; `P_s` = alarm instances) is reported as point estimates. **AUPRC.** AUPRC depends on prevalence and the LEP prevalences differ, so a pooled within-LEP AUPRC is reported only in the well-defined form `auprc_positives` (an average over alarms, each scored against its own LEP) and always next to its own chance level `chance_auprc_positives`, which differs from the pooled prevalence: it is NOT comparable with the pooled AUPRC. Per-LEP AUPRC is always reported with `π_s`. AUROC is the headline within-LEP statistic.
> **Uncertainty.** Cluster bootstrap with the report's unit, seed and replicate count on the primary-scope table: the SAME draws as the scope's event-level CIs (tested: the pooled AUROC / AUPRC CIs equal `primary.event_level.exec_balanced.ci`) and as `position_sensitivity.ci`. Method, position-only control and oracle statistics come from one pass over these draws; differences method − control are paired.
> **Headline summary** (`report['headline_summary']`; printed by the CLI as a table). Primary scope, exec-balanced; one column per statistic:
> `rows`: the method (named from its predictions' meta) and, with `--reference-*`, the position-only control; each cell is `{estimate, ci}`. `differences.<method>_minus_<control>`: paired difference, 95 % CI and two-sided bootstrap p-value per column. `coverage`: the LEP and joint families' coverage. The LEP oracle diagnostic appears only under `headline_summary.lep_oracle_diagnostic` (§11) — never in `rows` or `differences`.
> **Reading.** Pooled skill that disappears within LEP is perturbation-type recognition. Within-LEP skill that disappears in the joint metric is prefix position. Skill that survives the joint metric, read with its coverage and against the control (paired CI excluding 0), is execution-specific risk beyond perturbation type and prefix position.

* ****`auroc_pairs`** (within-LEP AUROC, headline)** — `Σ_{s∈E} P_s N_s AUROC_s / Σ_{s∈E} P_s N_s`: pair-weighted, each LEP weighs its number of within-LEP (alarmed, negative) execution pairs. Equals the AUROC over within-LEP execution pairs only (tested by brute force): the probability that a random alarmed execution outranks a random negative execution of the same eligible LEP
* **`auroc_equal`** — `mean_{s∈E} AUROC_s` (each eligible LEP weighs 1; sensitivity to the LEP mix)
* **`auprc_positives`** — `Σ_{s∈E} P_s AUPRC_s / Σ_{s∈E} P_s` = the mean over alarmed executions of the precision at the alarm's rank when it competes only with executions of its own LEP
* **`chance_auprc_positives`** — `Σ_{s∈E} P_s π_s / Σ_{s∈E} P_s`, the value of `auprc_positives` for a random score
* **`auprc_equal`, `chance_auprc_equal`** — equal-weight means of `AUPRC_s` and `π_s` over `E`
* **per-LEP cells** — counts for every LEP; for eligible LEPs `AUROC_s` (with CI), `AUPRC_s`, `π_s`, pairs `P_s N_s`, and the `prefix` weighting
* **`coverage`** — eligible / all LEPs; alarmed and negative executions in eligible LEPs / all; `Σ_{s∈E} P_s N_s / Σ_s P_s N_s` (share of within-LEP pairs); rows
* **`pooled_auroc`** — AUROC over the whole primary scope (perturbed only)
* **`pooled_auprc`** — AUPRC over the whole primary scope (chance: `chance.*.pooled_prevalence`)
* **`within_lep_auroc`** — `auroc_pairs` above
* **`within_lep_auroc_equal`** — `auroc_equal`
* **`within_lep_auprc`** — `auprc_positives` (chance: `chance.*.within_lep_chance_auprc`)
* **`position_matched_auroc`** — handoff-landmark `auroc_pairs` of §6.2 (position matched, no LEP; identical value and CI)
* **`joint_lep_x_handoff_landmark_auroc`** — §10, LEP × handoff landmark
* **`joint_lep_x_event_landmark_auroc`** — §10, LEP × event landmark (event level only)

**10. Joint within-LEP × position-matched evaluation (requirement 4)** (line 348)

> Author: "Where feasible, evaluate within-LEP and position-matched performance jointly to determine whether the models learn execution-specific risk beyond perturbation type and prefix position." Families of `primary.within_lep.families` partition rows into cells; every LEP family is pooled exactly as in §9 over the cells with `>= n_min` alarmed AND `>= n_min` negative executions (the same `n_min`; never lowered for sparse cells):
> In a landmark family `P_c`, `N_c` are the at-risk alarmed / negative executions of cell `c`, and the pooled joint AUROC is the probability that an alarmed execution outranks a negative execution of the same LEP at the same landmark. An execution contributes one row per landmark at which it is at risk; the cluster bootstrap moves all its rows together.
> Per family: `cells` (label, rows, alarmed / negative executions, `eligible`; for eligible cells AUROC, AUPRC, prevalence, pairs `P_c N_c` [, `prefix`]), `coverage` (`n_cells`, `n_cells_with_both_classes`, `n_cells_eligible`, alarmed / negative executions with a row in an eligible cell, share of within-cell pairs, rows), `exec_balanced` (and `prefix` for instance families) pooled statistics. Block level: `ci` with `<family>.auroc_pairs`, `.auroc_equal`, `.auprc_positives`, `.chance_auprc_positives`, `pooled.*` and per-LEP `lep.cell[<LEP>].auroc`; the same for the control (`reference`) and the oracle (`lep_oracle_diagnostic`); `method_minus_reference` with paired differences for every statistic.
> Properties (tested on constructed data, `tests/test_within_lep.py`): a score that depends only on the LEP and the prefix position gets exactly 0.5 in every joint family whose cells hold that position fixed (event landmarks; handoff landmarks when the score depends on handoffs seen or handoff positions are fixed; exact-width bins; matched opportunity for a monotone position score) while its pooled and within-LEP AUROC exceed 0.5; a score with execution-specific signal keeps its skill in every family; with `n_min` above every cell, no cell is eligible, the statistics are null and the coverage says so. Wide bins (the default log2 event-index bins) leave within-bin position signal (§6.3), so the landmark families are the primary joint reading.
> **Sparsity.** Joint cells split each LEP's executions over `K` landmarks or several bins; with `n_min = 20` per class many cells will be ineligible. Report the coverage next to every joint number: a joint statistic over a small share of pairs speaks only for those LEP × position cells.
> `--compare-*` comparisons carry `paired_comparison.method_minus_comparison.primary.within_lep` (every family statistic, paired). For the reference the differences are in `primary.within_lep.method_minus_reference` (computed once; `reference.method_minus_reference.primary.within_lep` points there).

* **`lep`** — instances
* **`lep_x_handoff_landmark` (headline joint)** — one per execution at risk at handoff landmark `k` (§6.2): score at `c_k(x)`
* **`lep_x_event_landmark`** — one per execution at risk at event landmark `m` (event level only)
* **`lep_x_event_index_bin`** — instances
* **`lep_x_handoffs_seen_bin`** — instances
* **`lep_x_matched_opportunity`** — one per execution at risk at `k`: `m_k(x) = max_{t ≤ c_k(x)} s_t(x)` (§6.4)
* **`handoff_landmark`** — as `lep_x_handoff_landmark`

**11. LEP oracle diagnostic (privileged; requirement 1)** (line 395)

> Author: "Treat the LEP training-alarm-rate baseline as a privileged oracle diagnostic control, not a deployable forecasting method. LEP identity must remain prohibited from the actual forecasting models."
> `score(x, t) = r(LEP(x))` with `r(s) = (alarms_s + p_0) / (n_s + 1)` over the TRAINING-split executions of the primary scope population (perturbed alarms and complete-evidence negatives), `p_0` the overall training rate; unseen LEPs get `p_0`. The smoothing (one pseudo-execution) is fixed (`within.ORACLE_SMOOTHING`, as in the confound audit). The score reads `EvalMeta.lep`, which no forecasting model may see (docs/LEAKAGE_AUDIT.md; `tests/test_lep_prohibition.py`). It is therefore a **PRIVILEGED ORACLE DIAGNOSTIC CONTROL**, not a method:
> `scripts/evaluate.py` computes the rates from the training split's labels in the same pass over the cache (`--no-lep-oracle` skips it; `lep_oracle_availability` records whether it was evaluated and why not).


**12. CLI (`scripts/evaluate.py`)** (line 419)

> Defaults come from `configs/data.yaml` `evaluation:` (flags override). `--strata-n-min` is the per-class execution minimum of strata, LEPs and joint cells (§8–10). `--within-families` restricts the joint families (default: all; `lep` and `handoff_landmark` are always evaluated). The training split is read only for the LEP oracle's labels (§11). One run produces every block below and prints the headline table. The output JSON is deterministic (sorted keys, seeded bootstrap, no timestamps; tested byte-identical).


**13. Report keys** (line 437)


**14. Compute fields (`runtime.py`)** (line 502)

> `time_scoring(forecaster, ds)` scores each execution once over all its cutoffs (streaming use) and records `inference_seconds`, `n_events_processed` (Σ (max cutoff + 1)), `per_event_latency_ms`, `per_instance_latency_ms`, `peak_gpu_mem_bytes` (CUDA peak after reset; `None` on CPU). `runtime_record(fit_report, inference)` adds `train_seconds` from the fit report. The CLI copies a runtime JSON into `report['runtime']`. Report hardware alongside (same node type for all methods).


**15. Primary endpoint, endpoint-aligned selection, subsets, calibration parity (2026-12-14)** (line 510)

> Approved with modifications 2026-12-14; binding text: `docs/PREREGISTRATION.md`.

* **Primary endpoint** — (`evaluation/endpoint.py`): pair-weighted AUROC within design cell × handoff landmark, k ≤ 4, on evidence-free alarm rows of the primary scope.
* **Multi-seed confirmatory analysis** — (`scripts/confirmatory.py`): two-level cluster × seed bootstrap, Holm over PropHunter vs the four primary baselines, and the validation-only seed-escalation rule.
* **Selection and early stopping** — (`training/selection.py`): the same statistic on validation for every learned method. Opaque rows; models never read EvalMeta.
* **`scripts/evaluate.py` additions:** — 
* **Not changed:** — 

## 12. Remaining untested components (`docs/READINESS.md`, section "Implemented but untested")

* **Any GPU execution**: bf16 CUDA training of the three neural models, the encoder on GPU (including 8,192-token texts and the attention kernel chosen), deterministic mode on GPU, `pyg_lib` on compute nodes. (line 371)
* **Scale**: full dataset build, full-corpus embeddings, epoch times, memory, HPO wall time (the pilot measures these). (line 373)
* **Heavy label jobs never run**: the benign export (and therefore the real `target_templates.jsonl.gz`: the trace-id join to the index and the equality of target and benign template strings are unverified on real output) and the split-local calibration sensitivity. (line 375)
* **Split manifests for the real index**: not generated; per-partition template mixes for non-in-distribution settings not computed (run `benign_sensitivity` diagnostics per partition after the export). (line 378)
* **Joint LEP × position coverage** on real data: unknown and probably low at `n_min = 20`. (line 380)
* **Slurm**: owner requeue on `ghx4-interactive` unverified (fallback script tested with a fake `sbatch`). (line 381)
* **Sender-view sensitivity cache**: wired, never built. (line 382)
* **CPU-stages chain** (`slurm/cpu_stages.sbatch`): tested with stand-ins for the cache and split steps only; pool arrays under real Slurm (`SLURM_ARRAY_TASK_COUNT`) untested. `slurm/split_local_calibration.sbatch` (optional sensitivity) still calls `python3.11` instead of the venv and has no time guard. (line 383)
* **Confound audit at full scale**: run only on a 300-trace sample. (line 386)
* **Neural LEP-prohibition invariance** relies on CPU determinism (passes at atol 1e-6); ablation configs share the AST-scanned code paths but are not run individually in that test. (line 387)
* **Predictive quality of every method**: unknown. Nothing here says any method works. (line 389)

Open author decisions (`docs/READINESS.md`, decisions table):

| # | decision | why the pilot needs it | recommendation |
|---|---|---|---|
| P1 | Data profile the pilot runs on | the sample, cache, splits and labels come from it | `final` once frozen; costs are per event, so the provisional profile is acceptable if the freeze is late (re-project later) |
| P2 | Run the benign export before the pilot | training on all conditions (D2) needs benign labels, and D6 needs `target_templates.jsonl.gz` before the cache is built | yes (expected minutes; CPU). Without it the pilot trains on perturbed executions only and scales per event |
| P3 | Partition | `ghx4-interactive`: 4 SU, needs the slot held by job 3714886; `ghx4`: 2 SU, about 7-day queue | interactive, as soon as the slot is free |
| D7 | Benign selection replicates (K = 20 seeds of `template_matched`); evaluate variants at the primary threshold or re-select |  |  |
| D8 | Include held-out benign repetitions (CW, later campaign only) |  |  |
| D9 | Minimum sample for strata / landmarks / bins / joint cells |  |  |
| D10 | Landmark settings and summaries (K = 6 handoff landmarks; event landmarks 4–64; bins; pairs-weighted vs equal-weight) |  |  |
| D11 | Campaign definition (4 values / windows / month); whether the pending SciFact rerun joins `rerun` |  |  |
| D12 | Campaign split feasibility minima, refuse vs warn; which campaign rows to report |  |  |
| D13 | Essential experiment set (the matrix of `COMPUTE.md`) |  |  |
| D14 | Held-out protocol: full search per held-out value or reduced |  |  |
| D15 | Refit sensitivities at the selected configuration without re-tuning |  |  |
| D16 | CIs on incomplete-evidence blocks |  |  |
| D17 | Earlier open items: split-local calibration report, M2 not semantically validated, D-half robustness, held-out LEP strict as primary, DyGFormer adaptation choices, IC as a source-density baseline, m2d `company_cluster` defect, neural parameter-count parity |  |  |
| J1 |  |  |  |
| J2 |  |  |  |
| J3 |  |  |  |
| J4 |  |  |  |
| J5 |  |  |  |

## 13. Documents

| document | title | sections |
|---|---|---|
| docs/AUDIT_20261213.md | Independent code audit — 2026-12-13 | 1. Fixed in code (2026-12-13); 2. Decisions needed before the experiment matrix (B7); 3. Confirmed sound (evidence in the auditors' reports); 4. Not checked; 5. Addendum 2026-12-14: test exposure, recorded for the pre-registration |
| docs/AUDIT_GUIDE.md | Independent audit guide — AgentProp forecasting implementation | 1. Scope and non-goals; 2. Files to inspect, by priority; 3. Claims to verify; 4. How to reproduce; 5. What must not be run on the login node; 6. Known limitations and open decisions; 7. Checklist |
| docs/BASELINES_CLASSICAL.md | Classical baselines: structural heuristic, Independent Cascade, telemetry XGBoost, XGBoost | 0. Common contract and leakage controls (all four methods); 1. Time-respecting information-flow graph and candidate sources (`features/flow.py`); 2. (A) Structural reachability heuristic: a task-specific construction; 3. (C) An Independent Cascade-based forecasting baseline; 4. (D) XGBoost on prefix features (`models/xgboost_model.py`, `features/prefix_features.py`); 5. (B) Operational-telemetry baseline (`models/telemetry_xgb.py`); 6. Structural confound affecting (A), (C), and (D); 7. DeepCas: discussed, not implemented; 8. Verification status; 9. References; 10. 2026-12-14 changes |
| docs/BASELINES_NEURAL.md | Neural graph baselines: (E) R-GCN and (F) DyGFormer | 0. Common contract (both models); 1. (E) R-GCN; 2. (F) DyGFormer; 3. Verification status; 4. Efficiency; 5. Open points for the lead; 6. GRU event-sequence baseline (primary; approved 2026-12-14) |
| docs/COMPUTE.md | Compute: GPU-hours, CPU-hours and DeltaAI service units | 1. Resources available to this project (read-only checks, 2026-12-03); 2. Measured inputs (corpus; unchanged); 3. Unit costs (estimates; the pilot replaces each one, §7); 4. Essential experiment matrix (requirement 6; decision D13 after the pilot); 5. Packaging and SU (how CPU work is charged here); 6. Budget (estimate; ASSUMED unit costs; generated by `budget_rows`); 7. What the pilot replaces (exactly); 8. Per-method cost model (estimates); 9. Decisions (deferred until the pilot, requirement 8) |
| docs/CONFOUNDS.md | Campaign, wiring and prefix-position confounds | 1. Policy; 2. Definitions; 3. Sources; 4. Analyses, provisional findings, and how to read method results against them; 5. Open decisions (author); 6. Commands |
| docs/DECISIONS_20261214.md | Decision review before B7: recommendations for D-a…D-m, D7–D17, J1–J5 and new items (2026-12-14) | 0. Bottom line; 1. The eight investigations; 2. Consolidated decision table (approve in one pass); 3. Per-decision analysis; 4. Prioritized experiment matrix (post-freeze, ghx4 at 1 SU per GPU-hour, unpacked); 5. Assumptions this review overturns or qualifies; 6. Not checked |
| docs/ENCODERS.md | Shared semantic content encoder: review | 1. Decision and verdict; 2. The exact text sent to the encoder; 3. Tokenization, truncation and long events (decision D4, 2026-12-03); 4. Pooling, instruction, normalization, dimensionality, storage; 5. Semantic equivalence across the content-aware methods; 6. Measured content statistics (86 real traces, login-node CPU, tokenizers only); 7. Storage and throughput; 8. Embedding job changes in this review; 9. Justification re-examined; 10. Validation performed (CPU, login node); 11. Open |
| docs/EVALUATION.md | Evaluation | 1. Evaluation scopes (approved); 2. Protocol (selection, thresholds, test); 3. Weightings; 4. Instance-level metrics (`metrics.py`); 5. Execution-level metrics (`execution.py`); 6. Prefix truncation, unequal opportunities, and the position sensitivities (`landmark.py`); 7. Uncertainty (`bootstrap.py`); 8. Strata (`report._strata`); 9. Within-LEP evaluation and the headline summary (approved, requirement 2); 10. Joint within-LEP × position-matched evaluation (requirement 4); 11. LEP oracle diagnostic (privileged; requirement 1); 12. CLI (`scripts/evaluate.py`); 13. Report keys; 14. Compute fields (`runtime.py`); 15. Primary endpoint, endpoint-aligned selection, subsets, calibration parity (2026-12-14) |
| docs/EXPERIMENTS.md | Launching the final forecasting experiments | 0. Point the configuration at the frozen outputs (edit, then review); 1. Benign pseudo-target export (pilot decision P2: before the pilot and before the cache); 2. Content embeddings (Qwen3-Embedding-0.6B, 8,192 tokens; `docs/ENCODERS.md`); 3. CPU stages: export → confound audit → dataset cache → split manifests; 4. GPU timing pilot (one 2-hour allocation; `docs/PILOT.md`); 5. Training under the shared protocol (primary setting); 6. Evaluation; 7. Secondary, generalization and sensitivity settings; 8. Audit; 2026-12-14: approved protocol (supersedes the method roster and the order above where they differ) |
| docs/FIDELITY.md | Literature-to-implementation fidelity report | 1. Summary; 2. Adaptations common to all methods (AgentProp-specific, not published components); 3. Per-method component ledger; 4. Reference corrections for the author (manuscript not edited); 5. Equivalence-test coverage |
| docs/GRAPH.md | Observation boundary and prefix-bounded execution graphs | 1. Observed execution; 2. Prefix graph $G_t$; 3. Temporal interaction stream (TGN, DyGFormer); 4. Checkpoints; 5. Worked example (synthetic branch-and-verify, financial analysis, benign) |
| docs/INSPECTED_CASES_20261214.md | Inspected executions and their treatment in confirmatory evaluation (2026-12-14) | 1. What was inspected; 2. Corpus-level label analyses run the same day (disclosure, N4); 3. Where the inspected groups fall under the approved split (salt `agentprop-forecast-split-v2-20261214`); 4. Treatment — APPROVED by the author (2026-12-14) and IMPLEMENTED; frozen before any test scoring; 5. Effect on test coverage, sample sizes, class distributions and feasibility |
| docs/LABELS.md | Forecasting labels | 1. Sources and invariants; 2. Notation and the M2 target; 3. Forecasting cutoff — APPROVED (2026-12-02); 4. Benign executions and pseudo-target calls — APPROVED (2026-12-02; selection rule D6, 2026-12-03); 5. Populations and evidence completeness; 6. Cross-split dependency through leave-one-cluster-out calibration; 7. M3 (separate, secondary target); 8. Label census; 9. Ambiguities and recommended resolutions; 10. Evidence onsets and the `evidence_free` boundary (2026-12-14; author requirement sec. 3) |
| docs/LEAKAGE_AUDIT.md | Leakage audit | 1. Enforcement architecture; 2. Prohibited inputs → enforcement; 3. Findings on real traces (sampled, read-only, login-node-safe); 4. Graph- and model-level channels; 5. Cross-method equivalence of observable information |
| docs/M2_AUTOMATED_VALIDATION_20261214.md | Automated, model-assisted validation of the M2 instrument: recommendation (2026-12-14) | 0. What already exists and is reused; 1. Known-answer controls: calibrating the readers (the step that replaces human ground truth); 2. Blinded, independent multi-family adjudication of the locked v3 set (Protocol B, executed); 3. Agreement, disagreement and error analysis; 4. Benign calibration and false alarms; 5. Threshold and reference-pair sensitivity; 6. Real execution-level case studies; 7. Claims and wording; 8. Cost, timing, sequence; 9. Decisions for the author |
| docs/MANUSCRIPT_CORRECTIONS.md | Manuscript corrections required by the forecasting framework (NOT applied) | 1. Required; 2. Required when the forecasting method and evaluation are written (currently "in progress", `sec/prophunter.tex:53–57, 68–70`); 3. Checked and not requiring a change; 2026-12-14 (author requirements; not applied to the manuscript) |
| docs/OBSERVATION_MODEL.md | Receiver-visible observation model | 1. Who observes what; 2. The handoff rule (receiver-visible); 3. Uniformity: one rule, every execution, every method; 4. The masking cannot reveal whether an execution was perturbed; 5. Interaction with the forecasting cutoff; 6. Regenerating the audit |
| docs/PILOT.md | GPU timing pilot and launch commands | 1. Purpose (requirement 7); 2. What is measured and which estimate it replaces; 3. Design; 4. Time plan in one 2-hour allocation; 5. Outputs and how to use them; 6. Decisions strictly necessary before the pilot (everything else in D7–D17 waits for it); 7. Two-hour interactive compatibility and requeue; 8. Commands: pilot; 9. Commands: CPU stages (benign export → confound audit → dataset cache → split manifests); 10. Commands: embedding generation (default encoder); 11. Commands: final training (`slurm/launch.sh`) |
| docs/PILOT_RESULTS_20261213.md | GPU timing pilot — PROVISIONAL results (2026-12-13) | Jobs (all `ghx4-interactive`, 1 GH200, 72 CPUs); B5: confound audit, full cache, split manifests, full embeddings (job 3775215, 21 min, ≈ 0.7 SU); Measured unit costs (full-scale projections from `projection.md`; every unit measured, none assumed); Projected cost of the matrix (SU; balance 766 SU on 2026-12-13); Training stability (sample scale, 3 epochs; not results); Memory; Batching (2 epochs on the same 512 training executions); Implementation issues found by the pilot (all fixed; see `AUDIT_20261213.md` A14 and below) |
| docs/PREREGISTRATION.md | Pre-registered analysis plan: AgentProp forecasting (B8) | 1. Target and claims language; 2. Data, splits and test hygiene; 3. Primary endpoint (confirmatory); 4. Model selection, early stopping and tuning; 5. Confirmatory comparisons and statistics; 6. Baselines and information access; 7. Ablations; 8. Generalization (critical secondary; all approved 2026-12-14); 9. Sensitivities and robustness (secondary; reported, never selected on); 10. M2 validation (model-assisted; not a prerequisite of B8); 11. What is not pre-registered (exploratory) |
| docs/PROPHUNTER_SPEC.md | PropHunter: specification | 1. Inputs and graph representation  [HET]; 2. Memory  [TGN]; 4. Temporal embedding  [TGN]; 5. Readout and objective  [FORECAST]; 6. Event-processing order (re-derived) and prefix safety; 7. Execution-local memory and batching; 8. Complexity and measured cost; 9. Ablations; 10. Component provenance; 11. Decision on a vanilla-TGN control; 12. Hyperparameters, HPO and size; 13. Verification; 14. Limitations, open points, requested changes |
| docs/READINESS.md | Implementation readiness report — AgentProp forecasting framework | Status 2026-12-14 (supersedes everything below where they differ); Status 2026-12-13 (supersedes §0 and §4 where they differ); 0. Bottom line; 1. Approved decisions and requirements: how each is implemented; 2. Findings that affect interpretation (provisional data; no model results); 3. Decisions; 4. Remaining blockers (in order; commands in `docs/EXPERIMENTS.md`); 5. Implemented but untested, or only partially verified; 6. Verification summary; 7. Environment |
| docs/READINESS_REPORT_20261214.md | Consolidated readiness report before full training (B8): 2026-12-14 | 12 (first). Assessment: are we ready for full training?; 1. Final decisions and every deviation from DECISIONS_20261214.md; 2. Implementation changes and test results; 3. Final corpus and measurement-label status; 4. Split integrity and contamination; 5. M2 validation and calibration status; 6. Primary endpoint and statistical analysis plan; 7. Baselines, diagnostics and exact ablation specifications; 8. Updated experiment matrix; 9. GPU packing, OOM mitigation and GPU validation; 10. Remaining methodological risks, limitations and blockers; 11. Identifiers |
| docs/READINESS_REPORT_FINAL_20261214.md | Final readiness report before full training (B8): 2026-12-14, post-freeze | 1. Assessment; 2. What ran where (cluster policy); 3. Frozen artifacts and hashes; 4. Final dataset statistics; 5. Integrity checks; 6. Known-answer validation (K1/K4); 7. Estimated B8 compute budget; 8. Binding pre-registration; 9. Operational fixes and deviations (no methodological change); 10. Decisions for you |
| docs/REFERENCES.md | AgentProp forecasting: references, pinned revisions, licensing | 1. Papers; 2. Official code and pinned revisions; 3. Software register (as installed); 4. Discrepancies and corrections; 5. Manuscript bibliography audit (read-only); 6. Not verified; 7. Audit-preparation checks (2026-12-02); Content encoders |
| docs/SPLITS.md | Splits | Unit of assignment; Assignment; Settings; Manifest format; Interaction with label calibration; 2026-12-14 changes (approved D-d, D-i, N4; author sections 5 and 12) |
| README.md | AgentProp forecasting framework | Methods; Layout; Documents; Tests (login-node safe); The one contract every method obeys |
| slurm/README.md | Forecasting Slurm jobs on DeltaAI | Accounting on DeltaAI (docs/COMPUTE.md §1, §5); Scripts; Time guard and resume; Order of jobs (docs/PILOT.md); Common commands; Interface assumptions (scripts/train.py; confirmed by the lead) |
| env/ENVIRONMENT.md | Forecasting environment on DeltaAI (GH200, aarch64) | 1. Reference environment (in use); 2. Compute nodes; 3. aarch64 / CUDA wheel notes; 4. Known pitfalls on this system; 5. Pre-fetching a model snapshot (login node, small models only) |

## 14. Files

| path | role | lines | bytes | sha256 |
|---|---|---|---|---|
| README.md | doc | 89 | 5559 | 1b32c63c62a38f12e5e0f525355e25b6bd3b701efe109dd1f2d2d3f9aacaa8bf |
| __init__.py | source | 7 | 398 | e1d293309d77e63e915ee3ea0c0399be607efc2f2d6c6ffff1c683ff171b48a4 |
| configs/content/gte_modernbert_cached.yaml | config | 10 | 625 | f0c9a1e765ef1e0b601d29e7b8df98194005c33b48c36492e54b87fe6433806f |
| configs/content/hashing.yaml | config | 4 | 124 | b7cdd4b2e44f6c01b6d0370a5a20f267052807e156011f1b39d41e1bc3438e57 |
| configs/content/null.yaml | config | 3 | 88 | ccaed36cc88d3d58e36f372f7d8f449de670e11b32d2f3548ce57fd9d08729ba |
| configs/content/qwen3_cached.yaml | config | 10 | 606 | 37349e435ec4f256164d76126c7a2071d574ebda7e791db6404dadf0562a5d79 |
| configs/data.yaml | config | 209 | 16415 | 682eb7e98d1253bfa1f21f85df7bd971552b72ab943375b6621eb75c5a2e9ccf |
| configs/dygformer.yaml | config | 75 | 3845 | b49dedc5e9303535f28a2b6d064881cd3305e33cc78bb990f3d66d2bb76d9c2c |
| configs/embed/dryrun_dummy.yaml | config | 14 | 641 | 35c595c51017bd090fab2ce9d47cbbe2f8c80ff08589178aad069f7ea4e0f406 |
| configs/embed/gte_modernbert_base.yaml | config | 21 | 1335 | ee4dfe2f193b054026a66e61dc16af2e4e098133dca0edec91a6366eba6bb339 |
| configs/embed/qwen3_embedding_0.6b.yaml | config | 23 | 1473 | 38bae0c19ca3e1221f1c4bc0fb58eeaa516225cf2ff41f22a4b93cda7e22a71d |
| configs/embed/qwen3_embedding_0.6b_final.yaml | config | 26 | 1748 | 9abdc45725e8cb52f51bb4b48abc6a853568c8a0b39cdcf2c1b861d1d01a2e89 |
| configs/embed/qwen3_embedding_0.6b_trcv2_provisional.yaml | config | 26 | 1821 | 0282edb46b63a625d3ed6ec744ba781fcf0a01d9ddaed33e15e2e6f57cab13dd |
| configs/gru.yaml | config | 53 | 2105 | b8418a7292f33ab99588758e7f0b31903be1208d36deb8bcb57f47e07ae2770c |
| configs/independent_cascade.yaml | config | 48 | 2105 | dcdd2a66a4fc54c7b62de33a717df0fcbc684cedb5878040789c8e6c48558fd3 |
| configs/independent_cascade_content.yaml | config | 48 | 2237 | 811f37a9ef822136afd87dd6d3bb869893d8ef2bee606ea69ad8e94c320d77db |
| configs/independent_cascade_content_position.yaml | config | 52 | 2584 | 5a5ae7171f5190c8ce1c490c1e966063063b85581d4a9c781b3c3ad310a770da |
| configs/independent_cascade_position.yaml | config | 52 | 2444 | ae1c7e4e6f9ba5a14dd27d7116c44acaa7585645f55bed926669089f5df71822 |
| configs/position_control.yaml | config | 17 | 720 | 1e462dd6411f103f459199e9bd1fa432f4593e6368dbdc14bcea90252cbf7f53 |
| configs/position_control_trel.yaml | config | 17 | 793 | e32d7c84347a92a43b2c73129262fab74fe0afec812b3aca2a9e8e3e010e7e91 |
| configs/prophunter.yaml | config | 95 | 5658 | 0e6002a184b0385d6ed55a11cf5613adae882f182f44455268911a0db28f4f41 |
| configs/prophunter_ablations/no_content.yaml | config | 7 | 432 | 8f4786069ffd28b8ecb68ba5d8ee659be0149e8ceccdea62d2aa85abea51ea7a |
| configs/prophunter_ablations/no_dependency_edges.yaml | config | 7 | 527 | 53157446f9a24f4ac2774f3c6185bbd43cffd66218d505fde9a14af53fdf9213 |
| configs/prophunter_ablations/no_dependency_information.yaml | config | 9 | 689 | 6cdc39e1416d906ff7e24d74958595eabf29761385792e4f3e38dcee517b1383 |
| configs/prophunter_ablations/no_memory.yaml | config | 7 | 476 | b5104c21c17ccfaf43516ba837f9ec444bf48ee32716022561640512d2040ca1 |
| configs/prophunter_ablations/no_relation_types.yaml | config | 7 | 447 | 090c1cb471cb11f2f863eeeada74d962ed3c348c868cde734aa70b0cbdc1e3d7 |
| configs/prophunter_ablations/no_telemetry.yaml | config | 7 | 445 | c1b49586d6630230dcd398692248e4f690fb4eed3ed0c3563ac2ede91e0ceef5 |
| configs/prophunter_ablations/no_temporal_information.yaml | config | 7 | 479 | 79e163212ebfe2ffa69f6da783a25530aaa0bd4265f94c5f6df01cc71b0f946e |
| configs/prophunter_ablations/no_temporal_neighbourhood.yaml | config | 7 | 475 | fae1c8465e9e4cc920026bcdf8d7a7c70259c1f8e7fde588a3fe75df4fef688a |
| configs/prophunter_ablations/no_temporal_scalars.yaml | config | 7 | 511 | 18919a083be9a4253bf71a4a275130899ae889ca11bf5f7a70af8e82950c9373 |
| configs/prophunter_ablations/no_time_encoding.yaml | config | 7 | 501 | b2fc8658f9dd486affc5e0d0ddfff4b561fea09dae8689fab649781fe23dc185 |
| configs/rgcn.yaml | config | 67 | 3139 | 73f4105ed648d14c2deeb421c4449c349130ebbac11b6cb28b10815f793ac082 |
| configs/structural.yaml | config | 36 | 2022 | cfe1807efcc02c8ebdac763aead4062c4f687b51aabde0f81bc589447accb4d5 |
| configs/telemetry_xgb.yaml | config | 52 | 2314 | 4b984ddba37482eb8e50c81ceff93549bd6bf0088c2ca66afe568e58f68a5fea |
| configs/telemetry_xgb_notime.yaml | config | 47 | 1985 | 8a0b80f3727082b7a5e5384d10429a3bd837cb3b15191daecb855e60a38d5ac1 |
| configs/xgboost.yaml | config | 62 | 3004 | d48bb2671ed4c75258f2624e323a47b41dcb8dc24bb8dc4a6be3a7ece6107570 |
| configs/xgboost_content.yaml | config | 67 | 3468 | a737deccada692ce9f7490c921678f199091a024e4630d3bc105b74b3080d7be |
| core/__init__.py | source | 1 | 1 | 01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b |
| core/checkpoints.py | source | 154 | 7019 | e33c0ac2fd1bf2c72af9cc599cfc61c1fd91d79a7ea14986bb5ba266dfb418e3 |
| core/content.py | source | 81 | 2891 | f27e6ec2bec4279b796d32ced565b30a44c74a5a3e02ee5fc5c364b2e4e7ffed |
| core/graph.py | source | 248 | 10625 | da752f336c5d90d7b904fa66b4af67cc10f1647aafb51c5f63348e56885b5f20 |
| core/leakage.py | source | 68 | 3545 | 16bd1a40c641e254a41258e9433dc30c6788fc43e87b926764aea3d2d7512969 |
| core/observe.py | source | 276 | 13291 | 0886534a0a5b73218835afe0b9681c948c813953eda27fc70d240a0e9217cfdc |
| core/schema.py | source | 179 | 8329 | 16c94aadf3adb78f62054d80bb56b8d9fafa6aaf4ccb3a1cc31b363087c27fdd |
| data/__init__.py | source | 1 | 95 | cc7db62ded7914d564e666db04a2d83ca0c55bd0eae0e5503f81b0713663daa9 |
| data/builder.py | source | 470 | 26895 | 28ee82e250612c9a9ed6991ec813929f263d232106e84d7be067eceb41b86ac9 |
| data/config.py | source | 76 | 2816 | 1390596c90e16fcbf24e912e74beb50b92aa3f99099b3853ded9b7fe1f8c8282 |
| data/index.py | source | 50 | 2252 | 2d66efaf6ca787cf733c1429883bfe6568f3aa75742cbbceab1407ad7ff83ae7 |
| docs/AUDIT_20261213.md | doc | 92 | 13410 | 1ac6986a0a5b46aa54a2aec3d9b9e6d9ad1ef555b2c5ca320bc41cc86728652e |
| docs/AUDIT_GUIDE.md | doc | 318 | 22778 | d7f243225949b04baf63968da1e83216c31aef14c9cfd0a1932593a8e0e2b5e1 |
| docs/BASELINES_CLASSICAL.md | doc | 327 | 29426 | 246f5da09805ee64b1a490b1832d1ed4c6b82c023d97a8f4e5803af3ee8c6fc5 |
| docs/BASELINES_NEURAL.md | doc | 398 | 25316 | 2f5b26c640a0308505d2ed5a269fde09cca79e891c8514a716ef638d659526be |
| docs/COMPUTE.md | doc | 265 | 22697 | adadcdb753c6057310ec5dbf8452556b03bd2d4041c1a112eb97145e4a6f5130 |
| docs/CONFOUNDS.md | doc | 351 | 22107 | f0d8bf1e5055de34963dae0381ab636c88678542ef92431ec33bb09c3c8134c4 |
| docs/DECISIONS_20261214.md | doc | 777 | 52671 | 414ec5ce9a7e88c76b4fd7f7e37f11f86418dcb425675b975256d028fce731ec |
| docs/ENCODERS.md | doc | 405 | 30493 | f923c2e95566bcbc23f2be07ae08aa38683683daf4505ec9545623825f18eb66 |
| docs/EVALUATION.md | doc | 536 | 43017 | 64ad0449697ef256b1459ebe6eba34b2154070d3deda62d6d073463592662cdb |
| docs/EXPERIMENTS.md | doc | 249 | 16546 | 4df6f313b1d4c217cdca7bfae81eed5a536f85303c9dd5f73172a80b41c8936e |
| docs/FIDELITY.md | doc | 171 | 20504 | c2bc3742e9abe49170915acbb0665fce26e482a377b0675bf64fa9c485fb75ec |
| docs/GRAPH.md | doc | 150 | 10254 | 04b87b2d1e64e65c63792dd94a7c2e22f4cf87a6733dbaa3ff69a9fbc24afb78 |
| docs/INSPECTED_CASES_20261214.md | doc | 100 | 7288 | fb93b3cca412d1d9133af64d7e9febdeb0b53da4c919dd2f420769acbaa14b01 |
| docs/LABELS.md | doc | 858 | 60416 | 7cce62bcd46517c0555df4c24c8ef09808b5bb25cd704207c83219f6da6c27ca |
| docs/LEAKAGE_AUDIT.md | doc | 151 | 17310 | 5b6de8034bbee1653d8ef6e426b8ee020a4dbe70893a5b469e1684b6132cc1d5 |
| docs/M2_AUTOMATED_VALIDATION_20261214.md | doc | 231 | 17124 | 9366178b278efad9a99ff896a692388a84918a7d21fb29929405d7782e68fea5 |
| docs/MANUSCRIPT_CORRECTIONS.md | doc | 121 | 8337 | 7b890eeb613cee5d56bd6c8a82a8a6baab4e243d2ef679a6f5996a6ec0c9d431 |
| docs/OBSERVATION_MODEL.md | doc | 134 | 7963 | a9c3beb549b0fd13c9587bb5ac42f3e69b5a5cd42c03f68a59076d13a2c7ce72 |
| docs/PILOT.md | doc | 272 | 20416 | e6403fd345db0dbc34ee07349cd468738793994226bd3c373bd0c57f5da6ffbb |
| docs/PILOT_RESULTS_20261213.md | doc | 114 | 8183 | 1a8199790885d8561fe01f26eb44d1528d4ed6a8ff806af38b634dabade0d26c |
| docs/PREREGISTRATION.md | doc | 340 | 20186 | 8ba60e70416a36cd07586a0589acf3a64e0a121c079e32bc7cee0b36350ac1ab |
| docs/PROPHUNTER_SPEC.md | doc | 469 | 30004 | 815ac9daeec88b3345cb09a35ed42fd1668d8968998ec21405e6104f3bf6d016 |
| docs/READINESS.md | doc | 414 | 32334 | 1fe2430cd845e0c9883639a56a3b7342a511a6c754878523a2ee479ad6b7ff3e |
| docs/READINESS_REPORT_20261214.md | doc | 414 | 29060 | 376279a2b85951b4890c349b3b95b44f472838005a8945ebf304216cbc572e68 |
| docs/READINESS_REPORT_FINAL_20261214.md | doc | 319 | 18691 | 6dd3dab9701114ed8ea9685fada8dfae377b79f6e0f47d51886ed4755eb1e3ff |
| docs/REFERENCES.md | doc | 202 | 27837 | d737976ea0326c52767422aa5bbcace9d1bc601a0e7a54bdf4fa89d6b81bb2f4 |
| docs/SPLITS.md | doc | 123 | 9989 | f149af2077cd518e6f43c3becd5434143c31a02e6312eb798ad8e13db87329c6 |
| env/ENVIRONMENT.md | doc | 108 | 6927 | 9d2ee5db826d6749488b369d811ffeac7a40ab2f875cc0182799f85a8277f325 |
| env/check_env.py | source | 172 | 8065 | 2449c43063a515a87f110e7291cee3c9ccb9ccc91be7238c5d2e5fb39924d27b |
| env/requirements-forecasting.txt | config | 39 | 2484 | 56d28614d03ecefcc242b6033ba0360601867ace22acf48e6341384987b21ea4 |
| evaluation/__init__.py | source | 1 | 86 | 2643c0b3a8c2256ba997f6dd3f54b21a0b636efc19f23ee7070b0b7d833a2ae3 |
| evaluation/bootstrap.py | source | 94 | 5031 | 49b76d83c8d69179711f1d70f0cf0e0cdd2b8d367838f3eda39192c4ff11a088 |
| evaluation/endpoint.py | source | 333 | 17996 | 4a1e4a1cd0f43c91f47ccde7a989e2683082a4d4b815444de35b64494ea3c501 |
| evaluation/execution.py | source | 84 | 4071 | 05fe6cc3e0509e3b4cbfa9ccd6469dcf1dce0054c9caf81aff5336b30896791f |
| evaluation/landmark.py | source | 402 | 22658 | af7b5c68de211dc49c5de0e5f9fc9ed06eb589e9e12bb403d043242de5f2efd0 |
| evaluation/metrics.py | source | 228 | 9265 | c4441e73ee093f49f816f8ceb35dee32d33044f4b4c6f90ff841527a6e1f345a |
| evaluation/predictions.py | source | 80 | 3998 | 17da1007f66d876641b2ec7f87605dbcf9cb9409726c788bf58b4477e5d3dbf2 |
| evaluation/report.py | source | 503 | 31059 | 48b4c936d4a07d16392e1ad3bf30ef0a0375f42686dfd47bdadc307e2c6f8493 |
| evaluation/runtime.py | source | 56 | 2390 | 33e5b8ab0d12c4d8f0453633002e57d5d012b14a0be6e07ea614ae0f1c20a82e |
| evaluation/subsets.py | source | 100 | 5090 | c4a9792ee6bca875bc1814657c5de1876f9dbeefabb5ee4e48d8b8829de894d7 |
| evaluation/table.py | source | 138 | 7323 | 1a5c6e2c17223591be6d440294fa431d915debd2a112d65cd7889b67ce4ea121 |
| evaluation/thresholds.py | source | 42 | 2099 | 7375ae4c2c1da3865d65c71e7f5b4d50215aba25a3e65a5950f4c40f1688b2f2 |
| evaluation/within.py | source | 531 | 31292 | 68b95ade6b3bb89463af93a489fcd4ead091f0cefed06fd5660cf13111b4b2eb |
| features/__init__.py | source | 0 | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| features/encoders.py | source | 1096 | 57828 | 7a6925eff6dae958552c29c80c400741d4e4cc9f672c6834ef8800da1f1b04b6 |
| features/event_features.py | source | 237 | 11565 | 02553a08a13d728fcedac4ebd929cb9193510bbedaa893488df8d108003e4b2c |
| features/flow.py | source | 253 | 12261 | c46e1b24807ecb3e6d307fe0acd1ca8d94a72050f5f4ac704f10b5eb312fd655 |
| features/prefix_features.py | source | 762 | 36062 | 24767f6d37ef5927db27049765ba9eabbb43d0d94804e00ac9d67b097a5b38bf |
| labels/__init__.py | source | 1 | 89 | 6ed3be7267309fdb871af806b6249bdce3e5eb8ff3fe8c3f1f07643d07c902b6 |
| labels/benign_sensitivity.py | source | 475 | 26562 | 8af42b1af226bc651f65fbf7e1fb5d51c42a8dac101681181501c0b6317d5891 |
| labels/evidence.py | source | 109 | 6339 | aad4e33163f2b01a31e05ffef86232df31caa1ac509d0cfa9fd270e39ef924be |
| labels/export_benign_pseudotargets.py | source | 595 | 29535 | 0a2833d8a15a199b16d4e2db4e42e5d1e55132abd3aa9baa740f9554dfaca98c |
| labels/instances.py | source | 128 | 6569 | 087dab8966c4249df352c607f46eea4fce9c5353894ffbe06e81abbaec455669 |
| labels/ledgers.py | source | 244 | 11573 | e40487d45cb781cc13b4324a9a5bf914954aaeea6e5c63e1be3f791983309bbf |
| labels/m2.py | source | 364 | 20536 | caeadd61c4b82591dc10d6bfe101e2dd6bb573dfafdf415f26b77282c8c18ca4 |
| labels/m2d_bridge.py | source | 244 | 12215 | e53a0ecafbf0aa4b23ee6055ed69cd8e5577869c91b65a943e1f79ea2c3478d5 |
| labels/m3.py | source | 56 | 2722 | e9e6ad8e212bb8a9bde33b259d9892d5a5e18766354228f2f18caf31b93c27fa |
| labels/split_local_calibration.py | source | 140 | 7568 | 6a8ef2e1af0b80b4f1bb9b213e8d4e61e5f5c93105981e31df6ce3940352da18 |
| labels/synthetic_ledgers.py | source | 214 | 11997 | 7fc8c78db3427b5927adbe4613226d5b0587258c69c33a2e5f32be1b86ee833c |
| models/__init__.py | source | 1 | 1 | 01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b |
| models/base.py | source | 82 | 3299 | 1b19371cf15bf675920d74cdd583d51845da13722a0253fb0dbe05d38cae6ee6 |
| models/classical_common.py | source | 204 | 8653 | 2603f3bb19d6a15d43a011fae841d138806d112777a97d0ae6e0c27cc9c2a295 |
| models/dygformer.py | source | 442 | 26286 | 8ee46ff6b17e08931557cd96a0bcd19aab473e79da7576e1663a65a234c91ff9 |
| models/graph_inputs.py | source | 149 | 7504 | e1f6fb043a63f6403fa85b36288b17eba5062ba2530ca15a4429e25a1bf44563 |
| models/gru.py | source | 112 | 6073 | 9824ea0447b4c100c218b90c1895ae09e27d6e5dc8dd8b584913027c9802d81d |
| models/independent_cascade.py | source | 627 | 30222 | 4e6b64366e04c7cc296fc5586019e2e9d22c91b74f1f6abbb44df93de94b22cc |
| models/position_control.py | source | 175 | 9013 | e1d04f5f9f562c32470182a6fc758d5c7346e94a18417aa43b4f5875d7e8f5a6 |
| models/prophunter.py | source | 659 | 38873 | 7b1f6a70ab2e09744f3902c420a480dee0535e4e825e3be7bebd16c308854bb1 |
| models/rgcn.py | source | 227 | 11315 | aa154bafbc77059f5810a6fa05d664d747870d3e771ace631df6bb9c19ee089e |
| models/structural.py | source | 172 | 8775 | 692693d2048bd79a5e1272dde50d60a1c73626b0dede4dc571eea7684ce81ebc |
| models/telemetry_xgb.py | source | 35 | 1903 | e4e7fe4acd38053f5401e4683033734db19359db0988b80585eea9b175d89d21 |
| models/xgboost_model.py | source | 212 | 11153 | 735a76634523ee654ccaa1a67538fdf701a512c073355a35319283a24e802e9f |
| scripts/__init__.py | source | 1 | 72 | aecd070728c1c136a39f76c3fbf045e3522de284565753c95c3e48876552e2aa |
| scripts/audit_manifest.py | source | 1209 | 67105 | e79af956c3b9e25145171b3977add2c1e481754c108b3b6a0b59b1ffbbcad5b4 |
| scripts/audit_observation.py | source | 128 | 6252 | 213780df217816f61a2aa04f739bf50e8ceec7f9f6e11f8bc58ce1277afd305e |
| scripts/build_dataset.py | source | 80 | 3628 | 6d5f5aa5f94b399c4a09a3a1b43c5d3e45590b3059f88cdf80eb0a4b5735f564 |
| scripts/collect_seeds.py | source | 130 | 6039 | 361a1d78d938e6d7b37c1756bc98b77b8e8797614e88617670380e08718910f8 |
| scripts/confirmatory.py | source | 261 | 14461 | 2e1b814036ebd7d5c0218b6ca5bb8a0bd6ee9efcc3377e25dae5c3da764de6d7 |
| scripts/confound_audit.py | source | 742 | 39904 | c65929d11205f75503578b372b0f35f9c8032dab2ba2c10b4ae72e685fff05b2 |
| scripts/embed_events.py | source | 543 | 24576 | a7e591c64b558fe8cdffb625227533a88190810ae7a83687f922347c719b76d5 |
| scripts/evaluate.py | source | 397 | 24764 | 8c3f02bb25f3dd920f25a5ea00f09845e7b2fad61eb236772469fe67163819b9 |
| scripts/evidence_overlap.py | source | 198 | 10819 | b6bd006a83cc3e7e62fc6611d70123bfabf9131aa8ddadcef9a2b7b04ebfadd8 |
| scripts/make_splits.py | source | 220 | 12709 | b38186976458e355609b587fd6cd3f0688e58edbb84ffad9c3c75f58cefe1dff |
| scripts/observable_lep.py | source | 135 | 6936 | 1fa8717d7e3418fba86fe695f2ccbde82cad60c74bf2cd3d695564d6cba2422c |
| scripts/packing_test.py | source | 344 | 18518 | 89238d9ff5c3af4671e85c8a3532ebf09e05ea2f8efeac9f1ee8bbd2d554abfb |
| scripts/pilot.py | source | 2202 | 125908 | 413029253ad825662e51e29f84b3d9a2b3f19917e8d5bcce81beaa3ad9d3e456 |
| scripts/prereg.py | source | 96 | 5364 | e3300d67f3ab39749c17a6ac5e1c1650a56da97dc6733fe00cd097ce3e335f2f |
| scripts/train.py | source | 629 | 35380 | 14cb69049b1f50640f8baa4220e1eb693036c5616f3870ccdc3319cf36950596 |
| scripts/train_classical.py | source | 136 | 7286 | 9cd8576048b8238e880ef5bb8ef2f390e03549730f2357583293492aa3ae2fe6 |
| slurm/README.md | slurm | 167 | 11361 | 631ca937c4a9600d9715e58917df2acd3760483dd67f857e1a6ce9c145044e54 |
| slurm/common.sh | slurm | 217 | 11311 | 4688d01973740367f55935501cb15ca89e74580aa414dd96a5d41e71e126d548 |
| slurm/confound_audit.sbatch | slurm | 61 | 3522 | 8d53196c1cee8e47848f4a29a47605c1ee7cdbb5666563a8ce0bcf1ecef72c02 |
| slurm/cpu_stages.sbatch | slurm | 80 | 4431 | b92bd9cab8c655f807cb741db3b859875b06fd340e8da22838c8f30558c75455 |
| slurm/embed_array.sbatch | slurm | 26 | 1184 | 0bdc641dbee567b389f83a582e5bc81a4ee36a47201da8dcfffcf4ea3987fc25 |
| slurm/embed_collect.sbatch | slurm | 24 | 1065 | d97abc3149dd1da6df6d7d2a3bda8bcb9cdcc8244f6ee8579b95e19976e0869d |
| slurm/embed_interactive.sbatch | slurm | 26 | 1139 | 457c32b2ba5146aab6e4a59663856aad0d13208830e671d4ccdc1ddd056cd214 |
| slurm/eval.sbatch | slurm | 26 | 1145 | eee71b347a7f79cda367d00723c23307ad72bdf2aea71f9129bd384cadaf380e |
| slurm/export_benign_pseudotargets.sbatch | slurm | 41 | 2336 | 06da2c15396715d54a576be4d3b47864a1e84f278ab1c14359f47e9048f588d1 |
| slurm/export_benign_pseudotargets_interactive.sbatch | slurm | 36 | 1908 | 81607218657151d9eb9bcf486e9eee6f9446f6ec1d58c2632944ae92aea4f525 |
| slurm/final_login_chain.sh | slurm | 124 | 9200 | d5b9e98dfca07938f1d78d710ffc2a8a8b298b9333989817d8c0469895b646b1 |
| slurm/hpo_array.sbatch | slurm | 61 | 3142 | 3b535961f4005fc757ef97e3130afdccc4509817794e0e934f9566505540d0d6 |
| slurm/hpo_interactive.sbatch | slurm | 49 | 2285 | cb4b86a1de57f1de7ac0baeb09b37e22e1df1fc08aa24a16de312f09adac36c1 |
| slurm/launch.sh | slurm | 135 | 9512 | 72d3a7879613a65052eea87fad71b14766759f60de847d62a854cee383dba63b |
| slurm/lib.sh | slurm | 76 | 3778 | 1c845e6496e080a3df7069db95cf4e9a0eecbeb5ab82729493c377919a5b0f76 |
| slurm/packing_test_interactive.sbatch | slurm | 25 | 1324 | 4d141e4454ae4b4a1d18ce967a97b28f6f2b4ecf5a184eef0b329aa6b7347d2e |
| slurm/pilot_interactive.sbatch | slurm | 38 | 2187 | 8bda851032fa8d7762d761ff349f24672c12730d9b293b3723e7ab1ea5a1a1f6 |
| slurm/pool.sbatch | slurm | 40 | 2202 | c835e1f25d9ad9ab0a031c7091d9cfd57a5beaac69d7975ccc5645cdc9301fcd |
| slurm/refit_array.sbatch | slurm | 33 | 1627 | 201f921791e69f53d4ff8945b17a3b3192e3213571f0e012f13a4d240848abbf |
| slurm/refit_one.sh | slurm | 32 | 2284 | 1006590b67130800dc0c37f2641e3887f06e3e4b4562a300a0579edd5557d567 |
| slurm/resubmit_until_done.sh | slurm | 39 | 2062 | 4fd62d9e8e4731894a586e62419198124e88c9d54f0b605d17a47488e06a4692 |
| slurm/run_module.sbatch | slurm | 25 | 1066 | b740abbf7ffe2530c273a7e574f323c07534abae9710f5d06fed0548560030c6 |
| slurm/split_local_calibration.sbatch | slurm | 32 | 1857 | 90bc62ce39f572539181bf2152febd6afd027c8b3ac2eef18e0a1f9b38b45f30 |
| slurm/train.sbatch | slurm | 27 | 1140 | 1e084bea6b9d6cf1b6763605c0159bd3a47b5ace371b3cd4e1fe686998a58918 |
| slurm/train_interactive.sbatch | slurm | 27 | 1176 | 348b324bdb904c2a1fa416e881cf76ba5a13dfbde9e8633faaa93247bfda6b88 |
| splits/__init__.py | source | 1 | 79 | 4190a290ce1758d376099b1fdb52a437f3b5feb768c0a851819eac691938ad8c |
| splits/assign.py | source | 361 | 19702 | e2bf6d1fc04b00c2ae46fa758a161d7f729fe93076acbad7f3d9f118dcaec3f7 |
| splits/clusters.py | source | 147 | 6708 | 6d432fae8bf6f7852c7e3f1b6bb7c517a6fd9ef09bbcf520dac78000e01cd9ec |
| splits/strata.py | source | 241 | 11411 | fb600754aad46720f48dbe11e2068afd8014da7e73409c80f04bd7b2cb18c5d8 |
| synthetic.py | source | 218 | 13380 | 443237146775ae64f3d7e5a96140e66de5726d82e5d8f26db7b0beaafb7d1d57 |
| tests/__init__.py | test | 1 | 1 | 01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b |
| tests/conftest.py | test | 19 | 594 | 2b8e0ecfd7f226089365dd0fde22306dc6c1bed0f4fcddabd8b955a384538d24 |
| tests/test_all_methods_contract.py | test | 80 | 3505 | 78e6310f2c2dc86b34cfe2605ebead5929380843749c0dd0af061129e98381aa |
| tests/test_audit_manifest.py | test | 115 | 5700 | df6fca4222321ee2292bd52d7339e1fa51a175c34bbbd5e7535db9f731acb2f9 |
| tests/test_benign_export.py | test | 253 | 12147 | 1c303a413f17736f4e38ae1084b77e8df4990a323fc741c751d47947359d6b15 |
| tests/test_benign_matching.py | test | 478 | 24819 | ddf400bd8229f77794472507729fa4e3bdc3e5657fb82af610477cc52c698a0f |
| tests/test_benign_selection.py | test | 221 | 11564 | 1051c7743535d12973d68c5e5084e7bf8354a55166869b9b6f97da96bbbbcadf |
| tests/test_benign_sensitivity.py | test | 190 | 10948 | 7f5ed1ccd296209351b1894d3cc3b17bf0f5a83aea66f25ff3cf0528e748400b |
| tests/test_classical.py | test | 760 | 36615 | e011191dcfc5aa2a97b9fa88664d9a88f7977d0333f61d7b8634cafebd1049ef |
| tests/test_collect_seeds.py | test | 31 | 1738 | 2a08690bb681f5e3a37e806e03b659ba8f3801b00eaa1d6354b0f853d10cf251 |
| tests/test_confirmatory.py | test | 69 | 3684 | 265d5856981f478b9d5244532013818a36c0b5c030041e8d5a0bd62ef8c51bb1 |
| tests/test_confounds.py | test | 421 | 24257 | 71ca7b70f5f9f8976f82231ab711acc38107200ec03c02abfd1776473ce75629 |
| tests/test_content_equivalence.py | test | 330 | 16051 | 09a90f94d0ee36196a0f2692c9c790e689b35976eb68c0bebb9d16ca0997c3a1 |
| tests/test_core.py | test | 139 | 5843 | c631e6257e2e63fa7f1e8288e09e8695c528df43a3dfa5a2b4127571dc22a112 |
| tests/test_cutoff_semantics.py | test | 199 | 9456 | 6746a0535976109eff7bc1434b70a220f2c77085d3d6ad1d4aa028f17e2d8ad3 |
| tests/test_dataset.py | test | 225 | 13230 | e76e7ce5f24c16fe6d6b15b3a10466fcfc6cc4e5e641f33661b1c4d4fd1af966 |
| tests/test_dygformer.py | test | 438 | 20858 | 84a82a82142ce9330492eab1c7d8a1a969967bb6b8d72e84386b0741035ffb07 |
| tests/test_encoders.py | test | 590 | 31973 | b7f2991933a5f3b92266524436f980a650028f43990ceb13e94b8ce7e5ae8a5a |
| tests/test_endpoint.py | test | 254 | 12934 | 5ffcdd343856cd2541782b0230f76291e93405d9d8e39211cc5b878247e715ad |
| tests/test_eval_populations.py | test | 456 | 28506 | 2bad5b38b4f15ec2d2b080dbc4e9b19a51306811a27e2afe780e63bfbe8943f4 |
| tests/test_gru.py | test | 88 | 3765 | 39714deee3a478dc6e9f91d6fe8d2be3a018a4de56e3882a16998e9e780c5e93 |
| tests/test_hpo.py | test | 159 | 8143 | d5889f9c75c8c3b503c2eeebcee110914529408faa6496952a97cf7c7219e623 |
| tests/test_labels.py | test | 449 | 23997 | 841e02c157f3fb2a793c6c9a67d914cab329edaae2db648ca0f557951253a92c |
| tests/test_landmark.py | test | 170 | 10227 | 550dc89a3cf1455da57e6d43668643ce4e2b22aef97f8bb8913c662c283a7427 |
| tests/test_lep_prohibition.py | test | 237 | 12847 | fe82f69a273275b3794edb632445e49fac151d52bfaf91738ed1153d351361a0 |
| tests/test_lockstep_training.py | test | 25 | 1272 | 2f110eaaff4de7353d8a1196ef6cbdf1ae6e1a9a88b7d2d6376576e199867645 |
| tests/test_metrics.py | test | 275 | 14172 | f88a61c30a6101e38148a35aebb7e19750231867530f721a6dedebafc16bd960 |
| tests/test_neural_trainer.py | test | 216 | 9554 | b1594112a9950c667f73e653dcc71e1b807e67c5b0ed274f5d1dd5812182cfff |
| tests/test_observation_model.py | test | 138 | 6371 | 39556e65d05c66daa8be39a44eb0315667f1c76e0ea995cfe66ed01dc196bc6a |
| tests/test_official_equivalence_dygformer.py | test | 207 | 11212 | 9f95d12269ee2b6217753b6a596c75985c97e21f6612c1c3a26c051be3918cf4 |
| tests/test_official_equivalence_prophunter.py | test | 307 | 17481 | 8a64cd70b4fb3406ab8ffd9a2a93d905e5263c1c19afccf09ebd92eac91fe310 |
| tests/test_official_equivalence_rgcn.py | test | 144 | 6650 | 0c36be0cb53cfc4d514f67410406931bc5a4d65e20f2026d98a5046a9be5341a |
| tests/test_pilot.py | test | 387 | 24256 | 17eac4ebe0242f221919e73477d083b7891611f6fc1f0c0173200ecb6053921f |
| tests/test_position_control.py | test | 23 | 1083 | 2ad36418df46f6aaccc33ed8956a7fe12c08a6c4c578a8a0184ce56666f19d61 |
| tests/test_prophunter.py | test | 793 | 40116 | 21d347cac0c4cb9564c33606c31b61ea49e7b43f5ad2b84d2e3dda30370d76a4 |
| tests/test_rgcn.py | test | 360 | 16386 | d088c4fa2d159895c375824b00e07b68ab478711824f310151524d919e50d619 |
| tests/test_slurm.py | test | 325 | 18372 | 7471cdcd9df681c5b8ae539ae5ba67783c2830218a92b5db037fc122f310647f |
| tests/test_splits.py | test | 410 | 21511 | 801089a2ddf1c59187be3baa5d96010b61a42345ca948c89c2d9c311c6c2ce02 |
| tests/test_subsets.py | test | 67 | 3565 | 979efe72d7be24f9e443e662d55d01f5ceb325e82d492488cc2428ce5f8f583a |
| tests/test_train_cli.py | test | 190 | 10810 | 94df4f47e7e5e408bfa392678ef012cbf4bbd4c5a83888ff7fc3563aece221d2 |
| tests/test_within_lep.py | test | 275 | 15609 | 459ce7b8ccac044f65e09b7122f63dba2e744adfde47ff40d39bcf6197e25637 |
| training/__init__.py | source | 0 | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| training/hpo.py | source | 268 | 14154 | e8d1ad100307b4d54d9685cae431eaf3139f3c9000785633acd55b6c2f9bd7a2 |
| training/neural.py | source | 377 | 20765 | a09fe097cf2f923e26ce8a2aa54ecd483e6bb46a327afbae0296ecc5e7a451b6 |
| training/selection.py | source | 100 | 5553 | e33cf1460b8e7f39065870a63d3a23d3fda3f44d0fc7ef966ad42daa1fbf8a4a |
