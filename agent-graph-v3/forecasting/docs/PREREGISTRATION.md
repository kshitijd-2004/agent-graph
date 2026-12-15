# Pre-registered analysis plan: AgentProp forecasting (B8)

Status: **DRAFT, awaiting the author's approval of the readiness report.** Amended 2026-12-14 (second author
message):
- human validation withdrawn;
- prospective landmark sensitivity, held-out topology and family, and the evidence-free training refit added;
- GPU packing disabled.
- Approved decisions: `DECISIONS_20261214.md`, as modified by the author on 2026-12-14.
- The binding record is `PREREGISTRATION.json`, written by `scripts/prereg.py` after the corpus and label freeze and
  committed to git before any B8 training.
- The record hashes this file, the code, the configs, the split manifest, the cache manifest and the label inputs.
- `scripts/confirmatory.py --split test` refuses to run if any of those hashes changed.
- No adaptive decision may use test performance. Everything below is fixed before any model is trained on the final
  corpus.

Scientific question: do temporal dependency graphs carry **execution-specific** forecasting value for future
instrument-defined M2 alarms? The design must remain defensible if PropHunter does not beat the strongest baseline.

## 1. Target and claims language

**Label.** `y = 1` iff the execution will receive a calibrated M2 alarm from the frozen deterministic instrument.
- Instrument: m2d-1.0.0-rc1, applied to the final corpus.
- These are **instrument-defined alarms**.
- They are **not** human-validated semantic divergence. **No human-rater validation will be conducted** (author
  decision 2026-12-14).
- Validity evidence for M2 comes from the **model-assisted** automated validation of
  `M2_AUTOMATED_VALIDATION_20261214.md`. It is reported as model-assisted, **never** as human-established ground
  truth.
- They are **not** evidence of causal propagation.

**Allowed wording:**
- "forecasts a future instrument-defined M2 alarm before the affected agent's checkpoint" (handoff level);
- "early warning before the alarming checkpoint act" (event level).

**Not allowed without further evidence:**
- "detects semantic propagation";
- "predicts causal propagation";
- "generalizes across domains or topologies" (only for the settings that were actually run, §8).

## 2. Data, splits and test hygiene

**Corpus.** The frozen final corpus: TRC-v2 plus the 180 recovered SciFact TRC cells, once integrated (§9). All
artifacts are rebuilt from the `final` profile:
- benign export;
- cache, including evidence onsets;
- embeddings;
- split manifests.

**Split.** `in_distribution`, seed 0, fractions 0.6 / 0.2 / 0.2, grouping `cluster_ticker`.
- `cluster_ticker` = related-document cluster ∪ FinQA ticker across years ∪ the two hand-written links.
- Salt `agentprop-forecast-split-v2-20261214`: one deterministic salt, fixed before any final manifest exists, never
  re-drawn.
- The split is integrity-checked by `splits/assign.py::integrity`. Every group, related-document cluster and fixture
  lies in one split, which includes benign repetitions and the M2 references of every target (same fixture). No
  benign training execution comes from a validation or test cluster. Generation fails on any violation.
- Manifests record `fixture_group`. The cluster bootstrap resamples these split groups.

**Test exposure history (disclosed).**
- No forecasting model has ever been scored on any test split.
- On 2026-12-13 the provisional confound audit (job 3775215) scored reference baselines on the provisional seed-0
  test split (stratum priors, LEP / condition oracles, campaign probes, the position reference).
  - Those outputs are preserved for audit in `scratch/confounds/trcv2_provisional/superseded_testsplit_20261213/` and
    may never be used for tuning or selection.
  - That partition no longer exists: the grouping and salt changed.
- Corpus-level label statistics from benchmark construction (alarm rates by LEP, family and so on) informed the
  evaluation design. Their effect was conservative.

**Feasibility.** Split feasibility counts labels on train and validation only. No test label is read before §5.

## 3. Primary endpoint (confirmatory)

**Setting.** Handoff level, primary scope, M2.
- Primary scope = perturbed executions; alarms (`alarm`) vs complete-evidence negatives (`neg_complete`).
- Benign executions are excluded from the endpoint. They are used in training (D2) and in the secondary
  operational scope.

**Rows.** One row per (execution, handoff landmark k).
- `c_k(x)` is the k-th handoff-checkpoint cutoff, for k = 1, 2, 3, 4.
- A row exists iff `c_k(x) < E(x)` (the `submit_final` issuing call).
- For an alarm, it also needs `c_k(x) < min(issue(l), t2(l))`: the **evidence-free** boundary (`labels/evidence.py`).
  - The prefix contains neither the alarming checkpoint act nor any version of a file on the alarmed checkpoint's M2
    evidence surface.
  - The surface is the alarmed role's current files and, for final checkpoints, the submitted file whoever wrote it.
  - The alarmed role's own earlier drafts of those files are excluded too.
  - This is computed with the instrument's own replay code.
- Row score = the method's event-level prediction at `c_k(x)`.

**Design cell (level L0).** LEP × propagation mode × task family × topology × collection campaign × CW wiring, crossed
with k.
- Within a cell, perturbation identity, task family, topology, propagation mode, campaign, wiring (experimental
  configuration) and handoffs-so-far are all constant.
- So any score that depends only on them scores exactly 1/2 (tested).

**Statistic.**
```
AUROC = Σ_c Σ_{a ∈ A_c, b ∈ B_c} [s_a > s_b + ½·1(s_a = s_b)] / Σ_c |A_c||B_c|
```
- Summed over every cell with at least one alarmed and one negative row.
- Pair weighting: every within-cell (alarm, negative) pair counts once.
- It is the probability that an alarmed execution outranks a negative execution of the same design cell at the same
  landmark.

**Sparse cells.** A deterministic ladder of cell definitions:

| level | fields |
|---|---|
| L0 | as above |
| L1 | LEP × mode × family × topology |
| L2 | LEP × family × topology |
| L3 | LEP |

- `prereg.py` takes the **first level whose validation rows meet the support thresholds**. It counts labels only.
- Thresholds: ≥ 5,000 within-cell pairs, ≥ 200 alarmed executions in two-class cells, and ≥ 90% of alarmed executions
  with rows covered.
- The level is recorded and then fixed for selection, early stopping and test.
- On the provisional corpus L0 met the support thresholds (16,078 pairs; 590 of 607 alarmed executions covered, 97%).

**Minimum support and coverage reported.**
- Rows, cells, two-class cells, cells meeting 20 / 20, pairs.
- Alarmed and negative executions with rows and covered.
- Alarm rows removed by evidence.
- Expected single-method 95% CI half-width at test scale: about 0.03–0.036 (validation-scale simulation).

**Two settings, two questions (approved 2026-12-14; reported in separately labelled tables, never pooled).**

| | primary: retrospective, evidence-free | sensitivity: deployable, prospective landmarks |
|---|---|---|
| question | does the method rank executions that will alarm **before** the scored divergence is observable in the prefix? | how would a monitor deployed at the k-th handoff rank executions? |
| row rule | handoff landmarks, with rows at or after the M2 evidence onset (t2) **removed with hindsight** | the k-th `agent_handoff` event, standard at-risk set, **no** evidence exclusion |
| available at prediction time | no: the exclusion uses each execution's future M2 evidence | yes: one rule for both classes, no lookahead |
| supports claims about | forecasting ahead of observable divergence (confirmatory, Holm) | deployment-time ranking, including recognition of already-visible divergence (descriptive) |

A forecasting claim rests only on the primary column. A deployability claim rests only on the prospective column, and
is never described as forecasting.

**Sensitivities (secondary, reported, never selected on).**
- **Prospectively identifiable landmarks** (approved 2026-12-14; `endpoint.PROSPECTIVE`).
  - Rows a deployed monitor could identify at prediction time, by one rule for both classes: the k-th
    `agent_handoff` event itself (no lookahead over routing transitions), at risk iff the alarming checkpoint has not
    been issued (standard landmark at-risk set).
  - **No** hindsight evidence exclusion.
  - Same design cells, predictions and two-level bootstrap. Reported with unadjusted paired differences.
  - It includes rows whose prefix already shows the scored evidence, so it measures deployment-time ranking,
    including recognition of observable divergence.
- Equal weight across LEPs: the mean of the per-LEP pooled statistic.
- Per landmark k.
- The `checkpoint_issue` boundary, which keeps evidence rows.
- Levels L1–L3.

## 4. Model selection, early stopping and tuning

**Selection statistic.** Every learned method's early stopping, XGBoost round selection and HPO trial choice
maximize the §3 statistic on the **validation** split.
- Selection population: perturbed executions (D3).
- Evidence-free rows, k ≤ 4, at the run's validation-chosen level.
- Implemented in `training/selection.py`.
- The model never reads EvalMeta: it receives opaque (execution, cutoff, cell) rows only.
- Deterministic fallbacks:
  - non-finite scores → −inf;
  - no within-cell pair → pooled execution-balanced AUPRC on the same validation instances, recorded per call.
- The pooled exec-balanced AUPRC is recorded as a secondary metric.

**Budgets.**

| method class | trials | default trial | search |
|---|---|---|---|
| neural: PropHunter, GRU, DyGFormer (R-GCN optional) | 8 each | the published / official default; shared optimizer lr 1e-3, weight decay 1e-4 | 7 seeded random draws; lr ∈ [1e-4, 1e-2] and weight decay ∈ [1e-6, 1e-3] for all |
| classical (structural, XGBoost ± content, telemetry ± time, Independent Cascade variants) | 20 each | — | XGBoost content PCA width ∈ {8, 32, 64} |
| position controls | single fit | — | — |

- Neural max epochs 30, patience 5.
- Budgets are equal within each class; the classical baselines get more trials than the proposed model
  (conservative).

**Seeds.**
- Five training seeds (0–4) for every stochastic primary method: the selected trial, plus refits 1–4 at the selected
  configuration, never re-tuned.
- Structural is deterministic (one seed).

**Seed escalation.** Pre-specified; validation only; symmetric across methods.
- After the five-seed refits, compute each primary learned method's validation endpoint SE = SD / √5.
- If any SE exceeds 0.005, add five seeds to **every** primary learned method before test is scored.
- The rule never reads a difference between methods (`scripts/confirmatory.py --split val`).

## 5. Confirmatory comparisons and statistics

**Family (Holm, family-wise α = 0.05).** PropHunter minus each primary baseline:

| comparison | question it answers |
|---|---|
| PropHunter − structural (Katz / reachability) | is machine learning necessary? |
| PropHunter − XGBoost (`xgboost_content`, content PCA searched) | is deep learning necessary? |
| PropHunter − GRU (same per-event inputs, no graph) | does explicit graph structure add value beyond temporal sequence modelling? |
| PropHunter − DyGFormer | does PropHunter improve on an existing temporal-graph architecture? |

**Statistic.** The difference of seed-mean endpoint values on **identical rows**: the same test executions,
landmarks, cells and evidence exclusions for every method.

**Uncertainty: two-level bootstrap**, 2,000 replicates, seed 20270301.
- Each replicate resamples split groups with replacement. The multinomial draw is **shared** by all methods and
  seeds, which makes the comparisons paired.
- Within each method, the training seeds are resampled with replacement.
- So intervals include fixture-cluster and training-seed variability.
- Reported per comparison:
  - effect size (difference) with 95% percentile interval;
  - two-sided bootstrap p;
  - Holm-adjusted p and decision;
  - per-method seed means, seed SD and every seed's value.
- Conclusions rest on the effect sizes and intervals. Significance is reported, not relied on alone.

**Secondary comparisons.** Descriptive, unadjusted, labelled. PropHunter minus each diagnostic:
- operational telemetry XGBoost, with and without time;
- Independent Cascade ± content, and its stacked IC + position variants;
- content-free XGBoost;
- the enhanced position control, with and without elapsed time;
- R-GCN, if run.

These establish skill **beyond operational telemetry and residual within-landmark position**. The design cells
already remove perturbation identity, family, topology, mode, campaign and wiring.

**Privileged diagnostics.** Never rows, never compared, never tuned:
- the LEP oracle;
- the design-cell oracle: the training alarm rate of the execution's design cell. It is exactly ½ on the endpoint;
  its within-LEP and pooled AUROC show how much design-level knowledge alone reaches;
- the observable-LEP classifier.

## 6. Baselines and information access

| method | role | inputs |
|---|---|---|
| PropHunter (TGN adapted) | proposed | shared per-event inputs + the typed temporal prefix graph (13 relations incl. `depends_on`) + context |
| GRU | primary | the SAME per-event inputs (shared `NodeInputEncoder`: type, role, tool, artifact kind, telemetry scalars incl. the two dependency counts, time, content) + context; no graph |
| DyGFormer | primary | shared per-event inputs + temporal graph neighbourhoods + context |
| XGBoost (`xgboost_content`) | primary | prefix features: structure, temporal, telemetry, roles, artifacts, dependency, context, content PCA {8, 32, 64} |
| structural (Katz / reachability) | primary | time-respecting flow graph; transparent heuristic or logistic combination |
| telemetry XGBoost ± time | diagnostic | runtime telemetry (± timing) + context |
| Independent Cascade ± content (± stacked position) | diagnostic | cascade on the flow graph; read position-matched (it is monotone in t) |
| XGBoost content-free | diagnostic | as XGBoost without content |
| position control (enhanced; + elapsed-time variant) | diagnostic | position, handoffs, roles, acting role, last event type, events since stage start, issuing-call flag, context |
| R-GCN | optional (deferred) | shared per-event inputs + static relational graph |

Independent Cascade and Katz are compared only on matched-landmark statistics. The primary endpoint is
landmark-matched. Their pooled values are shown for transparency only.

## 7. Ablations

All ablations run at PropHunter's selected configuration with the same optimizer, epochs, patience and early-stopping
statistic. Ablated inputs are zeroed with widths kept, so the parameter count is identical (tested).

**Claim-bearing: three seeds (0, 1, 2).**

| ablation | removes | keeps |
|---|---|---|
| `no_dependency_information` | every explicit dependency record: `depends_on` interactions (messages and temporal neighbourhoods) **and** the two dependency-derived scalars (`log_n_deps`, `n_cross_actor_deps`) | the other 12 relations, content, the other telemetry, time |
| `no_memory` | TGN memory (embedding = graph attention over inputs) | everything else |
| `no_content` | content embeddings (zeroed) | — |
| `no_telemetry` | operational telemetry scalars (zeroed) | — |

**Exploratory: one seed, labelled as such.**
- PropHunter `no_dependency_edges` (edges only, dependency counts kept: contrast with the strict ablation),
  `no_temporal_information`, `no_relation_types`.
- GRU and DyGFormer `no_content`.
- XGBoost feature-group ablations (CPU).

**Interpretation.**
- PropHunter − GRU answers "graph vs sequence with the same inputs".
- `no_dependency_information` answers "do the explicit dependency records help, everything else fixed".
- Neither alone isolates "graph structure": the GRU also differs in architecture, and the ablation keeps the other
  relations. Both are reported together.

## 8. Generalization (critical secondary; all approved 2026-12-14)

**Common protocol.** Every learned method runs at its trial-0 default with 3 training seeds (`launch_setting …
defaults`). Early stopping and Platt use the held-out-free validation split.

**Held-out LEP strict** (4 manifests):
- every learned method at its trial-0 default (no HPO), 3 training seeds;
- early stopping and Platt on the held-out-free validation split;
- the same endpoint on the held-out LEP's test rows, where design cells reduce to mode × family × topology ×
  campaign × wiring;
- reported next to each method's in-distribution trial-0 result, separating "defaults vs tuned" from "seen vs
  unseen LEP".

**Held-out topology strict** (3 manifests) and **held-out task family** (3 manifests), same protocol.
- In held-out topology the design cell has no topology dimension; in held-out family, no family dimension.
- Each is pre-registered now, so neither is decided after seeing the other's results.

No cross-domain or cross-topology claim is made without the corresponding setting.

## 9. Sensitivities and robustness (secondary; reported, never selected on)

**Evidence-free training refit** (exploratory, approved 2026-12-14).
- The selected configuration of each neural method, trained with `--boundary evidence_free`: positives end before
  the scored evidence, for perturbed and benign alarms alike.
- `--from-selected`, 1 seed, scored on the primary endpoint.
- It shows whether training on detection-prone positives changes the conclusions.

**Benign training dependence.**
- Refit without benign training executions (`--train-condition perturbed`), PropHunter and every primary learned
  baseline, 3 seeds.
- Plus K = 20 evaluation-time benign-selection replicates for the operational scope, thresholds fixed.

**Calibration.**
- `within_split` (split-local) and `train_units` (training-only: a prospective monitor calibrated without
  evaluation-cluster data) label sets.
- Reported: label agreement, coverage differences and test metrics under each relabelling, without refit.
- The calibration population, thresholds and exclusions are recorded.

**Detection vs forecasting.**
- Event-level results with lead-time strata (`events_to_onset` ≥ 4 and ≥ 8, `checkpoints_to_onset` ≥ 2) and the
  `evidence_free` and `stage_start` restrictions, read against the position control.
- Coverage and the share of instances with evidence overlap are reported (on the provisional corpus: 21.1% of
  positive-instance weight; 28.3% of landmark rows, all from final-answer alarms).

**Data and labels.**
- The unseen-company test subset (FinQA and SciFact only; code-review repositories are shared, stated as a
  limitation).
- The m2d evaluation half only (E).
- The operational scope with and without held-out benign repetitions.
- Within-LEP, pooled and position-matched columns.
- Campaign / month strata and the joint LEP × landmark families.

**Calibration metrics.** ECE and Brier after one Platt map fitted on each method's perturbed-validation predictions
(parity across neural and classical). Simulated chance AUPRC in small cells.

## 10. M2 validation (model-assisted; not a prerequisite of B8)

- **Human-rater validation (Protocol A) is withdrawn** (author decision 2026-12-14). It is not a prerequisite of B8,
  and no claim of human-validated semantic or causal propagation is made.
- M2 is examined by the automated, model-assisted framework in `M2_AUTOMATED_VALIDATION_20261214.md`.
- Its results are reported as **model-assisted validity evidence** for the instrument. They never become forecasting
  labels and never change the frozen instrument: rc1 stays frozen.
- If the framework revealed a defect that required changing the instrument, that would be a new instrument version
  with new labels and a complete rebuild and rerun. That would be an author decision, never automatic.

## 11. What is not pre-registered (exploratory)

- Everything labelled exploratory above.
- R-GCN, M3 forecasting, additional split seeds, the zero-shot LLM monitor: deferred, and reported as exploratory if
  run.
