# Evaluation

Code: `forecasting/evaluation/` (`metrics.py`, `table.py`, `execution.py`, `bootstrap.py`, `landmark.py`,
`within.py`, `report.py`, `runtime.py`, `predictions.py`, `thresholds.py`); CLI `forecasting/scripts/evaluate.py`;
selection in `forecasting/training/hpo.py` and `forecasting/scripts/train.py`. Tests: `tests/test_metrics.py`,
`tests/test_landmark.py`, `tests/test_within_lep.py`, `tests/test_eval_populations.py`, `tests/test_dataset.py`,
`tests/test_train_cli.py`, `tests/test_lep_prohibition.py`.
Evaluation may read `EvalMeta` and execution-level labels; models never do (they receive
`ForecastDataset.model_view()`; LEP identity is prohibited from every forecasting model, §11 and
docs/LEAKAGE_AUDIT.md).

Notation as in docs/LABELS.md §2: an execution `x` contributes cutoffs `T(x) = {t : t < E(x)}` (negatives) or
`{t : t < min(E(x), b(x))}` (alarms), `E(x)` the instance end (`policy.instance_end`), `b(x)` the onset boundary
(`policy.onset_boundary`). Unknown M2 calls and executions without a call are never instances.

## 1. Evaluation scopes (approved)

| scope | executions | negatives | role |
|---|---|---|---|
| **`primary`** | perturbed only (`EvalMeta.condition == 'perturbed'`) | complete evidence (`neg_complete`) | **headline scientific result** |
| `operational` | benign and perturbed | complete evidence (`neg_complete`, `benign_neg_complete`) | broader operational monitoring setting, reported separately |

* Positives are `alarm` (and `benign_alarm` in the operational scope). Unknowns stay excluded.
* **Incomplete-evidence sensitivities** are reported for BOTH scopes: `robust_incomplete` (complete +
  robust incomplete negatives) and `decision_relevant` (complete + decision-relevant incomplete negatives). They are
  evaluation-only and never used for selection or thresholds.
* The report names the headline: `report['headline'] == 'primary'`. `report['headline_summary']` puts the primary
  scope's pooled metrics next to its within-LEP, position-matched and joint LEP × position metrics, for the method
  and the position-only control, with paired differences (§9).
* M3 has only the primary scope (`operational.available = false`: M3 has no labels for benign executions).
* **Retained analyses (approved requirement 3):** the position-only control (§6.5), position-matched evaluation
  (landmarks, matched opportunity, position bins, §6.2–6.4), timing-free sensitivity configurations
  (docs/CONFOUNDS.md §4.6), campaign and wiring strata (§8), and the operational scope. The within-LEP and joint
  evaluation (§9–10) is added next to them, not instead of them.
* The scopes are sliced from one test population, by default every determinate call (`evaluation.test_population:
  all_determinate`). `scripts/train.py` writes M2 test predictions on that population, so the sensitivities are
  scored. When an older predictions file lacks some executions, `prediction_coverage` records them; a missing
  execution of a complete-evidence population is an error (the scopes must be fully scored).

## 2. Protocol (selection, thresholds, test)

The hyperparameter-search protocol is `training/hpo.py`: identical seeded random search and trial budget for every
learned method. On top of it:

1. **Training population.** Alarms + complete-evidence negatives of BOTH conditions (`policy.population: primary`)
   by default. `--train-condition perturbed` (`evaluation.train_condition`) drops benign executions from TRAINING
   only — a sensitivity that removes any dependence on benign pseudo-target labels. Validation and test are never
   condition-filtered by it.
2. **Selection population.** HPO selection uses `hpo.selection_metric` (execution-balanced AUPRC, event level) on
   validation executions of the selection population: `perturbed` by default (`--selection-population`,
   `evaluation.selection_population`), matching the primary scope; `all` is the alternative. The evidence
   population of the selection set follows the training population (complete-evidence negatives by default).
   With `--fit-val selection` (default; `evaluation.fit_val_population`) the validation data passed to `fit`
   (early stopping, Platt scaling) are restricted the same way, so epoch / round selection optimizes the same
   target; `--fit-val all` passes every validation execution. The restriction never changes the trial budget
   (tested). Trials record `selection_population_effective`; `--select` refuses trials selected on another
   population. Selection, fit-validation population and training condition are recorded in
   `selected/manifest.json` (`selection_population`, `fit_val_population`, `train_condition`,
   `test_prediction_population`, `selection`) and in the prediction files' meta, which the report copies into
   `protocol`.
3. **Validation populations, calibration and thresholds (D3, approved).** Author: "Use perturbed-only
   validation for early stopping, primary hyperparameter selection, and primary threshold calibration. Calibrate
   the combined operational evaluation threshold separately using its corresponding validation population."

   | what | validation executions | set by (default) |
   |---|---|---|
   | HPO selection (`hpo.selection_metric`) | perturbed only | `--selection-population`, `evaluation.selection_population` (`perturbed`) |
   | early stopping (neural epochs; XGBoost, telemetry-XGBoost and position-control rounds) | the fit-validation population = the selection population | `--fit-val`, `evaluation.fit_val_population` (`selection`, i.e. perturbed only) |
   | probability calibration: Platt scaling (XGBoost ± content, telemetry XGBoost ± time, Independent Cascade ± content, structural) | the fit-validation population (perturbed only) | same |
   | **primary threshold** | perturbed validation executions: `alarm` vs `neg_complete` | `report.scope_thresholds` |
   | **operational threshold** | ALL validation executions, benign + perturbed: `alarm`, `benign_alarm` vs `neg_complete`, `benign_neg_complete` (the same complete-evidence negative definition in both conditions) | `report.scope_thresholds` |

   R-GCN, DyGFormer and PropHunter have no post-hoc calibration (their sigmoid output at the early-stopped epoch
   is the score); the position-only control has no Platt step. **Calibration is fit once, inside `fit`, on
   perturbed-only validation, and serves both scopes**: the operational scope scores benign executions with
   probabilities calibrated on perturbed validation executions, and the prevalence difference between the
   perturbed-only and the combined population is absorbed by the operational THRESHOLD (chosen on the combined
   validation population), not by recalibration. Hence operational ECE / Brier measure how perturbed-calibrated
   probabilities transfer to the combined population; they are not a calibration claim for it. `--fit-val all`
   (every validation execution for early stopping and Platt) is a sensitivity, never the default.

   Both thresholds use `evaluation.threshold_rule` (`max_f1`, or `alert_rate` with `target_alert_rate`), computed
   by `evaluation/thresholds.py::choose_threshold_fast` (O(n log n); equality with `hpo.choose_threshold` tested).
   Validation predictions cover every validation execution of the training population (`scripts/train.py`
   writes them for benign executions too); incomplete-evidence validation negatives never enter a threshold. Each
   scope's threshold is used for every thresholded metric of that scope (both levels, its incomplete-evidence
   sensitivities, strata, landmarks). Each compared method keeps its own thresholds; the LEP oracle diagnostic
   (§11) has none.

   Recorded: `thresholds`; `threshold_records` and each scope's `threshold_record` (`condition`, `population_set`,
   the `populations` present, `validation_population`, counts and `by_condition` counts); `threshold_populations`;
   `validation_populations` (`hpo_selection`, `fit_validation`, `early_stopping_and_platt_calibration`, per-scope
   threshold populations). Without the benign export there are no benign validation executions, and
   `by_condition` shows that the operational threshold was then chosen on perturbed executions only.

   Tests (`tests/test_eval_populations.py`): `test_scope_thresholds_use_matching_validation_population`;
   `test_operational_threshold_is_chosen_separately_on_the_combined_validation_population` (benign validation
   scores move only the operational threshold; incomplete-evidence negatives move neither);
   `test_selection_early_stopping_and_platt_default_to_perturbed_validation` (defaults; a structural model fitted
   through `train.fit_one` with default arguments has exactly the Platt parameters of a fit on perturbed-only
   validation, which differ from a fit on all validation); `test_selection_ignores_benign_validation_instances`.
4. **Test once**, with the selected model and thresholds. Held-out settings: validation never contains the held-out
   value (docs/SPLITS.md). Report the mean and range over split seeds plus each seed's cluster-bootstrap interval;
   never pick the best seed.
5. Sensitivities (manuscript-literal boundary, incomplete-evidence negatives, benign policies, split-local
   calibration, training condition, selection population `all`, prefix-position sensitivities of §6) are separate
   evaluations of the same protocol, never used for selection.

Predictions file (`predictions.py`): `.npz` with aligned `uid` (str), `cutoff` (int64), `score` (float64), one per
instance, plus a `meta` JSON string. `Forecaster.score(ds)` output can be saved with
`save_predictions(path, scores, ds.cutoffs_by_uid(), meta)`.

## 3. Weightings

Every instance-level metric is reported twice: **prefix-level** (weight 1 per instance) and **execution-balanced**
(weight `1/n_x`, each execution counts once). Long executions dominate the prefix level; the execution-balanced
level is primary for selection. Neither weighting removes the prefix-position artefact of §6.

## 4. Instance-level metrics (`metrics.py`)

| Metric | Definition |
|---|---|
| AUROC | trapezoidal ROC area = `P(s+ > s-) + ½ P(s+ = s-)` under the weights (= sklearn `roc_auc_score`, tested with ties and weights) |
| AUPRC | step-wise average precision `Σ (R_k − R_{k−1}) P_k` over distinct thresholds (= sklearn `average_precision_score`, tested); always reported with the class **prevalence** (its chance level) |
| precision / recall / F1 | at the scope's validation threshold; alert iff `s >= threshold` |
| alert rate | weighted fraction of ALL instances alerting; false-alert rate = fraction of negatives alerting |
| alert-rate vs recall curve | at every distinct threshold (thinned to ≤ 200 points); plus recall at alert-rate and false-alert-rate budgets (default 1, 5, 10, 20 %) |
| ECE | 10 fixed equal-width bins on [0, 1], bin = `min(floor(10 s), 9)`; `Σ_b W_b/W · |ȳ_b − s̄_b|` |
| Brier | weighted mean of `(s − y)²` (= sklearn, tested) |
| horizon | positives binned by `events_to_onset` ∈ [1,2), [2,4), [4,8), [8,16), [16,32), [32,64), [64,∞), each against ALL negatives: AUROC, AUPRC + prevalence, recall at threshold |

## 5. Execution-level metrics (`execution.py`)

For threshold `th` and an execution's eligible cutoffs `T(x)`:

* **early-warning recall** = alarmed executions with at least one alert (`∃ t ∈ T(x): s_t >= th`) / alarmed
  executions — repeated alerts in one execution count once (tested);
* **false-alert rate** = negative executions with any alert / negative executions;
* **lead time** from the FIRST alert `t*` to the onset boundary: events `b − t*`, handoff checkpoints
  `#{u : t* < c(u) <= c(ℓ)}`, seconds `t_rel(b) − t_rel(t*)`; mean, median, quartiles over warned executions;
* **execution AUROC / AUPRC** of `max_t s_t` (threshold-free ranking of executions).

These are NOT opportunity-matched: negatives have more cutoffs than alarms (§6.4). The matched versions are in
`position_sensitivity.*.matched_opportunity`. At the handoff level the same definitions apply to handoff-cutoff
instances only.

## 6. Prefix truncation, unequal opportunities, and the position sensitivities (`landmark.py`)

### 6.1 How the artefact arises

Let `n(x) = |T(x)|`: `E(x)` for a negative, `min(E(x), b(x))` for an alarm. The class-conditional distribution of
the cutoff is, at the prefix level, `p(t | y) ∝ Σ_{x: y(x)=y} 1[t < n(x)]`, and under execution balancing
`p(t | y) = mean_{x: y(x)=y} 1[t < n(x)] / n(x)` — uniform on each execution's own `[0, n(x))`. Positives are
truncated at onset, so `n(x)` is smaller for alarms and `t | y=1` is stochastically smaller than `t | y=0` under
BOTH weightings. Any score `g(t)` that decreases with prefix position then has
`AUROC = P(t+ < t−) + ½ P(t+ = t−) > ½` without forecasting anything. Example (tested in
`test_landmark.py`): alarms with cutoffs 0..14 and negatives with 0..39 give `AUROC(−t) = 480/600 + ½·(1/40) =
0.8125` at both weightings. Execution balancing removes the dominance of long executions, not this artefact.

**Unequal opportunities.** Execution-level metrics built from `any_t` / `max_t` over `T(x)` give a negative
`E(x)` chances and an alarm only `min(E(x), b(x))`. For i.i.d. continuous noise
`P(max_alarm > max_negative) = n_a / (n_a + n_n)` (15 vs 40 cutoffs: 0.27), so the unmatched execution AUROC and
the false-alert rate are distorted in a direction that depends only on lengths.

The position-only control (`models/position_control.py`) is RETAINED as the reference for all of this: a method's
skill should be read against it under the sensitivities below, which are computed from the SAME per-instance
predictions (no retraining): event-level instances contain every eligible cutoff, so any landmark that precedes an
execution's bound is already scored.

### 6.2 Handoff landmarks (landmarking; van Houwelingen 2007)

Landmark `k = 1..K` (`--landmark-k`, default 6) is the cutoff `c_k(x)` of the k-th handoff checkpoint of `x` in
stream order (`core.checkpoints.handoff_cutoffs`). `x` is **at risk** at `k` iff `(x, c_k(x))` is an evaluated
instance: `c_k(x)` exists, `c_k(x) < E(x)`, and for an alarm `c_k(x) < b(x)` (the active onset boundary; `b =
issue(ℓ)` by default, and earlier handoff cutoffs are always below it). One row per at-risk execution: score
`s_{c_k(x)}(x)`, label `y(x)`. This is the landmark-dataset construction of dynamic prediction (van Houwelingen,
H. C. (2007), *Dynamic prediction by landmarking in event history analysis*, Scandinavian Journal of Statistics
34(1):70–85, doi:10.1111/j.1467-9469.2006.00529.x): prediction at a common time point among the subjects still at
risk. Alarms and negatives are compared after the same number of handoffs, so the truncation artefact in handoff
count is removed; alarms that already reached onset leave the risk set.

Per landmark: at-risk alarmed / negative executions (always), and when both are `>= n_min` (`--landmark-n-min`,
default 20): AUROC, AUPRC, prevalence, recall and false-alert rate at the scope threshold.

**Landmark-stratified pooled metrics** (with `P_k`, `N_k` the at-risk alarm / negative counts and
`π_k = P_k/(P_k+N_k)`; strata with `P_k, N_k > 0`):

* `auroc_pairs = Σ_k P_k N_k AUROC_k / Σ_k P_k N_k` — the probability that an alarm outranks a negative when both
  are drawn at the SAME landmark (pairs uniform over within-landmark pairs). **Default headline sensitivity.**
* `auprc_positives = Σ_k P_k AUPRC_k / Σ_k P_k`, read against `chance_auprc_positives = Σ_k P_k π_k / Σ_k P_k`.
* `auroc_equal`, `auprc_equal`, `chance_auprc_equal`: unweighted means over landmarks meeting the `n_min` rule
  (the set is fixed at the point estimate; bootstrap replicates reuse it).

Limits: alarms localized at the FIRST handoff are never at risk at a handoff landmark (they appear only in event
landmarks and position bins); `final`-localized alarms stay at risk like negatives. Executions appear at several
landmarks; the cluster bootstrap moves all their rows together. Residual differences in the EVENT position
`c_k(x)` at a fixed `k` are not removed (they are observable at the landmark and are quantified by the control and
the probe).

**Event landmarks** (`--event-landmarks`, default 4, 8, 16, 32, 64; event level only): the same construction with
`L(x) = m` for every execution — the prefix length is identical, so `g(t)` is constant within a landmark.

### 6.3 Position-stratified (matched) metrics

Instances are binned by the event index `t` (`--position-bins`, default edges 0, 1, 2, 4, 8, 16, 32, 64, 128, last
bin open) and, separately, by the number of handoffs seen `h(t) = #agent_handoff events at positions ≤ t`
(`--handoff-bins`, default 0, 1, 2, 3, 4, 5, 6, 8). Within bin `b`: `exec_balanced` (each execution weighs
`1/#(its instances in b)`) and `prefix` weighting; AUROC_b, AUPRC_b; averaged as in §6.2 with `P_b, N_b` the
weighted class totals of the bin. Between-bin position signal is removed; within-bin signal remains unless the
bins are exact (width 1), so log2 event bins leave a bounded residual (tested: exact bins give exactly 0.5 for `−t`,
log2 bins do not).

### 6.4 Matched opportunity (execution level)

At a landmark `L` (handoff `k` or event `m`): `m_L(x) = max_{t ≤ L(x)} s_t(x)`. Every at-risk execution has exactly
the cutoffs `0..L(x)` (handoff level: its first `k` handoff cutoffs), so alarms and negatives get the same number
of opportunities (event landmarks: `m + 1` cutoffs; handoff landmarks: `k` handoffs). Reported per landmark:
execution AUROC / AUPRC of `m_L`, early-warning recall and false-alert rate (`m_L >= threshold`), and next to it
the opportunity-UNMATCHED execution AUROC of `max` over all eligible cutoffs on the same executions; plus the
landmark-stratified averages. `opportunities` reports, by label, the per-execution number of eligible instances
and of handoff-cutoff instances (mean, quantiles, max), the at-risk counts per handoff landmark, and the mean
cutoff of each class under both weightings (the truncation signature of §6.1).

### 6.5 Position probe and the position-only control

`position_probe` evaluates the parameter-free scores `−t` and `−h(t)` (fixed sign, no fitting) pooled and under
§6.2–6.3: how much pooled skill prefix position alone yields on this scope. The trained position-only control is
evaluated under the same sensitivities with `--reference-val-pred / --reference-test-pred`; the report then holds
its blocks (`reference`) and the paired differences method − control (`reference.method_minus_reference`),
including the landmark-stratified and position-stratified statistics with paired cluster-bootstrap intervals.

## 7. Uncertainty (`bootstrap.py`)

* **Cluster bootstrap** (default unit: related-document cluster; `fixture` and `company` available): each replicate
  draws `K` clusters with replacement (multinomial counts, `numpy.random.default_rng(seed)`, default seed
  20270301, 2,000 replicates); every instance weight is multiplied by its cluster's count; metrics are recomputed;
  95 % percentile intervals over replicates with a defined value. Identical seeds give identical intervals
  (tested). The same draws serve both weightings and the execution-level metrics of a block;
  `bootstrap_many` evaluates several statistics on one set of draws (strata, position sensitivities).
* CIs are computed for: both scopes' event- and handoff-level blocks; the incomplete-evidence sensitivity
  event-level blocks (`evaluation.sensitivity_ci`, default true); every reported stratum; the position-sensitivity
  summary statistics (`position_sensitivity.ci`); the within-LEP and joint statistics of the method, the control
  and the oracle (`primary.within_lep.ci`, §9–11). The primary scope's event-level block, position sensitivities
  and `within_lep` use the same draws (`cluster_counts(#clusters of the scope, n_boot, seed)`).
* **Paired cluster bootstrap** for method differences: both methods are evaluated on the SAME draws; reported:
  difference, 95 % interval, two-sided bootstrap p-value. Each method keeps its own scope thresholds. Primary scope:
  event level, handoff level, the position-sensitivity statistics and the within-LEP / joint statistics;
  operational scope: event level.
* Label uncertainty from calibration is NOT propagated (labels are fixed frozen outputs); see docs/LABELS.md §6.

## 8. Strata (`report._strata`)

Fields: `lep`, `task_family`, `topology`, `campaign`, `wiring` (`evaluation.strata_fields`) in both scopes, plus
`condition` in the operational scope. A field absent from every execution's `EvalMeta` (e.g. `wiring` until it is
recorded) is reported as `{"available": false}`; `None` values are `'NA'` (in the operational scope, LEP `'NA'` are
the benign executions).

**Minimum-sample rule.** Metrics (ranking at both weightings, thresholded recall / precision / false-alert / alert
rate, execution-level metrics) and their cluster-bootstrap CIs are reported only when the stratum has
`>= n_min` alarmed AND `>= n_min` negative executions (`evaluation.strata_min_executions`, `--strata-n-min`); every
stratum reports its counts (instances, executions by class, bootstrap units). Default `n_min = 20`: under the
Hanley–McNeil (1982, Radiology 143:29–36) variance approximation with independent executions, an AUROC of 0.7 has
standard error ≈ 0.119 with 10 + 10 executions (95 % half-width ≈ 0.23, interval includes 0.5) and ≈ 0.083 with
20 + 20 (half-width ≈ 0.16, interval excludes 0.5); 20 is thus the smallest balanced size at which a moderate
effect is distinguishable from chance before accounting for cluster correlation, which only widens the
cluster-bootstrap interval. The same default applies to per-landmark and per-bin metrics (§6).

**Pooled within-stratum metrics** (`strata[field].within_stratum`), for every field: the aggregation of §9
applied to the field's values — pair-weighted AUROC (`auroc_pairs`) and positives-weighted AUPRC with its chance
level over the strata with `>= n_min` alarmed AND `>= n_min` negative executions, equal-weight means over the same
strata, `coverage`, and a cluster-bootstrap CI for `exec_balanced.auroc_pairs`. It removes all between-stratum
signal. For `lep` in the primary scope the full treatment is `primary.within_lep` (§9–11);
`strata.lep.within_stratum` equals its `lep` family (tested). Campaign and wiring are read the same way.
(Before 2026-12-03 `auroc_pairs` pooled every stratum with both classes; it now pools eligible strata only,
as approved for the within-LEP metric.)

Also per scope: **by negative population** (alarms vs one completeness population at a time; AUROC/AUPRC and
false-alert rates) and **by onset type** (handoff- vs final-localized alarms, each against all negatives of the
scope).

## 9. Within-LEP evaluation and the headline summary (approved, requirement 2)

Author: "Report pooled perturbed-only performance alongside within-LEP performance. Explicitly define how
within-LEP metrics are aggregated and weighted." Alarm rates differ strongly by LEP, so perturbation identity
alone yields pooled skill inside the perturbed-only primary scope (the LEP oracle diagnostic of §11 reaches
AUROC 0.70–0.75 on provisional data, docs/CONFOUNDS.md §4.4). Within-LEP metrics compare alarms only with
negatives of the same LEP. Code: `evaluation/within.py` (block `primary.within_lep`, family `lep`).

**Definition** (primary scope; exec-balanced weights `w = 1/n_x`, so each execution's instances sum to 1). For
each LEP `s`:

* `A_s`, `B_s` = alarmed / negative executions of LEP `s`; `P_s = |A_s|`, `N_s = |B_s|` (at the point estimate;
  in a bootstrap replicate each execution counts with its cluster multiplicity);
* `AUROC_s` = exec-balanced AUROC on LEP `s`'s instances = mean over `(a, b) ∈ A_s × B_s` of
  `P(s_i > s_j) + ½ P(s_i = s_j)`, `i` uniform over `a`'s cutoffs, `j` uniform over `b`'s;
* `AUPRC_s` (exec-balanced) with prevalence `π_s = P_s / (P_s + N_s)`;
* `s` is **eligible** iff `P_s >= n_min` and `N_s >= n_min` (`--strata-n-min`, `evaluation.strata_min_executions`,
  D9 default 20); the eligible set `E` is fixed at the point estimate and reused by every replicate.

Pooled within-LEP statistics:

| statistic | definition |
|---|---|
| **`auroc_pairs`** (within-LEP AUROC, headline) | `Σ_{s∈E} P_s N_s AUROC_s / Σ_{s∈E} P_s N_s`: pair-weighted, each LEP weighs its number of within-LEP (alarmed, negative) execution pairs. Equals the AUROC over within-LEP execution pairs only (tested by brute force): the probability that a random alarmed execution outranks a random negative execution of the same eligible LEP |
| `auroc_equal` | `mean_{s∈E} AUROC_s` (each eligible LEP weighs 1; sensitivity to the LEP mix) |
| `auprc_positives` | `Σ_{s∈E} P_s AUPRC_s / Σ_{s∈E} P_s` = the mean over alarmed executions of the precision at the alarm's rank when it competes only with executions of its own LEP |
| `chance_auprc_positives` | `Σ_{s∈E} P_s π_s / Σ_{s∈E} P_s`, the value of `auprc_positives` for a random score |
| `auprc_equal`, `chance_auprc_equal` | equal-weight means of `AUPRC_s` and `π_s` over `E` |
| per-LEP cells | counts for every LEP; for eligible LEPs `AUROC_s` (with CI), `AUPRC_s`, `π_s`, pairs `P_s N_s`, and the `prefix` weighting |
| `coverage` | eligible / all LEPs; alarmed and negative executions in eligible LEPs / all; `Σ_{s∈E} P_s N_s / Σ_s P_s N_s` (share of within-LEP pairs); rows |

Unit: execution pairs. The `prefix` weighting (instance pairs; `P_s` = alarm instances) is reported as point
estimates. **AUPRC.** AUPRC depends on prevalence and the LEP prevalences differ, so a pooled within-LEP AUPRC is
reported only in the well-defined form `auprc_positives` (an average over alarms, each scored against its own
LEP) and always next to its own chance level `chance_auprc_positives`, which differs from the pooled prevalence:
it is NOT comparable with the pooled AUPRC. Per-LEP AUPRC is always reported with `π_s`. AUROC is the headline
within-LEP statistic.

**Uncertainty.** Cluster bootstrap with the report's unit, seed and replicate count on the primary-scope table:
the SAME draws as the scope's event-level CIs (tested: the pooled AUROC / AUPRC CIs equal
`primary.event_level.exec_balanced.ci`) and as `position_sensitivity.ci`. Method, position-only control and
oracle statistics come from one pass over these draws; differences method − control are paired.

**Headline summary** (`report['headline_summary']`; printed by the CLI as a table). Primary scope,
exec-balanced; one column per statistic:

| column | statistic |
|---|---|
| `pooled_auroc` | AUROC over the whole primary scope (perturbed only) |
| `pooled_auprc` | AUPRC over the whole primary scope (chance: `chance.*.pooled_prevalence`) |
| `within_lep_auroc` | `auroc_pairs` above |
| `within_lep_auroc_equal` | `auroc_equal` |
| `within_lep_auprc` | `auprc_positives` (chance: `chance.*.within_lep_chance_auprc`) |
| `position_matched_auroc` | handoff-landmark `auroc_pairs` of §6.2 (position matched, no LEP; identical value and CI) |
| `joint_lep_x_handoff_landmark_auroc` | §10, LEP × handoff landmark |
| `joint_lep_x_event_landmark_auroc` | §10, LEP × event landmark (event level only) |

`rows`: the method (named from its predictions' meta) and, with `--reference-*`, the position-only control; each
cell is `{estimate, ci}`. `differences.<method>_minus_<control>`: paired difference, 95 % CI and two-sided
bootstrap p-value per column. `coverage`: the LEP and joint families' coverage. The LEP oracle diagnostic appears
only under `headline_summary.lep_oracle_diagnostic` (§11) — never in `rows` or `differences`.

**Reading.** Pooled skill that disappears within LEP is perturbation-type recognition. Within-LEP skill that
disappears in the joint metric is prefix position. Skill that survives the joint metric, read with its coverage
and against the control (paired CI excluding 0), is execution-specific risk beyond perturbation type and prefix
position.

## 10. Joint within-LEP × position-matched evaluation (requirement 4)

Author: "Where feasible, evaluate within-LEP and position-matched performance jointly to determine whether the
models learn execution-specific risk beyond perturbation type and prefix position." Families of
`primary.within_lep.families` partition rows into cells; every LEP family is pooled exactly as in §9 over the
cells with `>= n_min` alarmed AND `>= n_min` negative executions (the same `n_min`; never lowered for sparse
cells):

| family | rows | cell | weights |
|---|---|---|---|
| `lep` | instances | LEP | exec-balanced `1/n_x`; prefix 1 |
| `lep_x_handoff_landmark` (headline joint) | one per execution at risk at handoff landmark `k` (§6.2): score at `c_k(x)` | (LEP, `k`), `k = 1..K` | 1 |
| `lep_x_event_landmark` | one per execution at risk at event landmark `m` (event level only) | (LEP, `m`) | 1 |
| `lep_x_event_index_bin` | instances | (LEP, event-index bin of §6.3) | `1/#(instances of x in the cell)`; prefix 1 |
| `lep_x_handoffs_seen_bin` | instances | (LEP, handoffs-seen bin) | as above |
| `lep_x_matched_opportunity` | one per execution at risk at `k`: `m_k(x) = max_{t ≤ c_k(x)} s_t(x)` (§6.4) | (LEP, `k`) | 1 |
| `handoff_landmark` | as `lep_x_handoff_landmark` | `k` | position-only reference (no LEP): reproduces §6.2 exactly (pairs over every landmark with both classes; equal weight over landmarks meeting the landmark `n_min`) |

In a landmark family `P_c`, `N_c` are the at-risk alarmed / negative executions of cell `c`, and the pooled joint
AUROC is the probability that an alarmed execution outranks a negative execution of the same LEP at the same
landmark. An execution contributes one row per landmark at which it is at risk; the cluster bootstrap moves all
its rows together.

Per family: `cells` (label, rows, alarmed / negative executions, `eligible`; for eligible cells AUROC, AUPRC,
prevalence, pairs `P_c N_c` [, `prefix`]), `coverage` (`n_cells`, `n_cells_with_both_classes`,
`n_cells_eligible`, alarmed / negative executions with a row in an eligible cell, share of within-cell pairs,
rows), `exec_balanced` (and `prefix` for instance families) pooled statistics. Block level: `ci` with
`<family>.auroc_pairs`, `.auroc_equal`, `.auprc_positives`, `.chance_auprc_positives`, `pooled.*` and per-LEP
`lep.cell[<LEP>].auroc`; the same for the control (`reference`) and the oracle (`lep_oracle_diagnostic`);
`method_minus_reference` with paired differences for every statistic.

Properties (tested on constructed data, `tests/test_within_lep.py`): a score that depends only on the LEP and the
prefix position gets exactly 0.5 in every joint family whose cells hold that position fixed (event landmarks;
handoff landmarks when the score depends on handoffs seen or handoff positions are fixed; exact-width bins;
matched opportunity for a monotone position score) while its pooled and within-LEP AUROC exceed 0.5; a score with
execution-specific signal keeps its skill in every family; with `n_min` above every cell, no cell is eligible,
the statistics are null and the coverage says so. Wide bins (the default log2 event-index bins) leave within-bin
position signal (§6.3), so the landmark families are the primary joint reading.

**Sparsity.** Joint cells split each LEP's executions over `K` landmarks or several bins; with `n_min = 20` per
class many cells will be ineligible. Report the coverage next to every joint number: a joint statistic over a
small share of pairs speaks only for those LEP × position cells.

`--compare-*` comparisons carry `paired_comparison.method_minus_comparison.primary.within_lep` (every family
statistic, paired). For the reference the differences are in `primary.within_lep.method_minus_reference`
(computed once; `reference.method_minus_reference.primary.within_lep` points there).

## 11. LEP oracle diagnostic (privileged; requirement 1)

Author: "Treat the LEP training-alarm-rate baseline as a privileged oracle diagnostic control, not a deployable
forecasting method. LEP identity must remain prohibited from the actual forecasting models."

`score(x, t) = r(LEP(x))` with `r(s) = (alarms_s + p_0) / (n_s + 1)` over the TRAINING-split executions of the
primary scope population (perturbed alarms and complete-evidence negatives), `p_0` the overall training rate;
unseen LEPs get `p_0`. The smoothing (one pseudo-execution) is fixed (`within.ORACLE_SMOOTHING`, as in the
confound audit). The score reads `EvalMeta.lep`, which no forecasting model may see (docs/LEAKAGE_AUDIT.md;
`tests/test_lep_prohibition.py`). It is therefore a **PRIVILEGED ORACLE DIAGNOSTIC CONTROL**, not a method:

* reported only in blocks named `lep_oracle_diagnostic` (`primary.within_lep.lep_oracle_diagnostic`,
  `headline_summary.lep_oracle_diagnostic`) and, in the confound audit, `d_oracle_diagnostic`; each carries its
  role statement;
* never a method row, never in `differences`, `paired_comparison` or `reference` (tested: no `*minus*oracle*`
  key exists in the report);
* never selected or tuned, no threshold; it uses training LABELS only (no predictions);
* constant within an LEP, so every within-LEP and joint statistic is exactly 0.5 with the degenerate CI
  [0.5, 0.5] (tested). Its pooled AUROC is the skill perturbation identity alone yields in the primary scope; its
  `position_matched_auroc` is not 0.5 (position matching does not remove LEP signal).

`scripts/evaluate.py` computes the rates from the training split's labels in the same pass over the cache
(`--no-lep-oracle` skips it; `lep_oracle_availability` records whether it was evaluated and why not).

## 12. CLI (`scripts/evaluate.py`)

```bash
python -m forecasting.scripts.evaluate --split-manifest <m>.json --val-pred val.npz --test-pred test.npz \
    --out report.json [--profile P] [--task m3] [--level handoff] [--eval-population all_determinate] \
    [--runtime runtime.json] [--compare-val-pred v_b.npz --compare-test-pred t_b.npz] \
    [--reference-val-pred v_pc.npz --reference-test-pred t_pc.npz --reference-name position_control] \
    [--landmark-k 6] [--event-landmarks 4,8,16,32,64] [--position-bins 0,1,2,4,8,16,32,64,128] \
    [--handoff-bins 0,1,2,3,4,5,6,8] [--landmark-n-min 20] [--strata-n-min 20] \
    [--within-families lep_x_handoff_landmark,lep_x_event_landmark,...] [--no-lep-oracle]
```

Defaults come from `configs/data.yaml` `evaluation:` (flags override). `--strata-n-min` is the per-class
execution minimum of strata, LEPs and joint cells (§8–10). `--within-families` restricts the joint families
(default: all; `lep` and `handoff_landmark` are always evaluated). The training split is read only for the LEP
oracle's labels (§11). One run produces every block below and prints the headline table. The output JSON is
deterministic (sorted keys, seeded bootstrap, no timestamps; tested byte-identical).

## 13. Report keys

```
headline                      'primary'
scope_definitions             {primary, operational}: condition, population_set, role
headline_summary              scope, weighting, level, columns, statistic_keys, rows {method, [control]: {column: {estimate, ci}}},
                              chance, coverage, differences {<method>_minus_<control>: {column: {difference, ci, p_two_sided}}},
                              row_roles, lep_oracle_diagnostic {role, values} (NOT a row), table [text lines]
thresholds                    {scope: threshold};  threshold_records: {scope: rule, condition, population_set, populations,
                              validation_population, n_executions, n_alarmed/negative, by_condition, ...}
threshold_populations         {scope: validation population text};  validation_populations: hpo_selection, fit_validation,
                              early_stopping_and_platt_calibration, calibration_note, thresholds {scope: ...}
lep_oracle_availability       evaluated, reason, role
threshold_source, bootstrap, strata_rule, landmark_config, task, level, dataset
protocol                      selection_population, fit_val_population, train_condition (from the predictions' meta)
test_population, prediction_coverage, policy, split, predictions_meta, labels_census, cache_inputs,
versions_recorded_only, runtime
primary | operational         (operational: {available: false} for M3)
  definition, threshold, threshold_record
  event_level | handoff_level
    n_instances, n_executions, n_alarmed_executions, n_negative_executions, n_bootstrap_units
    prefix | exec_balanced: ranking, thresholded, budgets, calibration, curve, horizon, ci{auroc, auprc, recall, false_alert_rate}
    execution: point{early_warning_recall, false_alert_rate, lead_*, exec_auroc_max_score, ...}, ci{...}
  incomplete_evidence_sensitivity            (M2)
    robust_incomplete | decision_relevant: population_set, added_populations, n_incomplete_negative_executions,
                                           available, event_level (CIs), handoff_level
  by_negative_population {population: ...}  (M2);  by_onset_type {handoff, final} (M2)
  strata {field: {available, values: {value: counts, reported, [prefix, exec_balanced, execution, ci] | reason},
          within_stratum: {n_strata, n_strata_meeting_min, exec_balanced, prefix, coverage, ci}}}
  within_lep                                 (primary only)
    field, level, n_min_alarmed_executions, n_min_negative_executions, families_evaluated, bootstrap, n_instances,
    families {lep | lep_x_handoff_landmark | lep_x_event_landmark | lep_x_event_index_bin | lep_x_handoffs_seen_bin |
              lep_x_matched_opportunity | handoff_landmark:
              definition, unit, pooling, n_min, cells [{cell, n_rows, n_alarmed/negative_executions, eligible,
              [auroc, auprc, prevalence, pairs, prefix]}], coverage, exec_balanced{auroc_pairs, auroc_equal,
              auprc_positives, chance_auprc_positives, auprc_equal, chance_auprc_equal, pairs, n_cells_*}, [prefix]}
    ci {pooled.{auroc,auprc,prevalence}, <family>.{auroc_pairs,auroc_equal,auprc_positives,chance_auprc_positives},
        lep.cell[<LEP>].auroc}
    reference {name, families{<family>: {exec_balanced}}, ci}       (with --reference-*)
    method_minus_reference {statistic: {a, b, difference, ci, p_two_sided, ...}}
    lep_oracle_diagnostic {role, record{train_strata, overall_rate, ...}, families, ci}   (PRIVILEGED; not a method)
  position_sensitivity
    config, level, threshold, n_instances, n_executions
    handoff_landmarks | event_landmarks
      per_landmark [{landmark, n_alarmed_executions, n_negative_executions, meets_min_sample,
                     [auroc, auprc, prevalence, recall_at_threshold, false_alert_rate_at_threshold]}]
      stratified {auroc_pairs, auprc_positives, chance_auprc_positives, auroc_equal, auprc_equal,
                  chance_auprc_equal, n_strata_pairs, n_strata_equal}
      matched_opportunity {per_landmark [... exec_auroc_max_upto_landmark, exec_auprc_max_upto_landmark,
                           early_warning_recall_upto_landmark, false_alert_rate_upto_landmark,
                           exec_auroc_max_all_cutoffs_same_executions], stratified, stratified_unmatched_max_all_cutoffs}
    position_stratified {event_index | handoffs_seen: edges, per_bin, exec_balanced{...}, prefix{...}}
    opportunities {alarm | negative: n_executions, eligible_instances_per_execution, eligible_handoff_cutoffs_per_execution,
                   mean_cutoff_prefix_weighting, mean_cutoff_exec_balanced_weighting; at_risk_by_handoff_landmark}
    ci {'handoff_landmarks.auroc_pairs', '...auprc_positives', '...auroc_equal',
        '...matched_opportunity.exec_auroc_pairs', 'event_landmarks.*',
        'position_stratified.{event_index,handoffs_seen}.exec_balanced.{auroc_pairs,auprc_positives}'}
    position_probe {neg_event_index | neg_handoffs_seen: pooled{prefix, exec_balanced}, sensitivities{same keys as ci}}
paired_comparison             (with --compare-*): comparison_meta, thresholds_comparison,
  method_minus_comparison {primary: {event_level, handoff_level, position_sensitivity, within_lep}, operational: {event_level}}
reference                     (with --reference-*): name, meta, thresholds, threshold_records,
  primary | operational: {event_level, handoff_level (point estimates), position_sensitivity (with CIs)},
  method_minus_reference {same structure; primary.within_lep -> see primary.within_lep.method_minus_reference}
```

## 14. Compute fields (`runtime.py`)

`time_scoring(forecaster, ds)` scores each execution once over all its cutoffs (streaming use) and records
`inference_seconds`, `n_events_processed` (Σ (max cutoff + 1)), `per_event_latency_ms`,
`per_instance_latency_ms`, `peak_gpu_mem_bytes` (CUDA peak after reset; `None` on CPU).
`runtime_record(fit_report, inference)` adds `train_seconds` from the fit report. The CLI copies a runtime JSON into
`report['runtime']`. Report hardware alongside (same node type for all methods).

## 15. Primary endpoint, endpoint-aligned selection, subsets, calibration parity (2026-12-14)

Approved with modifications 2026-12-14; binding text: `docs/PREREGISTRATION.md`.

* **Primary endpoint** (`evaluation/endpoint.py`): pair-weighted AUROC within design cell × handoff landmark,
  k ≤ 4, on evidence-free alarm rows of the primary scope.
  * Design cell L0 = LEP × propagation mode × family × topology × campaign × wiring.
  * Deterministic ladder L0 → L3, chosen from validation label counts.
  * All two-class cells are pooled (D-g policy). `endpoint_summary` adds per-landmark, per-LEP and
    equal-weight-across-LEP values, plus coverage.
* **Multi-seed confirmatory analysis** (`scripts/confirmatory.py`): two-level cluster × seed bootstrap, Holm over
  PropHunter vs the four primary baselines, and the validation-only seed-escalation rule.
  * Test requires the pre-registration record and is scored once.
* **Selection and early stopping** (`training/selection.py`): the same statistic on validation for every learned
  method. Opaque rows; models never read EvalMeta.
* **`scripts/evaluate.py` additions:**
  * `primary_endpoint` block: one prediction file, the reference control, and the privileged design-cell oracle.
  * `--restrict` subsets (`evaluation/subsets.py`): `evidence_free`, `stage_start`, `lead_events_ge:N`,
    `lead_checkpoints_ge:N`, `unseen_company`, `e_half`, `exclude_heldout_benign`. These are label / metadata
    subsets of the scored instances.
  * `calibration_platt_parity`: ECE / Brier after one Platt map on perturbed validation, for every method alike.
  * Landmark and matched-opportunity cells gain `chance_auprc_simulated`.
  * Bootstrap unit `split_group`: the manifest's `fixture_group`.
* **Not changed:**
  * The joint within-LEP families of §9–10 keep the eligible-cell pooling approved on 2026-12-03. They are
    secondary.
  * Within-LEP pooling is unaffected: all four LEPs are eligible.
