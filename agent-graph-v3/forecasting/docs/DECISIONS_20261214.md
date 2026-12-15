# Decision review before B7: recommendations for D-a…D-m, D7–D17, J1–J5 and new items (2026-12-14)

> **Author decision 2026-12-14: APPROVED with modifications** (the author's message of 2026-12-14, sections 1-13).
> * Implemented as modified. Every deviation from this proposal is listed in `READINESS_REPORT_20261214.md` §1.
> * The binding analysis plan is `PREREGISTRATION.md`.
> * Superseded statements:
>   * The stage-based "0 of 4,270 handoff-landmark rows inside the alarmed stage" (§1.1) is replaced by the
>     instrument-exact evidence check: 28.3% of landmark rows contain scored evidence, all of them from
>     final-answer alarms. Those rows are excluded by the `evidence_free` boundary.
>   * The design cell now also conditions on campaign and wiring.

> **PROPOSAL, awaiting the author's approval. Nothing here is implemented, and no job was submitted.**
> Every number below is PROVISIONAL (profile `trcv2_provisional`, seed-0 in-distribution manifest of B5).
> Label-based numbers use **train and validation executions only**. No test label was read: test executions
> enter only the grouping counts of §1.4, through split assignment and fixture metadata. Probes are
> login-node, niced and single-process, under
> `/tmp/claude-97307/s/393849083437/scratchpad/decisions/` (`collect.py`, `analyse.py`, `analyse2.py`, `power.py`;
> session scratch, not durable; outputs `analysis.json`, `analysis2.json`, `power.json`).
> Primary scope sizes: train 6,263 perturbed executions (1,723 alarmed); validation 2,368 (664 alarmed).

## 0. Bottom line

1. **PropHunter's event-level numbers would mix forecasting with detection; its handoff-level numbers would
   not.**
   * Event level: 31% of positive-instance weight lies inside the alarmed role's own stage, where M2's evidence
     may already be written.
   * Handoff landmarks: 0 of the 4,270 alarmed rows fall inside the alarmed stage.
   * So the confirmatory claim should rest on handoff landmarks. Event-level results should carry lead-time
     and `stage_start` restrictions (§1.1).
2. **Within-LEP evaluation removes LEP identity exactly, but its null is not 0.5.**
   * Training alarm rates of observable design cells reach within-LEP AUROC **0.596** (family × topology, which
     every learned model except IC and structural receives as context).
   * Adding privileged LEP × propagation-mode detail raises this to **0.683**.
   * The prefix position alone gives **0.604** within LEP.
   * The headline therefore needs a finer stratum (design cell × handoff landmark), a design-cell oracle
     diagnostic, and held-out-LEP results (§1.2).
3. **IC and katz are handicapped by construction in pooled and within-LEP metrics.**
   * Any score that is non-decreasing in t gets pooled AUROC **0.392** and within-LEP **0.396** from position
     alone.
   * At handoff landmarks the handicap disappears (0.511).
   * Compare them position-matched and add a stacked IC + position variant (§1.3).
4. **Rebuild the splits with a FinQA-ticker grouping.**
   * Currently 1,436 of 2,359 FinQA test executions (25% of the whole test split) share a ticker with training
     executions. Cross-year 10-K pairs reach 0.98 text similarity.
   * A targeted grouping keeps the splits balanced: largest group 0.35%.
   * Full company/repository grouping does not: one group holds 17% of executions.
   * This is free in the post-freeze rebuild (§1.4).
5. **No fresh data holdout is needed.**
   * No forecasting model has ever been scored on a test split.
   * Re-draw the post-freeze split with a new salt and pre-register the analysis plan (§1.5).
6. **The baselines are mostly fair and strong; two gaps matter.**
   * No graph-free neural sequence model, so "is the graph needed?" cannot be answered.
   * XGBoost reads content through an 8-dimensional PCA, while the neural models read the full embedding.
   * A zero-shot LLM monitor is the most likely reviewer request; it is optional (§1.6).
7. **Statistics are close to publishable once three changes are made.**
   * A single pre-registered primary endpoint with Holm control across the baseline comparisons.
   * Seed variance inside the confirmatory interval.
   * Three seeds for claim-bearing ablations (§1.7).
8. **GPU memory: fragmentation, not batch size, is the immediate risk.**
   * PropHunter's widest point reserved 95.2 GB but allocated only 56.5 GB.
   * Full-scale batches are only 1.12× (Σ length) to 1.28× (Σ length²) the pilot's largest.
   * Fix: expandable segments plus an exact micro-batch fallback.
   * Packing 3–4 trials per GPU is the main cost lever; a ≤ 1 SU test settles it (§1.8).
9. **Matrix (§4): publication-critical work costs 188–411 SU unpacked**, about 25–54% of the ≈ 765 SU balance.
   * Optional recommended work costs 36–84 SU.
   * A hard reserve of 200 SU stays untouched until the critical results are in.
   * If packing works, the critical tier falls to roughly 70–155 SU.

## 1. The eight investigations

### 1.1 Does PropHunter forecast propagation, or detect failures that have already happened?

**Evidence** (train+val alarmed executions, primary scope, n = 2,387; 1,227 `final`-localized):

| quantity | value |
|---|---|
| positive-instance weight inside the alarmed role's stage `[s(ℓ), iss(ℓ))` (exec-balanced) | **31.2%** (handoff-localized 39.2%, final-localized 23.6%) |
| positive weight with `events_to_onset < 4` / `< 8` | 10.2% / 23.9% |
| positive weight with `checkpoints_to_onset = 1` | 31.1% |
| alarmed executions with no instance under `stage_start` | 0 (the boundary is feasible) |
| alarmed handoff-landmark rows (k ≤ 6) inside the alarmed stage | **0 of 4,270**; 55.8% exactly at the activation of the alarmed role, 44.2% earlier |
| AUROC of −t, `checkpoint_issue` → `stage_start` boundary (pooled, exec-balanced) | 0.608 → 0.714 |

**Reading.**
* The auditors' 17% of sampled positive prefixes containing M2's evidence comes from event-level instances
  inside the alarmed stage.
* Handoff-checkpoint cutoffs end at stage boundaries. At those cutoffs the alarmed agent has not yet acted in
  the alarmed stage: what the model sees is the upstream message and the state, not the divergent output.
* The residual exception: a role re-activated in review loops may have written divergent artifacts in an
  **earlier** stage.
* `stage_start` evaluation is cleaner as a construct, but it enlarges the position artifact (−t rises to 0.714).
  So it must be read against the position control and position-matched columns, never pooled alone.

**Conclusion.** Event-level metrics would overstate forecasting. Handoff-level and landmark metrics measure
forecasting: the prediction is made before the affected agent acts. Recommendations: D-a and N1.

### 1.2 Do observable LEP signatures undermine the results, even within LEP?

**Evidence.** Training-split alarm rates by stratum were used as execution-constant scores and evaluated on
validation. Execution-constant scores carry no execution-specific information.

| stratum prior | cells | pooled AUROC | **within-LEP AUROC** |
|---|---|---|---|
| LEP (the existing oracle) | 4 | 0.708 | 0.500 |
| family × topology (**observable context; every model except IC and structural receives it**) | 9 | 0.589 | **0.596** |
| LEP × family | 12 | 0.729 | 0.577 |
| LEP × campaign | 13 | 0.710 | 0.529 |
| LEP × propagation mode | 12 | 0.724 | 0.558 |
| LEP × family × topology | 36 | 0.751 | 0.644 |
| LEP × family × topology × campaign | 97 | 0.749 | 0.649 |
| LEP × propagation mode × family × topology (design cell) | 60 | 0.767 | **0.683** |

* Training alarm rates within an LEP range widely across family × topology cells: IPI 0.27–0.75, TRC 0.12–0.48,
  HC 0.05–0.20, ID 0.07–0.25.
* −t gives within-LEP AUROC 0.604, and 0.600 even within LEP × family × topology. Position survives every
  within-stratum view except landmarks.

**Reading.**
* LEP fingerprints (fixed injection strings, length changes) cannot inflate a within-LEP statistic by themselves:
  the LEP oracle scores exactly 0.5 there.
* They matter through two routes:
  * Pooled and operational metrics, where perturbation identity alone gives 0.708.
  * Sub-LEP design priors. A model that infers LEP × propagation mode from fingerprints and reads family and
    topology from context could reach about 0.65–0.68 within LEP without forecasting anything about this
    execution.
* The position control already includes family and topology one-hots, so it captures the 0.596 context prior.
  It does not capture the privileged sub-LEP part.

**Conclusion.**
* Within-LEP results are valid as a test that skill exceeds perturbation-type recognition. They are **not**
  sufficient for "execution-specific forecasting".
* The statistic that removes LEP, the observable design priors and position is the
  **within-design-cell × handoff-landmark AUROC**. It is feasible:
  * pair-pooling every cell with both classes covers ≥ 90% of pairs (n_min 5 alone already reaches 90–97%; §1.7);
  * in a validation-scale simulation, its CI half-width is about 0.03, against 0.022–0.028 within LEP.
* Held-out-LEP strict results are the complementary test: fingerprints of the held-out LEP were never seen in
  training.
* Recommendations: D-b, N1, N2 and D14.

### 1.3 Are Independent Cascade and katz unfairly disadvantaged?

**Yes, by construction, in pooled and within-LEP columns.**
* IC's forecast `P(E_t)` (cross-role activation within the prefix) is non-decreasing in t: the prefix graph
  only grows. The same holds for structural under `combine: katz` and for the `katz_only` ablation.
* The label is residual future risk. Positives are truncated at onset, so later prefixes belong more often to
  negatives.

Measured on train+val:

| score | pooled | within-LEP | handoff landmarks (pairs) |
|---|---|---|---|
| +t (any non-decreasing score's position component) | 0.392 | 0.396 | 0.511 |

* IC starts about 0.11 AUROC below chance in pooled and within-LEP metrics before its signal counts; position
  matching removes the handicap.
* Structural with `combine: logistic` can learn negative weights and is protected by its HPO.
* The fidelity notes already record that IC "largely tracks source density" (only the first role crossing
  matters).

**Conclusion.** This is a target mismatch (cumulative versus residual risk), not a bug.
* Do not read IC or katz from pooled or within-LEP columns.
* Compare them position-matched.
* Add a stacked `IC + position` variant so that IC also has a fair pooled comparison. Recommendation: D-c.

### 1.4 Does near-duplicate contamination require rebuilding the splits?

**Evidence** (grouping only; test executions counted by assignment and metadata, no labels):

| grouping | groups | largest group | test share, split seeds 0 / 1 / 2 |
|---|---|---|---|
| related-document cluster (current) | 860 | 90 executions (0.34%) | 0.218 / 0.183 / 0.207 |
| **cluster ∪ FinQA ticker ∪ 2 manual links** (targeted) | 724 | 94 (0.35%) | 0.217 / 0.194 / 0.188 |
| company / repository (existing sensitivity) | 438 | 4,583 (17.1%; top 5 = 27.5%) | 0.160 / 0.154 / 0.154 |

* **Current seed-0 split:**
  * 1,436 of 2,359 FinQA test executions (24.6% of all 5,848 test executions) have same-ticker executions in
    train.
  * 25 cross-year 10-K pairs exceed 0.5 similarity (maximum 0.98, `jkhy_2016`/`jkhy_2017`).
  * The hand-written pairs (`code_review_easy`/`code_review_conflicting`, `financial_clean`/`financial_version_conflict`;
    29–30 executions each) are unlinked.
* **Repository sharing in code review:** all 1,845 code-review test executions share a repository with train.
  SWE repositories are too few to hold out without lumpy splits.
* **Targeted grouping:** 79.6% of executions keep their seed-0 split.

**Conclusion: yes, rebuild with the targeted grouping.**
* The rebuild after the corpus freeze happens anyway, so the change costs minutes of CPU.
* Full company grouping is too lumpy to be primary.
* Report repository-level sharing as a limitation.
* Add an evaluation-only "unseen company" subset: 2,207 of 5,848 test executions (no code review, so it speaks
  only for FinQA and SciFact).
* The bootstrap unit must follow the split unit; otherwise CIs are too narrow for correlated tickers.
* Recommendation: D-d.

### 1.5 Does accidental test-set exposure warrant a fresh holdout?

**What was exposed.** Aggregate numbers only; no forecasting model was ever scored on a test split. The pilot
never touched production test (A1).
1. Job 3775215 scored the confound audit's references on the seed-0 test split; the outputs passed through the
   implementer's logs (A15). The references were stratum priors, the LEP and condition oracles, campaign
   probes and the position reference.
2. Corpus-level label statistics from benchmark construction (alarm rates by LEP, family and so on). These
   include today's test executions and shaped the evaluation design (within-LEP). That influence was
   conservative: it made the evaluation harder, not easier.

**Options.**

| option | effect | cost | verdict |
|---|---|---|---|
| (a) do nothing | the seed-0 partition whose reference numbers were seen stays the test set | 0 | weak |
| **(b) new split salt in the post-freeze rebuild + pre-registration** | the test set is a fresh random partition; the analysis plan, configs and code are hash-committed before any test scoring; test is scored once, by one logged job | 0 SU, ~½ day of paperwork | **recommended** |
| (c) fresh data holdout (new fixtures, new generation campaign, M2 labelling) | truly unseen | weeks; a new campaign adds the confound this design works to remove | no |
| (d) seal the pending 180 SciFact TRC cells as a holdout | small and confined to one cell (research × TRC) | — | no |

**Conclusion: no fresh holdout.**
* The exposure is to reference baselines and corpus aggregates, not to any comparison of forecasters.
* (b) removes even that. The targeted grouping alone already reassigns 20% of executions; a new salt
  re-randomizes all.
* Disclose (2) in the paper. Recommendation: N4.

### 1.6 Are the six baselines strong and fair?

| baseline | role | fair? | issue | fix |
|---|---|---|---|---|
| structural (Katz / logistic) | transparent propagation heuristic | yes (20 trials; the logistic combine can learn the position decay) | `combine: katz` and `katz_only` are monotone | position-matched reading (D-c) |
| Independent Cascade ± content | classical cascade model | **no, in pooled columns** | monotone; tracks source density | D-c: stacked `+position` variant, position-matched reading |
| telemetry XGBoost | deployable runtime-monitor reference | yes (same classifier and HPO as XGBoost) | relative timing proxies campaign | D-h: run `_notime` |
| XGBoost ± content | strong tabular learner | mostly | content enters as a train-fit **8-dimensional PCA**; neural methods get the full 1,024-dimensional embedding | N5b: PCA width {8, 32, 64} in its HPO (CPU) |
| R-GCN | static relational GNN | yes | its paper lr lies outside the shared range | D-e |
| DyGFormer | strong temporal-graph Transformer (DyGLib) | yes | — | — |
| *missing* | **graph-free neural sequence model** | — | without it, "the graph helps" rests only on PropHunter's internal ablations | **N5a** (publication-critical) |
| *missing* | **zero-shot LLM monitor** | — | the most likely reviewer question for LLM multi-agent systems | N5d (optional) |

Framing: PropHunter is TGN adapted (`PROPHUNTER_SPEC.md`), so the paper compares model families, not a new
architecture against TGN.

### 1.7 Are the metrics, statistical tests and five-seed protocol sufficient?

* **Metrics: sufficient.** AUROC, AUPRC with its chance level, event and execution levels, thresholded
  metrics, landmarks, within-LEP and joint metrics. The code equals sklearn and brute force. Add the
  design-cell family (N2).
* **Inference: not yet sufficient.**
  1. No pre-specified primary endpoint. Each report holds dozens of paired p-values (columns × comparisons ×
     scopes), and reviewers will ask about multiplicity. → N1: one endpoint; Holm across the method-versus-
     baseline comparisons; everything else descriptive with CIs.
  2. Seed variance is outside every interval: CIs are per seed, and `collect_seeds` gives mean and SD only.
     → N3: a cluster × seed bootstrap for the confirmatory comparisons.
  3. Ablations run one seed, so component claims are not credible when effects are small. → 3 seeds for
     claim-bearing ablations (N3).
  4. Selection uses pooled AUPRC, which rewards LEP and position shortcuts; the construct is within-cell.
     → N10: an alignment diagnostic (free).
* **Expected precision.** In a validation-scale simulation (synthetic score, 200 cluster-bootstrap replicates),
  the single-method 95% CI half-width is:
  * within-LEP: 0.022–0.028;
  * LEP × handoff landmark: 0.021–0.025;
  * design cell × handoff landmark: 0.028–0.033.

  Paired differences will be narrower by an unknown amount (method correlation).
* **Coverage on validation.**
  * Joint LEP × handoff landmark: 12 of 24 cells meet n_min = 20, but they hold 99.1% of pairs.
  * At-risk alarmed executions by landmark k = 1…6: 664, 403, 105, 29, 1, 1.
  * Design cells (LEP × family × topology) at n_min 20 / 10 / 5: 54% / 87% / 97% of pairs.
  * Per-LEP pair shares: HC 0.18, IPI 0.41, ID 0.14, TRC 0.28. Effective number of LEPs: 3.42, so no LEP
    dominates.
* **Five seeds:** sufficient for the main rows when combined with the cluster bootstrap and a pre-registered
  escalation rule (N3). One-seed ablations are not sufficient for claims.

### 1.8 How do we reduce GPU idling safely and prevent OOM failures?

* **Idle GPU.** GPU utilization is 10–20%. Training is bound by host-side Python graph construction: there are
  no data-loader workers, and validation re-featurizes every execution every epoch (`training/neural.py::_score`).
  The default configurations use ≤ 2 GB of GPU memory.
* **Safe levers** (none changes the training dynamics):
  1. **Packing.** 3–4 default-class trials per 1-GPU allocation, one process each, about 16 CPUs per process.
     Billing is per GPU-hour, so neural SU fall about 3× if per-process throughput stays ≥ 75% of solo. A
     ≤ 1 SU test decides it.
  2. **Validation-featurization cache** across epochs (exact).
  3. Do **not** raise the batch size: it is a protocol change, and it does not speed up R-GCN or DyGFormer.
* **Memory, measured against the pilot.**
  * Over 30 epochs (21,330 batches of 16), the largest full-scale training batch has Σ prefix length 1,011.
  * The pilot widest run's largest batch had 904 (ratio 1.12; Σ length² ratio 1.28). The pilot sample was
    enriched for long executions: p99 length 124 against 75.
  * Linear scaling puts the widest PropHunter point at about 63–72 GB allocated. That fits a 95 GiB GPU.
  * But the pilot reserved 95.2 GB at 56.5 GB allocated: **allocator fragmentation is the immediate OOM
    risk.**
  * A batch of the 16 longest executions would be 2.5× the pilot maximum. It is practically impossible under
    random shuffling, but it bounds the tail.
* **Safe OOM prevention** (N7):
  1. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (no semantic change).
  2. On `torch.cuda.OutOfMemoryError`, retry the batch as micro-batches with **exact** gradient accumulation.
     Executions never interact (block-diagonal memory) and there is no batch normalization, so the gradient is
     identical up to summation order and dropout-mask order. Log every split.
  3. Schedule by memory class: the widest PropHunter region runs alone on its GPU, never packed.
  4. Never turn an OOM into a −inf trial silently: that would bias HPO against wide configurations.

## 2. Consolidated decision table (approve in one pass)

"Before B8" means it must be settled before full training starts. "Pre-reg" means it must be fixed in the
pre-registration before any test scoring, but needs no retraining. Costs are SU (DeltaAI, ghx4 at 1 SU per
GPU-hour) plus implementation effort (engineering-day estimates, unmeasured).

| # | Item | Recommendation | Before B8? | Cost |
|---|---|---|---|---|
| **D-a** | Evidence in positive prefixes | Confirmatory endpoint at handoff landmarks (0/4,270 alarmed rows inside the alarmed stage); event level reported with lead-time strata (`events_to_onset` ≥ 4/≥ 8, `checkpoints_to_onset` ≥ 2) and an evaluation-time `stage_start` restriction read against the control; flag review_loop | Pre-reg | eval only; ½ d (N12) |
| **D-b** | Observable LEP | Keep within-LEP; add design-cell family (N2), design-cell oracle diagnostic, observable-LEP classifier diagnostic; held-out LEP strict critical (D14); remove any claim that models cannot know the LEP | Pre-reg | eval only; ½ d; < 0.1 SU |
| **D-c** | IC / katz monotone | Read position-matched; add `independent_cascade(_content)+position` stacked variants (L2 logistic on IC logit + control features, fit on train); document as "spread so far" | Before evaluation | ½ d; < 0.2 SU |
| **D-d** | Near-duplicates | Targeted grouping (cluster ∪ FinQA ticker ∪ 2 manual links) in the post-freeze rebuild; bootstrap unit = split group; unseen-company evaluation subset; repository sharing stated as a limitation | **Yes** | ½ d; rebuild minutes |
| **D-e / J1** | Neural lr range | Common lr ∈ [1e-4, 1e-2] log-uniform for all neural methods; trial 0 keeps the shared 1e-3 / 1e-4 | **Yes** | config |
| **D-f / J5** | Pair weighting | Keep pair-weighted headline; add equal-weight, per-LEP CIs, pair shares, effective #LEPs (3.42), leave-one-LEP-out range | Pre-reg | eval |
| **D-g** | n_min exception | Harmonize: pair-weighted pooled statistics pool every cell with ≥ 1 alarmed and ≥ 1 negative; n_min 20 for per-cell values and equal-weight means (changes the 2026-12-03 "eligible only" pooling; no change for within-LEP: all 4 LEPs are eligible) | Pre-reg | small code change |
| **D-h** | telemetry_xgb_notime | Add to the essential classical list | **Yes** (with classical batch) | < 0.05 SU |
| **D-i** | Campaign feasibility reads test labels | Gate on train/val labels + test execution counts only | Before any campaign manifest | small |
| **D-j** | Month compatibility | Add `campaign_month` to `strata_fields` (evaluation only) | No | eval |
| **D-k** | Position-control features | Add acting role, last event type, events since stage start, issuing-call flag (context one-hots already present); move `log1p(t_rel)` to a `+t_rel` variant | **Yes** | ½ d; CPU |
| **D-l** | Coverage variant labels | State explicitly; keep coverage secondary and unfunded | No | doc |
| **D-m** | Chance / calibration | Simulated chance for landmark / matched / design cells; evaluation-time Platt (perturbed validation) for neural scores so ECE / Brier compare across classes | Pre-reg | eval |
| **D7** | Benign replicates | K = 20 evaluation-time relabelling, operational scope, thresholds fixed; training dependence covered by the train-perturbed refit | No | 2–3.5 SU CPU |
| **D8** | Held-out benign repetitions | Include in training; operational scope reported with and without them (evaluation-time) | No | eval |
| **D9** | Minimum sample | 20/20 for any reported cell or stratum value; pooled pair-weighted statistics as D-g | Pre-reg | — |
| **D10** | Landmarks | K = 4 handoff landmarks (k = 5–6 hold 1 alarmed execution each); event landmarks 4–64; pair-weighted headline | Pre-reg | — |
| **D11** | Campaign definition | 4 values; the pending SciFact TRC rerun joins `rerun` only if its harness/config hash matches, else its own window | At freeze | — |
| **D12** | Campaign rows | Refuse infeasible (with D-i); report within-campaign oct/nov + LEP × campaign within-stratum (evaluation); campaign training settings unfunded | No | eval |
| **D13** | Essential set | The matrix of §4 (critical tier) | **Yes** | 188–411 SU |
| **D14** | Held-out protocol | Held-out LEP strict, **all methods at trial-0 defaults, 3 seeds**, early stopping / Platt on held-out-free validation; full per-LEP HPO unfunded | **Yes** | 61–117 SU (≈ 20–40 packed) |
| **D15** | Refit sensitivities | Refit at the selected configuration, no re-tuning, 1 seed; fund train-perturbed (critical) and `stage_start` (optional) only | **Yes** | in §4 |
| **D16** | CIs on incomplete-evidence blocks | On | No | CPU |
| **D17a** | Split-local calibration | Run the `train_units` label job; report label agreement and evaluation-time relabelled test metrics; no refit | No | 1–4 SU CPU |
| **D17b** | M2 semantic validation | Run validation set v2 before submission; forecasting claims are conditional on M2 | No (before publication) | outside this matrix |
| **D17c** | D-half robustness | Evaluation-time restriction of test to E-half clusters | No | eval |
| **D17d** | Held-out LEP strict as primary | No: in-distribution primary, held-out LEP strict a critical secondary | Yes | — |
| **D17e** | DyGFormer adaptation | Keep official choices (trainable time encoder, `pair_pool`) | No | — |
| **D17f** | IC as source-density baseline | Document; handled by D-c | No | doc |
| **D17g** | m2d `company_cluster` defect | Note only if m2d's company sensitivity is cited | No | doc |
| **D17h** | Parameter-count parity | Report selected parameter counts; no forced parity | No | — |
| **J2** | Classical 20 trials vs neural 8 | Keep | — | — |
| **J3** | D6 matching scope | Keep (clusters nest inside the targeted groups; partition-local still holds) | — | — |
| **J4** | Missing target templates → exclude | Keep | — | — |
| **N1** | Primary endpoint | AUROC within (LEP × propagation mode × family × topology) × handoff landmark k ≤ 4, pair-weighted, primary scope, M2, test, mean over 5 seeds; confirmatory: PropHunter vs each baseline and vs the position control, Holm at FWER 0.05; everything else descriptive | Pre-reg | eval |
| **N2** | Design-cell family + oracle | Add `design_cell` within-stratum family and its joint landmark family; privileged design-cell oracle diagnostic (never a row) | Pre-reg | ½ d |
| **N3** | Seeds and inference | 5 seeds; cluster × seed bootstrap for confirmatory comparisons; escalation rule: if seed SD of PropHunter − best baseline exceeds half the difference, add 5 seeds to both; 3 seeds for claim-bearing ablations | Yes | ½ d; 11–48 SU if triggered |
| **N4** | Holdout hygiene | New split salt in the post-freeze rebuild; hash-committed pre-registration (this table, configs, code snapshot, analysis plan); test scored once by one logged job; disclose corpus-level label analyses | **Yes** | ½ d |
| **N5a** | Graph-free sequence baseline | GRU over the shared `NodeInputEncoder` event inputs, same readout, trainer and 8-trial budget | **Yes** | 1–1.5 d; in §4 |
| **N5b** | XGBoost content width | PCA width ∈ {8, 32, 64} in `xgboost_content` HPO | **Yes** | config; CPU |
| **N5c** | IC + position | = D-c | — | — |
| **N5d** | Zero-shot LLM monitor | Optional: handoff landmarks, validation + test, probability from the answer token's log-probability | No | 2–3 d + env risk; 3–10 SU |
| **N6** | GPU packing | ≤ 1 SU packing test; if per-process throughput ≥ 75% of solo, pack 3–4 default-class trials per GPU | **Yes** | 1 d; ≤ 1 SU |
| **N7** | OOM prevention | `expandable_segments`; exact micro-batch fallback on OOM (logged); widest PropHunter region unpacked | **Yes** | 1 d; ≤ 1 SU test |
| **N8** | Environment pinning | Install torch 2.13.0, triton 3.7.1, numpy 2.4.6, torch_geometric into the venv (no `~/.local` fallthrough) | **Yes** | ½ d |
| **N9** | Validation-featurization cache | Cache validation arrays across epochs (exact) | Yes (cost) | ¼ d |
| **N10** | Selection alignment | Keep pooled exec-balanced AUPRC for selection and early stopping (approved; LEP never enters the trainer); report every trial's primary endpoint on validation; if the endpoint-best trial differs, report it as a sensitivity | Pre-reg | eval |
| **N11** | Subset evaluation mode | Allow evaluation on a declared subset of the predicted instances (`stage_start`, lead-time, unseen-company, E-half) with provenance recorded | Before evaluation | ½ d |
| **N12** | Cosmetics | Confound-audit probe block labels its validation rows "test"; projection header quotes 788 SU | No | minutes |

## 3. Per-decision analysis

Format: **Rec.** recommendation · **Why** · **Alt.** alternatives and their disadvantages · **Reviewer** likely
objection and the answer · **Cost** · **Gate**.

### D-a: Evidence already present in positive prefixes
* **Rec.**
  * The confirmatory endpoint is measured at handoff landmarks (N1).
  * Event-level results are secondary, reported with lead-time strata and an evaluation-time `stage_start`
    restriction (the instances are a subset of the default ones, so no retraining is needed).
  * Event-level results are always read against the position control and position-matched columns.
  * Review loops are flagged in M2 and M3 tables.
  * Wording: "early warning before the affected checkpoint" (event level) versus "forecast before the affected
    agent acts" (handoff level).
* **Why.**
  * 31.2% of positive weight sits inside the alarmed stage, where `write_file` evidence can already exist.
  * Handoff-landmark rows never do (0/4,270).
  * `stage_start` alone raises the −t artifact to 0.714, so it cannot stand without position matching.
* **Alt.**
  * (i) Train under `stage_start`: retrains everything, discards 31% of positive weight and enlarges the
    position artifact. Keep it as an optional refit.
  * (ii) Mask the alarmed role's writes: changes the observation model and is not deployable.
  * (iii) Leave as is: a reviewer can show the detection share.
* **Reviewer.** "Late positives are detection." → The primary endpoint excludes them by construction, and the
  `stage_start` and lead-time strata are shown.
* **Cost.** Evaluation only; N11 (½ day); CPU < 1 SU.
* **Gate.** Pre-registration.

### D-b: LEP identity readable from observables
* **Rec.**
  * Keep within-LEP. Add the design-cell family and the design-cell oracle diagnostic (N2).
  * Add an observable-LEP classifier diagnostic: XGBoost on content-free prefix features at the first handoff,
    trained on train and scored on validation.
  * Run held-out LEP strict (D14).
  * Correct any text that says models cannot know the LEP.
* **Why.**
  * The within-LEP null is 0.596 from observable context alone and up to 0.683 from design cells.
  * Fingerprints make the privileged part partly inferable.
  * Held-out LEP removes fingerprint familiarity altogether.
* **Alt.**
  * (i) Strip injection strings and length signals: a counterfactual observation model; real attacks leave
    fingerprints too.
  * (ii) Remove context features from the models: context is legitimately known at deployment, and removing it
    weakens every method.
  * (iii) Within-LEP only: leaves 0.6–0.68 of "free" within-LEP skill unexplained.
* **Reviewer.** "The model recognizes the attack template." → Design-cell × landmark AUROC, the oracle bar and
  held-out-LEP results.
* **Cost.** ½ day; CPU minutes.
* **Gate.** Pre-registration (endpoint); diagnostics any time.

### D-c: Independent Cascade and katz penalised by onset truncation
* **Rec.**
  * Read IC and katz in position-matched and joint columns.
  * Add stacked `IC + position` variants (IC logit plus the D-k control features, L2 logistic regression fitted
    on training instances with IC parameters frozen).
  * Describe IC as a cumulative-spread model.
* **Why.** +t alone gives 0.392 pooled and 0.396 within LEP, against 0.511 at landmarks: the handicap is about
  −0.11 AUROC.
* **Alt.**
  * (i) Re-derive IC as residual risk `P(future crossing | prefix)`: needs a model of future structure; out of
    scope.
  * (ii) Drop IC: reviewers expect a classical cascade model.
  * (iii) Only flag it: pooled tables would still invite misreading.
* **Reviewer.** "Strawman baseline." → Position-matched comparison plus the stacked variant. "Stacking makes IC
  XGBoost-like." → Report both; the increment over the position control is IC's own signal.
* **Cost.** ½ day; < 0.2 SU.
* **Gate.** Before evaluation (CPU, can run after the neural jobs).

### D-d: Near-duplicate documents straddle splits
* **Rec.**
  * Add grouping `cluster_ticker`: the related-document cluster ∪ FinQA ticker across years ∪ 2 manual links.
    Make it the primary split grouping in the post-freeze rebuild.
  * The bootstrap unit follows the split group.
  * Add an evaluation-only "unseen company/repository" subset.
  * State that code-review repositories are shared across splits.
  * D6 template matching and M2's leave-one-cluster-out calibration stay on the related-document cluster, which
    nests in the new groups.
* **Why.**
  * 24.6% of current test executions share a FinQA ticker with train; near-duplicate similarity reaches 0.98.
  * The targeted grouping keeps balance (largest group 0.35%; test share 0.19–0.22).
* **Alt.**
  * (i) Company/repository grouping as primary: one group is 17% of the corpus, so test share and composition
    swing by seed.
  * (ii) Keep clusters and report: contamination stays in a quarter of test.
  * (iii) Deduplicate fixtures: loses data and biases the fixture mix.
* **Reviewer.** "Code review leaks across repositories." → Limitation stated, per-family results, unseen-company
  subset for the other families.
* **Cost.** ½ day (new grouping kind and tests; the cluster restatement test is unchanged); rebuild minutes.
* **Gate.** **Before B8.**

### D-e / J1: Neural learning-rate range
* **Rec.** lr ∈ [1e-4, 1e-2], log-uniform, for PropHunter, R-GCN, DyGFormer and the sequence baseline. Trial 0
  stays at the shared 1e-3, weight decay 1e-4.
* **Why.** No method-specific privilege, and the range includes R-GCN's published rate.
* **Alt.**
  * Method-specific trial 0: breaks the equal default trial.
  * The current [1e-4, 3e-3]: invites "R-GCN mistuned".
* **Reviewer.** "The wide range wastes draws for TGN." → The cost falls equally on every method; diverged trials
  score −inf (A5).
* **Cost.** Config only.
* **Gate.** **Before B8.**

### D-f / J5: Pair-weighted within-LEP AUROC
* **Rec.** Keep it as the headline. Report the equal-weight mean, per-LEP AUROCs with CIs, pair shares,
  effective number of LEPs and the leave-one-LEP-out range.
* **Why.** Validation pair shares are 0.14–0.41; the effective number of LEPs is 3.42; no domination.
* **Alt.** Equal weight as headline: noisier, because LEPs with 70 alarms count as much as IPI with 328.
* **Reviewer.** "IPI drives the number." → Pair shares and leave-one-LEP-out.
* **Cost.** Evaluation.
* **Gate.** Pre-registration.

### D-g: The position-matched n_min exception
* **Rec.** Harmonize toward pair pooling.
  * Pair-weighted pooled statistics use every cell with both classes.
  * n_min = 20 applies to per-cell values, equal-weight means and strata tables.
* **Why.**
  * The pair-pooled statistic is the concordance over within-cell pairs, and small cells carry few pairs.
  * Dropping them discards 46% of design-cell pairs at n_min 20 and selects toward balanced cells.
  * Within-LEP is unchanged (all 4 LEPs are eligible).
* **Alt.**
  * n_min 20 everywhere: consistent, but biased coverage for fine cells.
  * Approve the exception for position-matched only: inconsistent.
* **Reviewer.** "Tiny cells are noisy." → They are weighted by pairs, and the cluster-bootstrap CIs include them.
* **Cost.** Small code change plus tests.
* **Gate.** Pre-registration.

### D-h: `telemetry_xgb_notime` never launched
* **Rec.** Add it to the essential classical list.
* **Why.** It is the timing-confound control for the deployable monitor.
* **Alt.** Rely on `drop_temporal` of XGBoost: a different feature set.
* **Cost.** < 0.05 SU.
* **Gate.** Before B8 (it runs with the classical batch).

### D-i: Campaign feasibility reads test labels
* **Rec.** Gate on train/val label counts and test execution counts only.
* **Why.** Removes a test-label read from manifest generation.
* **Cost.** Small.
* **Gate.** Before any campaign manifest is used (campaign training is unfunded).

### D-j: Month compatibility as a stratum
* **Rec.** Add `campaign_month` to `strata_fields`.
* **Why.** m2d alarm rates differ by month compatibility, and timing can proxy month.
* **Cost.** Evaluation.
* **Gate.** No.

### D-k: Position-control features
* **Rec.**
  * Add acting role, last event type, events since stage start, and whether the prefix ends on an issuing call.
  * Keep the family and topology one-hots.
  * Move `log1p(t_rel)` to a `+t_rel` variant.
* **Why.** The control should capture every non-forecasting regularity of where a prefix ends. `t_rel` proxies
  campaign.
* **Alt.** Keep the control minimal: then it underestimates the free skill, which flatters every method.
* **Reviewer.** "A stronger control is a moving target." → It is pre-registered and fitted once.
* **Cost.** ½ day; CPU.
* **Gate.** **Before B8.**

### D-l: Held-out-LEP coverage labels come from train/val benign executions
* **Rec.** State it; keep coverage secondary; unfunded.
* **Gate.** No.

### D-m: AUPRC chance in small cells; calibration across classes
* **Rec.**
  * Simulated chance (1,000 within-cell label permutations) for landmark, matched-opportunity and design cells.
  * Evaluation-time Platt scaling of neural scores on perturbed validation, so ECE and Brier compare across all
    methods. Monotone, so rankings are unchanged.
* **Alt.** Forbid cross-class calibration comparison: loses a reportable property.
* **Cost.** Evaluation.
* **Gate.** Pre-registration.

### D7: Benign selection replicates
* **Rec.** K = 20 evaluation-time relabelling replicates of `template_matched`, operational scope only, each
  method's thresholds held fixed. Report the spread.
* **Why.**
  * The primary scope is perturbed-only, so benign labels touch it only through training.
  * The train-perturbed refit (critical) measures that dependence.
* **Alt.**
  * Re-select per replicate: conflates selection with labels.
  * Retrain per replicate: about 20× the cost.
* **Cost.** 2–3.5 SU CPU (main rows only).
* **Gate.** No.

### D8: Held-out benign repetitions
* **Rec.** Include them in training. Report the operational scope with and without them.
* **Why.** They are coordinator–workers × later campaign only, a composition confound in the operational scope.
  Excluding them at evaluation time is free.
* **Gate.** No.

### D9, D10: Minimum sample, landmarks
* **Rec.**
  * n_min 20/20 for reported cells; pair-pooled statistics as D-g.
  * K = 4 handoff landmarks (alarmed at risk on validation by k: 664, 403, 105, 29, 1, 1).
  * Event landmarks 4–64; pair-weighted headline.
* **Gate.** Pre-registration.

### D11, D12: Campaigns
* **Rec.**
  * 4 campaign values. The pending SciFact TRC rerun joins `rerun` only if its harness/config hash equals
    `rerun`'s; otherwise it is a fifth window. Decide by configuration, not by date.
  * Infeasible campaign manifests are refused (gated as D-i).
  * Report within-campaign oct/nov and LEP × campaign within-stratum metrics; evaluation only. LEP × campaign
    priors give a within-LEP AUROC of only 0.529, so campaign is a minor within-LEP shortcut.
  * Campaign-held-out training is unfunded.
* **Gate.** D11 at the freeze; D12 no.

### D13: The essential set
See §4.

### D14: Held-out protocol
* **Rec.**
  * Held-out LEP strict for all 4 LEPs.
  * Every learned method at its trial-0 default: no HPO, 3 training seeds, early stopping and Platt on the
    held-out-free validation.
  * Report next to it each method's in-distribution trial-0 result, which already exists from HPO. That
    separates "defaults versus tuned" from "seen versus unseen LEP".
* **Why.**
  * The in-distribution selected configuration was chosen on a validation set containing the held-out LEP,
    which is a selection leak.
  * Defaults are symmetric and leak-free.
  * The full protocol (8 trials + 4 seeds per LEP) costs 200–460 SU for the neural methods alone.
* **Alt.**
  * (i) Full HPO per held-out LEP: unaffordable with a reserve.
  * (ii) Reuse the selected configuration: leaky; reviewers will flag it.
  * (iii) PropHunter only: unfair.
  * (iv) 2 seeds: saves 20–39 SU; 3 is the floor for a seed SD.
* **Reviewer.** "Defaults handicap tuned methods." → Equal for all, and the in-distribution trial-0 comparison
  quantifies the handicap.
* **Cost.** 61–117 SU unpacked (all neural methods); ≈ 20–40 packed; classical < 1 SU.
* **Gate.** **Before B8** (it is part of the matrix).

### D15, D16
* **Rec.**
  * Sensitivities are refits at the selected configuration without re-tuning, 1 seed.
  * Fund only train-perturbed (critical: D2's dependence on benign labels) and `stage_start` (optional).
  * CIs on incomplete-evidence blocks: on.
* **Gate.** D15 before B8; D16 no.

### D17: Earlier open items
* **a. Split-local calibration.**
  * Run the `train_units` label job (CPU) and report label agreement.
  * Evaluate the primary predictions against relabelled test labels: evaluation-time, no refit.
  * `within_split` is optional.
* **b. M2 semantic validation.** A publication-critical dependency outside this matrix: run validation set v2
  before submission. All forecasting claims are conditional on M2's validity.
* **c. D-half.** Evaluation-time restriction to E-half clusters (N11).
* **d. Held-out LEP as primary.** No: in-distribution stays primary, held-out LEP strict is the critical
  secondary.
* **e. DyGFormer choices.** Keep the official trainable time encoder and the `pair_pool` readout.
* **f. IC as source density.** Document (D-c).
* **g. `company_cluster` defect.** Note it only if m2d's company sensitivity is cited.
* **h. Parameter parity.** Report the selected parameter counts; do not force parity (the HPO ranges overlap).

### J2–J4
Keep, as implemented. Under J3, clusters nest in the D-d groups, so partition-local matching still holds.

### N1: Primary endpoint and confirmatory analysis
* **Rec.**
  * **Endpoint.** Pair-weighted AUROC within (LEP × propagation mode × family × topology) × handoff landmark
    k ≤ 4, on the primary scope (perturbed only), M2, in-distribution test split, mean over the 5 training
    seeds.
  * **Confirmatory family.** PropHunter versus each of the 7 comparators: structural, IC (+position), telemetry
    XGBoost, XGBoost (best of ± content, chosen on **validation**), R-GCN, DyGFormer, and the sequence
    baseline. Plus PropHunter versus the position control.
  * **Test.** Paired cluster × seed bootstrap, two-sided, Holm at FWER 0.05.
  * Every other column is descriptive with CIs: pooled, within-LEP, LEP × landmark, event level, operational,
    M3 and held-out LEP.
* **Why.**
  * Removes LEP priors, observable design priors and position at once.
  * Never contains the alarmed stage.
  * CI half-width ≈ 0.03 at test scale (simulated).
* **Alt.**
  * Within-LEP as primary: its null is about 0.60–0.68.
  * LEP × landmark: misses design priors.
  * Pooled: confounded (LEP oracle 0.708).
* **Reviewer.** "A narrow, handoff-only endpoint." → Event-level and pooled are reported. Handoff checkpoints
  are where an intervention would act.
* **Cost.** Evaluation; ½ day (with N2).
* **Gate.** Pre-registration.

### N2: Design-cell family and oracle
* **Rec.**
  * A composite stratum field `design_cell`, with its within-stratum family and its landmark joint family.
  * A privileged `design_cell_oracle_diagnostic`: training rates, never a row, like the LEP oracle.
* **Cost.** ½ day.
* **Gate.** Pre-registration.

### N3: Seeds and inference
* **Rec.**
  * 5 seeds for all stochastic methods.
  * Confirmatory CIs from a two-level bootstrap: clusters (shared draws across methods) × seeds resampled with
    replacement. Seed SD is reported.
  * Pre-registered escalation: if seed SD > ½ |PropHunter − best baseline| on the endpoint, add 5 seeds to both.
  * Claim-bearing ablations (PropHunter `no_memory`, `no_temporal_information`, `no_content`; `no_content` of
    R-GCN, DyGFormer and the sequence baseline) get 3 seeds.
  * Other ablations stay at 1 seed, descriptive.
* **Alt.**
  * 10 seeds for the main rows: about +30–70 SU.
  * Split-seed replication as the variance source: optional (§4).
* **Cost.** ½ day; the escalation costs 11–48 SU from the reserve (high end if the best baseline is R-GCN).
* **Gate.** Before B8 (seed counts).

### N4: Holdout hygiene
* **Rec.**
  * New split salt in the post-freeze rebuild.
  * A pre-registration commit: this table, the configs, the code snapshot hash and the analysis plan.
  * One logged test-scoring job.
  * State in the paper that corpus-level label statistics informed the design.
* **Cost.** ½ day.
* **Gate.** **Before B8.**

### N5: Baselines
* **a. Graph-free sequence baseline.**
  * A GRU over the shared event inputs (`NodeInputEncoder`), with readout [last hidden; context] and the same
    trainer and 8-trial HPO.
  * Cost: 1–1.5 days. Compute assumed similar to DyGFormer (unmeasured; ~1.1–2.1 GPU-hours per run).
  * Critical: without it, "temporal graph structure helps" rests on PropHunter's internal ablations alone.
* **b. XGBoost content width.** PCA ∈ {8, 32, 64} in `xgboost_content`'s HPO. Config; CPU. Critical for content
  fairness.
* **c. IC + position.** See D-c.
* **d. Zero-shot LLM monitor.**
  * Optional. A local open-weights instruct model reads the prefix at handoff landmarks; its score is the
    log-probability of "yes" to "will this lead to a downstream divergence".
  * Cost: 2–3 days of engineering; an aarch64 vLLM install risk; an estimated 3–10 SU.

### N6–N9: Efficiency and robustness
* **N6 Packing.**
  * A ≤ 1 SU interactive test: 4 default-configuration trials concurrently on one GH200, compared with solo
    runs.
  * Adopt if per-process throughput ≥ 75% of solo.
  * Needs a neural pool wrapper that propagates SIGUSR1 to every child and requeues on any exit 99.
  * 1 day.
* **N7 OOM.** Expandable segments; exact micro-batch fallback with logging; memory-class scheduling. 1 day; a
  ≤ 1 SU check by forcing a micro-batch split on the widest configuration.
* **N8 Environment.** Pin torch, triton, numpy and torch_geometric in the venv, re-run the GPU preflight, and
  freeze `pip freeze`. ½ day.
* **N9 Validation cache.** Cache `featurizer.transform` of validation executions across epochs (exact). ¼ day.

### N10: Selection alignment
* **Rec.**
  * Keep the approved selection and early-stopping metric (pooled exec-balanced AUPRC, perturbed validation).
    Moving selection to a within-LEP metric would put LEP metadata into the trainer, which the
    LEP-prohibition audit forbids.
  * Report every trial's validation endpoint.
  * If the endpoint-best trial differs from the selected one, report it as a sensitivity: 4 refits from the
    reserve.
* **Gate.** Pre-registration.

### N11, N12
* **N11.** Subset evaluation: allow evaluation on a declared, metadata-defined subset of predicted instances
  (`stage_start`, lead-time, unseen-company, E-half), with the subset definition recorded in provenance. The
  A6 check otherwise refuses a boundary mismatch. ½ day.
* **N12.** Cosmetic fixes.

## 4. Prioritized experiment matrix (post-freeze, ghx4 at 1 SU per GPU-hour, unpacked)

**Unit costs, from the pilot (15–30 epochs).**

| method | GPU-hours per run, default config | GPU-hours per run, HPO mix |
|---|---|---|
| PropHunter | 1.13–2.05 | up to 3.22 |
| R-GCN | 2.77–5.37 | up to 6.33 |
| DyGFormer | 1.08–2.09 | up to 2.12 |
| sequence baseline (*assumed* equal to DyGFormer; unmeasured) | 1.08–2.09 | up to 2.12 |

* Held-out LEP strict multiplies training by 3.35 (the 4 manifests together).
* M3 multiplies it by 0.66.
* Classical fits and evaluation are CPU work packed into 1-GPU allocations.

| tier | item | runs | SU (low–high) |
|---|---|---|---|
| **P0 pre-B8** | approved code changes, tests, env pin, packing + OOM tests (interactive), post-freeze rebuild (export, cache, targeted splits, new salt, audit, new embeddings), pre-registration | — | 3–6 |
| **P1 critical** | primary protocol: 4 neural × (8 HPO + 4 seeds) | 48 | 72.8–165.4 |
| P1 critical | classical: 8 configs (+ `notime`, `IC+position` ×2, PCA widths), HPO 20 + seeds; control (D-k) | CPU | 1–3 |
| P1 critical | evaluation: primary reports, N1/N2/N3 analysis, D7 replicates, D17a/c, N11 subsets | CPU | 10–20 |
| **P2 critical** | ablations at 1 seed (PropHunter 9, R-GCN 2, DyGFormer 3, sequence 1) | 15 | 20.0–50.2 |
| P2 critical | +2 seeds for 6 claim-bearing ablations | 12 | 16.7–40.4 |
| P2 critical | train-perturbed refit (D2 sensitivity), 4 neural | 4 × 0.66 | 4.0–9.1 |
| **P3 critical** | held-out LEP strict, defaults, 3 seeds, 4 neural (+ classical, CPU) | 12 × 3.35 | 60.9–116.6 |
| | **critical total** | | **188–411 (25–54%)** |
| P4 optional, recommended | M3: refit the selected M2 configurations on M3 labels, 3 seeds | 12 × 0.66 | 13–29 |
| P4 optional, recommended | `stage_start` refit, 1 seed, 4 neural | 4 | 7–15 |
| P4 optional, recommended | split seeds 1–2 at the seed-0 selected config, 1 seed (variance of the partition; selection leak stated) | 8 | 13–30 |
| P4 optional, recommended | zero-shot LLM monitor (N5d) | — | 3–10 (estimate) |
| | **optional recommended total** | | **36–84** |
| | **critical + recommended** | | **224–495 (29–65%)** |
| **Reserve** | hard reserve, released only after P1–P3 results are in; sized for one full primary rerun at the high end (~185 SU incl. evaluation); the N3 escalation (11–48) and N10 refits (4–25 per affected method) draw from it | | **≥ 200 (26%)** |
| unfunded (reserve-only, on reviewer request) | full-HPO held-out LEP (+180–430 over the reduced protocol); held-out family / topology / campaign (100–500 each); handoff-level training setting (60–140); sender-view / encoder / split-local refits (6–14 each); seeds for every other ablation (45–120); held-out LEP coverage | | — |

**Packing.** If the N6 test shows ≥ 75% per-process throughput at 4 per GPU, every neural row divides by about 3:
the critical tier becomes ≈ 70–155 SU. The reserve rule is unchanged; the freed SU would make the full-HPO
held-out LEP or split-seed HPO affordable, as a separate decision.

**Order.** P0 → P1 (HPO → selection → seeds → primary evaluation → confirmatory test) → P2 → P3 → P4. Queue waits
on `ghx4` were about 44 hours on Dec 13, so arrays should be submitted per tier, not per run.

## 5. Assumptions this review overturns or qualifies

1. "Within-LEP removes the confound." True for LEP identity. False for design-cell priors (0.596–0.683) and for
   position (0.604).
2. "`checkpoint_issue` positives are forecasting." 31% of positive weight lies in the alarmed stage. Handoff
   landmarks are clean.
3. "Related-document clusters prevent contamination." Not for FinQA cross-year filings (25% of test).
4. "IC is fairly compared in pooled metrics." It starts about 0.11 AUROC below chance.
5. "Per-seed bootstrap + mean/SD across seeds suffices." Confirmatory inference needs both variance sources and
   one pre-registered endpoint.
6. "n_min 20 everywhere is conservative." For pair-pooled statistics it discards pairs and selects balanced
   cells.
7. "Six baselines cover the space." They lack a graph-free sequence model, and XGBoost's content channel is an
   8-dimensional bottleneck.
8. "PropHunter widest OOM is a batch-size problem." Full-scale batches are only 1.12–1.28× the pilot's;
   fragmentation (95.2 GB reserved at 56.5 GB allocated) is the nearer risk.
9. "Six handoff landmarks." Landmarks 5–6 hold 1 alarmed validation execution each.
10. "Selection on pooled AUPRC is neutral." It rewards shortcuts; the cost is checked by N10 rather than by
    moving LEP into the trainer.

## 6. Not checked

* The real-data size of the detection share beyond the instance-weight proxy (the auditors' 17% came from 24
  alarms).
* Whether models actually exploit design-cell priors. That needs trained models; the bars in §1.2 are upper
  references.
* The sequence baseline's cost (assumed equal to DyGFormer).
* Packing throughput.
* The LLM monitor's cost.
* Post-freeze corpus changes (+180 SciFact TRC cells) scale the costs by a few percent.
