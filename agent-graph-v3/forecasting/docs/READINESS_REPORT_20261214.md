# Consolidated readiness report before full training (B8): 2026-12-14

> **Amendment 2026-12-14, second author message.** The full update of this report follows once the final corpus,
> labels and dependent forecasting artifacts are frozen.
> * **Human validation withdrawn.** Protocol A and the κ pilot are no longer prerequisites of B8. Model-assisted
>   automated validation is recommended in `M2_AUTOMATED_VALIDATION_20261214.md`; it is not human ground truth and does
>   not block B8.
> * **Remain approved:**
>   * packing disabled;
>   * held-out LEP, topology and family generalization (defaults, 3 seeds; launcher mode `defaults`);
>   * the evidence-free training refit (`--from-selected`, launcher mode `refit3`; benign alarms also get evidence
>     onsets);
>   * the **prospectively identifiable landmark sensitivity** (event-anchored landmarks, standard at-risk set, no
>     hindsight exclusion; `endpoint.PROSPECTIVE`);
>   * the final corpus and measurement freeze, the binding pre-registration, and the ≥ 200 SU reserve.
> * **§10 item 1 is withdrawn.** B8 now waits only for the freeze, the rebuild, the pre-registration record and your
>   explicit approval.
> * **Freeze status:** the final-corpus build and the M1/M2/M3 recompute (login-node CPU, approved in the corpus
>   session) are expected on 2026-12-15.

Responds to the author's approval of `DECISIONS_20261214.md` with modifications (2026-12-14, sections 1–13).
* **Status:** B8 has not started. No production test split was scored. No model was trained on the final corpus.
* **Provisional numbers:** every number from data is from the provisional corpus (`trcv2_provisional`) unless stated.
* **Analysis plan:** `PREREGISTRATION.md`.

## 12 (first). Assessment: are we ready for full training?

**Not yet.** The engineering and methods are ready and tested. The data are not.

* **Ready:**
  * every approved methodological and engineering change is implemented and tested (§2);
  * the primary endpoint, selection rule, statistics and pre-registration tooling exist and run end to end on real
    data (§6);
  * the GPU path is validated (§9);
  * the environment is pinned (§11).
* **Blocking:**
  1. **Final corpus and labels are not frozen** (§3).
     * The 180 recovered SciFact TRC cells ran cleanly but are not yet integrated.
     * Another session is building `agentprop-corpus-final-20261214`. Its M1/M2/M3 recompute needs a compute job
       that is waiting for your decision.
  2. **M2 semantic validation (Protocol A) has not started** (§5).
     * It needs qualified human raters: roughly 450–1,000 person-hours (agent estimate).
     * The locked packets must first be regenerated from the frozen final ledger.
     * You asked to prioritise it before full training; the sequencing question is in §10.
  3. **The final rebuild has not run.** That rebuild covers export, cache with evidence onsets, `cluster_ticker`
     splits, embeddings and the pre-registration record, and it depends on 1.
* **Not blocking, needs your decision:** the packing outcome (§9). The pre-specified rule was not met at k = 2 or 4.

## 1. Final decisions and every deviation from DECISIONS_20261214.md

Everything not listed below was implemented as recommended.

| # | DECISIONS_20261214 said | Implemented (why) |
|---|---|---|
| 1 | six baselines (+ GRU); Holm across 7 comparators + the control | **four primary baselines**: structural, XGBoost (= `xgboost_content`, chosen a priori, before any result), GRU, DyGFormer. Diagnostics: telemetry ± time, IC (± content, ± position), content-free XGBoost, enhanced position control (± elapsed time), design-cell oracle, observable-LEP classifier. R-GCN optional; LLM monitor deferred. Holm over 4 (author section 1) |
| 2 | N10: keep pooled AUPRC for selection, add a diagnostic | **selection AND early stopping on the primary endpoint** for every learned method, on validation only; pooled AUPRC recorded as secondary (author section 2). The trainer receives opaque (execution, cutoff, cell) rows and never EvalMeta. Concern: the selection statistic is noisier than pooled AUPRC (fewer rows); the deterministic fallbacks are in `training/selection.py` |
| 3 | design cell = LEP × mode × family × topology | **+ campaign + CW wiring** (L0), so the endpoint is beyond collection campaign and experimental configuration by construction (author section 4). Deterministic ladder L0 → L3 on validation label counts. L0 meets support on the provisional validation split: 16,078 pairs; 590 of 607 alarmed executions covered (97%); simulated CI half-width 0.036 vs 0.031 without campaign and wiring |
| 4 | D-a: "0 of 4,270 handoff-landmark rows inside the alarmed stage" | **That claim was incomplete.** A stage boundary is not an evidence boundary. The instrument-exact check (§6) finds scored evidence in 28.3% of landmark rows, all from final-answer alarms (mostly a submitted report written earlier by another role). New `evidence_free` eligibility (author section 3) |
| 5 | N3 escalation: compare seed SD with the difference | **precision-only, validation-only, symmetric rule:** if any primary learned method's 5-seed SE > 0.005 on the validation endpoint, add 5 seeds to all of them (author section 7: the rule must read only validation and no difference) |
| 6 | claim-bearing ablations: no_memory, no_temporal_information, no_content (+ baselines' no_content) | **no_dependency_information (new, strict), no_memory, no_content, no_telemetry × 3 seeds** (author section 8). Exploratory, 1 seed: no_dependency_edges, no_temporal_information, no_relation_types, GRU / DyGFormer no_content |
| 7 | D15 refits 1 seed | **≥ 3 seeds for every claim-bearing refit**, e.g. the no-benign-data refit (author section 7) |
| 8 | D-g: pair-pool all two-class cells everywhere | implemented for the **new primary endpoint**. The legacy joint within-LEP families in `report.py` keep the 2026-12-03 eligible-only pooling (secondary; within-LEP unaffected because all 4 LEPs are eligible) |
| 9 | N6 packing, adopt at ≥ 0.75 per-process throughput | measured at k = 2 and k = 4; **rule not met** (only PropHunter, k = 2, reaches 0.75); not adopted (§9) |
| 10 | N8: install the stack into the venv | **exact frozen copy** of the user-site stack (the bits the pilot ran on) loaded by a `.pth` in the venv's precedence slot; `PYTHONNOUSERSITE=1` in jobs. All 110 active distributions keep their versions |
| 11 | D-m: simulated chance for landmark / matched / design cells | landmark and matched-opportunity cells get `chance_auprc_simulated`. The design-cell endpoint is an AUROC (chance exactly ½), so no simulation is needed |
| 12 | held-out LEP at defaults, 3 seeds | as recommended; a launcher mode is still to be added (one trial + seeds 1–2), a 10-minute change at B8 setup |
| 13 | (new, other session, approved by you) | **inspected-case test exclusion (IC-1 / IC-2):** 8 hand-inspected fixture groups (12 fixtures) are removed from every test partition (`docs/INSPECTED_CASES_20261214.md`); train / val unchanged |

**Challenges I am raising rather than silently implementing:**
1. **M2 validation before training.** See §10: completing Protocol A first means weeks of human rating before any
   B8 compute. An alternative sequencing is given there for your decision.
2. **Training boundary vs evaluation boundary.**
   * Models train under D1 (`checkpoint_issue`): positives include prefixes in which the scored evidence is already
     observable (21% of positive-instance weight).
   * The primary endpoint evaluates only evidence-free rows. This is equal across methods, and selection is aligned
     with the endpoint, so it does not bias the comparison.
   * But a model may partly learn detection cues. I recommend a pre-registered **evidence-free training refit**
     (3 neural methods, 1 seed, exploratory; 2.5–6.1 SU) to show whether the conclusions change.
   * Changing D1 for the primary runs is your call; I do not recommend it, because it would discard 21% of positive
     weight.
3. **GPU resume is close to, not exactly, the uninterrupted run** (§9). The CPU test is exact. I recommend recording
   the requeue count per run and reporting it; a deeper fix is optional.

## 2. Implementation changes and test results

**New modules:**
* `labels/evidence.py`: instrument-exact evidence onsets via `m2r.replay`, read-only.
* `evaluation/endpoint.py`: primary endpoint, ladder, coverage, design-cell oracle.
* `training/selection.py`: endpoint-aligned selection and early stopping.
* `evaluation/subsets.py`: evaluation-only restrictions.
* `models/gru.py`: GRU baseline.

**New scripts:**
* `scripts/evidence_overlap.py`
* `scripts/confirmatory.py`: two-level bootstrap, Holm, escalation rule, test guard.
* `scripts/prereg.py`
* `scripts/observable_lep.py`
* `scripts/packing_test.py` (+ `slurm/packing_test_interactive.sbatch`)

**New configs:**
* `gru.yaml`
* `independent_cascade{,_content}_position.yaml`
* `position_control_trel.yaml`
* `prophunter_ablations/no_dependency_information.yaml`

**Changed:**
* `data/builder.py`: evidence onsets in cache records and manifest.
* `labels/m2.py`: `evidence_free` boundary.
* `splits/clusters.py`: `cluster_ticker`.
* `splits/assign.py`: `fixture_group`, integrity, train/val-only feasibility. The other session also added the
  inspected-case exclusion; both edits verified present.
* `scripts/make_splits.py`
* `training/neural.py`: endpoint early stopping, exact OOM micro-batch fallback, validation cache.
* `features/event_features.py`: `dependency_mode`.
* `models/{xgboost_model, position_control, independent_cascade}.py`
* `scripts/{train, evaluate}.py`: selector binding; `--ablation-seed`; `--restrict`; endpoint, oracle and Platt-parity
  blocks; split-group bootstrap.
* `evaluation/{landmark, metrics, table}.py`
* `slurm/{launch, lib, refit_one, common}.sh`: roster, claim-ablation seeds, `PYTHONNOUSERSITE`, expandable
  segments.
* `configs/{data, prophunter, dygformer, rgcn, xgboost_content, position_control}.yaml`
* Docs: PREREGISTRATION (new), DECISIONS, EVALUATION, SPLITS, LABELS, BASELINES_*, EXPERIMENTS,
  MANUSCRIPT_CORRECTIONS, AUDIT_20261213 (test-exposure addendum).

**Tests:** full suite after all changes: see §11 (log `$FC/scratch/full_suite_20261214c.log`). New tests:
* `test_endpoint.py` (10): constant-within-cell → exactly ½; brute-force pair AUROC with weights; evidence-free rows;
  refusal without onsets; label-only ladder; selector fallbacks; real-alarm evidence invariants with the
  instrument's code.
* `test_confirmatory.py` (5): Holm; two-level bootstrap determinism and pairing; escalation rule; test guard;
  pre-registration never overwritten.
* `test_gru.py` (5)
* `test_subsets.py` (3)
* `test_neural_trainer.py` (+2): **exact OOM fallback** (gradient equal to unsplit, partial gradients restored);
  exact validation cache.
* `test_classical.py` (+1): IC monotone in t; stacked variant prefix-safe and can fall.
* `test_splits.py` (+2): `cluster_ticker` links; integrity violations detected.

## 3. Final corpus and measurement-label status

* **180 recovered SciFact TRC cells (job 3714886).**
  * Job: COMPLETED in 1:26:57 on 2026-12-04.
  * Traces: 180 of 180 admitted, payload-verified (`v2-fix-d4612a29`), 0 unfinished, 0 rejected. The 3 cells
    earlier rejected as "injection unreachable" now fired.
  * **Not integrated** into any corpus index, M1/M3 output (`per_execution_v44`) or M2 ledger: every integration
    output is dated 2026-12-02.
* **Final corpus.** The corpus-consolidation session reports:
  * `agentprop-corpus-final-20261214` (`/work/nvme/biha/kdhande_corpus_final_20261214/`) is being built with the 180
    executions (r10 checks 180 of 180 pass) and the 9 duplicate ids resolved.
  * Next: S1–S13, M2 run twice from empty scratch with a byte-comparison FREEZE record.
  * **ETA unknown:** the recompute needs a compute job. You asked that session to avoid the GPU allocation; DeltaAI
    has no CPU partition; ghx4 was estimated to start in about 29 h.
* **Forecasting rebuild** (after the freeze, CPU work packed into a 1-GPU job): `final` profile, benign export,
  cache with evidence onsets, splits, embeddings (incremental), evidence-overlap report, observable-LEP diagnostic,
  `prereg.py`.
* **Consistency check of benchmark statistics vs forecasting labels:** the cache census will be compared with the
  frozen ledgers' counts (calls, alarms, unknowns, benign rate). The provisional cache already matched: 3,101
  positive / 13,231 negative / 355 unknown = the m2d_new ledger.

## 4. Split integrity and contamination

**Demonstration on the provisional corpus.** New grouping and salt, scratch directory, production splits untouched.
* Integrity: 23 of 23 seed-0 manifests pass, 0 violations.
* Unit counts: 724 groups, 860 related-document clusters, 903 fixtures.
* **Benign:** all 5,477 benign training executions come from clusters with no validation or test execution.
* Feasibility read no test label.
* In-distribution counts: train 16,238 / val 5,430 / test 5,108.

**Contamination fixes.**
* FinQA cross-year filings (24.6% of the old test split shared a ticker with train) are now grouped by company.
* The two hand-written pairs are linked.
* Residual: every code-review repository is shared across splits (limitation). The `unseen_company` subset covers
  FinQA and SciFact only.

**Test hygiene.**
* New salt, fixed once.
* Inspected-case exclusion (12 fixtures in 8 groups; none in test at seed 0).
* Superseded test-scored confound outputs preserved and prohibited (`AUDIT_20261213.md` §5).
* `confirmatory.py` scores test once, only against a matching pre-registration record.

## 5. M2 validation and calibration status

**Protocol A.**
* Design: 652 locked packets (v2); 2 blind human raters plus an arbiter; κ ≥ 0.60 pilot gate; pre-registered
  criteria A1–A9.
* **Status: nothing adjudicated, sealed key never opened.**
* **Staleness:** 59 of 652 packets (9%; 27% of research packets) hold pre-fix SciFact TRC subjects (53 replaced by
  TRC v2, 6 in the 180 excluded cells). Research strata changed (alarms 1,010 → 824).
* **Must regenerate** from the frozen final ledger: a two-run freeze, then `postfreeze/s80_validation.py` in a fresh
  package. A full redraw is scientifically free because the key is unopened.
* **Missing tooling:** packet rendering, rater guidelines, answer sheets, pilot set, κ tooling, scoring script.
* **Effort:** about 450–1,000 person-hours, at least 3 qualified people (agent estimate).
* **Open design gap:** A3 is scored on witness-slot units, which only the sealed key identifies.
* Protocol B (model-assisted) cannot count as validation.

**Calibration sensitivities (D17a).**
* `labels/split_local_calibration.py` supports `within_split` (split-local) and `train_units` (training-only: a
  prospective monitor without evaluation-cluster data).
* Both run after the freeze, against the final manifest: CPU, 1–4 SU each.
* Reported: label agreement, coverage changes, calibration population, thresholds and exclusions, and test metrics
  under each relabelling (no refit).

## 6. Primary endpoint and statistical analysis plan

Full text: `PREREGISTRATION.md`.
* **Endpoint:** pair-weighted AUROC within design cell (L0) × handoff landmark (k ≤ 4).
  * Primary scope; evidence-free alarm rows.
  * Benign executions excluded from the endpoint (training only).
  * Five seeds.
* **Selection and early stopping:** on the same statistic, validation only.
* **Confirmatory:** PropHunter minus {structural, XGBoost, GRU, DyGFormer}.
  * Paired on identical rows.
  * Two-level bootstrap (split groups shared across methods × seeds resampled within method), 2,000 replicates.
  * Holm at family-wise 0.05.
  * Reported: effect sizes, 95% intervals, adjusted p and per-seed values.
* **Evidence overlap, full provisional corpus** (3,101 alarms, instrument code):
  * Handoff-localized alarms: 0 of 1,901 landmark rows overlap.
  * Final-answer alarms: 1,565 of 3,630 overlap.
  * Repeated roles: 816 of 1,118 overlap.
  * After exclusion: 3,966 of 5,531 rows eligible; 2,822 of 3,101 alarmed executions keep an eligible row; 0 eligible
    rows contain evidence.
  * Event level: 21.1% of positive-instance weight overlaps.
* **Observable LEP** (content-free features, validation only): accuracy 0.79–0.85 vs chance 0.25; macro AUROC
  0.95–0.96 at landmarks k = 1–4. Perturbation type is almost fully readable, which is why design-cell conditioning
  and held-out LEP are required.

## 7. Baselines, diagnostics and exact ablation specifications

Baselines and information access: `PREREGISTRATION.md` §6. Every learned competitor sees the same observable event
information; the GRU gets the identical per-event inputs, without the graph.

**Ablations:** all at PropHunter's selected configuration; ablated inputs zeroed with widths kept (parameter count
identical, tested); same optimizer, epochs, patience and selection statistic.

| ablation | removes | remains | possible confound |
|---|---|---|---|
| `no_dependency_information` (claim) | `depends_on` interactions (messages, neighbourhoods) and `log_n_deps`, `n_cross_actor_deps` | 12 other relations (next, same-actor, reads / writes, handoffs, activates, …), content, other telemetry, time | routing relations still carry some dependency-correlated structure; the ablation isolates the explicit records, not every structural cue |
| `no_memory` (claim) | TGN memory (`use_memory: false`) | graph attention over inputs | none beyond capacity use (parameters kept) |
| `no_content` (claim) | content embedding (zeroed) | everything else | — |
| `no_telemetry` (claim) | the 7 telemetry scalars (zeroed) | time scalars, content, graph | also zeroes the 2 dependency counts (they are telemetry columns) |
| `no_dependency_edges` (exploratory) | `depends_on` interactions only | dependency counts kept | contrast with the strict version |
| `no_temporal_information`, `no_relation_types` (exploratory) | time encoding and time scalars / relation types | — | — |

## 8. Updated experiment matrix

**Basis.**
* Balance on 2026-12-14: **764 SU**.
* Unit costs: the pilot's full-scale epoch times (PropHunter 3.66 min, DyGFormer 4.04 min). GRU measured on
  2026-12-14 at 3.6× PropHunter's event throughput, so about 1.0 min per full-scale epoch, with 4 min overhead
  assumed.
* Epochs to early stopping: assumed 15–30. Pilot validation passes are an upper bound, because endpoint selection
  scores fewer rows.
* GPU-hours per run (default config, low; HPO mix, high):

  | method | GPU-h per run |
  |---|---|
  | PropHunter | 1.13–3.22 |
  | GRU | 0.32–0.80 (estimate) |
  | DyGFormer | 1.08–2.12 |

* Costs are on ghx4 at 1 SU per GPU-hour; CPU work is packed into 1-GPU pools.

| tier | item | SU unpacked |
|---|---|---|
| **critical** | primary protocol, 3 neural × (8 HPO + 4 seeds) | 30.4–73.6 |
| critical | PropHunter 7 ablations + GRU / DyGFormer no_content (seed 0) | 9.3–25.4 |
| critical | claim-bearing PropHunter ablations, +2 seeds × 4 | 9.0–25.8 |
| critical | no-benign-data refit, 3 seeds × 3 neural (×0.66 data) | 5.0–12.2 |
| critical | held-out LEP strict, defaults, 3 seeds × 3 neural (×3.35) | 25.4–47.3 |
| critical | classical: HPO 9 × 20 + controls, seeds, held-out, sensitivities (CPU) | 2–5 |
| critical | evaluation, confirmatory analysis, D7 replicates, two calibration label jobs, subsets | 10–20 |
| critical | post-freeze rebuild + preflight / smoke | 3–6 |
| | **critical total** | **94–215 (12–28%)** |
| recommended | held-out topology strict (3 values), defaults, 3 seeds | 15.2–28.3 |
| recommended | held-out family (3 values), defaults, 3 seeds | 19.4–36.2 |
| recommended | evidence-free training refit (exploratory, 1 seed × 3 neural) | 2.5–6.1 |
| | **critical + recommended** | **131–286 (17–37%)** |
| contingent (from reserve) | seed escalation, if triggered on validation (5 more seeds × 3 neural + XGBoost) | 12.7–30.7 |
| deferred | R-GCN full protocol + held-out; M3 forecasting (≈ 5–12); split seeds 1–2; zero-shot LLM monitor | — |
| **reserve** | untouched until critical results are in | **≥ 200 (26%)** |

**Held-out experiments (author section 9).**
* My recommendation: **pre-register held-out topology strict now**. It is the highest value: it tests whether any
  graph advantage survives a structural shift, which is the paper's claim.
* Also fund **held-out family** now. Both together cost 35–64 SU.
* Deciding the second one after seeing the first's test results would be an adaptive decision, so both must be
  decided before B8.

**With packing** (not adopted; §9). Measured SU factors are PropHunter 2.15× / DyGFormer 1.80× / GRU 1.40× at
k = 4, and 1.50× / 1.41× / 1.06× at k = 2.
* k = 4: the critical tier would fall to about 50–110 SU.
* PropHunter-only k = 2 (option b): it would fall to about 80–180 SU.

## 9. GPU packing, OOM mitigation and GPU validation

**Jobs** (all `ghx4-interactive`, 14 min 54 s, about 0.50 SU):
* 3785913 (7:56)
* 3785955 (cancelled at 0:00: my script did not pass the phase list)
* 3785957 (6:03)
* 3786016 (0:33)
* 3786026 (0:22)

**Setup.** Pilot-sample cache with evidence onsets, pilot validation split; no selection, no test prediction; 6
epochs; 16 threads per process; selection and early stopping on the primary endpoint. PROVISIONAL.

**Packing.** Per-process training throughput relative to a solo run on the same GPU:

| method | solo events/s (GPU util) | k = 2: packed / solo (SU factor) | k = 4: packed / solo (SU factor) |
|---|---|---|---|
| PropHunter | 3,050–3,170 (14%) | **0.75** (1.50) | 0.54 (2.15) |
| DyGFormer | 2,813–2,860 (22–23%) | 0.71 (1.41) | 0.45 (1.80) |
| GRU | 11,015 (10–11%) | 0.53 (1.06) | 0.35 (1.40) |

* **GPU contention.** GPU utilisation rises to 61–92% under packing, and per-process throughput falls.
  * The GPU, not the host, becomes the bottleneck once processes share it. The pilot's "host-bound, 3–4×" reading
    was optimistic.
  * The projected ~3× saving was **not** demonstrated: at best 2.15× (PropHunter, k = 4) and 1.4–1.8× for the others.
* **Approved rule** (every method ≥ 0.75 per process): **not met at k = 2 or k = 4**; only PropHunter reaches 0.75 at
  k = 2. **Packing is not adopted.**
* **Options for you:**
  * (a) keep unpacked (the costs in §8);
  * (b) pack PropHunter only, at k = 2 (meets the rule for that method; saves about a third of PropHunter's SU);
  * (c) replace the per-process rule with an SU rule. Runs are requeue-safe, so per-trial wall time is not binding;
    this would save 1.4–2.2×.
* **Numerics unchanged by packing:** PropHunter seed 0 trained alone and packed gave identical training losses and
  the same validation endpoint (maximum difference 0.0).

**Checkpoint / resume** (GRU, GPU):
* SIGUSR1 after the first epoch's checkpoint → exit 99 → `--resume` → exit 0.
* Training loss within 0.0011 of the uninterrupted run; validation endpoint 0.565 vs 0.580.
* GPU resume is close, not bit-identical; the CPU test is exact. Requeue counts will be recorded per run.

**OOM** (approved N7):
* Expandable allocator segments are on.
* **A fallback bug was found by the GPU check and fixed.** The first version retried inside the `except` clause,
  where the exception's traceback kept the failed attempt's activations alive. After the fix, the worst-case batch
  completes. That batch is PropHunter's widest allowed point on the 16 LONGEST training executions of the sample
  (1,657 events; longest 213): it runs out of memory once, splits into two halves, and finishes (peak 100.7 GB, at
  capacity).
* **Exactness on GPU:** a forced 3-split of an 8-execution batch reproduces the unsplit gradient to 7.6e-5 (largest
  gradient 0.38; bf16 summation order). The CPU test is exact to 1e-6.
* No OOM occurred in any default-configuration run.
* The widest PropHunter region must run alone. Default-class runs use ≤ 1.5 GB.
* Full-scale random batches are 1.12–1.28× the pilot's largest, and the worst case recovers by splitting.

**GPU preflight:** `check_env --require-gpu` passed on every job; torch 2.13.0+cu130 from the pinned copy.

## 10. Remaining methodological risks, limitations and blockers

1. **M2 validation sequencing (your decision).**
   * Protocol A needs human raters (about 450–1,000 person-hours) and regenerated packets, which need the frozen
     final ledger.
   * Options:
     * (a) **strict:** freeze → regenerate → κ pilot → adjudicate → only then B8. Weeks.
     * (b) **parallel:** freeze → regenerate packets → start rating and B8 together. Forecasting labels are the
       frozen instrument's either way. If Protocol A forces an instrument change (A9: a new sealed set), relabel and
       rerun B8 from the ≥ 200 SU reserve, which covers one full critical rerun at the high end.
     * (c) **gate on the κ pilot:** start B8 only after the rater pilot passes κ ≥ 0.60 and an early read of the
       pilot packets shows no gross instrument defect.
   * I recommend (c): it keeps your priority on validation without idling for weeks. Claims stay "instrument-defined"
     until Protocol A completes.
2. **Freeze dependency:** the corpus-consolidation session's compute-job decision is pending with you.
3. **Training on detection-prone positives** (D1) vs evidence-free evaluation: the refit in §8 is recommended.
4. **GPU resume is not bit-identical;** requeue counts will be recorded per run.
5. **Statistical power:** L0 cells are fine (CI half-width about 0.036 per method at validation scale). Small true
   differences (< 0.02) may be inconclusive; effect sizes and intervals will be reported regardless.
6. **Selection noise:** endpoint-aligned early stopping uses fewer validation rows than pooled AUPRC. Seed variance
   is monitored by the escalation rule.
7. **Limitations to state:**
   * code-review repositories shared across splits;
   * labels are instrument-defined, not semantic;
   * observable LEP fingerprints (handled by design cells and held-out LEP);
   * 279 of 3,101 alarmed executions (9%) have no evidence-free landmark row and do not enter the primary endpoint;
     they are mostly final-answer alarms whose report was written early.
8. **Pilot and projection** are historical tools (pilot runs pinned to the former selection metric). Costs above are
   measured from them plus the 2026-12-14 tests.

## 11. Identifiers

* **Git:** the forecasting package, its documentation, tests and reproducibility scripts are committed to branch
  `feat/semantic-propagation-measurement`. The commit is the one that adds this file
  (`git log --oneline -- forecasting/docs/READINESS_REPORT_20261214.md`). Only `forecasting/` was staged; the other
  uncommitted work in the repository was left untouched.
* **Code identity at test time:** `scripts/train.py::code_hash()` is recorded in every run manifest and in the
  pre-registration record.
* **GPU job code snapshots:**

  | snapshot | id |
  |---|---|
  | `$FC/code/packtest_20261214` | 8cbe8e9994107994 |
  | `$FC/code/packtest_20261214b` | bb4ec48eafaaa06c |
  | `$FC/code/packtest_20261214c` | b6c0fdde81bfc0dc |
  | `$FC/code/packtest_20261214d` | 44241abc21b17406 (OOM-fallback fix) |

* **Environment:**
  * venv `$FC/venv` (Python 3.11.17);
  * pinned stack `$FC/pinned_site/20261214`, TREE.sha256 `1bafa7fe96d649bd6428774f67c9cc89116f03304ccb50d763854b334b33354e`;
  * versions: torch 2.13.0+cu130, triton 3.7.1, numpy 2.4.6, torch_geometric 2.8.0.post1, xgboost 3.2.0,
    scikit-learn 1.9.1, scipy 1.17.1, transformers 5.25.1;
  * `PYTHONNOUSERSITE=1`, `TORCH_DISABLE_NATIVE_JIT=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
* **Provisional corpus and labels** (all numbers in this report):
  * index sha256 `a3345c76fa4292d813a3cab6d386644a3b053c9ef501b2ce46a88b446767ba4c`
  * calls ledger `9ec2863b026e053394c8f40791d96c881bd8925e2aeeec64ff29ec7e0c9ef787`
  * witness ledger `5c52dab22722e65fd33bcc40749064e7aecf3d860e58fd4b89a81367d06a8a65`
  * benign export `ef13b0c03917995a32df77d4a9db95ffe7452ae57457ae103e49c07632fe9558`
  * M3 `f3bf53ac7fd796c9961874da2d0981115f8b4b251c686e52258fd985aff11756`
* **m2r replay** (evidence onsets): `m2r/replay.py` sha256 `b9d4586069d604f0661c48093e6d7bd8aaee5a59a0ce6ae7228feddf772ad5b9`.
* **Final corpus:** `agentprop-corpus-final-20261214` (`/work/nvme/biha/kdhande_corpus_final_20261214/`). Hashes are
  pending its freeze.
* **Split salt of record:** `agentprop-forecast-split-v2-20261214`. The final manifests are not generated yet; they
  are integrity-checked at generation.
* **Pre-registration record:** not written yet. Run `scripts/prereg.py` after the final rebuild; it refuses to
  overwrite.
* **Audit manifest:** regenerated after both sessions' edits; `--check` reports 0 differences at commit time.
* **Full test suite:** see the reply to the author (log `$FC/scratch/full_suite_20261214c.log`).
