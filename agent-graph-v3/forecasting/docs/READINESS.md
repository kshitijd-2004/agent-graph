# Implementation readiness report — AgentProp forecasting framework

Date: 2026-12-03 (third pass: the author's decisions D1–D6 and requirements 1–10 of 2026-12-03 are
implemented). Scope: implementation and lightweight verification only.
* No model has been trained on benchmark labels.
* No corpus embeddings exist, no benign export has run, and no Slurm job was submitted.
* **No forecasting result of any kind exists.**
* Nothing was committed, and nothing outside `forecasting/` was modified. The manuscript is unchanged; the
  corrections it needs are in `docs/MANUSCRIPT_CORRECTIONS.md`.

Every number below is either measured on a stated sample or labelled an estimate.

## Status 2026-12-14 (supersedes everything below where they differ)

* The author approved `DECISIONS_20261214.md` with modifications. The implementation is complete and tested.
* The consolidated readiness report is `docs/READINESS_REPORT_20261214.md`. The binding analysis plan is
  `docs/PREREGISTRATION.md`.
* **B8 has not started.**
* **Still blocking:**
  * the final corpus and label freeze (in progress in the corpus-consolidation session);
  * (human validation withdrawn on 2026-12-14; model-assisted validation recommended, not blocking);
  * the final rebuild and the pre-registration record.
* Job 3714886 (the 180 SciFact TRC cells) finished on 2026-12-04. Its traces are admitted but not yet integrated.

## Status 2026-12-13 (supersedes §0 and §4 where they differ)

* Author approvals 2026-12-13: **P1** provisional profile (`trcv2_provisional`), **P2** benign export first,
  **P3** `ghx4-interactive`. B7–B8 wait for the corpus freeze and the author's approval of the final matrix.
* **B2 independent audit: done**, no BLOCKER in the design; 16 fixes applied (two GPU-only blockers found by the pilot), 13 decision items (D-a…D-m) before B7
  (`docs/AUDIT_20261213.md`).
* **B4 benign export: done** (job 3775092; provisional; `$FC/labels/trcv2_provisional/`).
* **B6 GPU timing pilot: done** (jobs 3775157 / 3775184 / 3775205; provisional; `docs/PILOT_RESULTS_20261213.md`).
  It found two GPU-only bugs (Triton ops on the compute nodes; checkpoint resume), both fixed. Projected cost:
  essential 86–197 SU, essential + recommended 360–831 SU, everything 1,359–3,136 SU (balance 766 SU).
* **B5: done** (job 3775215, 21 min; confound-audit rerun on validation only: job 3775272); provisional outputs under `$FC/scratch/{cache,splits,confounds}/trcv2_provisional/`, embeddings in `$FC/emb_store`.
* Full suite: **587 passed, 0 failed** on the login node (2026-12-13; log `$FC/scratch/full_suite_20261213b.log`).

## 0. Bottom line

* **D1–D6 and requirements 1–10 are implemented, documented and tested** (§1). The full suite passes: **579 passed, 0 failed, 0 skipped** (165 s on the login node, 2026-12-03); the
  audit manifest's `--check` reports no difference and every approved-decision check passes (§6).
* **Next stage:** an independent audit of this implementation (`docs/AUDIT_GUIDE.md`, `docs/AUDIT_MANIFEST.md`),
  then, once the authoritative corpus is frozen: benign export → embeddings → dataset cache and splits → GPU
  timing pilot (`docs/EXPERIMENTS.md`).
* **Not yet benchmark-ready.** Blockers in §4: the frozen corpus, the jobs, and the post-pilot approval of the
  experiment matrix. Only the decisions in §3.1 are needed before the pilot; D7–D17 are deferred until the pilot
  has measured the costs (requirement 8).
* **Compute facts that change planning (§2.6, verified read-only):** 
  * DeltaAI refuses jobs without a GPU, and no CPU-only allocation exists under this account, so CPU work
    runs packed inside 1-GPU allocations (up to 72 CPUs and 110 GB at 1 SU/h on `ghx4`).
  * `ghx4-interactive` bills 2 SU per GPU-hour, twice `ghx4`; `ghx4` had an estimated queue wait of about
    7 days.
  * The balance is 788 SU of 1,749. The essential matrix is estimated at 16.5–198 SU (2–25% of the balance);
    essential plus the recommended optional rows reach 52–792 SU (7–101%), so the pilot's measurements must
    come before D13/D14.
  * A pending job of the user (3714886, `agentprop-trc-rec2-all`) holds the single interactive slot; no
    interactive job can be submitted until it finishes.

## 1. Approved decisions and requirements: how each is implemented

### D1 — forecasting cutoff (`docs/LABELS.md` §3)

* `onset_boundary: checkpoint_issue` and `instance_end: final_issue` are the defaults (`configs/data.yaml`). Every
  prefix ends strictly before the issuing `handoff` / `submit_final` call that exposes the alarming checkpoint
  content; no prefix of any execution contains the final answer.
* Older cutoffs are sensitivity settings only: `checkpoint_event`, `stage_start`, and the manuscript literal
  (`--profile sensitivity_manuscript_boundary` = `checkpoint_cutoff` + `final_event`).
* Tests: `test_cutoff_semantics.py` (34, including real traces), `test_labels.py`, `test_dataset.py`.

### D2 — training population

* Primary training uses all eligible benign and perturbed executions (`evaluation.train_condition: all`).
* `--train-condition perturbed` is the configurable sensitivity, which also removes any dependence on benign
  labels.

### D3 — validation populations (`docs/EVALUATION.md` §2)

* Early stopping, HPO selection, Platt scaling and the **primary** threshold use perturbed-only validation
  (`selection_population: perturbed`, `fit_val_population: selection`).
* The **operational** threshold is chosen separately on the combined validation population (benign + perturbed,
  same negative definition). This was already the behaviour; it is now recorded in every report
  (`threshold_populations`, `validation_populations`) and tested:
  * `test_eval_populations.py::test_operational_threshold_is_chosen_separately_on_the_combined_validation_population`
  * `test_eval_populations.py::test_selection_early_stopping_and_platt_default_to_perturbed_validation`
* Platt scaling is fitted once, on perturbed-only validation, for both scopes, so the operational threshold, not
  the calibration, absorbs the prevalence difference.

### D4 — encoder token limit 8,192 (`docs/ENCODERS.md` §3)

* `max_tokens = 8192` (including special tokens) in the embed config and in the one content config that every
  content-aware method receives (`configs/content/qwen3_cached.yaml`). The gte-modernbert sensitivity encoder uses
  the same limit.
* **Remaining truncation policy:** a longer text keeps its head and tail (Qwen3: first 4,096 and last 4,095 body
  tokens) and drops the middle; it stays one sequence. The 86-trace sample's longest text is 6,402 tokens, so the
  expected truncation on that sample is 0; this is not a guarantee for the corpus. The embedding job now counts
  and lists every truncated text (`--stage verify` / `status`).
* **Cache identity:** `max_tokens` is part of the encoder id, so a 4,096-token store can never be served under
  the 8,192 config (`test_t4096_store_is_never_served_under_the_8192_config`).
* **Identical representation:** all five content-aware methods get the same object, encoder id and limit
  (`test_content_equivalence.py::test_every_content_aware_method_gets_the_one_shared_8192_representation`).
* Throughput cost estimated at about +3% GPU time (not measured; the pilot measures it on the longest texts).

### D5 — TGN `mean` + `mlp` cell dropped (`docs/PROPHUNTER_SPEC.md` §14)

* `configs/prophunter.yaml` `hpo.space.exclude: [{aggregator: mean, message_function: mlp}]`;
  `training/hpo.py::sample_configs` re-draws excluded points from the same seeded stream (same trial count,
  deterministic, default unchanged; it raises if a default is excluded or the space becomes empty).
* `PropHunter` and `PropHunterNet` refuse the cell at construction, citing D5, so ablations or manual configs
  cannot run it.
* The three remaining cells (`last`+`identity`, `last`+`mlp`, `mean`+`identity`) give the same result in paper
  order and official order (`test_remaining_cells_are_order_invariant`), and each is compared end to end with the
  official TGN (`test_official_equivalence_prophunter.py`, now 5 tests).
* No vanilla-TGN model; PropHunter remains the TGN entry.

### D6 — matched benign template selection primary (`docs/LABELS.md` §4.2–4.4)

* **Primary rule `template_matched`.** For a benign execution `x` in record set `S` (in `split_datasets`, `x`'s
  manifest partition):

      w_x(τ) = #{ perturbed y ∈ S : cluster(y) = cluster(x), template(y) = τ }
      π_x(τ) = w_x(τ) / Σ_{τ'∈E(x)} w_x(τ')     (uniform over E(x) if all are 0)
      u_x    = sha256("template-matched|{trace_id}|seed={k}") / 2^256  →  inverse CDF over E(x), sorted

  `E(x)` (eligibility) is unchanged: the structurally eligible templates of the frozen m2d frame (§4.1). If the
  selected row is unknown, the execution is excluded; there is no fallback.
* **Label independence.** The rule reads the trace id, the seed, `E(x)`, `x`'s cluster and the frame templates of
  the perturbed executions of the same cluster in the same partition. It reads no call, category, flag, score,
  threshold, localization, alarm or unknown status, M3 record or outcome (table in `LABELS.md` §4.2). Every target
  counts whatever its call.
* **No cross-split dependency.** Weights are counted per partition, so no benign label depends on any execution in
  another partition, in every split setting (strict and coverage). Dropped or out-of-scope executions count
  nowhere. Tests (`tests/test_benign_matching.py`, 16): deleting, re-templating or moving everything outside a
  partition leaves its labels unchanged; a whole-cache count fails that test (negative control); permuting or
  replacing every call field never moves a selected template.
* **Remaining dependence (frozen instrument, same for every policy, not modified):** `E(x)` comes from the m2r
  template inventory built over all perturbed targets of the family × topology; the calls themselves are coupled
  across splits by the leave-one-cluster-out calibration (`LABELS.md` §6; the split-local calibration
  sensitivity remains).
* **Sensitivity:** `single_template_hash` (the 2026-12-02 rule; seed 0 reproduces it exactly),
  `--profile sensitivity_hash_template`; selection-seed replicates now replicate `template_matched`.
* **Inputs:** the benign export now also supplies `target_templates.jsonl.gz`; **the dataset cache must be built
  after the export**. Without target templates, `template_matched` excludes benign executions
  (`target_templates_unavailable`) rather than drawing uniformly.
* Measured template mix: §2.5.

### Requirement 1 — LEP oracle diagnostic (`docs/EVALUATION.md` §11, `docs/CONFOUNDS.md` §4.4)

* The LEP training-alarm-rate score is a **privileged oracle diagnostic control**: it appears only in blocks named
  `lep_oracle_diagnostic` (evaluate report) and `d_oracle_diagnostic` (confound audit), each with its role
  statement. It is never a method row, never in differences or comparisons, never tuned and has no threshold
  (tested by a scan of every report key). It is 0.5 by construction in every within-LEP and joint statistic.
* **LEP identity is prohibited from every forecasting model** (`tests/test_lep_prohibition.py`):
  * all 11 method configurations are trained and scored with `EvalMeta.lep`, `condition`, `propagation_mode`,
    `repetition_index` and every privileged raw field changed; scores must be identical. A deliberately broken
    model that reads `EvalMeta.lep` fails the test;
  * every registered method is covered;
  * observed types carry no LEP or perturbation field;
  * an AST scan finds no read of privileged metadata on the model path.

### Requirement 2 — pooled and within-LEP performance (`docs/EVALUATION.md` §9)

* **Headline block** `headline_summary`: pooled perturbed-only AUROC/AUPRC next to within-LEP AUROC
  (pair-weighted and equal-weight), within-LEP AUPRC with its own chance level, position-matched AUROC and the
  joint LEP × landmark AUROCs, for the method and the position-only control, with paired differences.
* **Within-LEP aggregation (exact):** per LEP `s` with ≥ 20 alarmed and ≥ 20 negative executions,
  `AUROC_s` (execution-balanced) and pairs `P_s N_s`. Headline statistic
  `Σ_s P_s N_s AUROC_s / Σ_s P_s N_s` = the AUROC over within-LEP (alarmed, negative) execution pairs (tested by
  brute force). Also: the equal-weight mean, per-LEP AUROC with CI, coverage (share of LEPs, executions, pairs).
  AUPRC is pooled only as `Σ P_s AUPRC_s / Σ P_s` and always shown with its own chance level; it is not
  comparable with the pooled AUPRC.
* CIs use the same cluster-bootstrap draws as the pooled CIs; method − control differences are paired.
* Behaviour change: `strata.*.within_stratum` now pools eligible strata only, with coverage.

### Requirement 3 — retained analyses

Position-only control, landmark and position-matched evaluation, timing-free configurations
(`telemetry_xgb_notime`, XGBoost `drop_temporal`, neural `no_temporal_*`), campaign and wiring strata, and the
combined operational scope are all retained and still run (`test_landmark.py`, `test_eval_populations.py`,
`test_confounds.py`).

### Requirement 4 — joint within-LEP × position-matched evaluation (`docs/EVALUATION.md` §10)

* Families `lep_x_handoff_landmark` (headline joint), `lep_x_event_landmark`, `lep_x_event_index_bin`,
  `lep_x_handoffs_seen_bin`, `lep_x_matched_opportunity`, pooled pair-weighted over eligible (LEP, position)
  cells with the same `n_min` (never lowered), with per-cell counts, coverage and CIs, for the method, the control
  and the oracle.
* On constructed data, a score that depends only on LEP and position gets exactly 0.5 in the joint metrics while
  its pooled and within-LEP AUROC exceed 0.5; a score with execution-specific signal keeps its skill
  (`tests/test_within_lep.py`).
* **Joint cells will be sparse** at `n_min = 20`; coverage must be reported next to every joint number.

### Requirement 5 — CPU-hours vs GPU-hours (`docs/COMPUTE.md`)

* Every budget row is GPU-h **or** CPU-h, never both, plus the DeltaAI charge in service units (SU); the old
  "allocated GPU-h = GPU-h + alloc-h + CPU-h/4" conflation is gone. Benign export, confound audit, dataset cache,
  splits, text collection, classical fits and evaluation are CPU-h; only neural training/inference, embedding
  and the pilot are GPU-h. The rows are produced by `scripts/pilot.py::budget_rows`.
* **CPU resources (read-only checks, `COMPUTE.md` §1).** Only the DeltaAI cluster is visible; associations
  `biha-dtai-gh` (788 SU of 1,749) and `noalloc` (cannot submit). `sbatch --test-only` without a GPU is refused
  ("Jobs requesting no GPU resources cannot be submitted on DeltaAI"). Billing is `MAX_TRES`: a 1-GPU job with
  ≤ 72 CPUs and ≤ 110 GB costs 1 SU/h on `ghx4` and 2 SU/h on `ghx4-interactive` (confirmed on past jobs and in
  the site's `jobcharge` script). Conclusion: **no CPU-only resource is available**.
  * Adopted: pack CPU work into 1-GPU allocations (`slurm/cpu_stages.sbatch` for export → audit → cache →
    splits, with the embedding optionally on the otherwise idle GPU; `slurm/pool.sbatch` for classical fits and
    evaluation reports, 8–49 tasks per allocation). Packed, the essential CPU work (57–617 core-hours) costs
    2.6–30 SU instead of 20–181 SU unpacked.
  * A CPU allocation elsewhere (e.g. NCSA Delta via ACCESS) is an author/PI decision; it would save at most
    the 2.6–30 SU above.
  * Login nodes are not eligible.

### Requirement 6 — minimal essential experiment matrix (`docs/COMPUTE.md`, `training/hpo.py`)

* **Search protocol (configs):** PropHunter, DyGFormer and R-GCN each get the same 8 trials: trial 0 is the
  literature/official default, then 7 seeded random draws; `max_epochs` 30, patience 5; selection on
  perturbed-only validation. Classical CPU methods keep 20 trials each (cheap on CPU; a stronger baseline is
  conservative for PropHunter). Final comparisons use 5 independent training seeds at the selected configuration
  (the selected trial plus refits 1–4).
* **Defaults and their sources** (in each config, verified against the official clones or the paper):
  * PropHunter: official TGN command line @ d55bbe6 (1 layer, 10 most-recent neighbours, 2 heads, dropout 0.1,
    identity message). Deviations: `mean` aggregator (spec §2.3), width 128 (not 172).
  * DyGFormer: DyGLib @ 3aacc36 defaults (2 layers, 2 heads, channel 50, time features 100, sequence 32,
    patch 1, dropout 0.1). Deviation: node feature width 128.
  * R-GCN: arXiv 1703.06103 (2 layers, basis decomposition, per-relation normalisation). Deviations: hidden 128,
    8 bases, dropout 0.1.
  * All three: trial 0 uses the shared optimizer default lr 1e-3, weight decay 1e-4, so the default trial is equal
    across competitors; the official TGN/DyGLib lr 1e-4 is inside the searched range, R-GCN's full-batch 0.01 is
    not (judgement call J1, §3.3).
* The manifest checks equal budgets within each class (`method_configs.identical_n_trials_within_class`).
* A Slurm array task whose index is beyond the configured plan now fails visibly instead of finishing empty
  (`test_train_cli.py::test_trial_index_beyond_the_configured_plan_is_refused`).
* Matrix and costs: `COMPUTE.md` §4 and §6 (estimates until the pilot).

  | work (primary setting) | count | GPU-h | CPU-h | SU |
  |---|---|---|---|---|
  | neural HPO, 3 methods | 8 trials each | 4.8–75.4 | – | 4.8–75.4 |
  | neural seeds | 4 refits each (5 seeds with the selected trial) | 2.4–40.5 | – | 2.4–40.5 |
  | neural ablations | 9 + 2 + 3, one seed each | 2.6–47.9 | – | 2.6–47.9 |
  | classical HPO | 121 fits | – | 34.4–344.4 | 0.5–11.8 |
  | classical refits | 20 seed refits + 16 XGBoost groups | – | 14.2–236.8 | 0.2–9.4 |
  | evaluation | 72 reports | – | 6–30 | 0.1–2.9 |
  | export, audit, cache, splits, text collection | one process each | – | 1.8–5.7 | 1.8–5.7 |
  | embedding (8,192-token limit) | 72–129M tokens | 0.07–0.45 | – | 0.07–0.45 |
  | timing pilot | 2 h interactive | 2 | – | 4 |
  | **essential total** | | **11.9–166.2** | **56.5–616.9** | **16.5–198.0** |

  Neural training is 83% of the essential high bound. Recommended optional rows: 4 seeds for one ablation per
  component claim (PropHunter `no_memory`, `no_temporal_information`, `no_content`; R-GCN and DyGFormer
  `no_content`: 20 runs), held-out LEP strict (neural 24–387 GPU-h) and M3.

### Requirement 7 — the GPU timing pilot (`docs/PILOT.md`)

* `scripts/pilot.py` measures on the GPU, per neural method: training and inference **throughput** (events/s,
  executions/s, instances/s, ms per event); **peak memory** (`max_memory_allocated`, `max_memory_reserved`, host
  RSS, GPU utilization); **epoch cost** (train / validation / checkpoint seconds; first epoch vs steady state);
  **batching efficiency** (`batch_executions` 8/16/32/64 on the same 512 executions: throughput, memory,
  efficiency vs the configured 16); **checkpoint overhead** (`torch.save` / `torch.load` seconds and bytes, and
  the time-guard path: SIGUSR1 → mid-epoch checkpoint → exit 99 → resume cost); the widest configuration (never
  the D5 cell). On CPU: classical fits (wall, CPU seconds, RSS) and one evaluation report with every new block.
  Embedding throughput including the longest texts and a full batch at the 8,192-token limit (D4).
* Stage caps total 6,390 s inside one 2-hour allocation (390 s margin after the guard; tested). The
  projection replaces the assumed unit costs with these measurements and lists what remains assumed (epochs to
  early stopping, the HPO mix, linear scaling, the number of campaigns, queue waits).
* The measurement functions are tested on CPU (CUDA fields `None`); nothing has run on a GPU.

### Requirement 8 — deferral

D7–D17 are deferred until the pilot (§3.2). §3.1 lists only what is needed to run the pilot correctly.

### Requirement 9 — manuscript corrections

Recorded separately in `docs/MANUSCRIPT_CORRECTIONS.md`, not applied: the cutoff equation and its surrounding text
(`t < ι(ℓ)`), the end of every execution's prefixes, the redundant TGN entry (PropHunter is the TGN adaptation),
the benign-label sentence (D6), the bibliography (`yu2023dygformer` volume/pages/eprint; TGN venue), and the items
to include when the method and evaluation are written.

### Requirement 10 — documents and manifest

`READINESS.md` (this file), `EXPERIMENTS.md`, `AUDIT_GUIDE.md` and `AUDIT_MANIFEST.{json,md}` reflect the
decisions. The manifest records each decision with its approval date and checks it against the tree
(`approved_decisions`: D1–D6, requirements 1, 2 and 6, and the earlier approvals); all checks pass.

## 2. Findings that affect interpretation (provisional data; no model results)

1. **Half of all M2 alarms are `final`-localized** (1,746 of 3,480, frozen rc1). Their positives have the same
   cutoffs as negatives, and the forecaster must anticipate a divergence that first appears in the answer.
   Report results by onset type (implemented).
2. **Prefix position.** On a 300-trace sample (107 labelled perturbed executions), the model-free score −t reaches
   AUROC 0.59 pooled; 0.72 for coordinator–workers, 0.71 for review loop, 0.46 for branch-and-verify.
3. **LEP is the strongest confound inside the primary scope.** The LEP oracle diagnostic reaches AUROC 0.70–0.75
   (training-split rates, full ledgers, split seeds 0–2). Campaign priors 0.53–0.56, wiring 0.50–0.52, family ×
   topology 0.59–0.62. This is why the headline puts within-LEP and joint LEP × position metrics next to pooled.
4. **Campaign is identifiable from legitimate context** (probe AUROC 0.68–0.91); CW chain wiring exists only in
   November, and 951 of 1,086 chain-wired CW targets have no M2 call.
5. **D6 template mix (frozen rc1 frame, structure only).** Total-variation distance between benign and target
   template mixes in the three coordinator–workers strata (code review / financial / research):

   | measure | hash | global matching (not used) | cluster-local matching (D6) |
   |---|---|---|---|
   | stratum TV vs pooled targets | 0.188 / 0.103 / 0.110 | 0.009 / 0.000 / 0.000 | 0.073 / 0.069 / 0.095 |
   | mean within-cluster TV | 0.266 / 0.173 / 0.205 | 0.260 / 0.176 / 0.224 | 0.001 / 0.000 / 0.000 |

   The other six strata are ≤ 0.010. Cluster-local matching reproduces each cluster's target mix exactly; its
   remaining stratum-level gap is a composition effect (benign executions are not proportional to targets across
   clusters), not a matching error. Weights rest on few counts (median 8 targets per cluster × CW stratum, range
   4–24), and in held-out-LEP strict test partitions π_x is often a single template. Census:
   `/work/nvme/biha/kdhande_forecasting/scratch/d6_census/frame_template_census_rc1.json`.
6. **Compute environment (verified 2026-12-03, read-only).** No CPU-only jobs (refused by the site's submit plugin); 1-GPU allocations carry
   up to 72 CPUs and 110 GB at 1 SU/h on `ghx4`, 2 SU/h on `ghx4-interactive`; balance 788 SU of 1,749; `ghx4`
   queue estimate about 7 days; the single interactive slot is held by the user's pending job 3714886
   (`COMPUTE.md` §1).
7. **The handoff corruption remains legitimately visible** through workspace inconsistencies (13 of 52 removed
   segments; `OBSERVATION_MODEL.md`).

## 3. Decisions

### 3.1 Needed before (or to run) the timing pilot

| # | Decision | Why the pilot needs it | Recommendation |
|---|---|---|---|
| P1 | Data profile the pilot runs on | the sample, cache, splits and labels come from it | `final` once frozen; costs are per event, so the provisional profile is acceptable if the freeze is late (re-project later) |
| P2 | Run the benign export before the pilot | training on all conditions (D2) needs benign labels, and D6 needs `target_templates.jsonl.gz` before the cache is built | yes (expected minutes; CPU). Without it the pilot trains on perturbed executions only and scales per event |
| P3 | Partition | `ghx4-interactive`: 4 SU, needs the slot held by job 3714886; `ghx4`: 2 SU, about 7-day queue | interactive, as soon as the slot is free |

D2–D5 are decided and used as is by the pilot (widest PropHunter point = MLP + `last`; 8,192-token embed config;
perturbed-only validation).

### 3.2 Deferred until the pilot has measured the costs (requirement 8)

| # | Decision | Current default |
|---|---|---|
| D7 | Benign selection replicates (K = 20 seeds of `template_matched`); evaluate variants at the primary threshold or re-select | K = 20, primary threshold |
| D8 | Include held-out benign repetitions (CW, later campaign only) | include |
| D9 | Minimum sample for strata / landmarks / bins / joint cells | 20 alarmed and 20 negative executions |
| D10 | Landmark settings and summaries (K = 6 handoff landmarks; event landmarks 4–64; bins; pairs-weighted vs equal-weight) | K = 6, pairs-weighted |
| D11 | Campaign definition (4 values / windows / month); whether the pending SciFact rerun joins `rerun` | 4 values |
| D12 | Campaign split feasibility minima, refuse vs warn; which campaign rows to report | refuse |
| D13 | Essential experiment set (the matrix of `COMPUTE.md`) | proposed matrix |
| D14 | Held-out protocol: full search per held-out value or reduced | decide with pilot costs |
| D15 | Refit sensitivities at the selected configuration without re-tuning | refit |
| D16 | CIs on incomplete-evidence blocks | on |
| D17 | Earlier open items: split-local calibration report, M2 not semantically validated, D-half robustness, held-out LEP strict as primary, DyGFormer adaptation choices, IC as a source-density baseline, m2d `company_cluster` defect, neural parameter-count parity | as in `LABELS.md` §9, `BASELINES_*.md` |

### 3.3 Judgement calls made in this pass (confirm before the final training; none is needed for the pilot)

| # | Call | What was done | Alternative |
|---|---|---|---|
| J1 | Trial-0 optimizer of the neural methods | the shared default lr 1e-3, weight decay 1e-4 for PropHunter, DyGFormer and R-GCN (equal default trial across competitors; TGN/DyGLib's 1e-4 lies inside the searched range) | each paper's own lr at trial 0 (R-GCN's 0.01 is a full-batch rate outside the range) |
| J2 | Classical search budget | 20 trials each (CPU; stronger baselines are conservative for PropHunter); neural 8 each | 8 for every learned method |
| J3 | D6 matching scope | per related-document cluster within each split partition (the finest unit that is guaranteed within-split); stratum-level composition gap 0.07–0.10 in CW (§2.5) | per partition without the cluster restriction (closer stratum mix, coarser matching); still no cross-split dependency |
| J4 | Behaviour when target templates are missing | `template_matched` excludes benign executions (`target_templates_unavailable`) | uniform draw (would silently become the hash-like rule) |
| J5 | Within-LEP / joint headline statistic | pair-weighted AUROC (equal-weight mean reported next to it) | equal-weight as headline |

## 4. Remaining blockers (in order; commands in `docs/EXPERIMENTS.md`)

| # | Step | Resource | Estimate |
|---|---|---|---|
| B1 | **Frozen corpus and frozen M1/M2/M3 outputs**; `final` profile in `configs/data.yaml` | — | author |
| B2 | **Independent audit** of this implementation (`AUDIT_GUIDE.md`) | — | auditor |
| B3 | Pilot decisions P1–P3 (§3.1) | — | author |
| B4 | Benign pseudo-target export (+ `target_templates.jsonl.gz`); needed for D2, D6 and the operational scope | CPU; interactive slot or `cpu_stages` | 0.1–1 SU (estimate; minutes) |
| B5 | Dataset cache (after the export), confound audit (strata table), split manifests; embeddings on the same allocation's GPU | `cpu_stages.sbatch` on `ghx4` | 1.7–5.3 SU + embedding 0.07–0.45 GPU-h |
| B6 | GPU timing pilot → replace the estimates in `COMPUTE.md`, set walltimes and pool sizes | `ghx4-interactive` (or `ghx4`) | 4 SU (2 on `ghx4`) |
| B7 | **Approval of the experiment matrix with measured costs** (D13, D14; the other deferred decisions D7–D12, D15–D17; judgement calls J1–J5) | — | author |
| B8 | Primary training, selection, ablations, seeds; evaluation | `ghx4` arrays and pools | about 10.6–188 SU (estimate) |

The order is export → cache → splits; the pilot needs only the export first (P2). The pending job 3714886 blocks
every interactive submission until it finishes.

## 5. Implemented but untested, or only partially verified

* **Any GPU execution**: bf16 CUDA training of the three neural models, the encoder on GPU (including 8,192-token
  texts and the attention kernel chosen), deterministic mode on GPU, `pyg_lib` on compute nodes.
* **Scale**: full dataset build, full-corpus embeddings, epoch times, memory, HPO wall time (the pilot measures
  these).
* **Heavy label jobs never run**: the benign export (and therefore the real `target_templates.jsonl.gz`: the
  trace-id join to the index and the equality of target and benign template strings are unverified on real
  output) and the split-local calibration sensitivity.
* **Split manifests for the real index**: not generated; per-partition template mixes for non-in-distribution
  settings not computed (run `benign_sensitivity` diagnostics per partition after the export).
* **Joint LEP × position coverage** on real data: unknown and probably low at `n_min = 20`.
* **Slurm**: owner requeue on `ghx4-interactive` unverified (fallback script tested with a fake `sbatch`).
* **Sender-view sensitivity cache**: wired, never built.
* **CPU-stages chain** (`slurm/cpu_stages.sbatch`): tested with stand-ins for the cache and split steps only; pool
  arrays under real Slurm (`SLURM_ARRAY_TASK_COUNT`) untested. `slurm/split_local_calibration.sbatch` (optional
  sensitivity) still calls `python3.11` instead of the venv and has no time guard.
* **Confound audit at full scale**: run only on a 300-trace sample.
* **Neural LEP-prohibition invariance** relies on CPU determinism (passes at atol 1e-6); ablation configs share the
  AST-scanned code paths but are not run individually in that test.
* **Predictive quality of every method**: unknown. Nothing here says any method works.

## 6. Verification summary

* **Full suite** (`PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 nice -n 19 $FC/venv/bin/python -B -m pytest -q
  -p no:cacheprovider forecasting/tests/`): **579 passed, 0 failed, 0 skipped** in 165 s on the login node,
  2026-12-03 (496 in the previous pass). Log: `/work/nvme/biha/kdhande_forecasting/scratch/full_suite_20261203.log`.
* New test files in this pass: `test_benign_matching.py` (16), `test_within_lep.py` (8), `test_lep_prohibition.py`
  (5 functions, 11 method configurations), `test_hpo.py` (6 functions), `test_slurm.py` (10); extended:
  `test_eval_populations.py`, `test_encoders.py`, `test_content_equivalence.py`, `test_prophunter.py`,
  `test_official_equivalence_prophunter.py`, `test_pilot.py`, `test_train_cli.py`, `test_audit_manifest.py`.
* **Audit manifest** regenerated (`--date 2026-12-03`); `--check` reports 0 differences; every entry of
  `approved_decisions` is `consistent` or `evidence found` (tested by
  `test_audit_manifest.py::test_every_approved_decision_is_reflected_in_the_tree`).
* Lightweight real-data checks only: `test_dataset.py::test_real_build_smoke` (≤ 10 traces), the 20-trace evaluate
  smoke (renders every new block; metrics undefined at that size and not reported), the structure-only D6 census of
  the frozen rc1 frame (< 2 s). `bash -n` on every Slurm script; launch functions dry-run with a fake `sbatch`.
* Not run: anything on a GPU, the benign export, embeddings, the full dataset build, any training on the corpus.

## 7. Environment

* venv `/work/nvme/biha/kdhande_forecasting/venv`; pinned encoder weights in `.../hf_cache`.
* Official clones in `.../official/` (tgn @d55bbe6, DyGLib @3aacc36).
* Scratch outputs in `.../scratch/{benign,eval,confounds,compute,audit,observation,e2e_smoke2,d6_census,within_dev}`.
* No changes to the benchmark corpus, measurements, thresholds, graders, ledgers, perturbation operators or
  manuscript.
