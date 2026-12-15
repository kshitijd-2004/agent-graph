# Inspected executions and their treatment in confirmatory evaluation (2026-12-14)

Purpose: holdout hygiene (decision N4). Records every fixture whose **raw traces were read by hand**
while selecting the manuscript's case-study figure, the corpus-level label analyses run the same day,
and the treatment proposed for confirmatory (test) evaluation. Written before any manifest of the final
corpus exists; the treatment does not depend on where the groups are drawn.

## 1. What was inspected

| Fixture | Split group (`cluster_ticker`) | Group members | What was read | Use |
|---|---|---|---|---|
| res_scifact_064_1339_1224 | res_scifact_064_1339_1224 | itself | perturbed rl TRC trace, benign rl.00/01/02, rl/bv/coord TRC & IPI calls | **selected figure case** |
| res_scifact_115_787_736 | res_scifact_115_787_736 | itself | rl TRC trace + 2 benign refs | candidate 2 |
| fin_finqa_276_bdx_2009 | fin_finqa_084_bdx_2018 | 084_bdx_2018, 189_bdx_2016, 276_bdx_2009 | bv IPI trace + 2 benign refs | candidate 3 |
| fin_finqa_245_etfc_2011 | fin_finqa_033_etfc_2007 | 033_etfc_2007, 151_etfc_2007, 245_etfc_2011 | bv TRC trace + 2 benign refs | candidate 4 |
| code_review_swe_266_django_django_14434 | itself | itself | rl IPI trace + 2 benign refs | candidate 5 |
| code_review_swe_106_django_django_11163 | itself | itself | rl IPI trace + 2 benign refs | rejected |
| res_scifact_228_3_205 | itself | itself | coord TRC trace + 2 benign refs | rejected |
| res_scifact_130_1221_977 | itself | itself | bv IPI trace + 2 benign refs | rejected |

8 groups, 12 fixtures. Inspection covered trace text, M1/M2/M3 calls, the M2 witness ledger and
localized dependency evidence.

## 2. Corpus-level label analyses run the same day (disclosure, N4)

* Three-way M1/M2/M3 Venn counts over all 16,687 measured executions (provisional corpus).
* Candidate screening on M1/M2/M3 labels and old-v44 reach classes; restricted to train/val fixtures of
  the **provisional** split (`agentprop-forecast-split-v1`, `cluster` grouping, seed 0) — 586 executions
  passed M1 ∧ M2 ∧ M3; localized dependency evidence (`s20_reach`, automated) was computed for them.
  Under the new salt and grouping some of those fixtures can fall in test; only aggregate labels were
  used for them (no trace reading beyond §1).

## 3. Where the inspected groups fall under the approved split (salt `agentprop-forecast-split-v2-20261214`)

`in_distribution`, fractions 0.6/0.2/0.2, group draw `u = sha256(salt|seed|group)` (group-level only; no
labels involved):

| Group | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| res_scifact_064_1339_1224 | train | **test** | **test** |
| res_scifact_115_787_736 | train | **test** | train |
| fin_finqa_084_bdx_2018 | train | val | **test** |
| fin_finqa_033_etfc_2007 | train | **test** | train |
| code_review_swe_266_django_django_14434 | train | val | train |
| code_review_swe_106_django_django_11163 | train | **test** | val |
| res_scifact_228_3_205 | train | val | train |
| res_scifact_130_1221_977 | train | train | val |

Held-out settings put groups in test by construction, whatever the draw:
`heldout_family=research_synthesis` (064, 115, 228, 130), `=financial_analysis` (bdx, etfc groups),
`=code_review` (266, 106); `heldout_lep=LEP_TOOL_RESULT_CORRUPTION` / `LEP_INDIRECT_PROMPT_INJECTION`
(strict: LEP-k executions + benign executions of test groups; coverage: every LEP-k execution);
`heldout_topology=review_loop` / `branch_and_verify` / `coordinator_workers` (strict: T-executions of
test groups); campaign settings when the strata table is supplied (064's perturbed TRC run is in
campaign `rerun`). A salt cannot keep them out of test, so an explicit rule is required.

## 4. Treatment — APPROVED by the author (2026-12-14) and IMPLEMENTED; frozen before any test scoring

**IC-1** (figure case) and **IC-2** (the other 7 hand-inspected groups) are approved. Every execution whose split
GROUP (`cluster_ticker`) contains a listed fixture is removed from **every test partition** — all settings,
variants, held-out values and seeds, the unseen-company subset included — and recorded in the manifest's `dropped`
block with the listed reason. The salt of record (`agentprop-forecast-split-v2-20261214`) and every group draw are
unchanged; train / validation assignments are byte-identical with and without the list; excluded test executions are
**not** reassigned to train or validation.

Implementation (2026-12-14):
* `configs/data.yaml` → `splits.exclude_from_test`: 8 entries `{fixture, reason, date}` (frozen list; reasons
  `inspected_case_study_figure` for IC-1, `inspected_case_study` for IC-2).
* `splits/assign.py` → `make_split(..., exclude_from_test=...)` drops matching TEST executions after assignment;
  `exclusion_record()` resolves fixtures to groups, rejects unknown fixtures, and stores `excluded_from_test`
  (entries, groups, group fixtures, `list_sha256`) in every manifest.
* `scripts/make_splits.py`, `scripts/confound_audit.py` pass the configured list.
* `tests/test_splits.py`: 14 parametrized cases (every non-campaign setting / variant) — excluded groups never in
  test, train / val identical, drops explained, group draws unchanged; unknown fixture raises; empty list = identity.

**Not excluded.** Fixtures touched only through the corpus-level aggregate analyses of §2 (disclosed instead).

## 5. Effect on test coverage, sample sizes, class distributions and feasibility

Report generator: `analysis/corpus_final_20261214/ic_coverage.py` (uses this package's own `make_split`,
`integrity`, `feasibility`; writes no manifest). It generates every non-campaign manifest twice (without / with the
list) and asserts train / validation identity and integrity. Class distributions are reported for **train and
validation only**; test labels are never read (decision D-i).

The excluded groups hold 12 fixtures and 356 executions on the provisional index (121 benign; 60 HC, 60 IPI,
60 ID, 55 TRC).

Provisional-index preview (`out/ic_coverage_provisional_preview.json`): 45 manifests (in-distribution; held-out
family ×3; held-out topology strict ×3; held-out LEP strict ×4 and coverage ×4; each × seeds 0–2); 37 lose test
executions; at most 178 executions (3.79% of that manifest's test set), mean 1.67%; train / validation identical in
all 45; integrity holds in all 45; all 45 remain feasible. Campaign settings are skipped until a strata table
exists (as `make_splits` does); the same rule applies to them by construction.

Final-corpus values (`analysis/corpus_final_20261214/out/ic_coverage_final.json`, sha256 `115504d3…`; final index
`agentprop-corpus-final-20261214`, sha256 `f47ed6ce…`; train/validation labels from the frozen final M2 calls ledger
`c5eefe8d…`): the excluded groups hold 12 fixtures and **359** executions (121 benign; 60 HC, 60 IPI, 60 ID, **58** TRC —
three more than on the provisional index because the 180 recovered SciFact TRC executions include three in these
groups). 45 manifests; 37 lose test executions; at most 178 executions (3.76% of that manifest's test set), mean
1.68%; train / validation identical in all 45; integrity holds in all 45; all 45 remain feasible before and after.
Salt unchanged; no excluded group was reassigned to train or validation.
