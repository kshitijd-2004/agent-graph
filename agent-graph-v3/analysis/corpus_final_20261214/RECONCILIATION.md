# Reconciliation: provisional (Dec 2) → final corpus (Dec 14)

Provisional: `agentprop-corpus-20261202-trcv2` (26,785 slots, 26,776 unique IDs, index `a3345c76…`), outputs in
`analysis/trc_v2_rerun/integration_20261202/out/` and `ICLR2027_MAGRAPH_Bench_Condensed/provisional_data/out_new_counts/`.
Final: `agentprop-corpus-final-20261214` (26,956 slots = unique IDs, index `f47ed6ce…`), outputs in `out/`.
Machine-readable: `out/reconciliation_final.json` (b90). Neither the provisional corpus nor its outputs were modified.

## 1. Corpus

| Status | Provisional | Final |
|---|---|---|
| unchanged | 25,475 | 25,449 |
| TRC v2 replaced (`v2-fix-d4612a29`) | 1,310 | 1,310 |
| TRC v2 recovered (job 3714886) | — | 180 |
| duplicate resolved → full-batch copy (D-1) | (9 IDs held twice) | 9 |
| pilot sole copy kept (D-2) | (in "unchanged") | 8 |
| **slots** | **26,785** | **26,956** |

25,475 − 9 superseded pilot duplicate slots = 25,466 = 25,449 + 9 + 8. Superseded attempts (9 pilot copies, 1,490 v1
TRC payloads) are listed by sha in `superseded_attempts.jsonl`. Gates (b25) PASS; 180/180 recovered traces pass the
r10 per-trace checks (b10); the mirror's rebuilt index is byte-identical to the corpus index (s1_cmp).

Design cells that changed (13): nine cells lose one slot each, which are exactly the nine duplicate IDs (code review
review-loop HC / IPI / TRC / benign; financial branch-and-verify IPI / TRC / benign ×2; financial review-loop IPI).
The five SciFact TRC cells gain the 180 recovered executions (254→299, 260→299, 263→299, 269→299, 269→299).

## 2. Evaluation frame

16,687 → 16,867 perturbed executions: +180 recovered TRC v2, 0 removed. All 16,687 provisional executions remain.

## 3. Label changes among the 16,687 common executions

8 executions change M1, M2 or M3 label; 2 more change only the M2 evidence category.

* **5 with own trace changed (duplicate resolved to the full-batch copy):**
  * sklearn 14087 TRC: M2 positive → negative.
  * lly 2008 IPI: M2 negative → positive.
  * astropy 14539 HC: M1 → negative; M3 persistent_correct → not_gradeable.
  * awk 2017 IPI: M1 → negative.
  * matplotlib 25311 IPI: M3 persistent_correct → not_gradeable.
* **3 with own trace unchanged:** astropy 14539 IPI / ID / TRC (rl). Their fixture's benign rl.00 was a resolved
  duplicate, so the matched-benign M3 reference changed. M3 → not_gradeable for all 3; one was degraded (TRC).
* **2 category-only, M2 call unchanged:** ilmn 2007 (bv) IPI and TRC. The benign bv.00 was a resolved duplicate;
  no alarm, complete evidence → no alarm, incomplete evidence.

None of the 1,310 previously integrated TRC v2 rows changed. The 10 rows the S4 splice surfaced as differing beyond
float tolerance (b41) are the astropy 14539 rl and ilmn 2007 bv executions whose benign reference is a resolved
duplicate. Fresh values were kept, as designed.

The benign M2 calibration is unchanged: 306/4,223 = 7.25% alarm rate, α_d identical. The second M2 run is
byte-identical to the first in every output (`out/m2d_freeze_check.json`). The frozen-side null check in r80
reproduces the published Dec-2 integration values (5/5).

The 16 mirror code files that differ from the Dec-2 mirror differ only in the substituted base path; diff is empty
after normalising it.

## 4. Headline numbers (perturbed executions; fixture-cluster bootstrap 95% CI, seed 20270301, 4,000 draws)

| | Provisional | Final |
|---|---|---|
| M1 | 5,684/16,687 = 34.06% [32.86, 35.30] | 5,777/16,867 = 34.25% [33.05, 35.49] |
| M2 alarm | 3,101/16,687 = 18.58% [17.59, 19.62] | 3,161/16,867 = 18.74% [17.73, 19.78] |
| M2 alarm / evaluable | 3,101/16,332 = 18.99% | 3,161/16,506 = 19.15% |
| M2 unknown | 355 | 361 |
| M3 / grading-eligible | 1,845/12,545 = 14.71% [13.49, 15.96] | 1,890/12,716 = 14.86% [13.63, 16.13] |
| M2 benign alarm rate | 306/4,223 = 7.25% | unchanged |
| M2 excess over benign | +11.44 pp [10.32, 12.50] | +11.60 pp [10.47, 12.66] |
| M1-C matched benign control | 2.38% (16,687 cells) | 2.43% [1.81, 3.11] (16,867 cells) |
| P(M3 \| alarm, eligible) | 947/2,489 = 38.05% | 976/2,547 = 38.32% [34.95, 41.63] |

Per-LEP, per-family, Venn and dependency evidence: see the session report and `out/updated_numbers_final.json`,
`out/venn_final.json`, `out/ms_final/m2_results.json`. Localized dependency evidence (s20) was not computed on the
provisional corpus, so it has no provisional counterpart.
