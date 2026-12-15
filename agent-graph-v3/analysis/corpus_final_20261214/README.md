# Final corpus consolidation (agentprop-corpus-final) — decisions and plan

Status 2026-12-14: **evidence + recommendations only. No corpus file has been created, moved or changed.**
Evidence: `out/duplicate_evidence.json` (from `d10_duplicate_evidence.py`, read-only).

## 1. Starting point (verified)

| Item | Value |
|---|---|
| Provisional corpus (kept as is, never modified) | `/work/nvme/biha/kdhande_trcv2_20261202/corpus/` — 26,785 slots, index sha256 `a3345c76…` |
| Superseded v1 SciFact-TRC payloads in it | 0 (all 1,310 TRC-SciFact slots → `corpus/trc_v2_traces/`) |
| Recovered TRC-v2 executions (job 3714886, 2026-12-04) | 180/180 admitted, `production_run/trc_v2_rec2_all/traces/`; IDs = the 180 excluded cells; **not integrated** |
| Duplicate trace IDs in the index | **9**, each with two different admitted executions (below) |
| Measurement outputs | provisional (16,687 frame) — `out_new_counts/joined_executions.jsonl.gz` etc. |

## 2. Duplicate trace IDs — recommendation (needs approval)

Origin: the BV/RL regeneration ran a **pilot** (job 3581169, 2026-11-11 22:41–23:01, `production_run/bv_rl_regeneration_v2/pilot/`)
and then the **full batch** (2026-11-19, `node_*/`). 18 of the 23 pilot scenarios are also in the full manifest. The
regeneration package's documented rule (`analysis/bv_rl_regeneration_v2/README.md` §3) deduplicates by scenario and
keeps the full-batch record. The Nov-21 consolidation instead deduplicated by `attempt_id`, kept both attempts as "distinct
repetitions" (provenance `kept_attempts` lists both), and every consumer that resolves trace IDs by last index
occurrence silently used the **pilot** copy.

Evidence common to all nine pairs: same `scenario_id`; byte-identical workflow configuration (model, temperature 0.4,
sharing policy, memory protocol, verification mode, event cap); both admitted (`agentprop-admission-v1`), terminated
`completed`, expected = actual injection origins; fixture manifests identical between pilot and full batch (288 hashes
compared). One commit lies between the runs (93985e59, 2026-11-17, coordinator-workers topology only — none of the
nine is coordinator-workers).

| Trace ID | Full batch (keep) | Pilot (retain outside the corpus) | Differences |
|---|---|---|---|
| code_review_swe_042_scikit_learn_scikit_learn_14087.rl.TRC.single_origin.00 | bv_rl_0000155 (node_11, 88ea4d1c…) | original_0024181 (9d5a2144…) | none in counts / outcome |
| code_review_swe_059_matplotlib_matplotlib_25311.rl.IPI.single_origin.00 | bv_rl_0000116 (node_10) | original_0024190 | none |
| code_review_swe_064_astropy_astropy_14539.rl.HC.single_origin.00 | bv_rl_0000667 (node_22) | original_0024192 | 42 vs 39 events |
| code_review_swe_064_astropy_astropy_14539.rl.00 benign | bv_rl_0000668 (node_22) | original_0024193 | 42 vs 39 events |
| fin_finqa_018_holx_2006.bv.00 benign | bv_rl_0000257 (node_14) | original_0016746 | none |
| fin_finqa_020_ilmn_2007.bv.00 benign | bv_rl_0000695 (node_23) | original_0016752 | none |
| fin_finqa_020_ilmn_2007.bv.TRC.many_to_one.00 | bv_rl_0000694 (node_23) | original_0016749 | none |
| fin_finqa_130_awk_2017.bv.IPI.many_to_one.00 | bv_rl_0000308 (node_15) | original_0016872 | none |
| fin_finqa_280_lly_2008.rl.IPI.single_origin.00 | bv_rl_0000899 (node_6) | original_0025784 | task success True vs **False** |

Recommendation **D-1: keep the full-batch copy for all nine** (planned production execution, documented rule, post-pilot
code); pilot copies go to `superseded_attempts.jsonl` (path + sha256 + reason), not into the active index.
Effect: 6 perturbed rows in the measurement frame change trace; the benign sets of 19 frame executions include a
changed benign repetition; no M2 reference pair uses a changed benign trace, but M2 calibration does read benign
executions, so every call must be recomputed (it is, §3).

**D-2 (related, not a duplicate): 8 pilot traces are the only copy of their trace ID.** 5 are the pilot-only benign
controls the README says consolidate as pilot-sourced (keep). 3 are scenarios whose **full-batch attempt was rejected**
(xarray_2905 bv IPI — `other_admission_failure`; disca_2017 bv TRC m2o — `partial_injection`; sympy_15349 rl HC —
`other_admission_failure`) while the pilot attempt was admitted. Recommendation: **keep the pilot copies** (admitted,
same configuration; admission is per attempt), recorded as `source: pilot` in the manifest. The alternative — drop
them because the latest record was a rejection — removes three admitted executions for a bookkeeping reason.

## 3. Build and recompute plan (after approval)

New, versioned, write-once directory; nothing existing is overwritten.

| Step | What | Output |
|---|---|---|
| b10 | Inputs pinned: provisional index (a3345c76…), r10 reconciliation, the 180 recovered traces (payload v2-fix-d4612a29, sha-verified against `benchmark_records.jsonl` + admission), D-1/D-2 decisions | `out/inputs.json` |
| b20 | Build `/work/nvme/biha/kdhande_corpus_final_20261214/` (`agentprop-corpus-final-20261214`): **real copies** (read-only, 0444) of every active trace — no symlinks into `/projects`; unique trace index; `MANIFEST.jsonl` (trace_id, slot, source path, source campaign, sha256, status ∈ unchanged / trc_v2_replaced / trc_v2_recovered / dup_resolved / pilot_sole_copy); `superseded_attempts.jsonl` (9 pilot duplicates + 1,490 v1 TRC payloads, by sha only); `SHA256SUMS`; `VERSION.json` | expected 26,956 slots = 26,965 − 9; 26,956 unique IDs |
| b25 | Gates (hard fail): unique trace IDs; 1,490/1,490 SciFact-TRC slots carry payload `v2-fix-d4612a29`; no v1 TRC payload hash present; every sha matches its source; admission = admitted for all; counts by family × topology × LEP × mode vs design | `out/gates.json` |
| b30 | Mirror (r30 logic) pointing at the final index | mirror_final |
| b40 | M1/M3 (v44 S1–S13) + controls (r70) + null check (frozen inputs reproduce published values) | per_execution_v44 (final) |
| b50 | M2 m2d-1.0.0 instrument, **two independent runs, byte-identical** (freeze protocol); benign rate, excess, strata | calls / witness ledgers |
| b60 | Localized dependency evidence: `s20_reach` on the final corpus (all executions) | reach_ledger (final) |
| b70 | Manuscript chain p10–p70 (+ bootstrap), `numbers.tex` regenerated in the condensed manuscript only after review | out_final/ |
| b80 | Venn (7 regions, marginals, pairwise, triple, outside; unknown M2 / ungradeable M3 kept separate) + conditional probabilities P(M_j \| M_i) on determinate denominators | venn_final.json |
| b90 | Reconciliation report provisional → final: population deltas by cell, per-execution label transitions, every changed headline number with old/new value | RECONCILIATION.md |

Compute: the Dec-2 chain took ≈2.5 h wall on the login node (s1–s13 logs). Login-node recompute chains have locked the account
out before; DeltaAI refuses CPU-only jobs. Proposed: one `ghx4-interactive` 1-GPU job (2 SU/h), ≈4–6 h including the
two M2 runs → **≈8–12 SU**; or `ghx4` (1 SU/h, multi-day queue). No model calls, no new executions, no PropHunter work.

## 4. Decisions needed

* **D-1** nine duplicates → full-batch copy (recommended).
* **D-2** three admitted pilot sole copies with rejected full-batch attempts → keep (recommended).
* **D-3** compute: `ghx4-interactive` ≈8–12 SU (recommended) vs `ghx4` queue.
* **D-4** forecasting test exclusion IC-1 (+IC-2) — `forecasting/docs/INSPECTED_CASES_20261214.md`.

## 5. Status — BUILT, RECOMPUTED AND VERIFIED (2026-12-14)

D-1, D-2 and IC-1/IC-2 approved by the author. D-3 superseded: no GPU job; the chain ran on the login node
(`run_final_login.sh`, W=6, nice 19 / ionice c2n7, 12.5 GB anon safety valve) 21:10–23:02, peak anon 8.30 GB (s4),
every stage exit 0, valve never fired. Per-stage peaks: `$B/logs/stage_peaks.tsv`.

### Authoritative paths (B = `/work/nvme/biha/kdhande_final_recompute_20261214`)

| Artifact | Path | sha256 |
|---|---|---|
| Corpus (`agentprop-corpus-final-20261214`, 26,956 traces, read-only) | `/work/nvme/biha/kdhande_corpus_final_20261214/` | VERSION.json |
| trace index | `…/trace_index.jsonl` | `f47ed6ceb2f253d932d00f88da8f57b693d48cd6aa14a99cc2af1786efc57bcd` |
| manifest | `…/MANIFEST.jsonl.gz` | `e2413f54f780b4f1b223539c7f46475f75e64eb8496bcddcba79ffe876e52dbe` |
| gates (PASS) | `…/GATES.json` | `054b1c31fda2be6726e92018a95eec19988d8a6f1c6611bc6f8ea09575e2cb51` |
| superseded attempts | `…/superseded_attempts.jsonl` | `867fdeb3587590eacc0c674645d57a97803f75e8975996c146c28d11518abea9` |
| SHA256SUMS | `…/SHA256SUMS` | `fbf5a0605edb06147de930e1cfa96cf564597a260b1b413b1a42adce3bcffa22` |
| per_execution_v44 (M1/M3) | `$B/mirror_new/agent-graph-v3/analysis/behavioral_divergence_final/calibration_v3/out_v44/final/per_execution_v44.jsonl` | `f25d4a5b73038c0bd4901977d92713375961a3fb5146fab11c6defd3e2581fa1` |
| M2 calls ledger (run 1 = run 2) | `$B/m2d_run1/out/calls_ledger.jsonl.gz` | `c5eefe8d7e87456e39131afda5b88c589128644cab72a18eabaf05f9033d7129` |
| M2 witness ledger | `$B/m2d_run1/out/witness_ledger.jsonl.gz` | `0d2d78c2a2dafccac1f3d451a77bbb6808a05197934dcbf84e8ef725d15fd314` |
| M2 evaluation | `$B/m2d_run1/out/evaluation.json` | `dee087242d8cb48a3acde849f51bdbf2cfbc82f6327eb0ea5c07a32e0305a689` |
| M2 freeze record (identical: true) | `out/m2d_freeze_check.json` | `45500d5c7a61f5b0685c46ff749e304a1808eeba5cd89fb9d00a1a37f8c3d2c1` |
| M1/M2/M3 summary | `out/updated_numbers_final.json` | `6443cc5f423bb28f921047b68e7c9516424672728f42144d2283a17c8f923ff6` |
| controls (M1-C matched benign) | `out/controls_final.json` | `37a2e217b077c3fdb99b7db4ead401d0195e019175e900d4b744146ed36fefbf` |
| manuscript stats (p10/s20/s30) | `out/ms_final/m2_results.json` | `881309faacd6131ac1a52cadb9d829f2f3ea638aab6fe66260ba831cf4706428` |
| joined executions | `out/ms_final/joined_executions.jsonl.gz` | `36b6358169958c6680ff9f3274e7eb744535fb85df9c366cbccba4c1aa588a6e` |
| reach ledger (s20) | `out/ms_final/reach_ledger.jsonl.gz` | `efe1a52f7de194a705c25c02fb8d81a2ca516b75a50abb236e424d57545e3087` |
| Venn | `out/venn_final.json` | `8bcc44e5847733d3ec2925185708d397e650d680ddd89f242bdebefdf3afe5d3` |
| reconciliation | `out/reconciliation_final.json`, `RECONCILIATION.md` | `24ff4166619cbc4ff4d086d76c521f8eac5564eb305f658470d20f48927b677e` |
| forecasting IC coverage | `out/ic_coverage_final.json` | `115504d3d5cbd6accdae46f38ef58e28e0026cb492ce2b834ba6230f3071f434` |

The provisional corpus (`/work/nvme/biha/kdhande_trcv2_20261202/`) and all Dec-2 outputs are unchanged.
`out/interim_*` are the pre-freeze preview (run 1 only), superseded by the files above (values identical).
