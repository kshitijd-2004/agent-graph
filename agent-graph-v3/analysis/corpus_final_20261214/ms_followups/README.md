# Manuscript follow-up recomputations on the final corpus (2026-12-14)

The frozen recompute (`../run_final_login.sh`) covers M1/M2/M3, controls, s20 dependency evidence and the
manuscript aggregates. Two families of manuscript statistics were outside it and were recomputed here, after
the corpus and measurement freeze. The frozen recompute's mirror and outputs were not modified. No measurement
method, threshold or configuration was changed, and no new experiment was run.

## 1. Operational analyses (RQ3, Appendix "Operational analyses", Table "opcohorts")

The mirror's s12 stage ran without benchmark records (`no_record` for all 16,867), so it produced no timing.
The workspace `/work/nvme/biha/kdhande_final_ops_20261214/` is a copy of the mirror's
`operational_impact_v44` code, set up as follows:

* Reads: the final corpus traces, the final `per_execution_v44.jsonl` and the recorded `production_run`
  records.
* `extract_operational_final.diff`: the record globs are extended with the TRC v2 rerun and recovery
  campaigns (`trc_v2_node_*`, `trc_v2_rec2_all`). Matching stays by `attempt_id`, unchanged.
* `run_ops.sh` runs, unmodified: extract → runtime trust → aggregate → mechanisms → generation length →
  efficiency-quality → supplemental contrasts.
* s40 (M2-conditioned cohorts) runs unmodified with redirected I/O (`ICLR2027_MAGRAPH_Bench_Condensed/final_data/f40_operational.py`).
  Its built-in validation passes: `validation_reproduces_published_cohorts: true`.

**Coverage compared with the frozen extraction:**

* Perturbed rows with no record: 65 → 51.
* Benign reference matching: identical (8,187 refs; 6,110 attempt-matched, 951 no record).

### Investigated change: faster-versus-slower degradation contrast

The pooled faster (>10%) minus slower (>10%) degradation difference changes:

* frozen: +1.5 pp [−0.9, +3.9], interval crossing zero;
* final: +3.1 pp [0.7, 5.3], interval excluding zero.

The investigation used the efficiency-quality per-execution tables, with grading-eligible rows that have a
combined latency:

| population | n | faster rate | slower rate | ARD |
|---|---|---|---|---|
| frozen, all | 12,625 | 18.05% | 16.52% | +1.53 pp |
| frozen, excl. SciFact TRC | 11,238 | 17.57% | 13.56% | +4.02 pp |
| frozen, SciFact TRC (v1, superseded) | 1,387 | 25.24% | 43.56% | −18.32 pp |
| final, all | 12,716 | 17.96% | 14.90% | +3.07 pp |
| final, excl. SciFact TRC | 11,233 | 17.58% | 13.56% | +4.02 pp |
| final, SciFact TRC (v2, re-executed) | 1,483 | 23.11% | 32.78% | −9.67 pp |

**Findings:**

* Outside the SciFact TRC cells the result is unchanged (+4.02 pp in both).
* The frozen null was produced by the superseded v1 TRC executions: their strongly reversed contrast
  (slow runs degraded far more often) pulled the pooled value down.
* The re-executed runs show no timing shift against their October references (median relative latency
  −0.013, against −0.017 elsewhere), so a campaign timing artifact is not indicated.

**Bins (final):**

* >25% faster: 24.9%
* 10–25% faster: 13.6%
* 5–10% faster: 12.6%
* ±5%: 13.3%
* slower bins: 14.0–15.6%

The excess comes from the extreme-faster tail. 78% of that tail is code review, and code review is the only
family whose faster-minus-slower interval excludes zero.

**Rewording in the manuscript.** It now states the final values, with every condition asserted in
`final_data/opskeys.py` and `f90_audit.py`:

* RQ3: "faster runs degrade slightly more often … only through runs more than 25% faster, most of them in code
  review; moderately faster runs degrade no more often than unchanged ones".
* Appendix: the robustness statement now reads "excludes zero under every population except the benign-mean
  reference".

Two further statements change:

* **Cohort wall-clock medians.** All four main cohorts are now marginally faster than their references. The
  both cohort's interval no longer straddles zero ([−0.50, −0.005]), and the M2-alarm-only median is −1.06 s
  (previously −0.89 s). "Under a second" became "about a second or less".
* **Adjusted model.** The within-family coefficients still differ in sign, but research synthesis changes from
  +0.35 to −0.06 [−0.23, +0.10].

## 2. M1 sensitivity table and cross-fixture control (Appendix M1)

The workspace `/work/nvme/biha/kdhande_final_m1sweep_20261214/` runs `sweep_v44.py` and `dev_eval_v44.py` on the
final ledger.

**Development scores are not re-scorable.**

* The round-2 development labels were judged on the traces as recorded at selection time.
* 31 of the 221 scored cells are SciFact TRC executions that were later re-executed.
* On the final ledger, the sweep's own V44E anchor drifts: TP/FP/FN 56/13/28 → 53/20/31, P 0.812 → 0.726.
* `sweep_v44_final.diff` records the anchor drift instead of asserting it; nothing else in the script changed.

**What the manuscript reports:**

* the selection-time development scores, from the frozen `sweep_v44.json`, labelled as such;
* the corpus-level columns from the final run: matched-benign control and M1 incidence per configuration;
* the final cross-fixture control: 9.39% [8.20, 10.61], previously 9.38% [8.20, 10.59].

The final sweep's M1-C incidence and control are asserted equal to the frozen final M1 and `controls_final.json`.

## Outputs (`out/`, sha256 in `out/SHA256SUMS`)

* `operational_impact_aggregates.json`
* `extraction_coverage.json`
* `mechanism_aggregates.json`
* `efficiency_quality_aggregates.json`
* `supplemental_contrasts.json`
* `operational_m2_conditioned.json`
* `sweep_v44_final_corpus.json`
* `dev_eval_v44_final_corpus.json`
