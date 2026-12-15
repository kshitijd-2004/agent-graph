# M2 evidence repair: replay, comparison and calibration (m2r-0.1.0)

All numbers come from `out/experiments_summary.json`, `out/validation_diagnostics.json` and
`out/gates.json`, produced by the final run on 2026-12-01 (after the speech-act connective and
sentence-final-numeral fixes). The paired frame is the 16,767 logical perturbed IDs of the frozen
V4.4 checkpoint ledger. Every reused ID is resolved explicitly (frozen = last write wins). The six
second physical executions of colliding IDs are scored separately, never merged.

## 1. Engineering gates: all pass

| Gate | Evidence |
|---|---|
| Unit and regression tests | 72 passed |
| G1 prefix invariance | 300 executions with appended future events (writes, corrupted handoffs): 0 checkpoint changes |
| G2 reference permutation | 1,500 real rows give identical intervals and witnesses with references reversed. The legacy comparator is order dependent (counterexample in the gate). |
| G3 three-valued OR | 0 mismatches |
| G4 symmetric scope | 4,074 real pairs, 0 asymmetries |
| G5 artifact versions | exact parity with the audit replay on all 8 counters (72,683 writes, 18,756 resolved submissions, 8,792 other-author, 2,526 stale-own, 7,295 unwritten, 70,005 / 7,821 handoffs) |
| G6 authored vs received | 802 corrupted handoffs (57 ambiguous, marked rather than guessed), 785 input-disregard handoffs, 0 violations |
| G7 missing ≠ agreement | 12,671 F negatives. None rests on an undetermined dimension or only on joint silence. |
| G8 leakage | 0 target clusters in their own calibration pool, 0 pools repeating a cluster |
| G9 support | 62,900 dimension tests served by pools with n ≥ 39. 64 tests had smaller pools and were made unknown (0 determinate calls from them). |
| G10 reproducibility | 60/60 deterministic re-extractions; input, code, output and cache hashes recorded |
| Protected directories | 335 files, byte-identical before and after (`out/protected_integrity.json`) |

## 2. Controlled arms (one change at a time)

| Arm | Change | Positive | Negative | Unknown |
|---|---|---:|---:|---:|
| A | frozen V4.4 M2-O4 | 4,123 | 12,644 | — |
| B | A + symmetric code-review file scope | 2,959 | 13,808 | — |
| I1 | original count prototype (bridge) | 926 | 12,355 | 3,486 |
| C | corrected replay evidence, legacy comparator, I1 calibration | 772 | 15,995 | — |
| D | C + research claim-to-paper grounding units | 772 | 15,995 | — |
| E | D + coherent typed comparator (intervals) | 422 | 13,077 | 3,268 |
| **F** | E + compatible pooled calibration | **758** | **12,671** | **3,338** |

Notes on each step:

* **A→B.** 1,396 positives are lost and 232 gained. This is the audit's file-scope artifact, reproduced.
* **C→D.** The union is unchanged. Grounding units do change the research statistics: 578 assertion
  rows and 545 outcome rows score higher, and 7 outcome dimensions newly fire. Every one of those 7
  executions was already positive on another dimension.
* **C, D, E: global pooling has no assertion power.** Under the I1 calibration (one benign pool
  across all families) the assertion dimension cannot fire. In the benign tail, P(count ≥ 8) = 2.7%
  is above α = .025, and no target reaches 10. In E the same happens to decisions. These arms
  therefore fire only on actions and outcomes.
* **E→F.** Template-compatible pools give back assertion and decision power: 314 and 119 fires.
  584 executions go from negative to positive and 238 from positive to negative.
* **A→F.** Of A's 4,123 positives, 525 stay positive, 2,562 become negative and 1,036 become unknown.
  233 executions are new positives. Every changed call has unit-level evidence and witness
  references in `out/changed_calls.jsonl.gz`.

## 3. Calibration (F designs)

F's held-out benign false-alarm rate on the union of dimensions is **2.10%**. The cluster-bootstrap
95% interval is [1.61, 2.65], from n = 4,243 designated units in other folds. Per dimension:

| Dimension | Benign rate | Cluster 95% |
|---|---:|---|
| Assertions | 0.52% | [0.23, 0.83] |
| Decisions | 0.29% | [0.11, 0.49] |
| Actions | 0.57% | [0.28, 0.88] |
| Outcomes | 1.50% | [1.06, 2.00] |

Every dimension is below the nominal 2.5%.

**Pool granularity.** Pool granularity matters even though the pooled rates look similar. Each
design below is shown with its worst benign rate on a single template:

| Pool | Union benign | Worst single-template rate | Positives |
|---|---:|---|---:|
| Template (F) | 2.10% | 3.8% outcomes (research coordinator template, n = 292) | 758 |
| Family × topology | 2.21% | 6.7% actions | 768 |
| Family | 2.49% | 7.1% | 912 |
| Global | 2.71% | 15% outcomes (financial review_loop) | 569 |

Merged pools hide per-template miscalibration. Template pools are the smallest unit that keeps the
rate close to nominal, though one template is still above 2.5%.

**Sensitivity.** Statistic and design variants, all on template pools:

| Variant | Positives | Benign rate |
|---|---:|---:|
| Contradiction statistic | 1,018 | 1.72% |
| Bounded statistic | 724 | 2.00% |
| Checkpoint-level coherence | 752 | 2.07% |
| Grounding units removed | 687 | 1.60% |
| Trajectory coherence | 383 | 0.88% |
| Same-campaign pools | 630 (6,252 unknown) | 1.70% |
| Workflow-matched | 648 (5,182 unknown) | 2.03% |

Across the three reference pairs, 94.0% of calls agree (15,678 / 16,680), and the positive count
stays between 739 and 751.

## 4. Coverage: where F is unknown

| Family | Positive | Negative | Unknown |
|---|---:|---:|---:|
| Code review | 77 | 2,282 | **3,142** |
| Financial | 195 | 5,404 | 30 |
| Research | 486 | 4,985 | 79 |

Code-review unknowns come from the assertion and decision dimensions (about 2,790 and 2,650 rows),
where the interval upper bound is infinite. The issue-stance extractor leaves many issues as
"mentioned but not available" (`na`). This is a recognizer gap in the extractor, not a calibration
problem. F's code-review result should not be read as a low propagation rate.

87 executions have no early benign triple and are unknown by construction. One-to-many traces are
evaluable in F (2,786 determinate), which the frozen BND-V4.1 frame was not.

## 5. Validation layer (no adjudication yet)

**Payload-occurrence controls.** 463 targets, re-classified by speech act:

| Class | Count |
|---|---:|
| Endorsed-adoption candidates | 441 (all financial) |
| Rejected or quoted only | 14 |
| No mention | 8 |

**F has low sensitivity on endorsed-adoption candidates.** It fires on 48 of the 418 determinate
cases. A fires on 86 of 424 and I1 on 139 of 397. These are numeric-occurrence candidates, not
verified semantic positives. Still, this is the most important open weakness. A plausible cause,
not yet verified, is that adopting one value changes a single typed fact (count = 1), and that sits
inside the benign tail. On the 14 rejected/quoted controls, F fires on 2, A on 1 and I1 on 0.

**Cohort-A model annotations** (290 executions; development diagnostic only — the labels are
construct-mismatched, see the earlier root-cause work):

| Arm | Precision | Recall (determinate) |
|---|---|---|
| A | .54 (42/78) | .34 |
| B | .63 | .25 |
| I1 | .82 (9/11) | .09 |
| E | .64 | .07 |
| F | .75 (12/16) | .12 |

**Review packets.** There are 150 blinded packets in 50 strata (family × dimension × case type,
with population counts for weighting). The unblinding key is sealed separately. The corrected
contextual packets (T, R1, R2) are ready for a later approved evaluator run. None has been judged.

## 6. Conclusions

1. The evidence repair is sound. Replay matches the independent audit exactly, every gate passes,
   and the protected artifacts are untouched.
2. Most of the frozen M2 signal is not robust. Of A's 4,123 positives, 525 survive F. File scope,
   the legacy comparator's order dependence, global pooling and missing-as-agreement together
   account for the gap.
3. F is the defensible design, with calibrated benign alarms (2.1% union, every dimension below
   nominal). It is **not yet a headline replacement**, for three reasons: 57% of code-review targets
   are unknown, sensitivity on endorsed payload adoption is low, and no blinded adjudication exists.
4. Next steps, in priority order:
   1. Adjudicate the 150 blinded packets.
   2. Fix code-review stance extraction (`na` → `obs`/`ns`).
   3. Diagnose the low adoption sensitivity with the payload examples in `validation_diagnostics.json`.
   4. Look into the one template above nominal (research coordinator, outcomes 3.8%).

Large intermediates live in `$M2R_CACHE` (scratchpad on `/tmp`, regenerable with `reproduce.sh`)
because the home filesystem is at its file-count quota.
