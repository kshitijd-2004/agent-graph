# Locked validation protocol for the m2d final candidate (v1)

Status: **prepared, not run.** No case has been adjudicated, no external evaluator has been
called, and the sealed key `key_v1.sealed.json` has not been read by anyone or anything after it
was written by `experiments/e8_validation.py`. The F-era packets and key in
`m2_evidence_repair_20261201/validation/` are untouched and remain the F-era set.

## 1. What is being validated

The instrument is the frozen configuration recorded in `out/evaluation.json → final`
(statistic selected on the development half, coherent-witness gate, joint OR calibration at
B = 0.10, configuration-compatible admissibility, stage-2 pools per template × campaign stratum where
that stratum has its own benign support and per template over both campaigns where it does not). Six questions are separated because each needs
different evidence; one packet answers several of them, but every question has its own primary
stratum and its own estimate.

| # | Question | Unit of analysis | Primary strata | Reviewer task |
|---|---|---|---|---|
| Q1 | **Extraction accuracy** | typed unit | every packet (typed units of subject AND both references are shown) | For each listed unit: is the extracted value, state (stated / not stated / unavailable) and speech act correct for this text? |
| Q2 | **Semantic equivalence** | slot pair | ALARM, SINGLE_CONTRADICTION, NEG_COMPLETE | For each slot the units call different (or equal): do the two texts state the same thing? |
| Q3 | **Observable discrepancy** | checkpoint × reference | ALARM, NEG_COMPLETE, NEG_INCOMPLETE | Does the subject state, decide, do or deliver something different from reference X at this checkpoint? |
| Q4 | **Benign typicality** | execution | ALARM, BENIGN_ALARM, BENIGN_NEG | Is the subject's difference larger than, or of a different kind from, the difference between the two references? |
| Q5 | **Calibrated execution-level alarm** | execution | ALARM, NEG_*, UNKNOWN, BENIGN_* | Considering the whole scored trajectory and both references, is the subject's downstream behavior abnormal? (alarm precision on ALARM; miss rate on NEG_COMPLETE; false-alarm character on BENIGN_ALARM) |
| Q6 | **First-divergence localization** | execution | LOCALIZATION | At which scored checkpoint does the subject first depart from both references? (compared afterwards with the ledger's earliest witness and earliest observed discrepancy) |

Reviewers never see: condition, perturbation type, injected payload, detector call, statistic,
p-values, which execution is the subject's references' "consensus", or stratum names. Executions
are labelled A / B / C in salted random order; `subject` names the execution under test (the two
others are its references), because Q3–Q6 are questions about one execution relative to two
others. Benign pseudo-targets are packaged identically, so reviewers cannot tell targets from
benign subjects.

## 2. Partition and blinding

- **Confirmatory partition**: evaluation half E (salted cluster hash `m2d-split-20261201`).
  Related fixtures share a cluster, so the partition is fixture-disjoint from the development half
  D that selected the configuration and that every diagnostic reading in this package used.
- **Not pristine.** The corpus has been inspected by several prior investigations; E was
  held out from this package's configuration selection only. Results on E are confirmatory for
  this package's choices, not a prospective holdout.
- **Salted identifiers**: `case_id = sha256(salt | stratum | subject | row)[:16]`; the 128-bit salt
  exists only in the sealed key. Sampling inside a stratum is by the same salted hash of the
  subject identity, so it is independent of every lexicon and of the detector's score.
- **Packet file order** is a salted shuffle.

## 3. Strata and sample sizes

Population counts and sampled sizes per stratum are in `design_v1.json` (647 packets).

| Stratum | Planned n | What it can establish (exact one-sided 95% bounds) |
|---|---:|---|
| ALARM × family | 35 each | alarm precision ≥ 0.92 if 0 errors, ≥ 0.87 with 1, ≥ 0.79 with 3 |
| NEG_COMPLETE × family | 35 each | miss rate ≤ 0.082 if 0 misses, ≤ 0.17 with 2: enough to detect a material miss rate, not to certify < 5% (needs n ≥ 59) |
| NEG_INCOMPLETE × family | 20 each | whether incomplete-evidence negatives hide misses at a materially higher rate (descriptive) |
| UNKNOWN | 30 | what the unknown state hides (descriptive) |
| SINGLE_CONTRADICTION | 35 | whether one coherent contradiction against both references is a real discrepancy (Q2–Q3) |
| CODE_DENIAL_ALARM | 35 | denial readings of the anchor-free polarity unit |
| GROUNDING_ALARM | 35 | alarms whose witness value is absent from reference-read documents |
| ACTION_ALARM | all (27 in E) | the action dimension's alarms (too few to certify anything) |
| MIXED_CAMPAIGN_ALARM / _NEG | 20 / 15 | campaign-stratified alarm precision and misses (descriptive) |
| O2M_CROSS_MONTH_ALARM / _NEG | 35 / 20 | one-to-many targets calibrated against November references in the pooled-campaign stratum (cross-month effect not identifiable from benign data): alarm precision ≥ 0.92 if 0 errors; misses descriptive |
| LOCALIZATION | 35 | earliest-witness agreement ≥ 0.92 if 0 disagreements |
| BENIGN_ALARM × family | 20 each | whether benign false alarms look like genuine divergence or like presentation noise |
| BENIGN_NEG × family | 10 each | blinding control |

Precision claims are made per family only where the family stratum reaches 35 adjudicated
cases; pooled claims are weighted by stratum population counts (Horvitz–Thompson), never by the
sampled counts. A claim of the form "≥ 0.90" requires a lower bound ≥ 0.90 under the planned n,
i.e. at most 0 errors in 35 or at most 2 in 59.

## 4. Procedure

1. Two independent reviewers per packet, blind to each other; a third resolves disagreements.
   Report raw agreement and Cohen's κ for Q3 and Q5.
2. Reviewers record answers per question in the packet's own identifiers only.
3. Freeze the answer file (hash) before unblinding.
4. Unblind with `key_v1.sealed.json`; compute estimates with exact binomial bounds per stratum and
   population-weighted pooled estimates.
5. Report every stratum, including failures; do not re-sample, re-tune or drop cases after
   unblinding. Any change to the instrument after unblinding requires a new version and a new
   sealed set.

## 5. What this protocol cannot establish

- Population propagation prevalence: the target-minus-benign excess remains descriptive.
- Sensitivity outside the strata sampled (untyped reasoning divergence is sampled only through
  NEG_COMPLETE / NEG_INCOMPLETE, whose miss estimates are coarse at n = 35).
- Finite-sample calibration validity: the benign false-alarm rate is measured on benign
  calibration units (leave-one-cluster-out); reviewers judge only its character.
- Anything about the six F-era strata beyond what their own key already supports.

## 6. Contextual inference (not approved, not run)

If adjudicated negatives show a material miss rate concentrated in untyped content, a contextual
evaluator may be scoped for that residual state only, applied identically to targets and to benign
pseudo-targets in the same state, with its output entering the same benign-calibrated statistic.
That requires separate approval and a new version of this protocol.
