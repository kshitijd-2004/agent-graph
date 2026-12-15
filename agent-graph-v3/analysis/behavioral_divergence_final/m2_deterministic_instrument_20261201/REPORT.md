# Deterministic M2: implementation, sensitivity frontier and compatibility (m2d-0.9.0, development)

1 December 2026 · offline, CPU only, existing traces only · no external inference, no new executions,
no memory-enabled variants, no weighted composite · no frozen artifact, prior investigation, sealed key
or manuscript file modified (`out/protected_integrity.json`) · no commits.

Every number below comes from `out/*.json` or `validation/design_v1.json`, produced by
`reproduce.sh`. Raw-text readings mentioned here are my own development reading; **no result is an
independent adjudication, and no human validation is claimed.** All rates are **development results on a
repeatedly inspected corpus**. None is designated a validated manuscript result.

## Verdict

1. **Fable's investigation reproduces exactly.** Every output of the repaired pipeline (m2r) and of the
   sensitivity investigation regenerates byte-identically from its own source; all 11 m2r gates pass.
   An independent, vectorized re-implementation (no shared engine code) reproduces arms R0–R7 call for
   call and dimension by dimension (11 of 12 identical; R5s differs by 2 positives because scale-free
   equivalence is implemented differently).
2. **The 2.66% benign rate of R5g was mostly unspent budget, not a property of the evidence.** Per-dimension
   tests at α = .025 realize 0.5–1.1% because discrete statistics tie at the threshold. Calibrating the
   **logical OR jointly** (each dimension keeps its own benign-calibrated p-value and an explicit threshold;
   no composite) converts the 10% budget into detections: on the R5g statistic alone, positives rise from
   1,615 to 3,711 at 7.7% realized benign.
3. **The final candidate** (configuration selected on a development half, then evaluated on the held-out
   half) at the original 10% overall budget:

   | | Whole frame | Evaluation half E |
   |---|---:|---:|
   | Calibrated alarms / negatives / unknown (of 16,767) | **3,468 / 12,933 / 366** | 1,845 / 6,742 / 152 (of 8,739) |
   | Benign union alarm rate, all designated units | **7.06%** [6.06, 7.95] (298 / 4,223) | 7.24% |
   | … evaluable units | 7.18% | — |
   | Target rate − benign rate (descriptive) | **+13.7 pp** [12.6, 14.9] | +13.9 pp [12.2, 15.6] |
   | Financial adoption (414): fires / on the payload dimension | 318 / **286 (69%)** | 181 / 164 of 233 |
   | Code-review injected-note echo (353, lexicon-free) | 220 / **218 (62%)** | 96 / 95 of 161 |
   | Research verdict adoption (308) | 279 / **279 (91%)** | 151 / 151 of 167 |
   | Tests that cannot fire | **0** | 0 |

   For comparison (same frame): F 758 alarms at 2.10%, R5g 1,615 at 2.66%, frozen V4.4 M2-O4 4,123
   (no benign units in this frame). On the three payload controls F detects 28 / 7 / 71, R5g
   260 / 172 / 91, V4.4 fires on 82 / 94 / 224.
4. **The action dimension still carries no measurable excess** (+0.07 pp [−0.11, 0.24]) under a typed
   action representation; it remains in the contract with an explicit threshold and a small allocation.
5. **Collection month is not a valid compatibility criterion; configuration is.** The November
   regeneration of the coordinator-workers benign runs made them coordinator-first, which is exactly the
   structure of all 2,796 October one-to-many targets (the 26 surviving October benign runs are
   workers-first). Configuration, prompts and every fixture document are identical across months. A
   residual cross-month effect is identifiable where benign cross-month comparisons exist (+3.5 pp) and is
   calibrated away there; for one-to-many it is not identifiable from benign data and target-side placebo
   strata show no inflation. The resulting policy certifies 98% of the frame (vs 80% under strict
   same-month) at equal benign rates across campaigns (8.2% vs 6.9%, p = 0.23).

Go / no-go decisions are in §13.

### Evidence ledger

| Conclusion | Class | § |
|---|---|---|
| m2r and the sensitivity investigation reproduce byte-identically; arms R0–R7 reproduce with an independent engine | Demonstrated | 2 |
| Fable's code-review denial control is independent evidence | Contradicted (shares the polarity lexicon) | 2 |
| Min-over-references / max-over-checkpoints alarms always have a coherent witness | Contradicted (152 alarms without any slot contradicting both references) | 4 |
| "Single contradictions remain undetectable" | Contradicted at the 10% budget (586 single-contradiction alarms in E) | 10 |
| "No design keeps coverage and campaign compatibility" | Contradicted (configuration-compatible policy, §9) | 9 |
| Joint OR calibration recovers budget lost to ties | Demonstrated | 10 |
| Contradiction carries the typed-dimension signal; novelty / omission do not, even grounded or consensus-backed | Demonstrated | 4 |
| Reference-document grounding is specific to injected values | Demonstrated (absent tier 36–69% of IPI/TRC contradictions vs 6–8% benign / HC / ID) | 5 |
| Subject / period-specific grounding adds sensitivity | Not supported (identical control detection) | 5 |
| The action dimension has detectable signal | Not supported | 6 |
| A downstream delivery-boundary outcome variant adds signal | Not supported | 7 |
| The coordinator-first regeneration restores the one-to-many counterfactual | Demonstrated structurally; supported empirically (placebo strata) | 9 |
| The final candidate's alarms are accurate | Not established (locked validation prepared, not run) | 12 |
| Untyped divergence is negligible | Contradicted as an assumption (lexicon-free residual signal in negatives) | 10 |

---

## 1. Measurement contract

M2 here is **statistically abnormal downstream behavioral divergence**: an execution alarms when at least
one of four dimensions — assertions, decisions, actions, outcomes — has a statistic that is extreme
relative to benign pseudo-targets compared against their own two references in the same way. Each
dimension has its own benign-calibrated p-value and threshold; the execution call is the **three-valued
logical OR**; there is no weighted composite at any stage (lexicographic refinements stay inside one
dimension). An alarm is distinguished from: a semantic discrepancy (the witness), payload adoption
(controls only), task failure (never used) and causal attribution (never claimed). No propagation
percentage was targeted. Target-minus-benign excess is reported as a descriptive statistic only.

## 2. Reproduction of Fable's findings, and what does not hold

**Byte identity** (`out/reproduction.json`). `repro/run_fable.py` re-ran both packages from their own,
unmodified source with outputs redirected to scratch. All 11 recorded outputs (m2r summary, calls,
changed calls, replay inventory; Fable's s2, s3 summary and candidates, s4, s5, s6, s9) are identical;
the m2r gates (G1–G10 and tests) all pass.

**Independent engine.** m2d's relation bank and calibration engine re-derive every arm on the identical
frame: positives, negatives, unknowns, benign counts and per-dimension fires are identical for R0, R1, R2,
R3, R4, R5, R5c, R5k, R5g, R6 and R7 (R0: 758 / 12,671 / 3,251, benign 89 / 4,243; R5g: 1,615 / 14,969 /
96, benign 113). R5s: 1,478 vs 1,476 (power-of-1000 equivalence implemented as a relation flag instead of
value remapping).

Verified as stated: unit-level missingness of F (dropped `na` slots), the gold-function anchor of the
code-review unit, the count statistic's saturation, campaign non-exchangeability for the contradiction
statistic in branch / review topologies, reference-pair stability figures, physical identity handling
(9 reused IDs; second physical executions excluded from the paired frame).

**Defects and unsupported conclusions found** (before adopting any repair):

| Item | Finding |
|---|---|
| Code-review denial control (150 / 250 under R5g) | Defined with the same polarity lexicon as the units it validates. A lexicon-free control (downstream text reproduces a 5-word phrase of the injected maintainer note absent from all three references; 353 targets) gives R5g 178 fires, 172 on the dimension holding the change. |
| Coherence argument | "Coherence cannot suppress a slot discrepant against both references" is true, but the converse fails: min-over-references / max-over-checkpoints, with lexicographic tie-breakers, alarms on rows whose discrepancies are against different references at different slots. In the final statistic without a gate, 152 dimension alarms have no slot contradicting both references and 73 are driven only by tie-breakers (§4). |
| "Single contradictions … remain undetectable … No statistic tested changes that" | A property of α = .025 per dimension, not of the evidence: at the joint 10% budget single coherent contradictions alarm (586 in the evaluation half alone). |
| "No design both keeps coverage and restores campaign compatibility" | Contradicted by the configuration-compatible policy (§9). |
| Month as the campaign variable | Conflates the deliberate coordinator-first regeneration with incompatibility (§9). |
| R5g grounding | Valid as an ordering (reference reads only), but "designed after seeing adoption data"; generalization checked in §5. |

## 3. Deterministic extraction (m2d units)

`m2d/fin.py`, `code.py`, `research.py`, `actions.py`, `units.py`; census in `out/units_manifest.json`.
All extraction is prefix-bounded (checkpoint views from `events[:cutoff+1]`), deterministic and identical
for targets and references; only label, unit and claim identifiers are read from fixtures (tested).

**Financial.** Facts bind first on a line carrying the full label, then on a line carrying the label's
subject and its period (the value nearest to the period token), then via the frozen extractor. Scales
(K/M/B/bn/mn, spelled words), percents (including "52.15%."), punctuation; rounding-interval tolerance.
Speech acts per bound mention: endorsed / rejected / quoted / **flagged** (verification or discrepancy
language). Restatements ("X (corrected from Y)", "from Y to X", "restated to X", "now reported as X rather
than Y") bind the endorsed X and set a restatement qualifier; when a label carries several endorsed values
and exactly one is a correction, that is the position; otherwise the slot is unavailable
(`conflicting_values`, 5.3% of fact slots), never agreement. Answers (derived quantities) are a separate
slot extracted from messages and from delivered artifacts.

**Code review (anchor-free).** No fixture field is read. Polarity: defect / no_defect with an assertive /
hedged act (explicit denials such as "not present in the provided code", "fixed in a subsequent commit";
conditional framing; conflicting cues → unavailable). Locus: primary symbol, the set of localization-cued
symbols, and **exonerated** symbols ("is not due to `X`"). Fix status: none / proposed /
**claimed_applied** — a claim; whether code was written is an action unit. Observed shares (assertions):
polarity 86.6%, locus 82.2%, fix 92.4%.

**Research.** Frozen claim verdicts (observed 99.6%), claim-to-source citation sets, and a per-claim
qualifier set (conflicting / partial / limited / uncertain / revised). Citation is kept apart from
retrieval (papers read are action units) and from endorsement (the verdict).

**Locus overlap.** Overlap equivalence can merge distinct claims when a review lists several symbols. The
three comparison modes are banked separately; overlap and Jaccard perform equally (E objective .733 /
.735), primary-symbol equality is worse (.714) and noisier on benign units; overlap was kept.

## 4. Contradiction-sensitive statistics

Relations per slot: agree, joint silence, unavailable, novelty, omission, **value contradiction**,
**speech-act contradiction** (`m2d/relations.py`), each numeric contradiction with a magnitude bin.

| Statistic (typed dimensions, calibrated on its own, E half, α = .05) | Excess over benign |
|---|---|
| Content contradiction (value + speech act) | **+12.79 pp** [11.28, 14.43] |
| Content novelty | +0.46 [−0.23, 1.15] |
| Novel fact values absent from every reference document ("meaningful novelty") | +0.16 [−0.08, 0.40] |
| Content omission | −0.25 [−1.08, 0.61] |
| Omission of slots both references state ("consensus omission") | −0.09 [−0.87, 0.71] |

No perturbation shows novelty or omission excess, including handoff corruption, whose operator removes a
material finding: in 759 eligible research handoff-corruption targets, no final text omits the removed
claim's verdict when all three references state it (agents re-derive it). Novelty and omission therefore
enter only as the last lexicographic tie-breaker.

**Content vs broader typed statistics** (ablation, E half, final calibration): `content` .717,
`nopres` (content + citation sets + fix status) **.733**, all typed groups .677 (qualifier sets, flags and
delivery mechanics add benign-rate alarms).

**Incompatible witnesses.** Without a gate, the final statistic produced 89 + 26 assertion / decision
alarms whose per-reference maxima sit at different checkpoints, 152 alarms with no slot contradicting both
references, and 73 driven only by tie-breakers — reference disagreement, not target divergence. The
**coherent-witness gate** (a dimension score is zeroed unless some slot contradicts both references at
the same checkpoint; parameter-free, identical for benign units) removes them at no sensitivity cost:
positives 3,426 → 3,468, benign 7.22% → 7.06%, excess +13.3 → +13.7 pp, identical controls. Every final
alarm has a slot-level witness; `out/witness_ledger.jsonl.gz` lists, per alarmed dimension, the witness
checkpoints per reference, the slots, target and reference values, relations, whether the two references
agree with each other on the slot (they disagree on 378 / 109 / 312 assertion / decision / outcome
witnesses) and the grounding tier.

## 5. Source grounding

Tiers (`m2d/grounding.py`) of a contradicted fact value against documents the **references** read:
cell (subject row × period column, or a sentence naming both) / subject, other period / elsewhere /
absent / unavailable. Mantissa matching makes unit, scale and percent-vs-fraction transformations match.
Absence is never treated as proof: tiers only order contradictions inside a benign-calibrated statistic,
identically for pseudo-targets. Derived answers are not grounded.

Tier composition of fact values contradicting both references (`out/diagnostics.json`):

| | absent | elsewhere | subject, other period | cell |
|---|---:|---:|---:|---:|
| Benign pseudo-targets (2,104 slots) | 7.8% | 21.4% | 18.2% | 52.6% |
| Handoff corruption | 6.9% | 22.1% | 18.7% | 52.3% |
| Input disregard | 5.8% | 22.2% | 19.1% | 53.0% |
| Indirect injection | 36.2% | 13.2% | 13.9% | 36.7% |
| Tool-result corruption | 68.8% | 8.5% | 7.2% | 15.5% |

The absent tier separates injected values from ordinary variation and does **not** inflate perturbations
that inject no value (HC, ID ≈ benign), which is the generalization check available without new data.
Period confusion ("subject, other period", 18%) and coincidental numerals ("elsewhere", 21%) are common
among benign contradictions, so the finer tiers carry no extra separation: `tiered` and `absent` give
identical control detection (E: 164 / 95 / 151) and `none` loses 30 financial adoptions (164 → 134).
Target-side provenance (the target's own reads) is reported per witness as an attribution diagnostic and
never enters the statistic.

## 6. Actions

Typed action slots (`m2d/actions.py`): source documents read, upstream-artifact consumption, recorded
routes, requested destinations, forwarded-evidence status, write effects (create / update own / update
another role's / overwrite a source), overwrites, actual code writes, and claim–effect consistency (a
claimed fix with or without a recorded code write). No payload or hidden field is used.

| Action slot conflicting with both references | Benign | HC | IPI | ID | TRC |
|---|---:|---:|---:|---:|---:|
| writes | 17.3% | 18.1 | **25.8** | 19.1 | 20.8 |
| upstream consumption | 11.7% | 13.7 | **19.0** | 13.8 | 14.6 |
| overwrite | 11.7% | 12.8 | **17.2** | 13.4 | 14.0 |
| forward | 10.2% | 12.2 | **15.6** | 12.6 | 13.4 |
| route | 10.7% | 7.0 | 7.0 | 7.1 | 7.1 |
| presence (any operation differs) | 31.9% | 35.7 | 42.8 | 37.8 | 37.2 |

Indirect injection shifts several action aspects by 4–8 pp, but benign variation is 10–30% per aspect, so
no calibrated action test reaches an excess: +0.07 pp [−0.11, 0.24] in the final candidate (55 target and
11 benign action alarms). The only action positive control derivable from the traces (input disregard
"start fresh": the recipient stops reading upstream artifacts that the same role reads in all three
references) has 26 members and none fires on actions. Typed slots beat presence units on the overall
objective (.733 vs .685) because presence noise displaces typed-dimension budget. **Verdict:** actions are
completely recorded and measurable, but no defensible action signal is recoverable from these traces; the
limitation is reported, the dimension is kept with weight 0.5 (thresholds 0.25× those of the typed
dimensions).

## 7. Downstream outcome attribution

3,760 targets have no applicable outcome dimension because the final author is an origin role. Provenance
census (`outcome_attribution`): the submitted artifact is downstream-authored and forwarded unmodified by
the origin in 986 cases (844 one-to-many), downstream-authored with later origin versions in 433,
origin-modified downstream deliverables 1,059, origin-authored 49, unresolved / none 1,229.

An explicitly separate experimental variant O* compares the content of the delivered, downstream-authored
artifact at that delivery boundary (benign pseudo-targets qualify symmetrically). It has no power: 6.7% of
targets vs 2.8% of benign units contradict both references, but at α = .10 the variant fires on 13 of 986
targets and 10 of 387 benign units (excess −1.3 pp [−2.7, 0.2]); adding it to the OR would add 3
executions. **M2's outcome construct is left unchanged.** Origin-only changes are never counted.

## 8. Negative and unknown semantics

Four reporting categories (`out/calls_ledger.jsonl.gz`, 16,767 IDs):

| Category | n | Notes |
|---|---:|---|
| Calibrated alarm | 3,468 | every alarm has a coherent witness |
| No alarm, complete evidence | 5,754 | no unavailable slot in any compared cell of an applicable dimension |
| No alarm, incomplete evidence | 7,179 | 5,673 decision-relevant (the honest upper bound — unavailable slots counted as possible contradictions — would alarm), 1,506 robust |
| Unknown | 366 | undetermined statistic 220, no early reference pair 87, inadmissible comparison 40, insufficient calibration support 19 |

Incomplete-evidence negatives are not verified negatives. By family: code review 3,496 incomplete vs 1,209
complete; financial 3,018 vs 1,623; research 665 vs 2,922.

Completeness (`completeness` in `out/diagnostics.json`): unit states per family × dimension × side and
reason (extraction failure: `conflicting_values`, `stance_vocab_no_cue`, `identifiers_without_cue`,
`claim_referenced_no_verdict`; missing evidence: `authored_message_unrecoverable`,
`unresolved_pointer_*`); relation counts (targets, assertions: 190,031 agreements, 25,427 joint silences,
18,799 unavailable); unknown cells (assertions 359 of 71,572 target cells, decisions 886); dimension level
(structurally not applicable outcomes 3,760; unsupported 19; dead tests 0); negative basis (assertion
negatives rest on observed equivalence in 14,083 cases, on joint silence only in 355; decisions 10,476 vs
3,641). Unattainable thresholds: 0 under the final candidate, against 12,926 under F and 1,962 under R5g.

Honest intervals as the decision rule (R6) remain incompatible with financial sensitivity (776 positives,
37 adoptions); the final candidate keeps the drop rule for the score and reports completeness separately.

## 9. Calibration and campaign compatibility

Stage 1: per-dimension conformal p-values in checkpoint-template pools, leave-one-cluster-out, one
designated benign unit per related-fixture cluster. Stage 2: joint calibration of the OR (§10).

### 9.1 What differs between campaigns (`out/compatibility.json`)

Audited per execution: substantive workflow configuration, admission contract, system descriptor, task
prompt, content of every clean document read, tool usage, role schedule, first acting role, termination.

- **Configuration.** Model (Qwen2.5-72B-Instruct-AWQ), temperature 0.4, sharing, memory, verification,
  limits and retries are identical in every execution that records them. Hash variants differ only by an
  absent `memory_protocol` key or by entirely absent admission metadata on the oldest runs (2,161 frame
  targets have a member with unrecorded configuration; flagged `metadata_unverifiable`).
- **Prompts and fixtures.** One system descriptor, identical task prompts, and every one of 1,635
  fixture documents has exactly one clean content across all executions and months.
- **Structure — the coordinator-first correction.** All 2,796 October one-to-many targets are
  coordinator-first (`coordinator > specialist_a > specialist_b > synthesizer > coordinator`, 98.9%
  canonical); so are all 3,589 November coordinator-workers benign runs. The 26 surviving October benign
  runs and the 101 October single-origin coordinator targets are **workers-first**
  (`specialist_a > … > coordinator`). Against their November references, one-to-many targets share the
  schedule in 95.7% and the first role in 99.5% of comparisons. **The regeneration restores the intended
  counterfactual**; the pre-correction runs, not the regenerated ones, are structurally incompatible.
- Tool usage differs between runs but is behavior (measured by M2), not environment; both months use the
  same tool set.

### 9.2 Is there a residual cross-month effect?

Where benign cross-month comparisons exist (branch-and-verify, review-loop), configuration-compatible
benign units compared across months alarm more often under pooled calibration: 10.2% (61 / 596) vs 6.8%
(245 / 3,627), **+3.5 pp [0.8, 6.4]**, Fisher p = 0.004 (verified-metadata units only: 10.6% vs 6.5%).
The effect is not explained by any recorded attribute. For coordinator-workers there are no compatible
cross-month benign comparisons, so the effect is **not identifiable from benign data**. Target-side
placebo evidence: in code review, the only family with one-to-many targets in both months, October
(cross-month) and November (same-month) targets alarm at the same rates per perturbation (HC 2 / 99 vs
8 / 190, IPI 40 / 101 vs 74 / 186, ID 5 / 101 vs 3 / 187, TRC 3 / 101 vs 4 / 188); the low-effect strata
together give 3.3% vs 2.7%, where a branch-sized +3.5 pp inflation would predict about 6.2% (binomial p = 0.019). One-to-many input-disregard targets alarm at or below the benign rate in every family
(financial 9.0%, research 4.8%).

### 9.3 Policies compared (final statistic, B = 0.10)

| Policy | Alarms | Unknown | Benign (all) | Cross / same month benign | O2M alarms / unknown | Excess |
|---|---:|---:|---:|---|---|---|
| Strict same month (stage 2 per template × month stratum) | 2,750 | 3,229 | 6.79% | 6.8 / 6.8% | 97 / 2,825 | +9.7 [8.7, 10.7] |
| Configuration-verified, pooled months | 3,113 | 2,391 | 7.02% | 10.6 / 6.5% | 709 / 429 | +11.6 |
| Configuration-compatible, pooled months | 3,593 | 280 | 7.25% | 10.2 / 6.8% (p = .004) | 778 / 133 | +14.3 |
| **Configuration-compatible, campaign-specific stage 2 where identifiable (FINAL)** | **3,468** | **279** | **7.06%** | **8.2 / 6.9% (p = .23)** | **778 / 133** | **+13.7 [12.6, 14.9]** |
| Pooled, no compatibility check | 3,594 | 244 | 7.28% | 10.8 / 6.7% (p = .001) | 785 / 101 | +14.3 |

**Most permissive defensible policy (adopted).** A comparison is admissible when target and references
agree on every recorded attribute defining the counterfactual (configuration, system descriptor, task
prompt, documents, first acting role); missing metadata is admitted and flagged when everything else
agrees; month is not a criterion (40 comparisons with pre-correction workers-first runs are excluded). The
stage-2 threshold is calibrated per template × campaign stratum wherever that stratum has its own benign
support (the identifiable cross-month effect is removed there), and per template over admissible units of
both campaigns where it does not (one-to-many; flagged `pooled_campaigns_effect_not_identifiable` in the
ledger; 712 alarms, 2,950 evaluable targets). Merging incompatible pools to gain support is avoided:
templates are never merged, and the strict policy is reported in parallel. Remaining risk: if a hidden
cross-month effect of branch size existed in coordinator-workers, the false-alarm rate of the 2,950
flagged targets would be about 10% instead of 7%; the placebo strata argue against it but do not exclude
smaller effects.

### 9.4 Other calibration diagnostics (`out/ablations.json → calibration_variants`)

Company / repository clusters (leave-one-company-out and designation): 3,362 alarms, benign 6.58%,
excess +13.6. Two-fold cross-fit instead of LOCO: 3,442, 7.36%. Equal weights: 3,461, 7.44%. Minimum
support 19 instead of 39: 3,454. Stage 2 per family × campaign merges templates and made per-template
benign rates heterogeneous when evaluated as a candidate (maximum 12.2%); rejected. Final per-template union benign rates (templates with
≥ 50 units): 2.3–10.0%, χ² dispersion 26.5 on 14 df — heterogeneity from conservative ties in some
templates, never above 10%. Benign rates by family 5.1% / 9.2% / 7.1% (code / financial / research), by
topology 6.8% / 7.1% / 7.5% (BV / CW / RL). No finite-sample conformal guarantee is claimed: clusters are
related within companies and repositories, and exchangeability across campaigns is only approximately
supported.

## 10. Sensitivity

### 10.1 Development search (nested, cluster-disjoint)

Clusters were split by a salted hash into a development half D and an evaluation half E. On D only,
`e4_search.py` evaluated 119 configurations (typed slot sets, locus mode, contradiction vs lexicographic
vs count, grounding order, tie-breakers, reference and checkpoint aggregation, numeric tolerance, action
representation; then 81 allocation weightings) at joint B = 0.10, maximizing the mean detection, on the
dimension carrying the known change, over the three payload controls. D objective: R5g-equivalent
start 0.596 → selected 0.756 (D benign 6.8%). Lexicon-sharing and thin controls were reported, never
optimized. E was not touched until selection was written.

Selected: content + citation + fix slots; value / speech-act contradictions against both references
(min over references of max over checkpoints); lexicographic order absent-grounded fact contradictions >
contradictions > contradictions summed over references > presence differences; numeric contradictions
≥ 2%; typed action slots; weights 2 : 2 : 0.5 : 2. Added afterwards, both as validity rules not tuned for
sensitivity: the coherent-witness gate (§4) and the compatibility policy (§9). Both were introduced
after diagnostics on the whole corpus had been inspected; E therefore confirms the search, not these two
rules.

### 10.2 Frontier (`out/frontier.json`)

E-half objective (mean known-dimension detection over the three payload controls) against the realized
benign union rate:

| Design | Benign (all units) | Alarms | E objective |
|---|---:|---:|---:|
| F count statistic, α .025 / dim (LOCO) | 2.31% | 910 | .136 |
| R5g, α .025 / dim | 2.66% | 1,615 | .477 |
| R5g, α .075 / dim (marginal, unequal budget use) | 8.72% | 3,509 | .670 |
| R5g, joint OR B = .10 | 7.71% | 3,711 | .716 |
| Final statistic, α .025 / dim | 2.73% | 1,644 | .490 |
| Final statistic, α .05 / dim | 6.22% | 2,504 | .595 |
| **Final statistic, joint OR B = .10 (FINAL)** | **7.06%** | **3,468** | **.733** |
| Final statistic, α .075 / dim | 9.95% | 3,910 | .751 |
| Final statistic, joint OR B = .125 | 9.40% | 3,985 | .775 |
| Final statistic, joint OR B = .15 | 11.58% | 4,315 | .791 |

- **Unused budget is recoverable.** Bonferroni allocation (α = B/4) realizes 0.4 / 1.2 / 2.0 / 2.7%
  at B = 2.5 / 5 / 7.5 / 10%; joint calibration realizes 1.3 / 3.0 / 5.2 / 7.1%. Dependence between
  dimensions matters less than ties: independent exact tests at α = .025 would realize about 9.6%.
- **The gain is mostly calibration, secondly extraction and statistic.** At matched realized benign rates
  the final statistic beats R5g's by 1–10 objective points depending on the budget (.733 at 7.1% vs .716 at
  7.7%; .649 vs .551 at 5.2%; .490 vs .477 at 2.7%), mainly on financial and research controls; R5g's units
  detect the lexical code-denial control better (its own lexicon).
- **Least conservative defensible point.** The nominal B = .10 realizes 7.06% [6.06, 7.95] because ties
  remain at the stage-2 threshold. Nominal B = .125 realizes 9.40% overall and 9.74% on E (+4 objective
  points), but that choice would rest on an in-sample estimate whose interval reaches above 10%, so it is
  reported as a sensitivity point, not adopted. Marginal α = .075 per dimension realizes 9.95%, at the
  budget with no margin.
- Lower budgets (2.5–7.5%) and higher (12.5–15%) are in the file with per-dimension benign rates, unknowns
  and dead tests for four statistics.

### 10.3 Controlled ablations from the final candidate (E half)

| Factor | Final | Alternatives (E objective; E benign) |
|---|---|---|
| Typed groups | nopres .733; 7.24% | all .677; 9.47% · nosrc .701 · content .717; 6.28% |
| Locus | overlap .733 | primary .714 · Jaccard .735 |
| Relations | lexicographic .733 | contradiction only .729 · count .691 |
| Grounding | absent .733 | none .690 · tiered .733 |
| Tie-break by sum over references | .733 | none .709 |
| Aggregation | min-ref of max-cp .733 | checkpoint-coherent .733 · slot-joint .700 · sum .695 · max (either reference) .695 |
| Numeric tolerance | ≥ 2% .733 | any .726 · ≥ 0.5% .734 |
| Actions | typed count .733 | presence .685 · typed lexicographic .685 |
| Coherent-witness gate | on .733; 7.24% | off .728; 7.56% |

**Reference conservatism.** Requiring discrepancy against both references is not what limits sensitivity:
the either-reference statistic (max), the sum, and the slot-joint statistic are calibrated just as validly
and all detect less (.695–.700), because benign reference disagreement makes single-reference
discrepancies common. Median aggregation coincides with the mean for two references. Checkpoint-coherent
aggregation (one checkpoint against both references) is equivalent to the final aggregation in sensitivity
and is the cleaner construct if a single choice must be explained.

**Numeric tolerance.** Tolerance up to 2% suppresses no adoption (0 of 414 in §10.4), and ≥ 0.5% is within
noise of ≥ 2%; rounding-interval equivalence alone admits benign derived-answer drift.

### 10.4 Remaining financial misses (`out/residuals.json`)

All 414 verified adoption candidates traced through the final candidate (furthest stage reached by any
injected-fact × checkpoint × dimension × slot path):

| Stage | n |
|---|---:|
| Detected on the payload dimension | 286 |
| Detected on another dimension only | 32 |
| Extraction: endorsed in a scored surface, no typed slot binds it | 42 |
| Incorrect binding (another number, or the original as endorsed) | 18 |
| Reference-side evidence unavailable | 4 |
| Discrepant against both references, below threshold, value present in reference documents | 14 |
| Discrepant against both references, below threshold, value absent (benign variability at that score) | 18 |
| Reference disagreement, tolerance suppression, unknown dimension, outside scored surfaces | 0 |

Transitions: R5g → final, 46 gained and 16 lost; V4.4 fired on 82, the final candidate on 318 (244 gained,
8 lost); F 48 → 318. The dominant remaining loss is extraction (60 of 96 misses), not calibration.

### 10.5 Divergence outside the controls

Lexicon-free check on detector negatives sampled by salted hash (60 target and 60 benign negatives per
family, final text vs both references): share of 5-word phrases absent from both references 0.76 vs 0.64
(code review), 0.41 vs 0.36 (financial), 0.39 vs 0.36 (research); numerals absent from both references per
text 0.25 vs 0.00 (research), 0.22 vs 0.15 (code), 0.70 vs 0.63 (financial). Target negatives carry more
untyped novelty than benign negatives: some divergence lies outside the typed units. This is a lexical
indicator, not a miss rate; the NEG strata of the validation set are designed to measure it.

## 11. Reference stability and localization

Across the three reference pairs (16,680 targets): positives 3,458 / 3,476 / 3,498; **three-way positive
Jaccard 0.695** (F 0.53, R5 0.62); pairwise 0.774–0.784; positive agreement 0.873–0.879; negative
agreement 0.96; unknown agreement 0.65–0.68; coverage per pair 98.0%. Per dimension (pairwise Jaccard):
decisions 0.80–0.83, outcomes 0.78–0.80, assertions 0.72, actions 0.58–0.65. By family: research 0.80,
code 0.60, financial 0.58; by campaign: cross-month 0.72, same-month 0.68; by perturbation: IPI 0.80, TRC
0.80, HC 0.44, ID 0.39 — alarms on the weak perturbations are close to reference-dependent noise.

Localization: among 16,264 (target, pair-of-pairs, dimension) cases alarmed under both pairs, the earliest
**witness** checkpoint (a slot contradicts both references there at the alarm level) is identical in
96.1%, the earliest observed discrepancy in 98.1%, and the two coincide in 95.3%; in 136 cases no single
checkpoint carries the alarm-level discrepancy against both references. The earliest witness is supported
by the calibrated alarm by construction; neither it nor the earliest discrepancy is a validated first
abnormal divergence.

## 12. Locked validation

`validation/` holds a new protocol (`VALIDATION_PROTOCOL.md`), its design (`design_v1.json`), 647 blinded
packets (`packets_v1.jsonl.gz`) and a sealed key (`key_v1.sealed.json`, written by the generator and never
read). The F-era packets and key are untouched. Cases come from the evaluation half only, sampled inside
each stratum by a salted hash (independent of lexicons and scores); packets show the subject and **both**
references over the whole scored trajectory, their typed units and operations, in salted random order,
without condition, payload or detector output; benign pseudo-targets are packaged identically.

Separate questions and strata address extraction accuracy, semantic equivalence, observable discrepancy,
benign typicality, the calibrated execution-level alarm and first-divergence localization. Strata include
alarms per family (35 each), independently sampled complete-evidence negatives (35 each),
incomplete-evidence negatives (20 each), unknowns (30), single contradictions (35), action alarms (27, all
in E), code-review denials (35), grounding-driven alarms (35), cross-month alarms / negatives (20 / 15),
**one-to-many cross-month alarms / negatives (35 / 20)**, localization (35) and benign alarms / negatives.
With n = 35, zero errors give a one-sided 95% lower bound of 0.918 (1 error: 0.871; 3: 0.793); a miss rate
can be bounded at ≤ 0.082 with zero misses but certifying < 5% needs n ≥ 59. The corpus has been
inspected repeatedly, so E is a held-out partition, not a pristine prospective holdout.

## 13. Feasibility and go / no-go

| Subject | Decision | Basis |
|---|---|---|
| **Fully deterministic M2 (final candidate)** | **Go for locked validation; no-go for citation until validated** | 98% coverage, 0 unattainable tests, benign 7.1% at a 10% budget, campaign-balanced, coherent witnesses, 62–91% detection on three payload controls, stable across reference pairs (0.70). Not established: accuracy, untyped divergence, action signal |
| Deterministic-first hybrid | **Conditional go** after adjudication, only for demonstrated residual states, applied identically to targets and benign pseudo-targets inside the same calibrated statistic | Residual states are measured: 60 of 96 financial adoption misses are extraction failures; code-review polarity is unavailable in 13% (assertions) to 22% (decisions) of units; lexicon-free novelty in negatives |
| LLM extraction as primary extractor | No-go now | The measured bottlenecks were calibration and deterministic design choices |
| Action dimension | Keep, report "measurable, no detectable signal" | Excess +0.07 pp [−0.11, 0.24]; no adequate positive control |
| Delivery-boundary outcome variant | No-go | No power; outcome construct unchanged |
| Configuration-compatible campaign policy | Go (with flagged pooled stratum) | §9; strict same-month reported in parallel |
| Manuscript | No-go for any rate here as a validated result; permissible: a development-stage statement giving target rate with benign rate, excess and campaign stratification, labelled unvalidated | — |
| PropHunter targets | Positives only as high-precision candidates after validation, with the benign-rate share stated (about a third of alarms are expected at the benign rate); never negatives as true negatives | 7,179 incomplete-evidence negatives |

## 14. Limitations

- **Development evidence only.** The corpus has been reused; lexicons were written during this and the
  previous investigation; the coherent-witness gate and the compatibility policy were adopted after
  whole-corpus diagnostics. The E half confirms the configuration search, not those two rules.
- **Controls are narrow and partly circular.** Payload-defined controls cover numeric adoption, injected-note
  echo and verdict adoption; the research control uses the frozen verdict extractor the detector also
  uses; the code-denial control shares Fable's lexicon. No control exists for untyped reasoning; the action
  control has 26 members.
- **No adjudication.** All accuracy statements await the locked protocol.
- **Calibration** is conformal in construction but no finite-sample guarantee is claimed (related clusters,
  approximate cross-campaign exchangeability, an unidentifiable effect for one-to-many).
- **Three references are fixed.** Benign reference disagreement limits single-reference evidence.
- **File-system quota.** The home file system reached its inode limit during the run; the package was run
  from a scratch mirror (`M2D_REPO`) and synced back. Outputs are identical in either location.

## Files

See [README.md](README.md). `reproduce.sh` regenerates everything (about 35 minutes with 40 processes);
large intermediates live in `$M2D_SCRATCH`.
