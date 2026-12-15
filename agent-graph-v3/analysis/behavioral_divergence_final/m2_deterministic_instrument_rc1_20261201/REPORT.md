# Deterministic M2, release candidate m2d-1.0.0-rc1 — corrections, clean reproducible freeze, locked validation set

1 December 2026 · offline, CPU only, existing traces only · no new executions, no model or API calls, no memory
variants, no weighted composite, no parameter search, no manuscript change, no commits · the audited package
(`../m2_deterministic_instrument_20261201`), the acceptance audit and every prior frozen artifact are byte-identical
before and after each run (`out/protected_integrity.json`); sealed keys were neither read nor hashed.

**Evidence class.** Every number below is read from `out/*.json` of the frozen run (two byte-identical runs from empty
scratch, §10). Nothing here is validated: no human adjudication exists, and the locked set of §11 has not been run.
All rates are retrospective development results on a repeatedly inspected corpus. Fixture gold values were read in one
evaluation-only tool (`tools/binding_accuracy.py`, §3) and never by the instrument.

Frozen hashes (from `out/FREEZE.json`): ledger `0264c62ef6c7193c1379b46d8b620a814df6b4e20c2671b4aaa0f9696f0e8451` · implementation `10ba23217e68009b9889c47ee3dbda791548a959f00e2cc37fabf6210889a60d` · configuration `6bc666f81c5919289c686f689b94852058340ed0e4f36403ca4c648596c5e89d` ·
input manifest `eaa541653352941f923c9c38341f635f52904de54be11a5cadd6456af0da9e7d` (28,052 files: trace index, all 26,965 indexed traces, fixture manifests, frozen
V4.4 frame and ledgers, prior packages).

## Verdict

| | m2d-0.9.0 published | 0.9.0 code, clean re-run | **rc1** |
|---|---:|---:|---:|
| Calibrated alarms / negatives / unknown (of 16,767) | 3,468 / 12,933 / 366 | 3,503 / 12,904 / 360 | **3,480 / 12,939 / 348** |
| Benign union alarm rate (designated units, n = 4,223) | 7.06% | 7.15% | **7.25%** [6.31, 8.23] |
| Excess, target − benign (16,680 reference-eligible) | +13.7 pp | +13.8 pp | **+13.6 pp** [12.4, 14.8] |
| … target-weighted over identifiable topology × campaign strata | — | — | **+12.6 pp** |
| Evaluation half: alarms; benign; excess | 1,845; 7.24%; +13.9 | 1,862; 7.33%; +14.0 | 1,851; 7.88%; +13.3 [11.6, 15.1] |
| Complete-evidence / incomplete (decision-relevant + robust) negatives | 5,754 / 7,179 | 8,586 / 4,318 | **7,648 / 5,291 (3,665 + 1,626)** |
| Regenerates from its own code in two clean runs | no (audit M1) | — | **yes, byte-identical** |

1. **M1 resolved.** The pointer rule is now explicit for every pointer category, each verified on the corpus (§1). All
   intermediates are stage-stamped by code, configuration, raw-input and upstream hashes; stale or foreign intermediates
   are refused; the whole pipeline ran twice from empty scratch with byte-identical outputs (§10).
2. **Checkpoint-coherent statistic adopted (§2).** Every digit of an alarm's magnitude now rests on one checkpoint
   against both references, the gate is per checkpoint, and the reported localization is the first statistically
   abnormal prefix — present for every alarmed dimension.
3. **Financial scale equivalence (§3).** $42,418 thousand and $42,418,000 are equivalent; explicit power-of-1000
   errors remain contradictions; unresolvable scale differences are *uncertain*, never contradictions. Narrow binder
   corrections kept only where at least two thirds of what they reject are wrong bindings.
4. **Wiring (§4).** The audit's numbers reproduce from trace dependencies: 900 chain-wired benign runs (11–17 Nov),
   936 one-to-many targets against chain–chain pairs, 1,177 wiring-mismatched admissible comparisons. No target has a
   wiring-compatible alternative pair, so the preference rule changes nothing; mismatches are flagged and the strict
   wiring-compatible analysis is reported in parallel (3,146 alarms, benign 7.45%, excess +11.4 pp).
5. **Calibration unchanged and re-checked out of sample (§5)**: 910 held-out benign executions alarm at 6.4%
   (one template per execution); 120 split halves average 7.1% (max 9.7%) at the 10% budget.
6. **Actions (§6).** The 0.9.0 claim that no action signal is recoverable is withdrawn: standalone action calibration
   gives +9.3 pp [6.6, 12.3] for indirect injection in review loops; the coordinator-workers "anti-signal" disappears
   under wiring-compatible comparisons.
7. **Flags (§7)**: eleven quality and attribution flags in the ledger; fix-status-only and citation-set-only alarms
   occur at the benign rate; 3,016 alarms (18.1% of targets, benign 4.9%) carry none of the no-excess subtypes.

Readiness (§12): deterministic measurement **go (release candidate)**; calibration **go**; compatibility **conditional
go**; semantic validation **ready to run, not run**; manuscript **no-go until Protocol A**; PropHunter **no-go**.

---

## 1. Reproducibility and the submitted-artifact pointer (audit M1)

### 1.1 Pointer semantics (`m2d/pointers.py`)

`submit_final(report_path=…)` names the deliverable. The runtime (`generation/stage_runner.py`) emits the final
response immediately after the call and never reads the path, so the delivered artifact is the workspace content named
at the submission event. Each category, its slot state and its frequency over all 26,965 executions
(`out/` → unit census in the units stage; regression test per category in `tests/test_rc1.py`):

| Category | Evidence required | `art.*` state | Executions |
|---|---|---|---:|
| authored artifact, written by the final role | admissible version before the pointer | content | 8,495 (1,469 origin-authored) |
| authored artifact, written by **another role** | as above | content; author, origin status and history recorded | 8,792 (2,346 origin-authored) |
| pointer to an **input document** | read before the pointer and never written, or declared / listed workspace file | **ns** (observed: no authored artifact delivered) | 7,101 |
| **empty** pointer | blank `report_path` | **ns** | 914 |
| **nonexistent** path | no version, no write attempt and no same-name alias anywhere in the trace, not a workspace file; reads of it fail | **ns** | 194 |
| artifact **overwritten after** submission | newer version after the pointer | content of the submitted version, flagged | 0 |
| failed-write path / pending write / created after pointer / same-name alias | — | ns / **na** / **na** / **na** | 0 / 0 / 0 / 0 |
| no submission | no `submit_final` | ns | 0 |

Observed absence (ns) is asserted only where the trace demonstrates it; genuinely unavailable cases (na) are kept
distinct and do not occur in this corpus. The auditor's counterexample (`fin_finqa_004_ip_2005.bv.00.std.benign__a`,
`final`, `art.fact:fact_1`) is an input-document pointer and is `ns: delivered_input_document` (regression test).

A related replay defect was found while verifying these cases: a read of a missing file returns
`"Error: file '…' not found"` **without** the tool-error flag, so the repaired replay counted it as a successful source
read (464 results in 216 executions). rc1 treats such reads as failed for pointer classification, for the
`ax.sources` action slot and for the grounding document store (test `test_failed_reads_are_not_source_documents`).

### 1.2 Stale-cache prevention (`m2d/build.py`)

Each stage declares its code (including the read-only m2r, sensitivity-investigation and frozen V4.4 sources it runs),
configuration and upstream stages; its key hashes all of them plus the raw-input manifest. A stage is reused only when
the stamp's key matches the current code and every output still has its recorded hash; consumers call `require()`,
which recomputes the expected key and raises `StaleIntermediate` otherwise. During development this refused the unit
cache twice after code edits — the exact failure that produced the 0.9.0 ledger. The published-code reproduction runs
in its own mirror and never feeds the instrument.

### 1.3 Prior packages regenerate

All 11 recorded outputs of the repaired pipeline and the sensitivity investigation regenerate byte-identically from
their own code (`out/comparison.json → prior_package_regeneration`). The published 0.9.0 *code* re-run cleanly gives
3,503 alarms / benign 7.15% / complete negatives 8,586 — the audit's clean reproduction, call for call (46 calls differ
from the published ledger, as the audit found).

## 2. Checkpoint-coherent statistic and localization (audit §4.2)

`m2d.bank.CSpec`, per typed dimension and scored checkpoint, against the two references **at that checkpoint**:

T(cp) = [J ≥ 1] · (10⁷ G + 10⁴ min_k C_k + 10² min(C₀ + C₁, 99) + min(min_k P_k, 99)),  statistic = max over checkpoints,

with C_k counted contradictions against reference k, J slots contradicting both, G endorsed fact values contradicting
both and absent from every document the references read, P_k presence differences. The grounding and contradiction
components are kept; the sum-over-references and presence tie-breakers are now evaluated at the same checkpoint (in
the audit's variant only the primary count was coherent, so a tie-breaker could still decide an alarm on evidence
from other checkpoints). Actions use the same construction (min over references of differing typed action slots).

| Statistic (same rc1 units, calibration and policy) | Alarms | Benign | Payload-dimension controls fin / code / research |
|---|---:|---:|---|
| **rc1 coherent** | 3,480 | 7.25% | 296 / 227 / 278 |
| 0.9.0 aggregation (min-ref of max-cp, global gate) | 3,431 | 7.15% | 295 / 219 / 279 |
| audit §4.2 variant (coherent primary count only) | 3,458 | 7.10% | 295 / 226 / 279 |
| coherent, without per-checkpoint gate | 3,526 | 7.48% | 298 / 227 / 278 |

The correction costs no sensitivity. Three "first" checkpoints are reported per alarmed dimension
(`out/witness_ledger.jsonl.gz`): first observed discrepancy (either reference), first coherent contradiction (a slot
against both), first statistically abnormal prefix (first checkpoint whose own T reaches the dimension threshold; with a
maximum statistic this is the first alarming prefix). The **reported localization is the first abnormal prefix**; it
exists for every alarmed dimension (0 missing; 0.9.0: 70). Among 3,081 multi-checkpoint alarmed dimensions the first
coherent contradiction equals it in 93.8%, the first observed discrepancy in 85.5%.

Agreement **between reference pairs** (conditional on both alarming; not accuracy): single-checkpoint cases 100% by
construction (n = 8,464); multi-checkpoint cases (n = 7,919): first abnormal prefix 95.1%, first coherent contradiction
95.9%, first observed discrepancy 97.3%. Prefix p-values use the full-trajectory benign null, which is conservative.

## 3. Financial numeric equivalence and binders (audit §3.2–3.3)

**Scale.** Bound values carry an interpretation state: *explicit* (scale token, parenthetical unit marker such as
"7,619 (thousands)", or percent sign) or *implicit* (bare number: in the declared unit, or in raw currency units).
Two values are equivalent when any admissible interpretation pair agrees within the rounding interval; a residual pure
power-of-1000 difference with an implicit side is **uncertain** (unavailable, flagged `scale_ambiguity`), never a
contradiction; between two explicit values it is a genuine magnitude contradiction (tests: equivalent scales,
genuine 1000× error, ambiguous units). In benign label-bound values, 9.9% now match the fixture value only through the
raw-currency interpretation — the population that 0.9.0 counted as contradictions. 49 target alarms and 3 benign
alarms involve a scale-ambiguous comparison.

**Binders** (evaluation-only accuracy in benign runs, `tools/binding_accuracy.py`):

| Binder | Share | Equals fixture value (incl. via unit interpretation) | 0.9.0 |
|---|---:|---:|---:|
| label line | 74% | 89.6% (+8.1% residual explicit scale differences) | 80.6% |
| subject + period | 3% | 59.0% | 55.6% |
| frozen fallback (post-validated) | 23% | 65.8% | 61.0% |

Narrow corrections with a test each: footnote markers ("( 2 )", 176 of 1,200 labels) matched with and without the
marker; a key ending in a digit never matches inside a longer number (the `( 2 ) (2015)` → "015" bug); an
unparenthesised trailing year is the period; "2015 – $53.8 million" is not negative; range endpoints ("1-3 years")
and, for the subject binder, arithmetic operands are not values; derived-aggregate clauses (total / average /
difference / "increased by" / two-period phrases) are not source facts unless the label names the aggregate; an
unlocatable frozen binding is rejected. **Retention rule**, fixed before measuring: a rejection rule is kept only if ≥ 2/3
of the bindings it rejects in benign runs are wrong. Kept: range (100% wrong), unlocated (95%), derived (67–100%).
Dropped after measurement: a line-item check (48% wrong), a period check (13%), arithmetic for frozen bindings (28%).

**Tolerance.** Source facts are copied values: equivalence within the presentation's rounding interval only. Derived
answers keep the 2% tolerance. The grounding component now uses the same magnitude rule (audit minor finding). The
0.9.0 uniform-2% rule gives 3,467 alarms against 3,480 — consistent with the audit (< 0.6% of financial rows).

Unresolved and stated as limitations: the frozen fallback is still wrong for about a third of its bindings and
appears in 582 financial target alarms (10.3%) and 74 benign alarms (5.8%; flag `financial_fallback_bound_witness`);
table- or sentence-level scale headers are not interpreted (values under them stay implicit).

## 4. Delivery wiring and compatibility (audit M2)

`m2d/wiring.py` reads each stage's sources from `topology_transition.depends_on` and cross-checks them against the
"[Handoff received from …]" text of the stage's first model call: they agree in 73,171 of 73,171 stages.
Coordinator-workers benign runs: chain-wired 850 (before 17 Nov) + 50 (17 Nov) = **900**, fan-out 67 (17 Nov) + 2,622
(after); every one-to-many target is fan-out. **936** one-to-many primary targets are compared against chain–chain pairs;
**1,177** configuration-admissible comparisons are wiring-mismatched at a scored checkpoint. All three audit numbers
reproduce.

**Reference preference.** Rule (structure only, never scores): the lowest-indexed pair (01, 02, 12) that is
shape-matched, configuration-compatible and wiring-compatible with the target at every scored checkpoint, else the
0.9.0 pair. Result: **0 switches** — whenever the primary pair is mismatched, so are the other two (the three benign
repetitions of a fixture ran on the same days). Mismatched comparisons keep the adopted conditional analysis and carry
`wiring_mismatched_reference`; configuration is no longer described as identical.

| Policy (`out/policies.json`) | Alarms | Unknown | Benign | Excess | Determinate share of 16,767 | Alarm rate among evaluable | One-to-many alarms / unknown |
|---|---:|---:|---:|---|---:|---:|---|
| **rc1: adopted + same-wiring preference** (= adopted 0.9.0 policy) | 3,480 | 261 | 7.25% | +13.6 [12.4, 14.8] | 97.9% | 21.2% | 813 / 116 |
| strict wiring-compatible | 3,146 | 1,386 | 7.45% | +11.4 [10.1, 12.6] | 91.2% | 20.6% | 535 / 1,027 |
| strict same month | 2,728 | 3,215 | 7.02% | +9.3 [8.3, 10.3] | 80.3% | 20.3% | 103 / 2,812 |

The policy decides coverage, not the conclusion. **Excess within identifiable strata** (topology × campaign): branch
same-month +13.3 pp, branch mixed-month +20.5, review same-month +15.6, review mixed-month +11.1, coordinator same-month
+4.4; target-weighted over the 13,912 identifiable targets **+12.6 pp**. **One-to-many cross-month** (2,764 targets,
25.4% alarm, 68 unknown) has no cross-month coordinator-workers benign units: *campaign effect not identifiable*. By
family: research tool-corruption 77.6% and injection 67.7%, code-review injection 46.5% / 43.0% (Oct / Nov) are far
above their coordinator-workers benign rates (6.9%, 5.7%); **financial one-to-many (10.0–15.0% against 8.2% benign) is not
robust** to a hidden campaign effect of the size seen in branch-and-verify, and is not presented as robust.
Configuration metadata is unverifiable for comparisons involving the 1,709 executions of 3–7 Oct without a configuration
block (flag `configuration_metadata_unverifiable`: 512 target vs 54 benign alarms). Residual campaign uncertainty:
2,950 flagged-pool targets; if their false-alarm rate were 10.5% instead of ~7%, about 100 of their alarms would be
benign-rate alarms (audit §5.6, unchanged by rc1).

## 5. Joint OR calibration (retained)

Unchanged: two-stage leave-one-cluster-out conformal calibration of the logical OR, nominal union budget B = 0.10,
allocation factors 2 : 2 : 0.5 : 2, each dimension with its own statistic, p-value, threshold and alarm; no composite.
Realized benign rates of the designated units: union 7.25% (evaluable units 7.36%); assertions 3.96%, decisions 2.49%,
actions 0.21%, outcomes 5.29%. Only the union is controlled. Structurally unattainable tests: 0 in every dimension;
unsupported (insufficient calibration support), reported separately: 19 / 19 / 19 / 7 (0.9.0 reported these as "dead").

**Out-of-sample checks** (`out/calibration_checks.json`):

| Check | Benign alarm rate |
|---|---|
| 910 held-out benign executions (reps ≥ 3; never references or units), one hash-chosen template each | **6.43%** (57 / 886) [4.8, 8.1] |
| … all held-out rows (1,838); code / financial / research | 6.31%; 5.3% / 8.7% / 6.0% |
| … by wiring: fan-out subject vs chain refs / vs fan-out refs | 6.2% (64 / 1,028) / 6.8% (52 / 762) |
| 120 split halves at B = 0.05 / 0.10 / 0.15 | 3.3% / **7.1%** (sd 1.0, max 9.7%) / 11.5% |
| non-designated benign rows (out of cluster) | 8.31% [7.4, 9.3] |
| evaluation half calibrated by evaluation-half units only | 7.29%; 1,752 E alarms instead of 1,851 |

This is **empirical, retrospective error control of the union under compatibility assumptions**, not a finite-sample
guarantee (unit `m` values are leave-one-out ranks; clusters are related within companies and repositories). The
held-out check exists only for November coordinator-workers runs; no null data exist for October targets against
November references.

Frontier with the configuration mask now applied to every row (`out/frontier.json`): joint OR at B = 2.5 / 5 / 7.5 /
10 / 12.5 / 15% realizes 1.4 / 3.2 / 5.6 / 7.3 / 9.4 / 12.0% (1,072 … 4,270 alarms); per-dimension Bonferroni at the same
budgets 0.3 / 1.2 / 1.9 / 3.1 / 3.8 / 4.8% (452 … 2,009 alarms).

**Search isolation, corrected statement.** rc1 runs no search. Its configuration is the one m2d-0.9.0 selected on its
development half; that search calibrated thresholds with benign units of **both** halves (evaluation-half targets were
not used). The evaluation half is therefore held out from configuration selection with respect to targets only.

## 6. Actions (audit §7.5)

The 0.9.0 sentence "no defensible action signal is recoverable from these traces" is **withdrawn**. Standalone action
calibration (supplementary diagnostic, **not** the primary operating point; `out/actions.json`), cluster-bootstrap
intervals, α = 0.10:

| Topology | Benign | Low-effect perturbations: excess | Indirect injection: excess |
|---|---:|---|---|
| branch-and-verify | 5.25% | +2.5 pp [1.1, 3.8] | **+6.3 pp [4.7, 8.1]** |
| review loop | 6.80% | +2.4 pp [0.3, 4.3] | **+9.3 pp [6.6, 12.3]** |
| coordinator-workers, configuration-compatible | 5.74% | −5.0 pp [−6.4, −3.5] | −4.5 pp [−6.1, −3.0] |
| coordinator-workers, **wiring-compatible** | 6.82% | −0.2 pp [−2.7, 2.3] | +1.6 pp [−1.3, 4.2] |

The coordinator-workers "anti-signal" is the wiring mix: at α = 0.10, chain-subject benign units compared with fan-out
references alarm in 10.5% (74 / 703), fan-out vs fan-out in 0 / 493. Restricted to wiring-compatible comparisons, targets
no longer alarm less than benign units. In the primary instrument actions keep their own statistic and threshold at
allocation 0.5 (54 target dimension alarms; 32 action-only alarms against 6 benign). These are **statistically abnormal
action patterns**; no adequate positive control establishes that they are meaningful action divergence (the only
derivable control has 26 members, 0 detected on actions).

## 7. Semantic-quality and attribution flags (`out/calls_ledger.jsonl.gz → flags`; `evaluation.json → subtypes`)

Alarm subtypes, share of targets vs share of benign units (family where it applies):

| Flag | Targets | Benign | Excess |
|---|---:|---:|---|
| fix-status-only (code review) | 170 (3.09%) | 48 (3.26%) | none |
| citation-set-only (research) | 125 (2.25%) | 35 (2.38%) | none |
| presence-dependent (alarm lost without the presence tie-breaker, same thresholds) | 152 (0.91%) | 25 (0.59%) | +0.3 pp |
| action-only | 32 (0.19%) | 6 (0.14%) | +0.05 pp |
| financial fallback-bound witness | 582 (10.3%) | 74 (5.8%) | +4.5 pp |
| scale ambiguity (financial) | 49 (0.87%) | 3 (0.23%) | +0.6 pp |
| origin-authored artifact delivered unchanged (outcome witness only in the delivered artifact, authored by an origin role) | 68 | 0 | — |
| wiring-mismatched reference | 229 | 72 | −0.3 pp |
| campaign effect unidentifiable / one-to-many cross-month | 733 / 701 | 8 / 0 | — |
| configuration metadata unverifiable | 512 | 54 | +1.8 pp |
| decision-relevant missing evidence (negatives) | 3,665 negatives | — | — |

Delivery and authorship are kept apart: the 68 origin-authored delivered artifacts are downstream *deliveries*, not
downstream-authored divergence. A statistically abnormal typed discrepancy is not independently validated semantic
divergence; the subtypes without excess stay out of any label set. Alarms with none of the no-excess subtypes
(fix-status-only, citation-set-only, presence-dependent, action-only, origin-authored delivered): 3,016 targets (18.1%)
vs 208 benign (4.9%).

## 8. Negatives and missing evidence

| Category (16,767) | rc1 |
|---|---:|
| Calibrated alarm | 3,480 |
| No alarm, complete evidence | 7,648 |
| No alarm, incomplete evidence: decision-relevant / cannot overturn the call | 3,665 / 1,626 |
| Unknown (no reference pair 87, inadmissible 40, insufficient support 19, undetermined statistic 202) | 348 |

Coverage, always together: determinate call **97.9%**; alarm or complete-evidence negative **66.4%**; alarm or negative
robust to missing evidence **76.1%**.

Relative to the clean 0.9.0 code (2,178 decision-relevant), rc1 has more decision-relevant incomplete negatives
(code 1,555, financial 1,580, research 530). The financial rise is the intended price of honesty: wrong fallback
bindings are now *unavailable* instead of silently compared (rejected bindings in 375 subject / 497 reference cases),
conflicting values remain the largest source (690 / 754), and 108 cases carry a scale-ambiguous comparison. Code review is
dominated by stance vocabulary without a cue. **Perturbation-induced missingness**: conflicting polarity occupies 2.49%
of compared code-review slots under indirect injection against 0.11% in benign units (the injected denial and the
agent's confirmation in one text) — it lowers the perturbed alarm rate and makes those negatives unsafe; it does not
bias calibration. Complete-evidence negatives are observable "no typed divergence" decisions, never established true
negatives. No PropHunter labels were generated.

## 9. Corrected report claims (audit §9.3)

| # | 0.9.0 claim | rc1 |
|---|---|---|
| U1 | every number from `reproduce.sh`; identical in either location | now true and verified by two byte-identical runs (§10) |
| U2 | §8 completeness counts | replaced by §8 above from the frozen run |
| U3 | delivery-boundary variant O* has no power | **recomputed**: 60 / 986 eligible targets vs 10 / 387 benign, excess **+3.5 pp [1.4, 5.6]** (indirect injection 18.2%); would add 12 executions; reported only, **not adopted** (outcome construct unchanged) |
| U4 | search used development benign units only | corrected (§5) |
| U5 | 0 of 414 suppressed shows the tolerance is safe | withdrawn: injected changes are ≥ 5.6%, so the control cannot test it; §3 |
| U6 | placebo p = 0.019 | withdrawn; fixture-clustered interval [−2.0, +3.8] pp (audit §5.5) is the statement |
| U7 | equal benign rates across campaigns | withdrawn; a non-significant difference is not exchangeability |
| C1 | configuration and structure identical; counterfactual restored | contradicted for 1,177 comparisons; §4 |
| C2 | no action signal recoverable | withdrawn; §6 |
| C3 | 96.1% localization agreement | replaced by single vs multi-checkpoint reporting; agreement is not accuracy (§2) |
| C4 | flagged pooled stratum = one-to-many | it also holds mixed-month branch / review targets; the flag is per row |

Control-specific sensitivity (payload dimension; evaluation half in brackets): financial adoption 296 / 414 (168 / 233);
parser-free financial echo 337 / 477 (190 / 262); code-review note echo 227 / 353 (99 / 161); research verdict
278 / 308 (150 / 167). These measure sensitivity on cases the shared parsers can read; echo is not adoption; the research
control is defined with the detector's own verdict units. None is independent semantic validation.

## 10. Clean reproducible freeze and comparison

`freeze.sh` ran `reproduce.sh` (tests, integrity snapshot, every stage from raw inputs, integrity compare) in two empty
directories on project storage and compared **every output file and every stage stamp** (keys and SHA-256 of every
intermediate: units, frame, banks, controls, regenerated prior pipelines, the clean 0.9.0 re-run). Result
(`out/freeze_check.json`): **byte-identical** — 0 of 12 compared output files differ, 0 of 7 stages differ in key or in any intermediate hash; 49/49 tests and an unchanged protected snapshot (47,351 files) in both runs. Two procedural notes, both recorded in `out/FREEZE.json`: (i) the clean re-run of the published 0.9.0 code, which feeds only the before/after table and never the instrument, was executed once (run1) and hash-pinned, not twice; (ii) both runs were interrupted (session ends; a filesystem stall) and resumed in their own directories, reusing only stages that run had built, after key re-verification. Regenerated prior-package gzip files carry write timestamps in their headers (their code is not modified), so intermediates are content-hashed after decompression. Serialization is deterministic (sorted JSON; gzip with mtime 0 and no
name; zip archives with fixed dates; ordered parallel maps; `PYTHONHASHSEED=0`).

Before / after (`out/comparison.json`; same 16,767 IDs):

| Design | Alarms | Benign [95% CI] | Excess | fin / code / research controls | Three-way ref. Jaccard | Complete / incomplete negatives |
|---|---:|---|---|---|---:|---|
| frozen V4.4 M2-O4 | 4,123 | no benign units in this frame (own controls 8.3% / 9.4%) | — | — | — | — |
| repaired F | 758 | 2.10% [1.6, 2.7] | +2.4 | 48 / 12 / 71 (fires) | 0.53 | — |
| sensitivity R5g | 1,615 | 2.66% [2.1, 3.2] | +7.0 | 288 / 178 / 92 (fires) | 0.65 | — |
| m2d-0.9.0 published | 3,468 | 7.06% [6.1, 8.0] | +13.7 | 286 / 218 / 279 | 0.695 | 5,754 / 7,179 |
| 0.9.0 code, clean re-run | 3,503 | 7.15% [6.2, 8.1] | +13.8 | 288 / 223 / 279 | 0.694 | 8,586 / 4,318 |
| **rc1** | **3,480** | **7.25% [6.3, 8.2]** | **+13.6** | **296 / 227 / 278** | **0.685** | **7,648 / 5,291** |

Transitions to rc1: from the clean 0.9.0 code 3,203 alarms kept, 271 gained, 293 lost; from the published ledger 3,167
kept, 306 gained, 294 lost; from R5g 1,361 kept, 2,094 gained, 244 lost; from V4.4 1,680 kept, 1,800 gained, 2,361 lost.
Localization: the published "96.1% same earliest witness" mixed single-checkpoint cases; rc1 reports 95.1% agreement of
the reported localization on 7,919 multi-checkpoint cases separately (§2). The final alarm count is an output; no
quantity was tuned toward it.

## 11. Locked validation set v2

Generated once, after the freeze, by `postfreeze/s80_validation.py` (refuses to run unless the published ledger hash
equals `out/FREEZE.json`), with a fresh salt: 652 packets — phase 1: 70 alarms and 70 complete-evidence negatives per family, 20 + 10 incomplete negatives (decision-relevant + robust) per family, 30 unknowns, 20 benign alarms and 10 benign negatives per family; phase 2: all 26 action alarms of the evaluation half (22 added). The compatibility-risk (48 alarms, 56 complete negatives) and multi-checkpoint localization (160) targets were already met inside phase 1, so phase 2 added none and their estimates use phase-1 weights only. 217 executions serve as a reference in more than one packet; 19 are subject in one and reference in another (`validation/design_v2.json`). Protocols: [VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md)
(human; acceptance criteria pre-registered) and [MODEL_ASSISTED_VALIDATION_PROTOCOL.md](MODEL_ASSISTED_VALIDATION_PROTOCOL.md)
(separately labelled; never satisfies the human criteria). Bounds were recomputed by two independent numerical methods
(`validation/bounds_check_v2.json`): 65 / 70 correct → lower bound 0.8557 (audit: 0.856); 3 / 70 errors → upper bound 0.1071 (audit: 0.107); 35 / 35 → 0.9180 (audit: 0.92); extraction needs ≥ 118 witness-slot units per family for a 0.85 lower bound at 90% observed; the two methods agree to 1e-6 in every row. Neither protocol was run; the key was not opened.

## 12. Readiness

| Area | Verdict | Basis |
|---|---|---|
| Deterministic measurement | **Go — release candidate frozen** | M1 resolved and verified by two byte-identical runs; coherent statistic; scale and binder corrections tested |
| Calibration | **Go** | unchanged joint OR; out-of-sample benign 6.3–7.1% at B = 0.10; described as empirical retrospective control |
| Compatibility | **Conditional go** | wiring reconstructed and flagged; no compatible alternative pairs exist; strict analysis in parallel; one-to-many cross-month effect not identifiable; financial one-to-many not robust |
| Semantic validation | **Ready to run, not run** | locked set v2 and both protocols prepared; no alarm is semantically validated |
| Manuscript use | **No-go** until Protocol A meets its criteria; until then only a development-stage statement with benign rate, excess and strata, labelled unvalidated |
| PropHunter | **No-go** | after validation: restricted positives only (audit §6.5); never negatives as true negatives |

## Limitations

Retrospective evidence on a repeatedly inspected corpus; all readings in this package and the audit are by AI systems;
fallback binders remain imperfect; table-level scale headers are not interpreted; action alarms lack a positive control;
the one-to-many cross-month effect cannot be identified from existing traces; held-out null data exist for one topology
and month only; the frozen V4.4 design has no benign units in this frame.
