# Resolution of the acceptance-audit findings (m2d-0.9.0 → m2d-1.0.0-rc1)

Audit: `../independent_m2d_acceptance_audit_20261201/REPORT.md` §9.3–9.4. Status vocabulary:
**Corrected and verified** (code changed, test or frozen output demonstrates it) · **Mitigated with evidence** (risk
reduced and quantified, not removed) · **Retained as explicit limitation** · **Unresolved and blocking**.
Section numbers refer to this package's [REPORT.md](REPORT.md).

## Major

| # | Finding | Status | What was done; where verified |
|---|---|---|---|
| M1 | Published ledgers are not the output of the published code (stale unit cache; pointer rule) | **Corrected and verified** | Every pointer category defined and verified on the corpus (`m2d/pointers.py`; REPORT §1.1); auditor's counterexample is a regression test; content-addressed stage cache refuses stale intermediates (`m2d/build.py`, `test_build_cache_refuses_stale_intermediates`); two full runs from empty scratch byte-identical (`out/freeze_check.json`, `out/FREEZE.json`); the clean re-run of the published code is reproduced exactly (3,503 alarms) and kept apart from the instrument |
| M2 | Compatibility audit blind to delivery wiring and `propagation_mode` | **Corrected and verified** (audit, flags, parallel analysis); **mitigated** (residual) | Wiring from `depends_on`, cross-checked 73,171/73,171 against delivered text (`m2d/wiring.py`); 900 chain benign runs, the 17 Nov change, 936 one-to-many targets on chain pairs and 1,177 mismatched comparisons reproduced; score-independent same-wiring preference implemented (0 switches possible); `wiring_mismatched_reference` flag; strict wiring-compatible and strict same-month analyses in parallel (`out/policies.json`); "identical configuration" withdrawn. Residual: mismatched comparisons cannot be repaired from existing traces |
| M3 | Validation set drawn from the stale ledger; protocol incomplete | **Corrected and verified** | New set v2 drawn only after the freeze from the frozen ledger (hash-checked), fresh salt, both references, full untruncated evidence, raw-text pass before typed-unit pass, primary strata before special strata with stated inclusion probabilities and weights, cluster-aware uncertainty, repeated-reference census, ≥ 70 alarms and ≥ 70 complete negatives per family, pre-registered acceptance criteria, bounds verified by two methods (`validation/`, VALIDATION_PROTOCOL.md). Not run |
| M4 | Two conclusions contradicted (no action signal; counterfactual restored) | **Corrected and verified** | Both withdrawn; topology-specific action results reproduced and extended with the wiring-compatible null (REPORT §6); compatibility statement replaced by the measured wiring table (§4) |

## Moderate

| # | Finding | Status | Evidence |
|---|---|---|---|
| Mo1 | Scale-only differences counted as contradictions; fallback binders unreliable | Scale: **corrected and verified** (interpretation state; uncertain instead of contradiction; explicit 1000× errors kept; 7 financial tests). Binders: **mitigated with evidence** (narrow corrections kept only where ≥ 2/3 of rejections are wrong; frozen fallback 61.0% → 65.8% correct in benign runs); remaining fallback unreliability **retained as limitation** and flagged per alarm (`financial_fallback_bound_witness`) |
| Mo2 | Perturbation-induced missingness (code-review injection); incomplete negatives are not semantic negatives | **Retained as explicit limitation**, quantified (conflicting polarity 2.49% vs 0.11% of slots; decision-relevant vs robust incomplete negatives; reason census; three coverage measures) |
| Mo3 | Action null contaminated in coordinator-workers; action test without power at its allocation | **Mitigated with evidence**: contamination demonstrated and removed in the wiring-compatible standalone analysis; allocation 0.5 kept by design (no increase to raise counts); standalone calibration reported as supplementary only |
| Mo4 | One-to-many cross-month effect unidentifiable; financial one-to-many not robust; pooled excess should be stratified | **Retained as explicit limitation** (not identifiable from existing traces); **corrected** in reporting: stratified excess +12.6 pp over identifiable strata, one-to-many cross-month on its own line, financial one-to-many explicitly not robust |
| Mo5 | Residual cross-month gap in branch-and-verify; mixed-month targets in same-month-dominated pools | **Retained as explicit limitation**; per-row `campaign_effect_unidentifiable` flag (not only one-to-many) |
| Mo6 | Localization: three notions disagree; adopt checkpoint-coherent statistic | **Corrected and verified**: coherent statistic adopted; three notions reported per alarmed dimension; reported localization = first abnormal prefix, present for 100% of alarmed dimensions; single- and multi-checkpoint agreement reported separately |
| Mo7 | No formal guarantee; published benign rate in-sample | **Retained as explicit limitation** with out-of-sample checks repeated (held-out 910 executions 6.4%, split halves 7.1%, non-designated 8.3%, E-only 7.3%) |
| Mo8 | Controls are not independent validation | **Retained as explicit limitation**; parser-free financial echo control added; wording restricted (echo ≠ adoption; research control circular) |
| Mo9 | ~330 alarms of no-excess subtypes | **Corrected and verified** (flags in ledger, subtype rates with benign comparison; fix-status-only and citation-set-only confirmed at the benign rate) |

## Minor

| Finding | Status | Evidence |
|---|---|---|
| Evaluation-half benign units calibrated the development search | **Corrected** (claim corrected; rc1 runs no search) | REPORT §5 |
| "2,161 unverifiable" included 20 structurally inadmissible comparisons | **Corrected and verified** | per-row `configuration_metadata_unverifiable` flag; inadmissible rows are `unknown` with their own reason |
| Per-dimension frontier rows without the admissibility mask | **Corrected and verified** | `out/frontier.json` applies the mask to every row |
| Grounding component ignored the tolerance | **Corrected and verified** | same magnitude rule (`design.rc1_specs`, test `test_source_fact_and_derived_answer_tolerances`) |
| 62 outcome alarms on origin-authored delivered artifacts | **Corrected and verified** | `origin_authored_artifact_delivered` flag (68 in rc1), delivery kept separate from authorship |
| Weak-denial pattern matched imperative to-do text | **Corrected and verified** | `code._weak_denial`, test `test_weak_denial_in_imperative_frame_is_not_a_stance` |
| Excess denominator 16,680, not 16,767 | **Corrected** | both denominators and the evaluable denominator reported (`evaluation.json → headline.denominators`) |
| `dead_tests` counted unsupported rows | **Corrected and verified** | `evaluation.json → tests`: unsupported vs structurally unattainable (0) |
| Stage-1 pools mix campaigns | **Retained as explicit limitation** | unchanged by design (stage 2 is campaign-specific where identifiable) |

## Unsupported and contradicted claims (§9.3)

U1–U7 and C1–C4: all corrected or withdrawn — see REPORT §9 (U3: the delivery-boundary variant was recomputed and has
an excess of +3.5 pp; it is reported, not adopted).

## Additional defect found while verifying M1

Reads of missing files are returned as text ("Error: file … not found") without the tool-error flag and were treated
as successful source reads by the repaired replay (464 results, 216 executions). **Corrected and verified** in rc1's
evidence layer (pointer classification, `ax.sources`, grounding document store); test
`test_failed_reads_are_not_source_documents`.

## Unresolved and blocking

None for the release candidate. **Blocking for manuscript use and PropHunter:** semantic validation (Protocol A) has
not been run.
