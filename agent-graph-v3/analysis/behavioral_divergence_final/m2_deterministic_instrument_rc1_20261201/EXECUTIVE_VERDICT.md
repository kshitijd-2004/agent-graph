# Executive verdict — m2d-1.0.0-rc1

1 December 2026. Full evidence: [REPORT.md](REPORT.md); finding-by-finding status:
[AUDIT_FINDING_RESOLUTION.md](AUDIT_FINDING_RESOLUTION.md). Offline, CPU only, existing traces only; nothing prior was
modified; no sealed key was read; no commits. **No human validation exists for any number below.**

## Verdict

**The corrected instrument is frozen as a reproducible release candidate and is ready for locked validation.** All
four major audit findings are corrected; no architectural change was made and no parameter was searched.

| Area | Verdict |
|---|---|
| Deterministic measurement | **Go — release candidate frozen** (two byte-identical runs from empty scratch) |
| Calibration | **Go** — joint OR, B = 0.10, factors 2 : 2 : 0.5 : 2 unchanged; empirical retrospective control only |
| Compatibility | **Conditional go** — wiring flagged, strict analysis in parallel; one-to-many cross-month effect not identifiable |
| Semantic validation | **Ready to run, not run** — locked set v2 and both protocols prepared |
| Manuscript use | **No-go** until Protocol A (human) meets its pre-registered criteria |
| PropHunter | **No-go** — afterwards restricted positives only, never negatives as true negatives |

## Headline (frozen run; 16,767 eligible executions)

- **3,480 calibrated alarms**, 12,939 negatives, 348 unknown. Benign union rate **7.25%** [6.3, 8.2]; excess
  **+13.6 pp** [12.4, 14.8]; **+12.6 pp** over identifiable topology × campaign strata. Evaluation half: 1,851 alarms,
  benign 7.88%, excess +13.3 pp.
- Out of sample: 910 never-used benign executions alarm at **6.4%**; 120 split halves average **7.1%** (max 9.7%).
- Negatives: 7,648 complete-evidence, 5,291 incomplete (3,665 decision-relevant). Coverage 97.9% determinate / 66.4%
  alarm or complete negative / 76.1% robust to missing evidence — always quoted together.

## What changed

1. **Reproducibility (M1).** Explicit pointer semantics for every category, verified on the corpus (input-document and
   empty pointers = observed absence; no genuinely unavailable pointer occurs). Content-addressed stage cache refuses any
   intermediate not built by the current code. The published 0.9.0 code, re-run cleanly, gives exactly the audit's
   3,503 alarms.
2. **Checkpoint-coherent statistic.** Magnitude, witness and localization refer to one checkpoint against both
   references; localization = first statistically abnormal prefix, present for every alarmed dimension. No sensitivity
   cost (3,431 → 3,480 on the same units).
3. **Financial units.** Equivalent scales agree, explicit 1000× errors stay contradictions, unresolvable scale is
   *uncertain*. Binder fixes kept only where ≥ 2/3 of rejected bindings are wrong.
4. **Wiring (M2).** 900 chain-wired benign runs, 936 one-to-many targets on chain pairs, 1,177 mismatched comparisons —
   reproduced from trace dependencies. No compatible alternative reference pair exists, so mismatches are flagged; the
   strict wiring-compatible analysis gives 3,146 alarms, benign 7.45%, excess +11.4 pp.
5. **Actions (M4).** "No action signal" withdrawn: indirect injection +9.3 pp in review loops, +6.3 pp in
   branch-and-verify (standalone, supplementary). The coordinator-workers anti-signal was the wiring mix.
6. **Flags.** Eleven ledger flags; fix-status-only and citation-set-only alarms occur at the benign rate; financial
   alarms on fallback-bound values are flagged (582).
7. **Validation set v2 (M3)** drawn after the freeze with fresh salt and the audit's design corrections.

## Still true and stated

Financial one-to-many excess is not robust to a hidden campaign effect; fallback binders remain imperfect; code-review
injection creates its own missing evidence; action alarms are statistically abnormal patterns without a positive
control; nothing is validated until Protocol A is run.
