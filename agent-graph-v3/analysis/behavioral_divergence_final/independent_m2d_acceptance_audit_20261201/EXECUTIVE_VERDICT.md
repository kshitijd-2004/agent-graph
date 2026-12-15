# Executive verdict — independent acceptance audit of deterministic M2 (m2d-0.9.0)

1 December 2026. Full evidence: [REPORT.md](REPORT.md). Offline, CPU only, existing traces only. Nothing
protected was modified; the sealed validation key was never opened; no packet was adjudicated; no commits.
**No human validation exists for any number below.**

## Verdict

**The instrument is scientifically defensible enough to go to locked validation — but not with the ledger and
packets as they stand.** It must first be re-frozen from one clean run, and the validation set regenerated from
that run. Nothing found invalidates the architecture or the central claim. No redesign is needed.

| # | Subject | Decision |
|---|---|---|
| 1 | Deterministic M2 measurement architecture | **Go, conditional** on the re-freeze and the listed corrections |
| 2 | Joint OR calibration procedure | **Go** |
| 3 | Campaign compatibility policy | **Conditional go** — report strata separately; stop calling the configuration identical |
| 4 | Locked semantic validation | **No-go as locked; go after regeneration** |
| 5 | Eventual manuscript use | **No-go now**; path defined in REPORT §9.5 |
| 6 | PropHunter label generation | **No-go now**; restricted positives only after validation, never negatives |

## What was verified

- Every headline number follows from the published units. An engine written for this audit reproduces the ledger
  with **zero mismatches** in 62,840 dimension entries: 3,468 alarms / 12,933 negatives / 366 unknown; benign
  298 / 4,223 = 7.06%; excess +13.7 pp; evaluation-half results; all three control counts; zero unattainable
  tests; stability and localization statistics; the four categories.
- The allocation factors 2 : 2 : 0.5 : 2 scale thresholds only. The call is a logical OR. There is no composite.
- No label, payload, perturbation identity, evaluation field or fixture ground truth can reach a scored unit
  (377 of 377 scored checkpoints unchanged under scrambling). Evidence is prefix-bounded (684 of 684).
- Benign error control holds where it can be tested out of sample: 7.5% on repeated split halves, 7.9% on
  non-designated benign rows, and **6.3–6.7% on 910 held-out benign executions never used before** (budget 10%).
- Every alarmed dimension has a slot that contradicts both references at one checkpoint.

## Major findings (correct before manuscript use)

1. **The published ledgers are not the output of the published code.** A clean run regenerates 1 of 12 output
   files. One rule in `m2d/units.py:104–114` (artifact slots behind an empty or input-document pointer:
   unavailable in the cache, not stated in the code) explains the entire gap. Alarms barely move (3,468 → 3,503;
   benign 7.06% → 7.15%). Evidence-completeness numbers do: complete-evidence negatives 5,754 → 8,586;
   decision-relevant incomplete negatives 5,673 → 2,178. The validation strata move with them.
2. **The compatibility audit compared role schedules, not what each role receives.** On 17 November the
   orchestrator's delivery wiring changed. 900 of 3,589 November coordinator-workers benign runs are
   chain-wired; every one-to-many target is fan-out; 936 one-to-many targets (27%) are compared against chain
   reference pairs. This does not inflate typed-dimension alarms (chain comparisons alarm less), and the alarm
   rate among evaluable targets is stable across policies (20.4–21.9%). But "identical configuration" and
   "restores the counterfactual" are contradicted for those comparisons.
3. **The 647 packets must be regenerated and the protocol completed**: no acceptance criteria, sampling weights
   that do not match the draw order, detector units shown next to the text, 11% of packets truncated, reviewers
   undefined, n = 35 too small for the claims intended.
4. **Two conclusions must be withdrawn.** The action dimension does carry signal: under its own calibration,
   indirect injection gives +10.6 pp [7.7, 13.6] in review loops and +3.5 pp [2.0, 5.1] in branch-and-verify. Its
   pooled zero comes from a 0.5 weight and from a coordinator-workers benign null contaminated by the wiring mix
   (targets alarm *less* than benign units there: −3.8 pp [−5.1, −2.6]).

## Limitations to state explicitly (moderate)

- The benign rate of 7.06% is an in-sample leave-one-out figure. No finite-sample guarantee exists.
- For October one-to-many targets against November references the campaign effect cannot be identified. Research
  and code-review injection effects are far too large to be explained by it; the financial one-to-many excess
  (−0.8 to +6.2 pp) is not. Stratified over identifiable strata the excess is +12.9 pp, not +13.7.
- The placebo test weakens with fixture clustering (p 0.020 → 0.037; interval up to +3.8 pp).
- Financial extraction: label binding is accurate; the fallback binders are wrong 25–38% of the time; pure
  power-of-1000 differences are counted as contradictions (96 target alarms). In a development-half reading, 15 of
  17 fact-only financial witnesses were extraction artifacts and both exceptions were real payload adoptions.
- Code-review injection creates its own missing evidence (conflicting polarity 2.27% of slots vs 0.09% benign).
- About 330 alarms are of subtypes with no excess over benign (fix status only, citation set only, scale only,
  presence tie-break).
- Localization agreement is 91.8%, not 96.1%, once single-checkpoint cases are removed, and it is agreement
  between reference pairs, not accuracy.
- The research control is circular with the detector's own units; code echo is not adoption.

## What to do next, in order

1. Decide the pointer rule; fix scale equivalence; switch to the checkpoint-coherent aggregation (same
   sensitivity, cleaner construct); add wiring and alarm-subtype flags to the ledger.
2. Run `reproduce.sh` once from empty scratch; add a byte-identity gate; republish every number from that run.
3. Report three policies in parallel: strict same month, adopted, adopted + wiring-compatible. Report excess by
   topology × campaign, with one-to-many cross-month as its own line.
4. Regenerate the validation set with a new salt and the amended protocol (REPORT §8.2), fix the acceptance
   criteria (REPORT §9.5), then run it with human reviewers.
5. Only then: manuscript numbers, and PropHunter positives restricted as in REPORT §6.5.
