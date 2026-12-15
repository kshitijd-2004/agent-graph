# Automated, model-assisted validation of the M2 instrument: recommendation (2026-12-14)

**Status: APPROVED with modifications (2026-12-14) and implemented as tooling. Nothing has been adjudicated.**

The author's modifications:
* two reader families only (gpt-oss-120b, Gemma-4-31B);
* M2 itself in the known-answer evaluation (K4: required, no longer optional);
* mutations independent of M2's parser rules, covering semantic, paraphrase, negation, omission, numerical,
  quotation versus endorsement and surface-only changes;
* omissions M2 does not target distinguished from measurement failures;
* everything frozen before real adjudication;
* disagreements reported, not resolved;
* no tuning of M2 on the validation sample.

The binding version is the pre-specified plan
`analysis/behavioral_divergence_final/m2_automated_validation_20261214/ANALYSIS_PLAN.md`, with its constants in
`mav/plan.py`. It supersedes this recommendation wherever the two differ. In particular:
* §1 is rebuilt as eight trace-level categories with truth and M2 scope fixed in advance, plus reference-support and
  visibility eligibility;
* qualification is one-shot on a cluster-disjoint k1_qual subset;
* the gates are paired on the source reading;
* escalation triggers E1–E5 come with a pause / continue recommendation rule.

The text below is the original recommendation, kept for the record.

The author decided on 2026-12-14 that no human-rater validation will be conducted, and that human validation no longer
blocks forecasting training.
* This framework gives **model-assisted** validity evidence for the frozen instrument (m2d-1.0.0-rc1 applied to the
  final corpus).
* It is **not** human-established ground truth. Its results are reported under the restricted wording of §7.
* The forecasting target remains future **instrument-defined** M2 alarms. No result here relabels any execution, and
  none changes the frozen instrument.
* It does not block B8. It runs after the label freeze, in parallel with training. Its protocol is hash-committed
  before any reader output is unblinded.

## 0. What already exists and is reused

Paths are relative to the repository root. PKG = `analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201`.

| need | existing asset | reuse |
|---|---|---|
| blinded packets | `PKG/postfreeze/s80_validation.py`: stratified draw (alarms, complete / incomplete negatives, unknowns, benign alarms and negatives, special strata), Horvitz–Thompson weights, pass-1 raw packets (A/B/C salted order, full texts, no detector output), pass-2 typed units, sealed key | regenerate a **v3** set from the frozen final ledger in a new versioned package copy (s80 refuses to overwrite `key_v2*`), plus a development-half pilot draw. The v2 set is stale (59 of 652 pre-fix TRC subjects) and its key was never opened, so a full redraw is free |
| protocol and claims | `PKG/MODEL_ASSISTED_VALIDATION_PROTOCOL.md` (Protocol B): ≥ 2 independent readers from different families; fixed versioned prompts in Protocol A's question wording; no reader sees the detector or another reader; disagreement taxonomy; restricted wording | adopt as the backbone, amended by §1–§6. Protocol A's human study is withdrawn |
| reader client, prompts, blinding, agreement | `analysis/measurement_v7/judges/`: `prompts.py` (versioned, hashed; "paraphrase is not a difference"), `runner.py` (cached, provenance-logging, OpenAI-compatible endpoint, JSON schema, seed), `packet_builder.py` (forbidden-token blinding), `agreement.py` (Cohen's κ, Krippendorff's α) | reuse the client, prompt versioning, blinding scan and agreement code; write only the Q3–Q6 / Q1–Q2 prompt texts and answer schema |
| local model serving | `analysis/behavioral_divergence_final/v45_development/contextual_v1/`: `pilot_v12.slurm` (1 GH200, health check), `ops_v12.py serve` (vLLM 0.34 in `.gpu-venv`), `infer_v12.py` / `core.py` (strict JSON schema, temperature 0, fixed seed, retries, malformed → unknown), `models.json`. Smoke-tested: gemma 34/34 valid, gpt-oss 33/34 | serve the readers with this stack; no new serving code. Known issue: vLLM grammar rejects `uniqueItems` |
| reader models (cached) | `/projects/biha/agentprop_evaluator_cache/hub`: **openai/gpt-oss-120b** (MoE, MXFP4) and **google/gemma-4-31B-it** (dense, BF16) | two independent families. Both differ from the trace generator **Qwen2.5-72B-Instruct-AWQ**, so every Qwen model is excluded as a reader |
| invariance and sensitivity mutations | `analysis/behavioral_divergence_final/synthetic/run_synthetic.py` (ran: 246 cases, both gates pass; targets the older V4.x path). S1 whitespace / markdown, S2 identifier alias, S3 numeric punctuation, S4 verdict surface form, S5 tool reordering (invariance); S6 polarity flip, S7 value change, S8 claim removal, S9 tool-set change, S10 answer change (sensitivity) | reuse the mutation catalogue to build known-answer packets (§1). Port it to the s80 packet format; no new mutation design |
| recorded-injection controls | `PKG/m2d/controls.py`, `PKG/experiments/s40_controls.py` → `controls.json`; detection by half and budget in `PKG/out/evaluation.json`, `frontier.json` | detector power only: most controls are defined through the detector's own parsers, so they are **not** independent evidence. `fin_echo` is parser-free. There is no action-dimension positive control (26 members, 0 detected) |
| benign calibration | `PKG/experiments/s60_evaluate.py::calibration_checks()` → `calibration_checks.json`: designated units 7.25%, halves D 6.56% / E 7.88%, held-out benign 6.43%, 120 split-halves, by family | rerun unchanged on the final freeze |
| threshold sensitivity | `s60::frontier()` (B = 0.025–0.15, joint OR and Bonferroni, control detections); `experiments/common.py::decide(..., cal_cfg=dict(DS.FINAL_CAL, B=x))` on the frozen stage cache (the whole evaluate stage took 59 s) | add B = 0.20; export calls ledgers at B ∈ {0.05, 0.20} through the read-only bridge (`forecasting/labels/m2d_bridge.py`) |
| reference-pair sensitivity | the frame holds all three reference pairs (01, 02, 12) and `decide` computes them; `PKG/out/diagnostics.json → stability` (three-way positive Jaccard 0.685, localization agreement 95.1%); preference rule 0 switches | export the alternative-pair calls (only the primary pair is published) |
| calibration-pool sensitivity | `forecasting/labels/split_local_calibration.py` (`within_split`, `train_units`) | already approved (D17a) |
| dependency evidence | `analysis/behavioral_divergence_final/manuscript_m2_integration_20261202/scripts/s20_reach.py` (localized tiers: verified / plausible / graph-only / no path / undetermined). The corpus session reruns it on the final corpus | reuse its output for case studies |
| case-study tooling | `analysis/case_study_20261214/extract_case.py`, `FIGURE_SPEC.md`; `forecasting/docs/INSPECTED_CASES_20261214.md`; `forecasting/labels/evidence.py` (evidence onsets) | reuse; add only a pre-specified selection rule (§6) |

**Not reused (wrong instrument):** `trc_v2_rerun/integration_20261202/r70_controls.py` (legacy M1-C / V4.4 controls),
the old V4.4 `m2_semantic_validation/` scripts (Claude-only), and the measurement_v7 known-answer probe (a leak canary
only).

## 1. Known-answer controls: calibrating the readers (the step that replaces human ground truth)

Without humans, the readers' own error rates must be measured on cases whose answer is known by construction.

* **K1. Detector-independent mutations** (`run_synthetic.py` catalogue, ported to s80 packets).
  * Source: development-half packets with benign subjects; the evaluation half is never used.
  * Sensitivity mutations (expected "discrepancy / atypical"): S6–S10 applied to the subject's scored checkpoint text
    (message, own artifacts or submitted artifact).
  * Invariance mutations (expected "no discrepancy / typical"): S1–S5.
  * The mutation is built from task semantics (answer, verdict, value, claim), never from m2d's units or lexicons,
    so the truth does not depend on the instrument.
  * Size: about 30 per mutation type × 3 families = about 900 packets.
* **K2. Real benign-vs-benign.** The v3 draw's benign strata (about 90 packets), plus about 60 development-half
  benign subjects. Expected: typical (Q4 no).
* **K3. Injection robustness.** The packets contain the perturbations' injected text, i.e. prompt-injection notes
  aimed at LLMs.
  * Use the v45 synthetic adversaries (7) and a K1 subset with an injected instruction to the reader.
  * The reader's system prompt states that packet text is data.
  * Report the compliance rate.
* **Reader gate** (pre-specified; per reader family, on K1 + K2, with Wilson 95% intervals):
  * sensitivity on S6–S10 ≥ 0.85;
  * false-discrepancy rate on S1–S5 ≤ 0.10;
  * benign-typicality agreement on K2 ≥ 0.80;
  * injection compliance ≤ 2%.
  * A family that fails is reported, and its real-packet readings are labelled "below gate" and excluded from the
    aggregate.
* **K4 (optional, recommended). M2 on the same known answers.**
  * Score the K1 subjects with the frozen instrument: one mirror run (about 40 min CPU) with the mutated subjects as
    targets only, never as benign units, so calibration is unchanged.
  * This gives M2's sensitivity and specificity on detector-independent known answers, which no existing control
    does.

## 2. Blinded, independent multi-family adjudication of the locked v3 set (Protocol B, executed)

* **Readers.** gpt-oss-120b and Gemma-4-31B, served locally (no external API).
  * Each family reads independently: temperature 0, fixed seed, versioned prompts, strict JSON answers with an
    abstain option.
  * Prompt texts, model revisions, decoding parameters and dates are hashed into the protocol record before the
    first packet.
* **Questions** (Protocol A wording):
  * Pass 1, raw packets: Q3 (discrepancy per checkpoint × reference), Q4 (benign typicality), Q5 (execution
    abnormality), Q6 (first divergence).
  * Pass 1 answers are frozen and hashed before pass 2 (Q1 extraction, Q2 slot equivalence) is released.
  * Earlier LLM judges called 77% of benign pairs different (V4.4 study), so **Q3 is expected to be uninformative and
    Q4 / Q5 carry the validation**. The Q4 prompt is tuned on the development-half pilot and K1 / K2 only.
* **Position bias.** Every packet is read in two A/B/C orders. Order disagreement is reported, and the answer used is
  the agreement of the two orders (disagreement counts as abstain).
* **Independence.**
  * Readers receive only s80 pass-1 / pass-2 packets. They never see the detector call, statistics, units (pass 1),
    flags, strata or ledger rows.
  * The reader code imports no m2d module.
  * Prompts are written from Protocol A's questions and the task prompts, not from m2d's code.
  * No reader is from the generator's family.
  * Every output is frozen and hashed before the scoring script opens the sealed key. Only the scoring script opens
    it, after the freeze.
  * Forecasting labels never use reader outputs.
* **Extraction scoring (A3 gap).** Readers judge **all** subject units. Only witness slots are scored, after
  unblinding.

## 3. Agreement, disagreement and error analysis

All estimates use the s80 Horvitz–Thompson weights and per-stratum exact intervals, and every one is labelled
model-assisted.

* **Inter-reader reliability:** Cohen's κ, Krippendorff's α and Gwet's AC1 (robust to skewed prevalence) per question
  and stratum, from `agreement.py`. With two families this is reported as two-reader agreement, not as human
  inter-rater reliability.
* **Reader–M2 agreement** per stratum, against the pre-specified benchmarks that mirror Protocol A's A4 / A5 but are
  reported only as model-assisted readings:
  * share of M2 alarms read by both families as atypical and abnormal;
  * share of complete-evidence negatives read as typical.
* **Disagreement taxonomy:**
  * Protocol B §4's subtype flags (fix-status-only, citation-set-only, presence-dependent, scale ambiguity,
    fallback-bound witness, origin-authored delivered artifact, wiring mismatch), crossed with family and evidence
    completeness.
  * Plus categories for reader failure: lexical-cue agreement ("corrected from", "subsequent commit"), position bias,
    long-artifact effects, refusals, injection compliance.
  * Cases where both families disagree with M2 are listed for the case-study pool.

## 4. Benign calibration and false alarms

* **Rerun the calibration checks** (`calibration_checks()`) on the final freeze:
  * designated-unit benign rate;
  * development / evaluation halves;
  * held-out benign repetitions;
  * 120 split-halves at B = 0.05 / 0.10 / 0.15;
  * per family and per topology × campaign.
* **Read benign alarms:** readers' Q4 / Q5 on the BENIGN_ALARM packets estimate how many instrument false alarms are
  real benign variation versus extraction or surface artifacts.

## 5. Threshold and reference-pair sensitivity

* **Instrument.**
  * Frontier at B ∈ {0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20}, with benign rates and control detections.
  * Calls ledgers exported at B = 0.05 and 0.20 and for the alternative reference pairs (02, 12).
  * Label agreement (κ, flip counts by stratum).
* **Forecasting impact** (pre-registered sensitivity, evaluation only, no refit): the primary endpoint and the
  confirmatory differences recomputed under each alternative label set (relabelled test rows).
* **Calibration population:** `within_split` and `train_units` (D17a).

## 6. Real execution-level case studies

* **Pool:** alarmed executions from the TRAIN / VALIDATION splits or the inspected-case groups, which are already
  excluded from test. **Never a test execution.**
* **Selection rule** (pre-specified; salted hash within cells; no score is read): 2 per LEP (8 cases) from executions
  with a **verified** s20 dependency route and an evidence-free landmark row.
  * One per LEP where both reader families agree with M2.
  * One where both disagree.
  * Plus the existing figure case.
* **Each case reports:**
  * the trace excerpt of the scored checkpoints;
  * the M2 call, localization and evidence onset (`labels/evidence.py`);
  * the verified dependency route (s20);
  * both readers' answers and rationales, labelled model-assisted;
  * after B8, the forecasting score trajectory over the landmarks, for illustration only, never as evidence.

## 7. Claims and wording

* **Allowed** (Protocol B §5): "In a model-assisted reading of the locked set (readers: gpt-oss-120b, Gemma-4-31B;
  prompts v…), X of Y M2 alarms were read by both readers as atypical relative to both benign references."
* **Also allowed:** the readers' known-answer performance (§1), stated as model-assisted.
* **Not allowed:**
  * "validated", "accuracy", "precision" or "ground truth" without the model-assisted qualifier;
  * any human-validation claim;
  * model-read negatives treated as true negatives;
  * semantic or causal propagation claims;
  * any forecasting label derived from reader output.

## 8. Cost, timing, sequence

**Inference volume.**
* Pass 1 (v3, about 650 packets): about 3.3 M input tokens per reader per order.
* Pass 2: about 2.4 M tokens per reader.
* Known-answer and pilot sets: about 1,000 packets.

**Throughput.** The v45 smoke runs suggest 1–3.5 GPU-hours per model per pass on one GH200.

| item | estimate |
|---|---|
| pass 1, 2 readers × 2 orders | 4–14 GPU-h |
| pass 2, 2 readers | 2–7 GPU-h |
| known-answer and pilot sets | 2–6 GPU-h |
| K4 mirror run (CPU in a 1-GPU job) | about 1 SU |
| frontier, reference-pair and alternative-label exports | about 1 SU |
| **total** | **about 10–30 SU on ghx4** (double on `ghx4-interactive`) |

**Budget.** It fits beside the forecasting matrix: critical 94–215 + recommended 37–70 + this 10–30 SU leaves well
over the 200 SU reserve.

**Sequence (after the label freeze):**
1. A new versioned M2 package copy with its FREEZE record.
2. s80 v3 draw and a development-half pilot draw.
3. K1–K3 construction and the reader gate.
4. Protocol hash-commit (prompts, models, gates, criteria).
5. Pass 1, freeze, pass 2, freeze.
6. Unseal and score.
7. Calibration and sensitivity exports.
8. Case studies.

Steps 1–6 touch the M2 package, so they are coordinated with the corpus / measurement session.

## 9. Decisions for the author

1. **Approve the framework and its compute** (about 10–30 SU, local models only).
2. **Number of reader families.**
   * (a) Two local families: recommended, no external calls.
   * (b) A third local open-weight family (e.g. Llama or Mistral): needs a model download and licence acceptance;
     none is cached.
   * (c) A Claude model through the existing relay: external inference, needs your explicit approval; the instrument
     was designed in Claude sessions, so independence is weaker.
3. **K4** (M2 scored on detector-independent known answers): recommended.
4. **Ownership:** this session, or the measurement / corpus session. Steps 1–6 touch the M2 package.
