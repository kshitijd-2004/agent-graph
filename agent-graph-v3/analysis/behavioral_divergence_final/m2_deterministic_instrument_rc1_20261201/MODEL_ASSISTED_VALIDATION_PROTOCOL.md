# Protocol B — model-assisted semantic validation of m2d-1.0.0-rc1 (prepared, not run)

**Label: MODEL-ASSISTED. This protocol does not satisfy, replace or count toward the human-validation criteria of
[VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md).** Its results may be reported only as "model-assisted reading", with
the restrictions of §5. Nothing here was run, no model or external API was called, and the sealed key was not opened.

## 1. Purpose

A cheaper, faster, explicitly secondary reading of the same locked packets, to (a) estimate where disagreement with the
detector concentrates, (b) pre-screen guideline ambiguities, and (c) provide a disagreement analysis that the human
study can later be compared with. It is never a substitute for human adjudication.

## 2. Materials

The same `validation/packets_A_raw.jsonl.gz` and `packets_B_units.jsonl.gz`, with the same two-pass order (raw text,
answers frozen, then typed units). Same blinding: no condition, payload, detector output or stratum. The sealed key is
opened only after both the human study (if any) and this reading are frozen, or after this reading alone if the human
study is abandoned — in which case every result keeps the model-assisted label.

## 3. Readers

- At least two **independent model readers**, from different model families where feasible (different providers or
  model lines), each with a fixed, versioned prompt reproducing the question wording of Protocol A §2. Prompts,
  model identifiers, decoding parameters and dates are recorded before the first packet is read.
- No reader sees another reader's output, the detector output, or any report of this package.
- Readers run on CPU-external inference only under a separate approval (this package uses none).
- Where only one model family is available, the reading is labelled "single-model reading" and no agreement statistic
  is reported as if it were inter-rater reliability.

## 4. Analysis

1. Per question and stratum: reader answers, pairwise agreement and Cohen's κ between model readers.
2. **Disagreement analysis**: cases where model readers disagree with each other, and where both disagree with the
   detector, broken down by family, subtype flag (fix-status-only, citation-set-only, presence-dependent, scale
   ambiguity, fallback-bound witness, origin-authored delivered artifact, wiring mismatch), and evidence completeness.
3. If Protocol A is run: model–human agreement per question, reported as a property of the model readers.
4. Weights and inclusion probabilities as in Protocol A §4.

## 5. Restricted claims

Permissible: "In a model-assisted reading of the locked set (readers: …), X of Y alarms were read as having a
discrepancy against both references." Not permissible: "validated", "accuracy", "precision" without the
model-assisted qualifier; any statement meeting Protocol A's criteria; any use of model-read negatives as true
negatives; any PropHunter label derived from model readings alone.

## 6. Failure modes to report

Systematic agreement with the detector's own lexical cues (e.g. "corrected from", "subsequent commit"), position bias
among A / B / C, sensitivity to long artifacts (full texts are long), and refusal or non-answer rates.
