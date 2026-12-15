# Manuscript corrections required by the forecasting framework (NOT applied)

Status 2026-12-03. **The manuscript was not modified.** This file lists the corrections that the approved
forecasting decisions (D1–D6, approved 2026-12-03; `docs/READINESS.md` §3) require. Each item gives the
location, the current text, the proposed text and the reason. The author applies them.

Manuscript: `agent-graph-v3/ICLR2027_MAGRAPH_Bench_Condensed/`. Line numbers are those of 2026-12-03.

## 1. Required

### C1. Forecasting cutoff equation (D1) — `sec/prophunter.tex:19–22`

Current:

```latex
y_t(x)=\mathbf 1\bigl[\mathrm{M2}(x)=\text{alarm}\ \wedge\ t<c\bigl(\ell(x)\bigr)\bigr].
```

Proposed (the symbol is the author's choice; `\iota` is used here):

```latex
y_t(x)=\mathbf 1\bigl[\mathrm{M2}(x)=\text{alarm}\ \wedge\ t<\iota\bigl(\ell(x)\bigr)\bigr],
```

with a definition next to it, e.g.: "where $\iota(u)\le c(u)$ is the position of the tool call that issues
checkpoint $u$ (the agent's \texttt{handoff} or \texttt{submit\_final} call immediately before the checkpoint
event)."

Reason. Every checkpoint event is issued by the same agent's tool call immediately before it (485/485
checkpoints in 120 stratified traces and 1,233/1,233 in 300 random traces), and the `submit_final` call carries
the final answer (113/120 sampled). With `t < c(ℓ)`, a positive prefix may end on the issuing call, which already
contains the alarming content: detection, not forecasting. This affected 1,746 of the 3,480 frozen alarms (those
localized only at the final response). Implemented as `onset_boundary: checkpoint_issue`
(`docs/LABELS.md` §3); `checkpoint_cutoff` (the current equation) remains only as a sensitivity.

### C2. Text after the equation — `sec/prophunter.tex:23–27`

Current: "Because M2 at a checkpoint depends only on that checkpoint's prefix, $c(\ell(x))$ is the earliest cutoff
at which an alarm is determined; later prefixes of an alarmed execution are detection, not forecasting, instances
and are excluded. Lead time is the number of events, and of handoff checkpoints, between $t$ and $c(\ell(x))$."

Proposed: "M2 at a checkpoint depends only on that checkpoint's prefix, so $c(\ell(x))$ is the earliest cutoff at
which an alarm is determined; the content it evaluates is already exposed by the issuing call at
$\iota(\ell(x))$. Prefixes from $\iota(\ell(x))$ on are detection, not forecasting, instances and are excluded.
Lead time is the number of events, and of handoff checkpoints, between $t$ and $\iota(\ell(x))$."

### C3. End of every execution's instances (D1) — `sec/prophunter.tex:10–11`, `:32–34`, `:43–45`

* Line 10–11, "every prefix that ends before the final response is an instance" → "every prefix that ends before
  the call that submits the final response is an instance".
* Line 32–34, "$z_t(x)=\mathrm{M3}(x)$ before the final response" → "before the final-answer submission".
* Line 43–45, "prefixes containing the final response are excluded from both classes" → "prefixes containing the
  final-answer submission or the final response are excluded from both classes".

Reason: the `submit_final` call carries the final answer, which M3 grades and which M2's `final` checkpoint
evaluates. Implemented as `instance_end: final_issue` for M2 and M3.

### C4. Redundant TGN entry — `sec/prophunter.tex:65–67`

Current: "…a static relational GNN~\citep{schlichtkrull2018rgcn}; and temporal graph networks, with
TGN~\citep{rossi2020tgn} as the primary and DyGFormer~\citep{yu2023dygformer} as an additional competitor."

Proposed: "…a static relational GNN~\citep{schlichtkrull2018rgcn}; and a temporal-graph competitor,
DyGFormer~\citep{yu2023dygformer}. \OurMethod{} is our adaptation of TGN~\citep{rossi2020tgn}; no separate TGN
model is evaluated. A position-only control scores each prefix by its position alone."

Reason: PropHunter is the faithful TGN adaptation (`docs/PROPHUNTER_SPEC.md`); listing TGN separately implies a
model that does not exist. The position-only control is part of every report (`docs/EVALUATION.md`).

### C5. Benign labels (D6) — `sec/prophunter.tex:32`

Current: "Benign executions enter with their own pseudo-target calls."

Proposed: "Benign executions enter with their own pseudo-target calls: one eligible checkpoint template per
execution, chosen by a deterministic hash of the execution's identity with probabilities matched to the template
mix of the perturbed executions of the same related-document cluster in the same split, so that the choice
depends on no call, score or outcome and on no other split."

Reason: approved D6 (`docs/LABELS.md` §4). Uniform hash selection is reported as a sensitivity.

### C6. Bibliography — `refs_added.bib`

* `yu2023dygformer`: add `volume = {36}`, `pages = {67686--67700}`, and the arXiv identifier 2303.13047
  (e.g. `eprint = {2303.13047}, archivePrefix = {arXiv}`).
* `rossi2020tgn`: the arXiv entry (2006.10637) is correct. If a venue is given, it is the ICML 2020 Workshop on
  Graph Representation Learning and Beyond (GRL+), not the main conference.

## 2. Required when the forecasting method and evaluation are written (currently "in progress", `sec/prophunter.tex:53–57, 68–70`)

These are not errors in the current text, which defers the specification. They must appear when it is written:

| Item | Decision | Source |
|---|---|---|
| Primary models are trained on all eligible benign and perturbed executions; perturbed-only training is a sensitivity | D2 | `docs/EVALUATION.md` |
| Early stopping, hyperparameter selection and the primary threshold use perturbed-only validation; the combined operational threshold is calibrated on the combined validation population | D3 | `docs/EVALUATION.md` |
| Headline result: perturbed-only test executions with complete-evidence negatives; combined benign + perturbed reported separately as operational | approved 2026-12-02 | `docs/EVALUATION.md` |
| Within-LEP metrics next to the pooled headline, with their aggregation and weighting; joint within-LEP × position-matched evaluation | requirements 2, 4 | `docs/EVALUATION.md` |
| The LEP training-alarm-rate score is an oracle diagnostic control that uses perturbation identity, not a forecasting method | requirement 1 | `docs/CONFOUNDS.md` |
| Shared content encoder (Qwen3-Embedding-0.6B), 8,192-token limit, identical representation for every content-aware method | D4 | `docs/ENCODERS.md` |
| TGN configurations: the search excludes mean aggregation with the MLP message function (paper and official code differ there) | D5 | `docs/PROPHUNTER_SPEC.md` §14 |
| Search protocol: literature defaults first, equal modest search for all neural methods, independent training seeds for final comparisons | requirement 6 | `docs/COMPUTE.md`, `training/hpo.py` |

## 3. Checked and not requiring a change

* `sec/method.tex:18–21` defines the M2 checkpoint cutoff $c(u)$. It is correct for the measurement instrument and
  stays; $\iota(u)$ is a forecasting quantity and can be defined in `sec/prophunter.tex`.
* `sec/prophunter.tex:47–50` (label thresholds calibrated on benign units of other clusters; split-local
  recalibration as a sensitivity) matches the implementation.
* `sec/related.tex:26` cites TGN and DyGFormer as dynamic-graph methods; no change.

## 2026-12-14 (author requirements; not applied to the manuscript)

* **Target:** call M2 positives "instrument-defined (calibrated) M2 alarms" throughout.
  * Never "semantic divergence" or "propagation" without qualification, until Protocol A validation is complete.
  * Predicting a future instrument-defined alarm does not establish semantic or causal propagation.
* **Primary result:** handoff-level, evidence-free, design-cell × landmark AUROC (`docs/PREREGISTRATION.md`).
  * Describe it as forecasting before the affected agent's checkpoint, with the scored evidence not yet observable.
  * Describe event-level results as early warning, which includes recognition of observable divergence.
* **Model:** PropHunter is TGN adapted to prefix forecasting. Do not present it as a new architecture.
* **Splits and test exposure:** disclose the split grouping (FinQA by company), the repository sharing in code review
  (limitation), and the test-exposure history (`docs/PREREGISTRATION.md` §2).
