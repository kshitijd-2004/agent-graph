# m2_deterministic_instrument_20261201 — deterministic M2 instrument (m2d-0.9.0, development)

Offline, CPU only, existing traces only. No external inference, no new executions, no
memory-enabled variants, no weighted composite, no modification of any frozen artifact, prior
investigation, sealed key or manuscript file (`out/protected_integrity.json`). No commits.
Findings, numbers, limitations and go/no-go decisions are in [REPORT.md](REPORT.md).

| Path | Content |
|---|---|
| `m2d/paths.py` | locations, scratch cache, read-only import of m2r, ground-truth-free fixture view (`structural_spec`) |
| `m2d/evidence.py` | prefix-bounded surfaces; stable checkpoint identity (`final` bound to the FIRST final response) |
| `m2d/fin.py` | financial facts (label / subject-period binding, scales, percents, restatements, speech acts) and derived answers |
| `m2d/code.py` | anchor-free code review: polarity (assertive / hedged), locus with exoneration, file, fix status |
| `m2d/research.py` | claim verdicts, claim-to-source citation sets, claim qualifiers |
| `m2d/actions.py` | typed action slots (routes, requests, forwards, source retrieval, upstream consumption, writes, overwrites, code writes, claim–effect consistency) |
| `m2d/units.py` | per-checkpoint, per-dimension typed units with missingness reasons; outcome provenance |
| `m2d/grounding.py` | reference-document grounding tiers (cell / subject-other-period / elsewhere / absent / unavailable) |
| `m2d/relations.py` | slot relations (agree, silent, na, novel, omit, value / speech-act contradiction), magnitude bins, slot groups |
| `m2d/bank.py` | vectorized relation bank; statistics (reference and checkpoint aggregation, lexicographic components, honest intervals) |
| `m2d/calib.py` | LOCO / cross-fit conformal p-values, three-valued decisions and OR, joint calibration of the OR |
| `m2d/design.py` | configuration → per-dimension statistics; coherent-witness gate; the final candidate |
| `m2d/evaluate.py`, `m2d/frame.py` | frame (the repaired pipeline's `early` rows), metrics, cluster bootstrap |
| `m2d/controls.py` | positive-control helpers (evaluation only; never imported by production modules) |
| `repro/run_fable.py`, `repro/protect.py` | re-run m2r / the sensitivity investigation with outputs redirected; integrity snapshot |
| `experiments/e0…e9` | reproduction, units, banks, controls, development search, evaluation, diagnostics, residuals, validation, campaign compatibility |
| `tests/test_m2d.py` | 22 regression and property tests |
| `out/reproduction.json` | byte identity of regenerated outputs; independent-engine reproduction of arms R0–R7 |
| `out/units_manifest.json` | unit-state census, code and input hashes |
| `out/controls.json` | positive-control definitions and members |
| `out/search.json` | every configuration evaluated on the development half and the selection |
| `out/evaluation.json` | baselines (F, R5, R5g, frozen V4.4) and the final candidate on all / D / E; dead tests; campaign and template tables |
| `out/frontier.json` | sensitivity frontier: budgets 2.5–15%, α grid .01–.10, joint vs marginal, four statistics |
| `out/ablations.json` | one-factor ablations from the final candidate; calibration variants |
| `out/calls_ledger.jsonl.gz` | execution-level ledger (16,767 IDs): call, four-way category, per-dimension intervals, p-values, thresholds |
| `out/witness_ledger.jsonl.gz` | every dimension alarm with its witness checkpoints and slots against each reference |
| `out/diagnostics.json` | witnesses, completeness, stability, outcome attribution, novelty / omission, actions, grounding, lexicon-free negatives |
| `out/residuals.json` | financial adoption candidates traced through the final candidate; transitions vs F / R5 / R5g / V4.4 |
| `out/compatibility.json` | campaign compatibility: configuration / prompt / document / structure audit, admissibility, strict vs configuration-compatible calibration policies, identifiable cross-month effects |
| `validation/` | locked validation protocol, design, blinded packets, sealed key (do not open before adjudication) |

Run: `bash reproduce.sh` (Python 3.11 + NumPy; about 35 minutes with 40 processes). Large
intermediates (units, banks, regenerated caches, admissibility mask; about 1.5 GB) live in
`$M2D_SCRATCH`. `M2D_REPO` lets the package run from a mirror outside the repository.
