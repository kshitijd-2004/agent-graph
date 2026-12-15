# m2_deterministic_instrument_rc1_20261201 — deterministic M2, release candidate m2d-1.0.0-rc1

Corrects the audited development version m2d-0.9.0 (`../m2_deterministic_instrument_20261201`, never modified)
according to the independent acceptance audit (`../independent_m2d_acceptance_audit_20261201`). Offline, CPU only,
existing traces only; no new executions, no model or API calls, no memory variants, no weighted composite, no
parameter search, no manuscript change, no commits. Prior frozen and audited artifacts are byte-identical before and
after every run (`out/protected_integrity.json`); sealed keys are never read (not even hashed).

| Start here | |
|---|---|
| [EXECUTIVE_VERDICT.md](EXECUTIVE_VERDICT.md) | one page: what changed, readiness verdicts |
| [REPORT.md](REPORT.md) | full report; every number comes from `out/*.json` of the frozen run |
| [AUDIT_FINDING_RESOLUTION.md](AUDIT_FINDING_RESOLUTION.md) | every audit finding (§9.3, §9.4) with its status |
| [VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md) | locked human adjudication protocol (not run) |
| [MODEL_ASSISTED_VALIDATION_PROTOCOL.md](MODEL_ASSISTED_VALIDATION_PROTOCOL.md) | separately labelled model-assisted protocol (not run) |

## Layout

| Path | Content |
|---|---|
| `m2d/` | the instrument (module map in `m2d/__init__.py`); new in rc1: `build.py` (stage cache), `detio.py` (deterministic I/O), `pointers.py`, `wiring.py`; corrected: `units.py`, `fin.py`, `relations.py`, `bank.py` (checkpoint-coherent `CSpec`), `design.py` (frozen configuration), `actions.py`, `code.py`, `evidence.py` |
| `pipeline.py` | stage registry and runner (inputs → fable → units → frame → banks → controls → ref090 → evaluate → compare) |
| `experiments/s00…s70` | the stages; `s80_validation.py` runs once, after the freeze |
| `repro/` | `run_fable.py` (regenerates m2r and the sensitivity investigation from their own code), `protect.py` (integrity snapshot), `freeze_check.py` (byte-identity gate) |
| `tests/` | 49 regression and property tests (pointer categories incl. the auditor's counterexample, stale-cache refusal, scale equivalence, genuine 1000× errors, ambiguous units, periods, line items, derived quantities, restatements, coherent statistic, wiring, calibration) |
| `tools/binding_accuracy.py` | evaluation-only binder accuracy against fixture values (never used in production) |
| `out/` | frozen outputs: `calls_ledger.jsonl.gz`, `witness_ledger.jsonl.gz`, `evaluation.json`, `policies.json`, `variants.json`, `calibration_checks.json`, `actions.json`, `frontier.json`, `diagnostics.json`, `comparison.json`, `provenance.json`, `inputs_manifest.json`, `output_manifest.json`, `FREEZE.json`, `freeze_check.json`, `protected_integrity.json` |
| `validation/` | locked set v2: `packets_A_raw.jsonl.gz`, `packets_B_units.jsonl.gz`, `design_v2.json`, `bounds_check_v2.json`, `key_v2.sealed.json` (do not open before adjudication) |

## Reproduce

```bash
export M2D_SCRATCH=/work/nvme/biha/<empty dir>      # outside the repository (home is near its inode quota)
bash reproduce.sh                                     # one full run from raw inputs (~40 min, 48 processes)
FREEZE_BASE=/work/nvme/biha/<empty dir> bash freeze.sh   # two runs + byte-identity gate + publication into out/
#   (the comparison-only re-run of the published 0.9.0 code runs once, in run1; RESUME=1 continues an interrupted run)
M2D_SCRATCH=$FREEZE_BASE/run1 python3.11 -B postfreeze/s80_validation.py   # only after the freeze
```

Python 3.11 + NumPy + pytest. A stage is reused only when its stamp's key (code, configuration, raw-input and
upstream-output hashes) matches the current code; any other intermediate is refused (`m2d.build.StaleIntermediate`).
