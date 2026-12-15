# independent_m2d_acceptance_audit_20261201

Independent acceptance audit of the deterministic M2 instrument m2d-0.9.0
(`../m2_deterministic_instrument_20261201/`). Offline, CPU only, existing traces only. Read-only on the audited
package, on every frozen artifact, on the validation packets and on the sealed key (never opened). No commits.

| Path | Content |
|---|---|
| [EXECUTIVE_VERDICT.md](EXECUTIVE_VERDICT.md) | one-page verdict and next steps |
| [REPORT.md](REPORT.md) | full audit: reproduction, calibration, semantic validity, witnesses, campaigns, missing evidence, controls, validation protocol, classified findings, go / no-go, acceptance criteria |
| `reproduce_audit.sh` | regenerates every file in `out/` |
| `scripts/` | the audit's code (see the table at the end of REPORT.md) |
| `out/*.txt` | output of each script, named after it |
| `out/protected_integrity.json` | 48,357 protected entries unchanged between start and end of the audit |

## Reproduce

```bash
bash reproduce_audit.sh        # Python 3.11 + NumPy
```

Step 1 re-runs the published package end to end in an isolated mirror under `$AUDIT_SCRATCH` (about 27 minutes
with 56 processes; skipped when the mirror already exists). Step 2 runs the audit (about 15 minutes). Large
intermediates stay in `$AUDIT_SCRATCH`, outside the repository.

Two things to know:

- **Two states are analysed.** `pubstate` is the unit cache behind the published numbers, reconstructed from the
  clean re-run by `scripts/a19_legacy_units.py`; `regen` is what the published code produces. The published ledger
  is reproduced exactly from the first and not from the second (REPORT §1.4).
- `out/a22_cache_diff.txt` was produced against the package's original scratch cache
  (`ORIGINAL_PUBLISHED_CACHE`). If that cache no longer exists the script compares against `pubstate` instead.

## Boundaries

- The sealed key `validation/key_v1.sealed.json` is hashed for the integrity check and never parsed. Properties
  of the packet generator were studied on a second draw generated inside the mirror with a fresh salt.
- Raw trace text was read for development-half cases only (`out/a75_read_*.txt`). Those readings are the
  auditor's own, model-assisted, and are not adjudication.
- Fixture ground-truth values are read in one script (`scripts/a72_binding.py`) to measure binding accuracy of
  the extractor. They never enter any recomputed call.
