"""m2d -- deterministic M2 instrument, release candidate m2d-1.0.0-rc1.

Offline, CPU only, existing traces only.  Corrects the audited development
version m2d-0.9.0 (``../m2_deterministic_instrument_20261201``, never modified)
following the independent acceptance audit
(``../independent_m2d_acceptance_audit_20261201``).  No architectural redesign:
the joint OR calibration, the allocation factors 2 : 2 : 0.5 : 2, the typed
slot groups, the grounding order and the selected configuration are kept.

Layers
------
paths      locations, scratch, read-only imports of m2r / frozen extractors
detio      deterministic serialization (sorted JSON, gzip mtime 0, fixed zip times)
build      stage cache: keys from code, configuration, input and upstream hashes;
           stale or foreign intermediates are refused, never silently reused
evidence   prefix-bounded surfaces with stable checkpoint identity; failed reads
pointers   submitted-artifact pointer semantics (observed absence vs unavailable)
fin        financial extraction: unit / scale interpretation state, narrow binder
           corrections (footnote markers, unparenthesised periods, ranges,
           arithmetic and derived-aggregate contexts, period checks)
code       anchor-free code-review extraction (weak-denial imperative fix)
research   claim verdicts, claim-to-source sets, claim qualifiers
actions    typed action slots (failed reads are not source reads)
units      per-checkpoint, per-dimension typed units with missingness reasons
wiring     delivery dependencies reconstructed from topology transitions
grounding  reference-document grounding tiers for contradicting fact values
relations  slot relations; scale-aware numeric equivalence ('uncertain' when a
           power-of-1000 difference cannot be resolved)
bank       vectorized relation bank; checkpoint-coherent statistic and its
           per-checkpoint components (magnitude, witness and localization refer
           to one checkpoint against both references)
calib      conformal p-values, three-valued decisions, joint OR calibration
design     the frozen rc1 configuration (no search)
flags      semantic-quality and attribution flags
evaluate   frame, metrics, cluster bootstrap
"""
VERSION = 'm2d-1.0.0-rc1'
DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
