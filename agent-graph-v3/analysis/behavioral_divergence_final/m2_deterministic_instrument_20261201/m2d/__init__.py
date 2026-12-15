"""m2d -- deterministic M2 instrument (development version m2d-0.9.0).

Offline, CPU only, existing traces only.  Builds on the repaired evidence
layer (m2r-0.1.0, imported read-only) and on the experimental repairs of the
independent sensitivity investigation (re-implemented here, never imported
for production units).

Layers
------
paths      locations, read-only imports of m2r / frozen extractors, scratch
evidence   prefix-bounded surfaces with STABLE checkpoint identity (the final
           checkpoint is bound to the first final response, so appending a
           later final response can never change an existing checkpoint view)
fin        financial extraction: label-anchored binding, units / scales /
           percents / punctuation, restatements, speech acts, answers from
           messages and delivered artifacts, source facts vs derived answers
code       anchor-free code-review extraction: polarity with assertive /
           hedged / conditional acts, primary locus and locus set, file,
           fix status (none / proposed / claimed-applied)
research   claim verdicts, claim-to-source sets, claim qualifiers
actions    typed action slots (routes, requests, forwards, source retrieval,
           upstream consumption, writes, overwrites, code modification,
           claim-effect consistency) besides the presence units
units      per-checkpoint, per-dimension typed units with explicit
           missingness reasons (one record per physical execution)
grounding  reference-document grounding tiers for contradicting fact values
bank       vectorized relation bank (cell = row x dim x checkpoint x reference)
stats      statistics (contradiction, presence, magnitude, grounding orders,
           reference and checkpoint aggregations) as (lo, hi) intervals
calib      conformal calibration (LOCO, template pools, campaign strata),
           three-valued decisions, marginal and joint-OR calibration
"""
VERSION = 'm2d-0.9.0'
DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
