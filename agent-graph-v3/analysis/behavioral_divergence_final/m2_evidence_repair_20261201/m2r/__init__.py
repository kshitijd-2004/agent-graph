"""m2r -- repaired evidence foundation and semantic comparison for AgentProp M2.

Development package (offline, CPU only).  Every module reads the raw trace
corpus and frozen artifacts read-only; nothing outside
``m2_evidence_repair_20261201/`` is written.

Layers
------
identity   physical execution identity, duplicate-ID resolution
replay     prefix-bounded event ledger: versioned artifacts, authorship,
           admissible writes, pointer resolution, routing, provenance channels
speech     endorsed / quoted / rejected / hedged classification of authored mentions
atoms      typed per-checkpoint, per-dimension units (mask independent)
compare    coherent typed comparison, witness references, nonconformity statistics,
           plus the legacy consensus-count comparator for controlled ablations
calibrate  compatibility keys, pools, conformal p-values, three-valued OR
stats      interval estimates
"""
VERSION = 'm2r-0.1.0'
DIMS = ('assertions', 'decisions', 'actions', 'outcomes')
