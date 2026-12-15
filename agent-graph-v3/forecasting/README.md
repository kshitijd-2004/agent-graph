# AgentProp forecasting framework

Forecasting, from an observed execution prefix, whether a **future calibrated M2 downstream alarm**
will occur (primary target), and separately whether **M3 matched task degradation** will occur
(secondary target). M1, M2 and M3 are never merged; labels come only from the frozen measurement
outputs. M2 alarms are operationally defined statistical anomalies, not validated semantic
propagation.

**Status: implemented and verified on synthetic data and small real-trace smoke runs; not yet
trained or evaluated on the benchmark.** See `docs/READINESS.md` before launching anything.

Primary result: **perturbed-only** evaluation (alarms vs complete-evidence negatives, event level);
combined benign + perturbed evaluation is the separate **operational** setting. Forecasting prefixes
end strictly before the tool call that issues the first alarming checkpoint, and every execution's
prefixes end before the `submit_final` call (`docs/LABELS.md` §3).

## Methods

| name | method | file |
|---|---|---|
| `structural` | (A) structural reachability heuristic (task-specific construction) | `models/structural.py` |
| `telemetry_xgb` | (B) operational-telemetry XGBoost | `models/telemetry_xgb.py` |
| `independent_cascade` | (C) Independent Cascade-based forecaster | `models/independent_cascade.py` |
| `xgboost` | (D) XGBoost on prefix features (8 groups, ablations) | `models/xgboost_model.py` |
| `rgcn` | (E) R-GCN, static relational baseline | `models/rgcn.py` |
| `dygformer` | (F) DyGFormer, temporal-graph competitor | `models/dygformer.py` |
| `prophunter` | **PropHunter**, our TGN-based method (faithful TGN adaptation) | `models/prophunter.py` |
| `position_control` | prefix-position reference control (not a competitor) | `models/position_control.py` |

## Layout

```
core/        observation boundary (observe.py), data contract (schema.py), checkpoint positions,
             prefix-bounded heterogeneous graph + temporal interaction stream (graph.py),
             content interface, adversarial leakage checks
labels/      M2 / M3 label construction from frozen ledgers, prediction instances, benign
             pseudo-target export and split-local calibration (sensitivity; Slurm only)
splits/      related-document clusters, fixture/cluster-disjoint and held-out split assignment
data/        configuration, trace index, dataset cache builder
features/    shared neural event features, prefix features, information-flow graph, encoders
models/      forecasters (common interface in base.py)
training/    shared HPO protocol (hpo.py), shared neural trainer (neural.py)
evaluation/  metrics, execution-level / lead-time metrics, cluster bootstrap, reports, runtime
scripts/     build_dataset, make_splits, embed_events, train, evaluate, pilot, confound_audit,
             audit_observation, audit_manifest
configs/     data.yaml, one YAML per method (+ ablations), content/, embed/
slurm/       DeltaAI job scripts (ghx4, ghx4-interactive; time guard + requeue)
env/         requirements, environment notes, check_env.py
docs/        specifications and reports (below)
tests/       unit, equivalence and leakage tests (synthetic traces in the real schema; small real-data checks)
```

## Documents

| document | content |
|---|---|
| `docs/READINESS.md` | implementation readiness report (start here) |
| `docs/GRAPH.md` | observation boundary and prefix-graph construction, with a worked example |
| `docs/LABELS.md`, `docs/SPLITS.md`, `docs/EVALUATION.md` | labels, populations, splits, metrics, selection protocol |
| `docs/PROPHUNTER_SPEC.md` | mathematical specification of PropHunter |
| `docs/BASELINES_CLASSICAL.md`, `docs/BASELINES_NEURAL.md` | baselines: formulations, adaptations |
| `docs/FIDELITY.md` | literature-to-implementation fidelity report |
| `docs/REFERENCES.md` | verified references, pinned revisions, licences |
| `docs/ENCODERS.md` | shared content encoder selection |
| `docs/LEAKAGE_AUDIT.md` | leakage audit |
| `docs/OBSERVATION_MODEL.md` | receiver-visible observation model; handoff visibility rule and its no-revelation checks |
| `docs/CONFOUNDS.md` | campaign, wiring and prefix-position confounds; within-campaign / campaign-held-out protocols |
| `docs/PILOT.md` | GPU timing pilot (one 2-hour interactive allocation) and cost projection |
| `docs/AUDIT_GUIDE.md` | guide for an independent implementation audit |
| `docs/AUDIT_MANIFEST.{json,md}` | generated audit manifest (`python -m forecasting.scripts.audit_manifest`; `--check` verifies hashes) |
| `docs/COMPUTE.md` | GPU-hours, CPU-hours and DeltaAI service units; resources; essential experiment matrix |
| `docs/MANUSCRIPT_CORRECTIONS.md` | manuscript corrections required by the approved decisions (not applied) |
| `docs/EXPERIMENTS.md` | exact commands for the final experiments |

## Tests (login-node safe)

```bash
cd /u/kdhande/agent-graph/agent-graph-v3
PYTHONDONTWRITEBYTECODE=1 nice -n 19 /work/nvme/biha/kdhande_forecasting/venv/bin/python \
    -m pytest -q -p no:cacheprovider forecasting/tests/
```

## The one contract every method obeys

`Forecaster.score_execution(ex, cutoffs)[k]` depends only on `ex.events[:cutoffs[k]+1]` and the
deployment context (task family, topology), plus parameters fitted on training data. Models never
see `EvalMeta` (fixture, cluster, LEP, condition, campaign), identifiers, paths, perturbation
records, grades or measurement outputs. `core/leakage.check_prefix_invariance` and
`tests/test_all_methods_contract.py` enforce this for every registered method.
