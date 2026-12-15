# Launching the final forecasting experiments

Nothing here has been submitted. Run these steps only after:
* the independent audit of the implementation (`docs/AUDIT_GUIDE.md`);
* the benchmark corpus and the M1/M2/M3 outputs are permanently frozen;
* the pilot decisions P1–P3 are taken (`docs/READINESS.md` §3.1).

Training (§5 onward) additionally waits for the pilot's measured costs and the author's approval of the
experiment matrix (D13/D14 and the other deferred decisions, `READINESS.md` §3.2–3.3).

**Approved decisions this procedure implements** (`READINESS.md` §1):
* D1: forecasting prefixes end strictly before the issuing event of the alarming checkpoint (`checkpoint_issue`,
  `final_issue`);
* D2: primary models train on all eligible benign and perturbed executions;
* D3: early stopping, HPO selection, Platt scaling and the primary threshold on perturbed-only validation; the
  operational threshold separately on the combined validation population;
* D4: shared encoder limit 8,192 tokens, one content config for every content-aware method;
* D5: the PropHunter search excludes `mean` + `mlp`;
* D6: `template_matched` benign selection (per cluster, per split partition);
* search: 8 trials per neural method (literature default first), 20 per classical method, 5 training seeds.

**Compute rules** (`docs/COMPUTE.md` §1, §5):
* account `biha-dtai-gh`; every job must request a GPU (`--gpus-per-node=1`): DeltaAI refuses CPU-only jobs;
* a 1-GPU allocation carries up to 72 CPUs and 110 GB at **1 SU/h on `ghx4`** (queue estimate ≈ 7 days) or
  **2 SU/h on `ghx4-interactive`** (2 h limit, one job per user);
* CPU work (export, audit, cache, splits, classical fits, evaluation) runs packed in such allocations, never on a
  login node;
* the user's pending job 3714886 holds the only interactive slot until it finishes; do not touch it.

Jobs checkpoint on the time guard (`slurm/common.sh`: SIGUSR1 300 s before the end → checkpoint → exit 99) and
request requeue; if an owner requeue is refused, `slurm/resubmit_until_done.sh` resubmits while the job exits 99
(`docs/PILOT.md` §7).

`slurm/common.sh` sets `TORCH_DISABLE_NATIVE_JIT=1`: torch 2.13 otherwise compiles Triton helpers at first use
and the compute nodes have no `Python.h` (every neural model failed in pilot job 3775157).

**Pass variables through the submitting environment** (`VAR=... sbatch script`), never `--export=ALL,VAR=...`:
values such as `--refit-seeds 1,2,3,4` contain commas, which `--export` splits.

```bash
cd /u/kdhande/agent-graph/agent-graph-v3
FC=/work/nvme/biha/kdhande_forecasting     # set explicitly: the Cray environment exports FC=ftn
mkdir -p $FC/logs
P=final                                     # pilot decision P1 (before the freeze: trcv2_provisional)
```

## 0. Point the configuration at the frozen outputs (edit, then review)

Add a profile `final` to `forecasting/configs/data.yaml`, modelled on `trcv2_provisional`, with:
* `corpus.index`;
* `labels.m2.calls_ledger`, `labels.m2.witness_ledger`, `labels.m2.freeze_record`;
* `labels.m2.benign_export` (after §1) — `labels.m2.target_templates` defaults to the file next to it;
* `labels.m3.per_execution`;
* `cache.dir: $FC/cache/final`;
* `splits.out_dir: $FC/splits/final`.

The approved policy is already the default; check that the profile does not override it:
`onset_boundary: checkpoint_issue`, `instance_end: final_issue`, `benign_policy: template_matched`,
`benign_selection_seed: 0`, `population: primary`, `evaluation.train_condition: all`,
`evaluation.selection_population: perturbed`, `evaluation.fit_val_population: selection`.

Login-safe check of the inputs:

```bash
PYTHONDONTWRITEBYTECODE=1 nice -n 19 $FC/venv/bin/python -B -m forecasting.scripts.pilot --out $FC/pilot/$P --profile $P --stages preflight
```

## 1. Benign pseudo-target export (pilot decision P2: before the pilot and before the cache)

The export reuses every frozen m2d intermediate read-only and recomputes only the decision step and the benign
witnesses; minutes are expected (estimate). It writes `benign_pseudotargets.jsonl.gz` and
`target_templates.jsonl.gz` (the frame template of every primary target, structure only), which D6 needs. It
refuses to finish unless the recomputed target calls equal the frozen calls ledger and the designated-unit alarm
count equals `evaluation.json`.

```bash
PYTHONDONTWRITEBYTECODE=1 nice -n 19 $FC/venv/bin/python -B -m forecasting.labels.export_benign_pseudotargets \
    --preflight --pkg <frozen m2d package> --scratch <its frozen run scratch>        # login-safe; writes nothing
# either alone (interactive slot, 2 SU/h, resumable) ...
PKG=<frozen m2d package> SCRATCH=<its frozen run scratch> OUT=$FC/labels/final \
    sbatch forecasting/slurm/export_benign_pseudotargets_interactive.sbatch
# ... or as the first step of the CPU-stages chain (§3)
```

Then set `labels.m2.benign_export: $FC/labels/final/benign_pseudotargets.jsonl.gz` in the `final` profile.
**The dataset cache must be built after this** (it stores each perturbed record's frame template). Without
target templates, `template_matched` excludes benign executions (`target_templates_unavailable`).

## 2. Content embeddings (Qwen3-Embedding-0.6B, 8,192 tokens; `docs/ENCODERS.md`)

Set `trace_index` (and a new `texts_dir`) in `configs/embed/qwen3_embedding_0.6b.yaml` to the frozen corpus. Any
`overrides` go into BOTH that file and `configs/content/qwen3_cached.yaml` (both carry `max_tokens: 8192`; the
token limit is part of the encoder id, so mismatched stores are refused).

Preferred: on the otherwise idle GPU of the CPU-stages allocation (§3, `EMBED_CONFIG=...`). Alternatives:

```bash
EC=forecasting/configs/embed/qwen3_embedding_0.6b.yaml
EMBED_CONFIG=$EC HF_HUB_OFFLINE=1 sbatch -p ghx4 forecasting/slurm/embed_interactive.sbatch    # 1 SU/h
$FC/venv/bin/python -m forecasting.scripts.embed_events --config $EC --stage status          # incl. truncation summary
```

`--stage verify` reports the number of truncated texts (expected 0 on the 86-trace sample; not guaranteed for the
corpus) and lists each one. The collect stage embeds both handoff views, so the sender-view sensitivity needs no
second run.

## 3. CPU stages: export → confound audit → dataset cache → split manifests

One `ghx4` 1-GPU allocation with 72 CPUs and 110 GB (1 SU/h), resumable by markers in `$FC/cpu_stages/<profile>/`
(`docs/PILOT.md` §9). The confound audit writes the strata table that the campaign split settings read.

```bash
PROFILE=$P sbatch forecasting/slurm/cpu_stages.sbatch
PROFILE=$P EMBED_CONFIG=forecasting/configs/embed/qwen3_embedding_0.6b.yaml HF_HUB_OFFLINE=1 \
    sbatch forecasting/slurm/cpu_stages.sbatch                    # + embeddings on the idle GPU
# sensitivity caches (own cache dirs): --profile sensitivity_handoff_sender_view
```

Manifests: `$FC/splits/final/<setting>[__<held_out>][__<variant>]__seed<k>.json`: in-distribution, held-out family /
topology / LEP (strict, coverage), within-campaign and held-out campaign. Feasibility checks refuse undersized
campaign splits (`_feasibility_summary.json`).

## 4. GPU timing pilot (one 2-hour allocation; `docs/PILOT.md`)

```bash
PILOT_DIR=$FC/pilot/$P PILOT_ARGS="--profile $P" HF_HUB_OFFLINE=1 sbatch forecasting/slurm/pilot_interactive.sbatch   # 4 SU (P3)
#   or on ghx4 (2 SU; queue ≈ 7 days):  ... sbatch -p ghx4 forecasting/slurm/pilot_interactive.sbatch
cat $FC/pilot/$P/projection.md
```

The pilot measures, per neural method on the GPU: training and inference throughput, peak memory (allocated,
reserved, host RSS, GPU utilization), epoch cost, batching efficiency (batch 8/16/32/64), checkpoint save/load
cost and the time-guard path; the widest configuration; on CPU: classical fits and one full evaluation report;
embedding throughput including 8,192-token texts. Then:
* replace the estimates in `docs/COMPUTE.md` with `projection.md`;
* set walltimes (≈ 2× the measured per-run time) and pool sizes (`CLASSICAL_POOL_K`, `EVAL_POOL_K`);
* the author approves the experiment matrix (D13, D14) and the deferred decisions.

## 5. Training under the shared protocol (primary setting)

Primary setting: M2, event level, in-distribution, split seed 0; training on all conditions (D2); HPO selection,
early stopping and Platt scaling on perturbed-only validation (D3; `--selection-population perturbed --fit-val
selection` are the defaults). Headline: perturbed-only test evaluation.

```bash
source forecasting/slurm/launch.sh $P          # defines launch_setting / evaluate_setting; submits nothing
export CLASSICAL_POOL_K=<from pilot> EVAL_POOL_K=<from pilot>
launch_setting m2_event_id $SPLITS/in_distribution__seed0.json "" full
AFTER=$FC_LAST_JOBS evaluate_setting m2_event_id $SPLITS/in_distribution__seed0.json "" full    # 72 reports
```

Run directories are `$FC/runs/<profile>/<name>/<manifest stem>/<method>`; `train.py` binds each to its split
manifest, cache and label policy (`data_binding.json`) and refuses any other (audit 2026-12-13, A2).

`launch_setting ... full` submits:
* **neural** (PropHunter, R-GCN, DyGFormer): an HPO array of `hpo.n_trials` tasks read from the config (8:
  trial 0 = the literature/official default + 7 seeded draws), then a refit array (`afterok`): the selection,
  the essential ablations (PropHunter 9, R-GCN 2, DyGFormer 3, one seed each) and 4 training seeds, one GPU each;
* **classical** (CPU): one pool of every HPO fit (20 per learned config; 1 for the position-only control) packed
  into 1-GPU allocations, then one pool of every selection, ablation (16 XGBoost groups) and seed refit.

Content-aware methods all get `configs/content/qwen3_cached.yaml`; a content-aware run without it refuses to
start. A trial index beyond the configured plan fails visibly.

## 6. Evaluation

`evaluate_setting` writes one report per prediction set (the selected trial, every seed and every ablation of every
method: 72 for the primary setting) in one CPU pool. Each report contains:

| block | contents |
|---|---|
| `headline_summary` (headline) | pooled perturbed-only AUROC/AUPRC; within-LEP AUROC (pair-weighted and equal-weight) and AUPRC with its own chance level; position-matched AUROC; joint LEP × handoff-landmark and LEP × event-landmark AUROC; for the method and the position-only control, with paired differences |
| `primary` | perturbed only, complete-evidence negatives, event + handoff level, CIs; `within_lep` (per-LEP cells, coverage, joint families) |
| `operational` | benign + perturbed, with its own threshold from the combined validation population |
| incomplete-evidence sensitivity | robust, decision-relevant; both scopes |
| strata | LEP, family, topology, campaign, wiring (metrics only with ≥ 20 alarmed and ≥ 20 negative executions) |
| position sensitivities | handoff and event landmarks, position-stratified metrics, matched-opportunity execution metrics |
| position-only control | same blocks, with paired differences |
| `lep_oracle_diagnostic` | the privileged LEP training-alarm-rate score: a diagnostic of what perturbation identity alone yields; never a method row or comparison |
| paired comparison | the method vs PropHunter |

Report the coverage next to every within-LEP and joint number: joint cells are sparse at `n_min = 20`.

Seed variation (audit 2026-12-13, A8): one report's CI covers test-sample variance only. After the evaluation
pool, aggregate each setting over the 5 training seeds and report the seed-matched differences vs PropHunter:

```bash
$FC/venv/bin/python -m forecasting.scripts.collect_seeds --run-dir $FC/runs/$P/m2_event_id/in_distribution__seed0
```
Thresholds come from validation, per scope (`threshold_populations` records which).

## 7. Secondary, generalization and sensitivity settings

The same functions, with other manifests or flags. Held-out settings use mode `seeds` (or the protocol D14 sets).

| setting | command |
|---|---|
| M3 (secondary target) | `launch_setting m3_event_id $SPLITS/in_distribution__seed0.json "--task m3" seeds`; evaluate with `"--task m3"` |
| handoff level | `"--level handoff"` |
| held-out LEP (strict primary, coverage), family, topology | `for f in $SPLITS/heldout_lep__*__strict__seed0.json; do k=$(basename $f .json); launch_setting m2_$k $f "" seeds && AFTER=$FC_LAST_JOBS evaluate_setting m2_$k $f "" seeds; done` (D14) |
| within-campaign / held-out campaign | the `within_campaign__*` / `heldout_campaign__*` manifests |
| training on perturbed executions only (D2 sensitivity) | `"--train-condition perturbed"` (also removes dependence on benign labels) |
| selection on all validation executions (D3 sensitivity) | `"--selection-population all"` |
| onset boundary (D1 sensitivities) | `"--boundary checkpoint_event"` / `"--boundary stage_start"`; manuscript literal: `--profile sensitivity_manuscript_boundary` |
| robust incomplete-evidence negatives in training | `--profile sensitivity_robust_incomplete` |
| benign policy (D6 sensitivities) | `--profile sensitivity_hash_template` (fixed hash, the 2026-12-02 rule) / `"--benign-policy union_over_templates"` / `designated_units_only` |
| benign template-selection replicates (evaluation only) | `evaluate_setting ... "--set policy.benign_selection_seed=K"` (K = 1..19; replicates of `template_matched`), or `labels/benign_sensitivity.py` (`docs/LABELS.md` §4.4) |
| handoff sender view | `--profile sensitivity_handoff_sender_view` (own cache) |
| timing confound | `telemetry_xgb_notime`, XGBoost `drop_temporal`, neural `no_temporal_*` ablations; campaign strata |
| split-local calibration | `MANIFEST=… PKG=… SCRATCH=… TARGET_TEMPLATES=<profile export>/target_templates.jsonl.gz sbatch forecasting/slurm/split_local_calibration.sbatch` per manifest (`train_units` recommended), then a separate cache with `--set labels.m2.calls_ledger=… --set labels.m2.witness_ledger=… --set labels.m2.benign_export=… --set cache.dir=…`; `train.py` refuses those labels with any other manifest |
| onset at the stage start (audit D-a) | `--profile $P+sensitivity_stage_start` (profiles compose with `+`) |
| encoder sensitivity | `CONTENT=forecasting/configs/content/gte_modernbert_cached.yaml` after embedding with `configs/embed/gte_modernbert_base.yaml` |
| repeated splits | split seeds 1 and 2 |

Refit sensitivities run at the selected configuration without re-tuning (D15), as costed in `docs/COMPUTE.md` §6.

## 8. Audit

```bash
$FC/venv/bin/python -B -m forecasting.scripts.audit_manifest            # regenerate docs/AUDIT_MANIFEST.{json,md}
$FC/venv/bin/python -B -m forecasting.scripts.audit_manifest --check    # verify hashes against the tree
```

Record the manifest hash with every run. `docs/AUDIT_GUIDE.md` is the independent auditor's entry point.

## 2026-12-14: approved protocol (supersedes the method roster and the order above where they differ)

* **Environment (N8).**
  * The torch / triton / numpy / PyG stack is a frozen copy, `$FC/pinned_site/20261214` (`TREE.sha256` 1bafa7fe…),
    loaded by `venv/lib/python3.11/site-packages/zz_forecasting_pinned_site.pth`.
  * Every job sets `PYTHONNOUSERSITE=1` (`slurm/common.sh`).
  * Test command: `PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 nice -n 19 ionice -c 3
    $FC/venv/bin/python -B -m pytest -q -p no:cacheprovider forecasting/tests/`
* **Rebuild after the freeze.**
  * Run export → cache (with evidence onsets; `labels.m2.replay_package`) → splits (`cluster_ticker`, salt v2,
    integrity checks) → embeddings → `scripts/evidence_overlap.py` (coverage report).
  * Then `python -m forecasting.scripts.prereg --profile final --split-manifest
    $SPLITS/in_distribution__seed0.json --out $FC/prereg/final/PREREGISTRATION.json`.
  * Commit the record before B8.
* **Roster** (`slurm/launch.sh`):
  * Neural: `prophunter gru dygformer`; R-GCN optional via `FC_NEURAL_METHODS`.
  * Classical: `structural xgboost_content` (primary) plus the diagnostics.
  * Ablations: claim-bearing ones with 3 seeds (`ablseed:` specs).
  * Selection and early stopping on the primary endpoint (`evaluation.endpoint`).
* **Confirmatory analysis.**
  * On validation first: `scripts/confirmatory.py --split val`. This applies the seed-escalation rule.
  * Then `--split test --prereg …`, once.
* **Packing (N6).** Use 4 default-class neural trials per GPU allocation only if `scripts/packing_test.py` meets the
  pre-specified rule (`docs/READINESS_REPORT_20261214.md` §9). The widest PropHunter region always runs alone.
