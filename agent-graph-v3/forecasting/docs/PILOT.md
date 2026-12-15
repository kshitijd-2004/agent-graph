# GPU timing pilot and launch commands

* Code: `scripts/pilot.py`.
* Job: `slurm/pilot_interactive.sbatch`; fallback loop: `slurm/resubmit_until_done.sh`.
* Tests: `tests/test_pilot.py` (11) and `tests/test_slurm.py` (10).  They run on CPU with a synthetic
  corpus and the dummy encoder, about 50 s + 20 s on the login node.

**Not submitted.**  Every time below is an estimate unless marked measured.

## 1. Purpose (requirement 7)

Before the final experiment matrix is approved (D13, D14), replace the speculative unit costs of
`docs/COMPUTE.md` §3 with measurements on one GH200, and project the full-corpus cost in GPU-h, CPU-h and SU
with the same rows as COMPUTE.md §6 (`projection.json`, `projection.md`).

## 2. What is measured and which estimate it replaces

| measurement | how (stage) | replaces / decides |
|---|---|---|
| **throughput**, training: events/s, executions/s, instances/s (steady state) | optimizer-step hook (CUDA-synchronized) + epoch boundaries (`neural_default`, `neural_widest`) | neural epoch cost (COMPUTE §3) |
| **throughput**, inference: events/s, instances/s, ms per event | validation passes; `selected/runtime.json` (validation + test) | per-run overhead |
| **peak memory**: `torch.cuda.max_memory_allocated` and `max_memory_reserved` of the training loop and of the whole run (peaks kept across the trainer's and the inference timer's resets); host RSS (VmHWM, polled VmRSS); GPU utilization (nvidia-smi, 1 sample / 2 s) | `ResourceMonitor`, `TrainProbe` (every training stage) | neural GPU sharing (after the pilot); RSS → pool sizes |
| **epoch cost**: per epoch train / validation / checkpoint seconds; epoch 0 (featurizer fit + featurization) vs steady state; call → `fit` start (data load) | `TrainProbe.summary` (`neural_default`: 3 epochs) | epoch cost; per-run overhead (featurization, load) |
| **batching efficiency**: throughput, steady epoch seconds, peak memory at `batch_executions` 8 / 16 / 32 / 64 on the SAME 512 training executions (2 epochs, no in-fit validation); efficiency = throughput ratio / batch ratio vs the configured 16 | `batching` | whether a batch size other than 16 is worth proposing (decision after the pilot) |
| **checkpoint overhead**: `torch.save` seconds and bytes of `ckpt_last.pt` / `ckpt_best.pt` / `model.pt` per epoch; `torch.load` seconds | `TrainProbe` (`torch.save` wrapper); `checkpoint` | epoch cost (checkpoint term) |
| **time-guard path**: SIGUSR1 sent after half an epoch's steps → seconds to the mid-epoch checkpoint, exit 99; the same command again → seconds to the first optimizer step after resume, completion | `checkpoint` (small subset, 1 epoch) | full-scale guard check (validation pass + step + checkpoint ≤ 240 s); resume cost of 2-h interactive slots |
| **widest configuration** (R-GCN 256 / 3 layers / 16 bases; DyGFormer 256 / 64 / 2 layers / L 64 / P 1; PropHunter 256 / 2 layers / 20 neighbours / MLP messages with the `last` aggregator — never the D5-excluded mean + MLP cell, checked with `training.hpo.excluded_by`) | `neural_widest` (1 epoch) | widest factor (high end of HPO / refit costs); memory peak |
| **classical fits**: wall, process CPU seconds (all threads: effective cores), peak RSS, selection inference | `classical` (one fit + selection per configuration) | classical fit cost (CPU-h); RSS → `CLASSICAL_POOL_K` |
| **evaluation**: wall, CPU seconds, RSS of one report with every block (primary, operational, landmark / position, within-LEP, joint LEP × position, headline, LEP-oracle diagnostic) at the production bootstrap size | `evaluate` | evaluation CPU-h; RSS → `EVAL_POOL_K` |
| **embedding**: tokens/s, padded tokens/s, padding factor, chars/token, model load, peak GPU memory (production config); **long texts**: the 256 longest texts of the sample and a full batch AT the 8,192-token limit (D4; synthetic, truncated exactly as production texts) → tokens/s and peak memory, length distribution | `embed` | embedding GPU-h (overall and long-text rate, long-text token share); memory at the limit |
| **CPU stages**: dataset cache (per trace), split manifests (full index: exact) | `cache`, `splits` | cache and split CPU-h |

The projection uses measured units wherever they exist and lists the rest:
* the unit's provenance is in `projection.json` `provenance`;
* `measured_units` and `assumed_units` name the measured and the still-assumed units;
* `remaining_assumptions` lists what the pilot cannot measure: epochs to early stopping (15–30), the HPO
  mix between the default and the widest point, linear scaling, the number of campaigns, pool scheduling,
  queue waits and the billing rule.

## 3. Design

**Sample** (stage `sample`, index only).
* `--per-cell 80` executions are drawn with `random.Random(20261202)` from each of the 18 cells of task
  family × topology × condition.
* The `--n-longest 40` longest executions are added (memory peaks; the longest has 267 events).
* On the current index (login node, 2026-12-03): **1,476 executions, 75,704 events**.  That is 5.8% of
  events and 6.6% of Σ*T*²; *T* mean 51.3.

| stage | entry point (in-process) | records |
|---|---|---|
| `preflight` | configs, index, ledgers, benign export, encoder spec, WIDEST vs `hpo.space` + `exclude`, stage budgets | `preflight.json`; fails on missing inputs |
| `sample` | trace index | sample, corpus statistics |
| `cache` | `scripts/build_dataset.py --trace-ids <sample>` | wall, CPU, RSS, counts, benign-export availability |
| `splits` | `scripts/make_splits.py --seeds 0` (all settings, full index) | wall, CPU, RSS (exact production cost); manifests |
| `embed` | `scripts/embed_events.py --stage all` (production embed config, sample only) + long-text benchmark | see §2 |
| `neural_default` | `scripts/train.py --n-trials 1` (trial 0 = default), 3 epochs, then selection | see §2 |
| `classical` | `scripts/train.py --n-trials 1`, one fit + selection per configuration | see §2 |
| `evaluate` | `scripts/evaluate.py` (PropHunter vs the position control, every block) | see §2 |
| `neural_widest` | `scripts/train.py --trial-index 0` at the widest point, 1 epoch | see §2 |
| `checkpoint` | torch.load of the default run's files; guard run + resume on the small subset | see §2 |
| `batching` | `scripts/train.py --trial-index 0`, 2 epochs, `batch_executions` ∈ `--batch-sizes`, small subset | see §2 |
| `project` | `budget_rows` with the measured units | `projection.{json,md}` |

* **Small subset.**  `splits/pilot_small.json` is the in-distribution manifest restricted to 512
  training and 64 validation executions of the sample, with no test.  It gives every batch size and the
  guard measurement the same data.
* **Instrumentation without changing the trainer.**  The pilot observes `train.main` only inside its own
  process, through:
  * PyTorch's public optimizer-step hook;
  * thin wrappers of `NeuralForecaster._val_metric / _score / _save / fit` and `scripts.train.fit_one`;
  * `torch.save` and `torch.cuda.reset_peak_memory_stats`.

  If those internals are renamed, the measurements degrade to `null`; the trainer is unaffected.  Every
  measurement function works on CPU and reports `None` for the CUDA-only fields (tested).
* **Idempotent and resumable.**  Each stage writes `measurements/<stage>.json` and is skipped afterwards
  (`--redo <stage>` forces it).  Training resumes from `ckpt_last.pt`; embedding skips stored hashes.
  On SIGUSR1/SIGTERM the running trainer checkpoints, the pilot exits 99 and the same command continues.
* **Deadline check.**  A stage is not started when less than its budget plus `--stop-before-end`
  (420 s) remains before `SLURM_JOB_END_TIME` (exit 99).
* **Budgets.**  A training run that exceeds its budget is stopped through the checkpoint path and
  recorded as `partial`, with the measured step throughput.
* **Login-node policy.**  Only `preflight` and `project` run outside a Slurm job.

## 4. Time plan in one 2-hour allocation

| stage | estimate (sample = 5.8% of events) | cap (s) | cap basis |
|---|---|---|---|
| job preflight (`check_env`) + `preflight` + `sample` | ≤ 2 min | 120 | |
| `cache` | 1–2 min (1,476 reads × 21–55 ms + labels) | 300 | start check |
| `splits` | ≈ 1 min (index only) | 120 | start check |
| `embed` + long-text benchmark | 3–6 min: collect ≈ 1 min; ≈ 7.3M tokens at 106k–349k tokens/s; 2 model loads; tokenizing ≈ 31k texts; ≈ 0.5M + 0.26M long-text tokens | 600 | start check + chunk deadline |
| `neural_default` × 3 | 1–3 min each (3 × 0.5–3 min × 5.8% + featurization + inference) | 3 × 600 | per-run budget |
| `classical` × 7 | 2 s – 3.5 min each ((0.01–1.0 h) × 5.8%) | 900 | fits are not interruptible; each starts only with ≥ 300 s + 420 s left |
| `evaluate` | ≈ 1 min (6.9 s per 33k rows × 100 replicates → ≈ 15k rows × 2,000) | 420 | start check |
| `neural_widest` × 3 | ≤ 1 min each (1 epoch × 1.5–4×) | 3 × 300 | per-run budget |
| `checkpoint` × 3 | ≤ 1 min each (1 epoch on 512 executions + 2 start-ups) | 3 × 150 | per-run budget |
| `batching` × 3 × 4 | 15–45 s each (2 epochs on 512 executions) | 12 × 60 | per-run budget |
| `project` | < 10 s | 60 | |
| **total** | **≈ 30–55 min** expected | **6,390 s (106.5 min) if every cap is hit** | usable 7,200 − 420 = 6,780 s: margin 390 s |

`pilot.time_plan` computes this table, and `tests/test_pilot.py` asserts that it fits.  If the estimates
are badly wrong, the caps bound each stage, and the remaining stages run after a resubmission of the same
command.

## 5. Outputs and how to use them

* `<out>/preflight.json`.
* `<out>/measurements/*.json`: one per stage and run, with host and Slurm job id.
* `<out>/runs/<method>__<variant>/`: train.py run directories.
* `<out>/projection.{json,md}`.  `projection.json` holds:
  * `units` with `provenance`;
  * `rows` (GPU-h, CPU-h, SU per row) and `totals` (three columns, share of the balance);
  * `measurements` (per-method throughput, memory, epoch, batching, checkpoint tables);
  * `time_guard_check`;
  * `remaining_assumptions`.

After the pilot:
1. Replace COMPUTE.md §3 with `projection.md` and bring D13 / D14 to the author with the measured
   ranges.
2. Set the pool sizes in `launch.sh` from the measured RSS:
   * `CLASSICAL_POOL_K` = min(72 / 4, 99 GB / `units.fit_rss_gb`);
   * `EVAL_POOL_K` = min(72 / `units.eval_cores`, 99 GB / `units.eval_rss_gb`).
3. Set walltimes to about 2× the measured per-run time.
4. If `time_guard_check` shows a full-scale validation pass + step + checkpoint above 240 s, use `ghx4`
   (not 2-h interactive slots) for that method's training.  Otherwise a signal during validation can
   cost up to one epoch.
5. Decide neural GPU sharing (`TRIALS_PER_TASK`) from the peak reserved memory and the GPU utilization,
   and a batch size from the batching table, or keep 16.
6. Re-project with the exact number of unique tokens once the production collect has run (login node,
   reads JSON only):

```bash
python -m forecasting.scripts.pilot --out $FC/pilot/final --stages project \
    --full-collect-manifest <production texts_dir>/collect_manifest.json
```

## 6. Decisions strictly necessary before the pilot (everything else in D7–D17 waits for it)

| # | decision | why it is needed to run the pilot correctly | recommendation |
|---|---|---|---|
| P1 | **Corpus / data profile** the pilot runs on (`--profile`) | the sample, cache, splits and labels come from it | `final` once frozen.  The per-event costs transfer, so the provisional profile is acceptable if the freeze is late.  Re-project later with `--profile final --stages splits,project --redo splits` inside any Slurm job (minutes; the measured costs are kept, and the corpus totals stay those of the provisional sample, a few % difference at most) |
| P2 | **Benign export before the pilot** (order export → cache; D2, D6) | the pilot trains on all conditions only if its cache has the benign pseudo-targets, and the cache needs `target_templates.jsonl.gz` next to the export for the D6 `template_matched` benign labels (otherwise those benign executions are excluded, reason `target_templates_unavailable`) | run the export first (minutes, CPU; §9).  Without it the pilot still runs on perturbed executions only, and the projection scales per event (stated as an assumption) |
| P3 | **Partition** of the pilot | `ghx4-interactive` (4 SU; starts within the 2-h class, but only after job 3714886 releases the single slot) or `ghx4` (2 SU; queue of about 7 days) | interactive, as soon as the slot is free |
| — | already decided, used as is | D4 (8,192-token limit: production embed config), D5 (widest PropHunter point = MLP + `last`), D2 / D3 (train all conditions; perturbed-only validation for early stopping and selection), the search protocol (trial 0 = default) | — |

Not needed before the pilot, and deferred by requirement 8:
* D7–D12, D16, D17;
* D13 (essential set; proposal in COMPUTE §4) and D14 (held-out protocol);
* D15 (sensitivity refits);
* whether ablations get seeds; neural GPU sharing; batch size; pool sizes; walltimes;
* the author/PI question of a CPU allocation elsewhere (COMPUTE §1).

## 7. Two-hour interactive compatibility and requeue

Partition and QoS facts (read-only `scontrol show partition`, `sacctmgr show qos`, `scontrol show config`,
2026-12-02/03):
* `ghx4-interactive`: MaxTime 02:00:00; QoS `qos_ghx4int` with **MaxJobsPU 1 and MaxSubmitPU 1**.
* `JobRequeue=0`, `PreemptMode=REQUEUE`, `MaxBatchRequeue=5`, `KillWait=30`, `OverTimeLimit=0`;
  Slurm 25.11.8.
* `--signal=B:USR1@300` arrives 300–360 s before the end.

| script | `--time` | time guard → checkpoint | exit 99 | note |
|---|---|---|---|---|
| `pilot_interactive` | 02:00:00 | as train; per-stage start check against `SLURM_JOB_END_TIME` | yes | 72 CPUs / 110 GB (same 2 SU/h); OMP threads 16 like the production neural jobs |
| `embed_interactive` | 02:00:00 | USR1 → current chunk committed, exit 99; `--stop-before-end 420` | yes | |
| `train_interactive` | 02:00:00 | USR1 → `ckpt_last.pt` at the next minibatch | yes | stop latency = rest of a validation pass + one batch (the pilot measures it) |
| `hpo_interactive` | 02:00:00 | as train | yes | trials default to the config's `hpo.n_trials` |
| `eval` | 01:00:00 | none (deterministic, re-run) | no | many reports: `evaluate_setting` (one `ghx4` pool) |

**Requeue.**  Every script sets `#SBATCH --requeue` (required because `JobRequeue=0`).  `fc_finish` runs
`scontrol requeue` after exit 99.  Whether an owner may requeue is **not verified**, because no job may be
submitted.  The fallback `slurm/resubmit_until_done.sh` needs no requeue permission and is tested with a
fake `sbatch`/`sacct`.  Classical fits are not interruptible: a pool line that receives the signal exits
99 and is re-run.

## 8. Commands: pilot

```bash
cd /u/kdhande/agent-graph/agent-graph-v3
FC=/work/nvme/biha/kdhande_forecasting
mkdir -p $FC/logs
P=final        # data profile (P1); before the freeze: trcv2_provisional
# 0) login-node preflight (reads configs / index / file metadata only)
PYTHONDONTWRITEBYTECODE=1 nice -n 19 $FC/venv/bin/python -B -m forecasting.scripts.pilot --out $FC/pilot/$P --profile $P --stages preflight
# (A) one ghx4-interactive allocation (only when job 3714886 no longer holds the slot); self-requeues on exit 99
PILOT_DIR=$FC/pilot/$P PILOT_ARGS="--profile $P" HF_HUB_OFFLINE=1 sbatch forecasting/slurm/pilot_interactive.sbatch
# (B) same, without in-job requeue (login node, inside tmux/screen)
PILOT_DIR=$FC/pilot/$P PILOT_ARGS="--profile $P" HF_HUB_OFFLINE=1 \
    bash forecasting/slurm/resubmit_until_done.sh -n 4 -- forecasting/slurm/pilot_interactive.sbatch
# (C) ghx4 instead (2 SU instead of 4; queue wait about 7 days)
PILOT_DIR=$FC/pilot/$P PILOT_ARGS="--profile $P" HF_HUB_OFFLINE=1 sbatch -p ghx4 forecasting/slurm/pilot_interactive.sbatch
cat $FC/pilot/$P/projection.md
```

Variables are passed through the submitting environment (`VAR=... sbatch`, sbatch's default
`--export=ALL`), never as `--export=ALL,VAR=...`.  `--export` splits on commas, which breaks values such as
`--refit-seeds 1,2,3,4`.

## 9. Commands: CPU stages (benign export → confound audit → dataset cache → split manifests)

One `ghx4` 1-GPU allocation with 72 CPUs and 110 GB (1 SU/h).  The steps run in dependency order (the
cache must follow the export, D6) and are resumable by markers in `$FC/cpu_stages/<profile>/`.  With
`EMBED_CONFIG` set, the embedding pipeline runs in parallel on the allocation's otherwise idle GPU.

```bash
PROFILE=final sbatch forecasting/slurm/cpu_stages.sbatch
PROFILE=final EMBED_CONFIG=forecasting/configs/embed/qwen3_embedding_0.6b.yaml HF_HUB_OFFLINE=1 \
    sbatch forecasting/slurm/cpu_stages.sbatch                     # + embeddings on the idle GPU
# only the export, before the pilot (P2), in the interactive slot (2 SU/h; expected minutes):
sbatch forecasting/slurm/export_benign_pseudotargets_interactive.sbatch
PYTHONDONTWRITEBYTECODE=1 nice -n 19 $FC/venv/bin/python -B -m forecasting.labels.export_benign_pseudotargets --preflight   # login-safe
```

## 10. Commands: embedding generation (default encoder)

Before running, set `trace_index` (and a new `texts_dir`) of `configs/embed/qwen3_embedding_0.6b.yaml` to
the frozen corpus.  Any `overrides` go into BOTH the embed config and `configs/content/qwen3_cached.yaml`.
Preferred: co-scheduled in `cpu_stages.sbatch` (§9).  Alternatives:

```bash
EC=forecasting/configs/embed/qwen3_embedding_0.6b.yaml
EMBED_CONFIG=$EC HF_HUB_OFFLINE=1 sbatch -p ghx4 forecasting/slurm/embed_interactive.sbatch    # 1 SU/h
EMBED_CONFIG=$EC HF_HUB_OFFLINE=1 sbatch forecasting/slurm/embed_interactive.sbatch            # interactive, 2 SU/h
$FC/venv/bin/python -m forecasting.scripts.embed_events --config $EC --stage status
EMBED_CONFIG=forecasting/configs/embed/gte_modernbert_base.yaml HF_HUB_OFFLINE=1 sbatch -p ghx4 forecasting/slurm/embed_interactive.sbatch   # optional sensitivity
```

## 11. Commands: final training (`slurm/launch.sh`)

```bash
cd /u/kdhande/agent-graph/agent-graph-v3
source forecasting/slurm/launch.sh final          # defines the functions; submits nothing
# pool sizes from the pilot (§5), e.g.:
export CLASSICAL_POOL_K=12 EVAL_POOL_K=16
# ---- ESSENTIAL: primary setting (M2, event level, in-distribution, split seed 0; train all conditions;
#      selection on perturbed-only validation)
launch_setting m2_event_id $SPLITS/in_distribution__seed0.json "" full
AFTER=$FC_LAST_JOBS evaluate_setting m2_event_id $SPLITS/in_distribution__seed0.json "" full    # 72 reports
# ---- OPTIONAL, recommended (D14 after the pilot): M3 (HPO + seeds), held-out LEP strict
launch_setting m3_event_id $SPLITS/in_distribution__seed0.json "--task m3" seeds
AFTER=$FC_LAST_JOBS evaluate_setting m3_event_id $SPLITS/in_distribution__seed0.json "--task m3" seeds
for f in $SPLITS/heldout_lep__*__strict__seed0.json; do
    k=$(basename "$f" .json)
    launch_setting m2_$k "$f" "" seeds && AFTER=$FC_LAST_JOBS evaluate_setting m2_$k "$f" "" seeds
done
```

What `launch_setting` submits per setting (MODE `full`):
* **Neural**, per method:
  * an HPO array `--array=0-$((n_trials-1))%4`, with `n_trials` read from the config (8);
  * a refit array (`afterok`): selection + essential ablations + 4 seeds, one GPU each (PropHunter 14
    tasks, R-GCN 7, DyGFormer 8).
* **Classical**:
  * one HPO pool of 121 fits (`pool.sbatch`, 2 allocations);
  * one refit pool of 43 lines (`afterok`).

`evaluate_setting` submits one pool of one report per prediction set.  `tests/test_slurm.py` dry-runs all
of this with a fake `sbatch`.

Other settings use the same functions:
* the held-out family / topology / LEP coverage / campaign manifests;
* `"--level handoff"`;
* the sensitivities that retrain at the selected configuration (D15):
  * onset boundary `--boundary checkpoint_cutoff`;
  * `--profile sensitivity_robust_incomplete`;
  * `--profile sensitivity_handoff_sender_view` with its own cache;
  * the split-local calibration cache;
  * `--train-condition perturbed`;
  * the encoder sensitivity with `CONTENT=forecasting/configs/content/gte_modernbert_cached.yaml`.

These are single refits, as costed in COMPUTE.md §6.  Benign template-selection replicates are
evaluation-time relabelling: `evaluate_setting ... "--set policy.benign_selection_seed=K"`.
