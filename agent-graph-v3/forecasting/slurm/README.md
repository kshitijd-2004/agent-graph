# Forecasting Slurm jobs on DeltaAI

All scripts share these settings:
* account `biha-dtai-gh`, one node, `--gpus-per-node=1`;
* explicit `--cpus-per-task` / `--mem`, `PYTHONDONTWRITEBYTECODE=1`;
* outputs and logs under `/work/nvme/biha/kdhande_forecasting/`;
* the venv interpreter `/work/nvme/biha/kdhande_forecasting/venv/bin/python`, by absolute path, with no
  Python module loaded (forecasting/env/ENVIRONMENT.md).

**None has been submitted.**  Tests (`tests/test_slurm.py`, `tests/test_pilot.py`):
* `bash -n` on every script, plus the 2-hour limit, the USR1 guard, `common.sh` / `fc_finish`, and no
  `--export=ALL,...` examples;
* the time-guard path with a real bash shell and a Python child that checkpoints on USR1 and exits 99;
* the resubmission loop with a fake `sbatch` / `sacct`;
* the CPU pool runner: concurrency, markers, resume, sharding, the signal path;
* `refit_one.sh`;
* the CPU-stages chain;
* a dry run of `launch.sh` with a fake `sbatch`: array sizes from the configs, 121 classical HPO fits,
  43 classical refits, 72 reports, equal to the projection.

## Accounting on DeltaAI (docs/COMPUTE.md §1, §5)

* **Every job must request a GPU.**  The job-submit plugin rejects GPU-less jobs ("Jobs requesting no GPU
  resources cannot be submitted on DeltaAI"), so CPU-only work runs inside 1-GPU allocations.
* **Billing is MAX_TRES.**  One GPU = 72 CPUs = 110 GiB = billing 1000.  A 1-GPU job with ≤ 72 CPUs and
  ≤ 110 GB is charged **1 SU/h on `ghx4`** and **2 SU/h on `ghx4-interactive`**, whatever its CPU and
  memory request below that.  SU = billing × elapsed s / 1000 / 3600.
* CPU work is therefore **packed** into 1-GPU allocations with up to 72 cores / 110 GB:
  * `cpu_stages.sbatch` (export → audit → cache → splits, plus optional embedding on the idle GPU);
  * `pool.sbatch` (classical HPO trials, classical refits, evaluation reports).
* Use the interactive partition (2×; one job per user) only for the pilot or urgent short jobs.
* Balance 788 SU (2026-12-03, `accounts`).

## Scripts

| script | partition | walltime | resources | purpose |
|---|---|---|---|---|
| `lib.sh` | n/a | n/a | n/a | sourced, side-effect free: `fc_method_info` / `fc_n_trials` (trial counts and ablation names via scripts/train.py's loader), `fc_refit_specs`, `fc_refit_pred_dir` |
| `common.sh` | n/a | n/a | n/a | sourced by every job: environment, preflight, time guard, requeue, `fc_run_guarded(_many)`, **`fc_run_pool`**, `fc_seconds_left`; sources `lib.sh` |
| `pilot_interactive.sbatch` | ghx4-interactive | 2 h | 72 CPU, 110G | GPU timing pilot (docs/PILOT.md), resumable stages; `sbatch -p ghx4 ...` for the 1 SU/h variant |
| `cpu_stages.sbatch` | ghx4 | 12 h | 72 CPU, 110G | benign export → confound audit → dataset cache → split manifests (markers; resumable); `EMBED_CONFIG=...` adds the embedding pipeline on the GPU |
| `pool.sbatch` | ghx4 | 24 h | 72 CPU, 110G | runs a file of shell commands `POOL_K` at a time (`POOL_THREADS` each); array = shards; resumable |
| `hpo_array.sbatch` | ghx4 | 24 h per task | 16 CPU, 100G | neural HPO trials as an array (`--array=0-<n_trials-1>`; `n_trials` from the config); optional `TRIALS_PER_TASK` GPU sharing |
| `refit_array.sbatch` | ghx4 | 24 h per task | 16 CPU, 100G | selection + ablations + seeds of one neural method, one GPU per task (`REFITS`) |
| `refit_one.sh` | (inside jobs) | n/a | n/a | one `train.py --select` refit in its own run directory (parallel-safe) |
| `hpo_interactive.sbatch` | ghx4-interactive | 2 h | 16 CPU, 100G | HPO trials sequentially (default: all `n_trials` of the config; skips DONE) |
| `train.sbatch` / `train_interactive.sbatch` | ghx4 / ghx4-interactive | 24 h / 2 h | 16 CPU, 100G | train one method config, resumable |
| `embed_interactive.sbatch` | ghx4-interactive (or `-p ghx4`) | 2 h | 16 CPU, 96G | collect + embed + verify in one allocation |
| `embed_collect.sbatch` / `embed_array.sbatch` | ghx4 | 4 h | 8 / 16 CPU | embedding stage 1 / stage 2 (one task per shard) |
| `eval.sbatch` | ghx4-interactive | 1 h | 16 CPU, 64G | one `forecasting.scripts.evaluate` report (many: `evaluate_setting`) |
| `run_module.sbatch` | ghx4 | 8 h | 16 CPU, 100G | any module |
| `confound_audit.sbatch` | ghx4 | 4 h | 8 CPU, 100G | full-corpus confound audit (also a step of `cpu_stages.sbatch`) |
| `resubmit_until_done.sh` | login node | n/a | n/a | resubmit a resumable job while it exits 99 / times out (no requeue permission needed) |
| `launch.sh` | login node | n/a | n/a | `launch_setting` / `evaluate_setting` (docs/PILOT.md §11) |

`export_benign_pseudotargets*.sbatch` and `split_local_calibration.sbatch` belong to the labels
workstream.

Partition facts (`sinfo`, `scontrol show partition`, `sacctmgr`, 2026-12-02/03):
* `ghx4`:
  * MaxTime 2-00:00:00, default 30 min;
  * nodes with 4× GH200 120GB, 288 CPUs, 485 GB; `DefMemPerGPU` 113,000 MB;
  * queue waits about 7 days (a `--test-only` estimate on 2026-12-03).
* `ghx4-interactive`: MaxTime 02:00:00; QoS `qos_ghx4int` with MaxJobsPU 1 and **MaxSubmitPU 1**.
  * A second submission is rejected while one job is pending or running.
  * The user's pending job 3714886 currently holds that slot.
* `full` and `test` allow only account `bbka-dtai-gh`.
* `scontrol show config`: `JobRequeue=0` (scripts set `--requeue`), `PreemptMode=REQUEUE`,
  `MaxBatchRequeue=5`, `KillWait=30`, `OverTimeLimit=0`, `PriorityFlags=MAX_TRES`,
  `JobSubmitPlugins=lua`; Slurm 25.11.8.

Before the first submission (once):
```bash
mkdir -p /work/nvme/biha/kdhande_forecasting/logs     # Slurm does not create --output dirs
```

## Time guard and resume

* Every job script sets `#SBATCH --signal=B:USR1@300 --requeue --open-mode=append`.
* About 300 s before the walltime (Slurm may signal up to 60 s early), `common.sh` forwards SIGUSR1 to
  the Python process(es):
  * `forecasting.scripts.train` checkpoints `ckpt_last.pt` at the next minibatch and exits 99;
  * `forecasting.scripts.embed_events` commits the current chunk and exits 99;
  * `forecasting.scripts.pilot` lets the running trainer checkpoint, records its state and exits 99;
  * `fc_run_pool` signals every running line, starts no new line and exits 99 when lines remain.
    Classical trials are not interruptible: a running one exits 99 and is re-run.
* `--stop-before-end $FC_STOP_BEFORE_END` (420 s) keeps the embedding and the pilot from starting work
  they cannot finish (`SLURM_JOB_END_TIME`).
* Stop latency of training = the rest of a validation pass + one minibatch.  The pilot measures it and
  checks the full-scale worst case against 240 s.
* `fc_finish` treats exit 99, or any non-zero exit after a time-guard signal, as **resumable** and runs
  `scontrol requeue $SLURM_JOB_ID`:
  * training always passes `--resume`; embedding skips stored hashes; pools and the CPU stages skip
    finished lines and steps (markers);
  * requeues are bounded by `FC_MAX_RESTARTS` (20);
  * `FC_REQUEUE=0` disables them;
  * whether an owner may requeue is unverified.

  The fallback needs no requeue permission:

  ```bash
  EMBED_CONFIG=forecasting/configs/embed/qwen3_embedding_0.6b.yaml HF_HUB_OFFLINE=1 \
      bash forecasting/slurm/resubmit_until_done.sh -n 6 -- forecasting/slurm/embed_interactive.sbatch
  ```
* **Passing variables**: always use the submitting environment (`VAR=... sbatch script`, sbatch's default
  `--export=ALL`).  `--export=ALL,VAR=...` splits on commas, which breaks values such as
  `--refit-seeds 1,2,3,4` or `--ablations no_content,no_temporal_scalars`.
* Every job starts with `check_env.py --require-gpu`, which prints versions and the GPU and runs a bf16 +
  SDPA smoke test.  Exit 3 means no usable GPU.

## Order of jobs (docs/PILOT.md)

1. Benign export (`export_benign_pseudotargets_interactive.sbatch`, or the first step of
   `cpu_stages.sbatch`).  The dataset caches, the pilot's included, must be built after it (D6
   `target_templates.jsonl.gz`).
2. Timing pilot (`pilot_interactive.sbatch`; it builds its own small cache, manifests and embedding
   store).
3. `cpu_stages.sbatch`: audit → cache → splits (+ embeddings on the idle GPU).  It can be submitted
   before or during the pilot, because the `ghx4` queue is long.
4. `launch_setting` / `evaluate_setting` with the pool sizes from the pilot.

## Common commands

```bash
cd /u/kdhande/agent-graph/agent-graph-v3
# timing pilot (docs/PILOT.md §8)
PILOT_DIR=/work/nvme/biha/kdhande_forecasting/pilot/final PILOT_ARGS="--profile final" HF_HUB_OFFLINE=1 \
    sbatch forecasting/slurm/pilot_interactive.sbatch
# CPU stages (+ embeddings) in one ghx4 allocation
PROFILE=final EMBED_CONFIG=forecasting/configs/embed/qwen3_embedding_0.6b.yaml HF_HUB_OFFLINE=1 \
    sbatch forecasting/slurm/cpu_stages.sbatch
# embedding alone
EMBED_CONFIG=forecasting/configs/embed/qwen3_embedding_0.6b.yaml HF_HUB_OFFLINE=1 sbatch -p ghx4 forecasting/slurm/embed_interactive.sbatch
/work/nvme/biha/kdhande_forecasting/venv/bin/python -m forecasting.scripts.embed_events \
    --config forecasting/configs/embed/qwen3_embedding_0.6b.yaml --stage status     # login node: reads shard files only
# one configuration
CONFIG=forecasting/configs/rgcn.yaml RUN_DIR=/work/nvme/biha/kdhande_forecasting/runs/rgcn_m2_seed0 \
    TRAIN_ARGS="--profile final --split-manifest <m.json> --content-config forecasting/configs/content/qwen3_cached.yaml" \
    sbatch forecasting/slurm/train.sbatch
# HPO of one method by hand (launch.sh does this): the array size comes from the config
source forecasting/slurm/lib.sh
N=$(fc_n_trials forecasting/configs/prophunter.yaml)                    # 8
CONFIG=forecasting/configs/prophunter.yaml HPO_DIR=/work/nvme/biha/kdhande_forecasting/hpo/prophunter_m2 TRAIN_ARGS="..." \
    sbatch --array=0-$((N - 1))%4 forecasting/slurm/hpo_array.sbatch
# a pool of CPU commands (one per line; $FC_PY expands in the job)
POOL_FILE=<file> POOL_K=12 POOL_THREADS=4 sbatch --array=0-0 forecasting/slurm/pool.sbatch
# one evaluation report
EVAL_ARGS="--profile final --split-manifest <m.json> --val-pred <run>/selected/val_pred.npz --test-pred <run>/selected/test_pred.npz --out <run>/report.json" \
    sbatch forecasting/slurm/eval.sbatch
```

A trial is complete when `HPO_DIR/trials/<k>/result.json` exists (`hpo_array` / `hpo_interactive` also
write `HPO_DIR/trial_<k>/DONE`).  A pool line is complete when `<POOL_FILE>.done/<md5 of the line>` exists.

## Interface assumptions (scripts/train.py; confirmed by the lead)

1. `python -m forecasting.scripts.train --config <method yaml> --run-dir <dir> --resume --split-manifest
   <splits.json> [data / content flags]`.
2. Exit code **99** after an interruption (checkpoint saved, resumable); 0 only when finished.
3. `--trial-index K` runs trial K of `hpo.sample_configs(space, n_trials, seed)` (K < `hpo.n_trials`).  All
   trials of one method and setting share ONE run directory.
4. `--select [--ablations a] [--refit-seeds s]` selects the best finished trial and writes `selected/`
   (+ `ablations/<a>/`, `seeds/seed<s>/`).  `refit_one.sh` runs each ablation and seed in its own run
   directory, which links `trials/` and `trials_plan.json`, so refits can run in parallel.

Monitoring: `squeue -u $USER`; logs in `/work/nvme/biha/kdhande_forecasting/logs/<job-name>-<jobid>.out`;
pool lines log to `<run>/<method>/logs/` and next to each report.
