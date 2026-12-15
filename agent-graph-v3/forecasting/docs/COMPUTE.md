# Compute: GPU-hours, CPU-hours and DeltaAI service units

Status 2026-12-03.  **No job has run; nothing was submitted.**  Every cost below is an **estimate** until
the timing pilot (`docs/PILOT.md`) replaces its unit cost with a measurement.  The budget rows are produced
by code (`scripts/pilot.py::budget_rows`): the pilot's `projection.md` has exactly the rows of §6, with
measured units.

```bash
# regenerate the tables of this document (login node: reads the trace index and the configs, < 1 s)
python -m forecasting.scripts.pilot --out <dir> --stages project --assumed     # -> <dir>/projection_assumed.{json,md}
```

Three quantities, never mixed:

* **GPU-h**: GPU-hours of work that needs a GPU: neural training and inference, embedding generation,
  the pilot allocation.  One run per GPU.
* **CPU-h**: CPU core-hours reserved: wall-hours × cores given to the task.  That is 4 per classical fit
  (its `n_jobs`), 1 per evaluation report and 1 per single-process stage (benign export, confound
  audit, dataset cache, split manifests, text collection).  The CPU cores a GPU job uses for its own
  driver are part of that GPU job and are not counted again.  **CPU-h are never added to GPU-h.**
* **SU**: the DeltaAI charge that follows from how the work must be packaged on this allocation (§1, §5).

## 1. Resources available to this project (read-only checks, 2026-12-03)

| fact | value | source |
|---|---|---|
| cluster | `delta-gh` (DeltaAI) is the only cluster in this Slurm database | `sacctmgr show cluster` |
| associations of the user | `biha-dtai-gh` and `noalloc` (QoS `noalloc` has MaxSubmitPU 0: cannot submit) | `sacctmgr show assoc user=$USER`, `sacctmgr show qos` |
| balance | **788 SU** of 1,749 deposited (`biha-dtai-gh`) | `accounts` |
| partitions usable by `biha-dtai-gh` | `ghx4` (default; MaxTime 2 days; 150 nodes), `ghx4-interactive` (MaxTime 2 h; QoS `qos_ghx4int` MaxJobsPU 1, MaxSubmitPU 1) | `sinfo -s`, `scontrol show partition` |
| partitions not usable | `full` and `test`: `AllowAccounts=bbka-dtai-gh` only | `scontrol show partition` |
| node | every `gh*` node: 4× GH200 120 GB, 288 CPUs, 485,760 MB; `DefMemPerGPU` 113,000 MB | `scontrol show partition`, `sinfo` |
| CPU-only jobs | **rejected**: `sbatch --test-only -A biha-dtai-gh -p ghx4 -c 16 --mem=32G …` → "Jobs requesting no GPU resources cannot be submitted on DeltaAI." (job-submit plugin `lua`) | lead's `--test-only` check; `scontrol show config` (`JobSubmitPlugins = lua`) |
| billing | `PriorityFlags=MAX_TRES`; `ghx4` `TRESBillingWeights` CPU = 13.888888, Mem = 9.06195 per GiB, GPU = 1000; `ghx4-interactive` doubled (27.78 / 18.12 / 2000); `full`/`test` ≈ 0 | `scontrol show config`, `scontrol show partition` |
| charge | SU = billing × elapsed seconds / 1000 / 3600 | `/sw/user/scripts/jobcharge` (line 276) |
| consequence | billing of a job = max(1000 × GPUs, 13.89 × CPUs, 9.06 × GiB).  One GPU = 72 CPUs = 110.35 GiB.  A **1-GPU job with ≤ 72 CPUs and ≤ 110 GB bills 1000 = 1 SU/h on `ghx4`, 2 SU/h on `ghx4-interactive`**.  Past jobs agree: 1 GPU / 32 CPUs / 113,000 MB on `ghx4` billed 1000; 1 GPU on `ghx4-interactive` billed 2000 | arithmetic; `sacct` of past jobs (lead) |
| NCSA documentation | DeltaAI lists only GPU partitions (charge factor 1.0 `ghx4`, 2.0 `ghx4-interactive`) and states "1/4 node = 1 GPU ≈ 72 CPU cores ≈ 110 GB of RAM"; it says nothing about CPU allocations on other systems | docs.ncsa.illinois.edu, DeltaAI "Running jobs" page (public) |
| queue | a `--test-only` request for 1 GPU / 72 CPUs / 110 GB on `ghx4` was accepted with an estimated start of 2026-12-10, a wait of about 7 days | lead, `sbatch --test-only` |
| interactive slot | the user's pending job 3714886 (`agentprop-trc-rec2-all`, `ghx4-interactive`) holds the single submission slot; no interactive job (pilot, export, embedding) can be submitted until it finishes; it must not be touched | `squeue -u $USER` |

**Conclusion.**  No CPU-only resource is available under this account; the read-only checks above find none.
* **(a) Adopted:** run all CPU work inside 1-GPU allocations, packed to use up to 72 cores and 110 GB,
  which cost the same 1 SU/h as the GPU alone (§5).
* **(b) Author/PI decision:** request a CPU allocation elsewhere (for example NCSA Delta CPU nodes
  through ACCESS).  Nothing of the kind is visible from this account, and it would need its own
  account, environment and data access, none of which has been checked.  With the packing of §5 the
  whole essential CPU workload costs 2.6–30 SU (estimate), so a separate CPU allocation would save at
  most that amount.
* **(c) Not eligible:** login nodes are for light work only (site policy; an earlier set of parallel
  recomputations on a login node locked the account out).  Only `--stages preflight / project` of the
  pilot and the config readers of `slurm/lib.sh` run there.

## 2. Measured inputs (corpus; unchanged)

| quantity | value | source |
|---|---|---|
| executions | 26,956 resolved logical traces (26,965 index lines, 9 shadowed duplicates); 9,025 benign, 17,931 single-LEP | trace index `analysis/measurement_validation/.cache/trace_index.jsonl`, resolved last-wins |
| events *N_ev* | 1,311,215; *T* mean 48.6, median 48, p90 67, p99 89, max 267; Σ*T*² = 69,996,813 | same index (`pilot.corpus_stats`) |
| events by condition | benign 447,547; perturbed 863,668 (four LEPs 213,072–216,941 each) | same |
| content per event | 154.9 Qwen3 tokens (cell-reweighted); unique tokens *U_tok* 72–129M at the 8,192-token limit (D4) | docs/ENCODERS.md §6–7 |
| classical models | XGBoost / position control on **CPU** (`tree_method hist`, `n_jobs` 4); IC uses scipy L-BFGS-B (CPU) | `models/` |
| search protocol | neural: **8 trials** per method (trial 0 = the literature default + 7 seeded draws), `max_epochs` 30, patience 5, `batch_executions` 16; classical: **20 trials**; final comparisons with **5 training seeds** (selected trial + 4 refits) | `configs/*.yaml` `hpo.n_trials`, `training/hpo.py` (`NEURAL_N_TRIALS`, `CLASSICAL_N_TRIALS`, `FINAL_TRAINING_SEEDS`) |
| evaluation | `evaluate.py` is CPU-only; a report has all blocks (primary, operational, landmark / position, within-LEP, joint LEP × position, headline, LEP-oracle diagnostic); 6.9 s single-thread for 33k rows × 100 bootstrap replicates | evaluation workstream, 2026-12-03 |

## 3. Unit costs (estimates; the pilot replaces each one, §7)

| unit | value (low–high) | resource | basis |
|---|---|---|---|
| neural epoch, full primary training split (all conditions, D2) + perturbed-only validation pass (D3) + epoch checkpoint, default configuration | R-GCN 0.5–2 min; DyGFormer 1–3 min; PropHunter (lock-step) 0.5–2.5 min | GPU | per-epoch work model §8 (launch- and Python-bound) |
| widest allowed HPO point / default, per epoch | 1.5–4× | GPU | assumption; PropHunter's widest point is MLP + `last` (D5 excludes mean + MLP) |
| epochs per run | 15–30 | GPU | patience 5, max 30 |
| per-run overhead (data load, featurization, post-fit validation, 2 × selection inference) | 2–15 min | GPU | assumption |
| classical fit (fit + validation scoring), full primary split, 4 cores | position control 0.01–0.1 h; structural 0.02–0.2; telemetry XGBoost 0.05–0.5; XGBoost (both) 0.1–1.0; IC (both) 0.08–0.8 h wall | CPU | ≤ 787k rows; XGBoost ≤ 2,000 rounds with early stopping; IC ≤ 300 L-BFGS-B iterations |
| peak RSS of one classical process (whole corpus loaded) | 4–12 GB | CPU | assumption (cache + features + 2.3 GB content table for content configs) |
| selection inference / fit, classical | 0.1–0.5 | CPU | assumption |
| one `evaluate.py` report (2,000 bootstrap replicates, all blocks, 1 thread) | **5–25 min** | CPU | 6.9 s × (≈262k test rows / 33k) × (2,000 / 100) ≈ 18 min |
| peak RSS of one report | 2–8 GB | CPU | assumption |
| embedding | 72–129M unique tokens at 106k–349k tokens/s; texts at the limit ≈ 2.6× slower per token (41k tokens/s) for ≤ 5% of tokens; model load 1–5 min | GPU | docs/ENCODERS.md §7 (+3% at 8,192 tokens) |
| text collection (embedding stage 1) | 11–26 min, 1 process | CPU | I/O bound |
| benign export | 0.1–1 h, 1 process | CPU | "minutes" (labels workstream); 1 h walltime |
| confound audit | 0.5–2 h, 1 process | CPU | 300-trace sample: 20–40 ms per trace and pass + probes |
| dataset cache | 1–2 h, 1 process | CPU | 26,956 reads at 21–55 ms + labels |
| split manifests (seed 0, every setting) | 3–15 min, 1 process | CPU | index only |
| pilot | 2 h | GPU (interactive) | one allocation |

## 4. Essential experiment matrix (requirement 6; decision D13 after the pilot)

**Primary setting**: M2, event level, in-distribution split, split seed 0, training on **all conditions**
(D2), model selection, early stopping and the primary threshold on **perturbed-only validation** (D3),
primary result on perturbed-only test executions.

| method | resource | HPO trials | training seeds (selected + refits) | essential ablations (1 seed each) |
|---|---|---|---|---|
| PropHunter | GPU | 8 (trial 0 = default + 7 draws) | 1 + 4 | 9: no_memory, no_temporal_neighbourhood, no_time_encoding, no_temporal_scalars, no_temporal_information, no_relation_types, no_content, no_telemetry, no_dependency_edges |
| R-GCN | GPU | 8 (trial 0 = default + 7 draws) | 1 + 4 | 2: no_content, no_temporal_scalars |
| DyGFormer | GPU | 8 (trial 0 = default + 7 draws) | 1 + 4 | 3: no_content, no_time_encoding, no_temporal_scalars |
| structural | CPU | 20 | 1 (deterministic) | — |
| telemetry XGBoost | CPU | 20 | 1 + 4 | — |
| XGBoost (content-free) | CPU | 20 | 1 + 4 | — |
| XGBoost (content-aware) | CPU | 20 | 1 + 4 | 16 feature-group ablations |
| IC (content-free) | CPU | 20 | 1 (deterministic) | — |
| IC (content-aware) | CPU | 20 | 1 + 4 | — |
| position-only control | CPU | 1 | 1 + 4 | — |

*Why this is enough.*
* Each neural method gets the same search: its literature or official default plus 7 seeded draws,
  selected on the same validation population, with no exhaustive search.
* Final comparisons use 5 independent training seeds at the selected configuration.
* The classical CPU baselines get 20 trials.  Tuning baselines more than the proposed model is
  conservative, and they are cheap on CPU.
* Ablations run once at the selected configuration.  A single-seed ablation effect is read only
  against the 5-seed spread of the full model.

**Proposed minimal seeded ablations (decide with the author after the pilot; OPTIONAL, recommended).**
Give 4 refit seeds to one ablation per component claim:
* PropHunter `no_memory`, `no_temporal_information` and `no_content`;
* `no_content` of R-GCN and DyGFormer (the cross-method content claim).

That is 20 GPU runs and 20 reports.  The other ablations stay single-seed and descriptive.

**Evaluation (CPU)**: 72 reports.
* Counted as 10 selected configurations + 12 neural seed refits + 20 classical seed refits + 14 neural
  ablations + 16 XGBoost groups.
* Each report contains the primary (perturbed-only), operational, landmark / position, within-LEP and
  joint LEP × position blocks.
* `launch.sh::evaluate_setting` writes exactly these 72 lines (tested against the projection).

**Infrastructure (essential)**:
* CPU: benign export, confound audit, dataset cache, split manifests, text collection.
* GPU: embedding generation and the pilot.

Everything else is OPTIONAL.  Recommended: the seeded ablations above, held-out LEP strict, and M3.

## 5. Packaging and SU (how CPU work is charged here)

| work | how it runs | SU rule |
|---|---|---|
| benign export → confound audit → dataset cache → split manifests (dependency order; the cache must follow the export, D6) | `slurm/cpu_stages.sbatch`: ONE `ghx4` 1-GPU allocation, 72 CPUs, 110 GB, steps resumable by markers; optionally the embedding pipeline in parallel on the otherwise idle GPU (`EMBED_CONFIG=...`) | wall of the chain × 1 SU/h; the embedding rides free when co-scheduled |
| classical HPO (121 fits) | `slurm/pool.sbatch`: ONE pool, *k* fits × 4 threads per allocation with *k* = min(72 / 4, 99 GB / RSS) = 8–18, sharded over 2 allocations (array) | pool makespan (list scheduling: ≤ Σ wall / *k* + max wall) × 1 SU/h |
| classical selection + refits (43 lines: 7 selections, 20 seed refits, 16 XGBoost groups) | one pool; every refit in its own run directory (`slurm/refit_one.sh`), so they run in parallel | as above |
| evaluation (72 reports) | one pool, `EVAL_POOL_K` reports × 1 thread (12–49 by memory) | as above |
| neural HPO (8 trials × 3) | `hpo_array.sbatch`, one GPU per trial, 4 at a time; array size read from the config | GPU-h × 1 SU/h |
| neural selection + ablations + seeds | `refit_array.sbatch`: one GPU per refit, in parallel (same GPU-h as one sequential job; a sequential PropHunter chain of 14 runs could exceed the 2-day limit at the high estimate) | GPU-h × 1 SU/h |
| pilot | `pilot_interactive.sbatch`, 2 h, 72 CPUs, 110 GB | 2 SU/h on `ghx4-interactive` (4 SU); 1 SU/h if run on `ghx4` (2 SU, but a queue wait of about 7 days) |

* **Packing saves about 6×** on CPU work.  The essential CPU work (57–617 core-hours) costs 2.6–30 SU
  packed (§6).  Unpacked, with one 1-GPU allocation per fit, report and stage (1 SU per wall-hour), it
  would cost 20–181 SU.
* **The interactive partition costs 2×** and allows one job at a time.  Use it only for the pilot, or
  for work that cannot wait for the queue of about 7 days.
* **Neural trials sharing a GPU** (`TRIALS_PER_TASK`) could cut GPU-h further if the pilot measures
  low GPU utilization and small memory.  That is a decision after the pilot.
* **Queue waits are not charged and not modelled.**  `launch_setting` submits each stage chain with
  `afterok` dependencies.  `AFTER=$FC_LAST_JOBS evaluate_setting …` queues the evaluation at the same
  time, so the waits overlap.  When a dependent job starts accruing queue priority was not verified.

## 6. Budget (estimate; ASSUMED unit costs; generated by `budget_rows`)

### 6.1 Totals

| group | GPU-h | CPU-h | SU | share of the 788 SU balance |
|---|---|---|---|---|
| **ESSENTIAL** | **11.9–166.2** | **56.5–616.9** | **16.5–198.0** | **2–25%** |
| OPTIONAL, recommended (seeded ablations, held-out LEP strict, M3) | 32.5–531.0 | 176.4–1,679.5 | 35.1–594.1 | 4–75% |
| ESSENTIAL + recommended | 44.3–697.2 | 232.9–2,296.4 | 51.6–792.1 | 7–101% |
| OPTIONAL, other | 111.7–1,815.7 | 623.1–6,062.0 | 122.2–2,047.2 | 16–260% |
| ALL | 156.0–2,512.9 | 855.9–8,358.4 | 173.8–2,839.3 | 22–360% |

* Neural training is 83% of the essential high bound (163.8 of 198.0 SU).  It is driven by the unmeasured
  epoch cost and the number of epochs to early stopping.
* CPU work is 617 core-hours at the high end but only 30 SU, because it is packed.
* The essential matrix fits the balance with a wide margin even at the high end.  Essential plus the
  recommended rows reaches the whole balance at the high end, so D13 and D14 need the pilot's numbers.

### 6.2 Essential rows

| row | resource | count | GPU-h | CPU-h | SU | arithmetic |
|---|---|---|---|---|---|---|
| benign export | CPU | 1 process | | 0.10–1.00 | 0.10–1.00 | 1 core × 0.1–1 h, CPU-stages allocation |
| confound audit | CPU | 1 process | | 0.50–2.00 | 0.50–2.00 | 1 core × 0.5–2 h |
| dataset cache | CPU | 1 process | | 1.00–2.00 | 1.00–2.00 | 1 core × 1–2 h |
| split manifests | CPU | 1 process | | 0.05–0.25 | 0.05–0.25 | 1 core × 3–15 min |
| text collection (embedding stage 1) | CPU | 1 process | | 0.18–0.43 | 0.18–0.43 | 1 core × 11–26 min |
| embedding generation (8,192-token limit) | GPU | 72–129M tokens | 0.07–0.45 | | 0.07–0.45 | 72M / 349k s⁻¹ + 1 min … 129M / 106k s⁻¹ × (1 + 0.05 × (106/41 − 1)) + 5 min |
| timing pilot | GPU | 1 allocation | 2.00 | | 4.00 | 2 h × 2 SU/h (interactive) |
| PropHunter HPO | GPU | 8 runs | 1.27–25.1 | | 1.27–25.1 | low 8 × (15 × 0.5 min + 2 min); high (30 × 2.5 + 15) min + 7 × (30 × 2.5 × 2.5 + 15) min |
| R-GCN HPO | GPU | 8 runs | 1.27–20.5 | | 1.27–20.5 | epoch 0.5–2 min, same form |
| DyGFormer HPO | GPU | 8 runs | 2.27–29.8 | | 2.27–29.8 | epoch 1–3 min, same form |
| PropHunter / R-GCN / DyGFormer seeds | GPU | 4 runs each | 0.63–13.5 / 0.63–11.0 / 1.13–16.0 | | same | 4 × run at the selected configuration (high: (1 + 4) / 2 × the default epoch) |
| PropHunter / R-GCN / DyGFormer ablations | GPU | 9 / 2 / 3 runs | 1.42–30.4 / 0.32–5.50 / 0.85–12.0 | | same | as seeds |
| classical HPO | CPU | 121 fits | | 34.4–344.4 | 0.48–11.8 | Σ wall = 20 × (0.02 + 0.05 + 0.1 + 0.1 + 0.08 + 0.08) + 0.01 = 8.6 h (low) … 86.1 h (high); × 4 cores; SU = max(8.6 / 18, 0.1) … 86.1 / 8 + 1.0 |
| classical refits | CPU | 36 fits (+ 7 selections) | | 14.2–236.8 | 0.20–9.40 | 4 seeds × 5 stochastic configs + 16 XGBoost groups; each × (1 + 2 × 0.1–0.5) for selection inference |
| evaluation | CPU | 72 reports | | 6.0–30.0 | 0.12–2.92 | 72 × 5–25 min × 1 core; *k* = 49 (2 GB) … 12 (8 GB) |

The full row list (optional settings, sensitivities, split seeds) with its arithmetic is in
`projection_assumed.md`.  It covers the recommended held-out LEP strict setting (neural 24.1–387.3 GPU-h;
classical + evaluation 145–1,391 CPU-h, 2.1–51 SU) and M3 (4.7–76.2 GPU-h; 30–280 CPU-h, 0.4–10.7 SU).
It also covers the optional settings, priced with the full protocol (8 trials + 4 seeds per held-out value
and setting; size factors 3.34 / 2.50 / 2.00 / 3.0 / 1.0), the sensitivities refit at the selected
configuration (one seed each), and repeated split seeds 1 and 2.

## 7. What the pilot replaces (exactly)

| unit of §3 | replaced by (pilot measurement → full-corpus scaling) |
|---|---|
| neural epoch cost | steady-state epoch (epochs ≥ 2): train seconds × (full train events / pilot train events) + validation seconds × (full perturbed validation events / pilot validation events) + checkpoint seconds |
| per-run overhead | (call → `fit` start) × (corpus / sample events) + first-epoch excess (featurization) × train scale + post-fit validation × validation scale + 2 × selection inference (validation + test) × their scales |
| widest / default factor | (widest epoch-0 train seconds − default featurization excess) / default steady-state train seconds (or the optimizer-step ratio) |
| classical fit cost | fit + validation scoring seconds × train scale; CPU seconds / wall = effective cores |
| classical RSS (→ pool *k*) | process RSS at the call + (peak − call RSS) × corpus / sample events, maximum over configurations |
| selection inference fraction | (validation + test inference seconds) / fit seconds, maximum over configurations |
| evaluation report | `evaluate.py` with every block, production bootstrap size: seconds × (full test events / pilot test prefix events); CPU utilization → cores per report; RSS scaled as above |
| embedding rate | tokens/s of the pilot embed stage (production config, bf16); the long-text rate and token share from the long-text benchmark; *U_tok* exact with `--full-collect-manifest` |
| collection / cache build | per-trace seconds × 26,956 |
| split manifests | measured on the full index (exact) |
| generalization size factors | exact, from the seed-0 manifests of the full index |

Also measured, for decisions rather than for the projection:
* peak GPU memory (allocated and reserved) and GPU utilization per method at the default and the widest
  configuration, which decides neural GPU sharing;
* batching efficiency (`batch_executions` 8 / 16 / 32 / 64 on the same data);
* checkpoint save / load seconds and sizes, and the time-guard path;
* the full-scale time-guard check: validation pass + one step + checkpoint ≤ 240 s.

**Assumptions that remain after the pilot** (also listed in `projection.json`):
* epochs to early stopping (15–30): the pilot runs 3 epochs on about 6% of the events;
* HPO draws cost between the default and the widest point;
* cost scales linearly in events (R-GCN also scales with Σ*T*²: at most about 15% over-estimate);
* RSS scales linearly in events above the process baseline (conservative);
* a benign execution costs the same per event as a perturbed one, if the pilot cache lacks the benign
  export;
* the number of campaigns;
* the list-scheduling bound for pools;
* queue waits;
* the billing rule of §1.

## 8. Per-method cost model (estimates)

Training split ≈ 16.2k executions, ≈ 787k events per epoch, ≈ 4.06M prefix-graph edges per epoch.  All
neural models are small (hidden 128; ≈ 0.4–1.1M parameters plus the 1024 → 64 content projection).
FLOPs per epoch are ≤ 10¹⁴, seconds of GH200 compute, so **epoch time is set by kernel launches and
per-execution Python work**, which is why the ranges are wide.

| method | per-epoch work | estimate per epoch (train + val) |
|---|---|---|
| R-GCN | all cutoffs of an execution as one block-diagonal batch: Σ_x Σ_{t∈C_x} ∣E_t∣ ≈ 25.5 × ∣E∣ ≈ 104M edge messages per layer (event level); 1,011 minibatches | 0.5–2 min |
| DyGFormer (L 32, P 1, 2 layers, width 200) | ≈ 0.13 GFLOP per query forward; ≈ 787k queries → 3 × 10¹⁴ FLOP; cost is history building + ≈ 200–300 launches per execution | 1–3 min |
| PropHunter / TGN, lock-step | sequential steps ≈ ⌈16.2k / 16⌉ × max *T* per batch ≈ 61k per epoch, ≈ 10–30 small ops each | 0.5–2.5 min |

GPU memory (estimate): R-GCN ≈ 1 GB activations + ≈ 1.4 GB messages per batch (`max_batch_nodes`
200,000); DyGFormer ≈ 0.5 GB; TGN ≈ 1.5 MB per execution; content table in RAM ≤ 2.3 GB.  The pilot
measures allocated and reserved peaks, including the longest executions (267 events).

## 9. Decisions (deferred until the pilot, requirement 8)

* **D13 (essential set)**: §4 as proposed; seeded ablations as proposed or none.
* **D14 (held-out protocol)**: the full protocol per held-out value (8 trials + 4 seeds) or a reduced one.
  Re-using the in-distribution selected configuration is not valid, because its validation set contains
  the held-out value.
* **D15**: refit sensitivities at the selected configuration without re-tuning, as costed.
* Not D-numbered (after the pilot): neural trials per GPU, `CLASSICAL_POOL_K` / `EVAL_POOL_K` from the
  measured RSS, walltimes (about 2× the measured per-run time).
* **Author/PI, independent of the pilot**: whether to request a CPU allocation elsewhere (§1 b).

Commands: `docs/PILOT.md` §8–11, `slurm/README.md`.
