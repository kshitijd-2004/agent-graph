# GPU timing pilot — PROVISIONAL results (2026-12-13)

> **PROVISIONAL.** Profile `trcv2_provisional` (TRC-v2 corpus, 180 SciFact TRC cells excluded pending rerun).
> Cost measurements on a 1,476-execution stratified sample (5.8% of events), 3 epochs (1 for the widest
> configurations). Nothing here is a forecasting result. The pilot never trained on, selected with or scored a
> production test execution (`splits/pilot_eval.json`: production test dropped; sampled production-validation groups
> split into pilot val 165 / pilot test 159; train 855). Full training (B8) waits for the corpus freeze and the
> author's approval of the experiment matrix (B7).

Outputs: `/work/nvme/biha/kdhande_forecasting/pilot/trcv2_provisional/` (`projection.{md,json}`,
`measurements/`, `PROVISIONAL.md`, `environment_freeze.txt`, superseded attempts in `superseded_20261213/`).
Code: snapshots `/work/nvme/biha/kdhande_forecasting/code/pilot_20261213{,b,c}` (SHA256SUMS + SNAPSHOT_ID each).

## Jobs (all `ghx4-interactive`, 1 GH200, 72 CPUs)

| job | what | elapsed | outcome |
|---|---|---|---|
| 3775092 | B4 benign export (provisional m2d run) | 0:31 | done; 15,272 rows; 16,596/16,596 target calls equal the frozen ledger; designated units 306/4,223 = published |
| 3775157 | pilot, snapshot a | 3:31 | sample, cache, splits, embed, 7 classical fits done; **every neural stage failed** (A14 below) |
| 3775184 | pilot, snapshot b | 8:37 | neural default / widest, evaluation, batching done; **checkpoint stage failed** (GPU resume bug) |
| 3775205 | pilot checkpoint + projection, snapshot c | 1:02 | done |

Pilot cost: 13.7 allocation-minutes ≈ 0.46 SU (2 SU/h).

## B5: confound audit, full cache, split manifests, full embeddings (job 3775215, 21 min, ≈ 0.7 SU)

* Cache: 26,776 executions in 72 s (traces already in the page cache after the audit's scan), 54 shards; benign
  export and target templates available; 8,947 benign executions labelled (78 without a row); perturbed 17,751
  (M2 calls: 3,101 positive, 13,231 negative, 355 unknown; 1,064 without a call); **0 early `submit_final`
  calls** (audit A12).
* Split manifests: 71 (seeds 0–2; in-distribution, held-out family / topology / LEP strict + coverage, within-
  and held-out campaign), 0 refused as infeasible. The strata table has **4 campaigns** (nov, oct,
  oct_preadmission, rerun); the projection assumed 3, so the optional campaign rows scale by about 4/3.
* Embeddings: 363,041 unique texts, 90.7M body tokens, complete (0 missing, 0 orphans); 12 texts truncated at the
  8,192-token limit (833 tokens dropped).
* Confound audit: its references were scored on the **test** split as designed; fixed to validation (audit
  A15), the test-scored outputs set aside unused, rerun in job 3775272.

## Measured unit costs (full-scale projections from `projection.md`; every unit measured, none assumed)

| method | full-scale epoch | per-run overhead | widest / default | train events/s (sample) | GPU util | peak GPU alloc / reserved (default) |
|---|---|---|---|---|---|---|
| PropHunter | 3.7 min | 13 min | 2.28× | 3,683 | 10% | 1.05 / 1.96 GB |
| R-GCN | 10.4 min | 10 min | 1.37× | 1,129 | 13% | 0.92 / 1.27 GB |
| DyGFormer | 4.0 min | 4 min | 1.03× | 2,897 | 20% | 1.35 / 1.58 GB |

* Classical fits: 0.2–3.7 s on the sample (projected full-scale RSS ≤ 18 GB per fit, conservative); evaluation
  report: 67 s on the sample → 43 min per full report (1 core, 2.9 GB); cache: 47 s per 1,476 traces → 14 min
  for the corpus; split manifests (all settings, full index): 1.4 s.
* Embedding (Qwen3-0.6B, 8,192 tokens): 97.9k tokens/s, padding 1.05, peak 22.4 GB; long texts 81.2k tokens/s →
  full corpus 0.21–0.38 GPU-h.

## Projected cost of the matrix (SU; balance 766 SU on 2026-12-13)

| group | GPU-h | SU | share of 766 SU |
|---|---|---|---|
| ESSENTIAL | 81–188 | 86–197 | 11–26% |
| OPTIONAL, recommended (M3, held-out LEP strict, seeded minimal ablations) | 268–625 | 274–634 | 36–83% |
| ESSENTIAL + recommended | 349–813 | 360–831 | 47–108% |
| everything | 1,329–3,086 | 1,359–3,136 | 177–409% |

The range comes almost entirely from the remaining assumption of 15–30 epochs to early stopping (patience 5, max
30) and from HPO draws costing between the default and the widest point. R-GCN is the most expensive method
(about half of every neural row). The held-out settings multiply training by their exact size factors (LEP strict
3.35×, coverage 4.29×, family 2.56×, topology 2.00×).

## Training stability (sample scale, 3 epochs; not results)

* All three neural methods train on the GPU with bf16 autocast and float32 heads; training loss decreases
  monotonically (PropHunter 0.536 → 0.513, R-GCN 0.540 → 0.503, DyGFormer 0.540 → 0.513); no NaN/inf losses or
  scores; the widest configurations complete one epoch (losses 0.55–0.62).
* Time guard: signal → checkpoint 0.02–0.03 s; interrupted runs exit 99 and the resumed runs complete (first
  optimizer step 0.8–1.3 s after start); full-scale worst case (validation pass + step + checkpoint) 12–39 s, well
  under the 240 s guard, so 2-hour interactive slots are usable for training.
* What the pilot cannot say: epochs to early stopping, convergence on the full data, seed variance.

## Memory

* Default configurations use ≤ 1.4 GB of GPU memory and ≤ 3.1 GB host RSS.
* **PropHunter widest (256 hidden, 2 layers, 20 neighbours, MLP + last): 56.5 GB allocated, 95.2 GB (88.7 GiB)
  reserved on a 95.1 GiB GH200** — about 1.7× headroom on allocation, almost none on the caching allocator. Peak
  memory depends on the batch (16 executions), not on the corpus size, and the sample includes the 40 longest
  executions, but a batch that draws several of the longest executions could OOM. Mitigations to decide before B8:
  cap batches by events (not executions) for the widest region of the PropHunter space, or set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and accept the risk.
* R-GCN widest 2.7 / 3.5 GB; DyGFormer widest 3.4 / 3.8 GB.

## Batching (2 epochs on the same 512 training executions)

| method | batch 8 | 16 (default) | 32 | 64 |
|---|---|---|---|---|
| PropHunter throughput / memory vs 16 | 0.70 / 0.61 | 1.00 / 1.00 | 1.34 / 1.68 | 1.65 / 3.24 |
| R-GCN | 1.02 / 0.76 | 1.00 / 1.00 | 1.01 / 1.40 | 0.99 / 2.31 |
| DyGFormer | 1.02 / 0.64 | 1.00 / 1.00 | 1.06 / 1.65 | 1.06 / 3.11 |

R-GCN and DyGFormer do not speed up with larger batches and every method leaves the GPU 80–90% idle: training is
bound by host-side (Python) graph construction, not by the GPU. Two levers for B7, neither measured yet:
(1) run 3–4 trials per GPU allocation (default runs need ≤ 2 GB GPU memory; 72 CPUs / 16 threads each), which
could cut the neural SU by up to ~3–4× if the host work scales with cores — a ≤ 1 SU packing test would settle
it; (2) a larger PropHunter batch changes training dynamics, so it is a protocol decision, not a free speed-up.

## Implementation issues found by the pilot (all fixed; see `AUDIT_20261213.md` A14 and below)

1. **torch 2.13 Triton-compiled ops** (bmm outer product, scatter_add, topk, norm) need `Python.h`, absent on
   the compute nodes: every neural model failed (job 3775157). Fixed: `TORCH_DISABLE_NATIVE_JIT=1` in
   `slurm/common.sh`; the job preflight now runs those ops forward + backward on the GPU.
2. **GPU checkpoint resume** failed (`RNG state must be a torch.ByteTensor`): checkpoints load with
   `map_location=<device>`, so saved RNG states arrived on CUDA. Every time-guard requeue would have crashed on
   restart. Fixed in `training/neural.py::_set_rng_state` (+ the best-state copy stays on CPU); regression test.
3. **Environment not pinned in the venv:** torch 2.13.0, triton 3.7.1, numpy 2.4.6 and torch_geometric come from
   the user site-packages (`~/.local`, the venv uses `--system-site-packages`); an upgrade there would silently
   change every job. Versions are recorded in `environment_freeze.txt`; installing them into the venv before B8
   is recommended.
4. The projection header still quotes the 2026-12-03 balance (788 SU); the actual balance is 766 SU (cosmetic).
