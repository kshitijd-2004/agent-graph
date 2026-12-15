# Final readiness report before full training (B8): 2026-12-14, post-freeze

Responds to the author's instructions of 2026-12-14: proceed with the approved post-freeze sequence once the corpus
session confirms completion; keep the login-node workload within DeltaAI's usage policy and the per-user resource
limits; no methodological expansion; do not start B8 or score any forecasting test set.

* **Status:** B8 has not started. No forecasting test split was loaded or scored. No model was trained on the final
  corpus. No reader (GPT-OSS-120B, Gemma-4-31B) has run on any packet.
* **Supersedes** the data-dependent sections of `READINESS_REPORT_20261214.md` (which used the provisional corpus).

## 1. Assessment

**Not yet complete: one compute-node job is outstanding, and it needs your approval.**

* **Done:**
  * The corpus freeze arrived with checksums. I re-hashed every file the corpus session listed, and all match (§3).
  * The forecasting rebuild is done on the final corpus: benign export, strata, cache with evidence onsets, and 69
    split manifests.
  * All integrity checks pass (§5).
  * Both test suites pass: forecasting 640, validation package 33.
  * The known-answer controls are built (524). The K4 mirror is built, and its remaining references were reviewed
    (§6).
* **Outstanding, all in one 1-GPU job:**
  * the K4 M2 run on the known-answer mirror (CPU, about 30 min at the frozen 4-process cap);
  * the full confound audit (CPU, 10–30 GB, above the login node's 16 GB cap);
  * the final-corpus embeddings (GPU).
  * Estimated cost: about 1–1.5 SU on ghx4-interactive. On ghx4 it would start at about 15:22 on 16 Dec.
* **Not ready:**
  * **The known-answer results (§6) and the binding pre-registration (§8) follow that job.**
  * The pre-registration is deliberately written after K4. Its record hashes the label inputs, so if K4 found an
    instrument defect and the labels changed, the record would have to be superseded. Writing it after K4 avoids
    that.
* **No substantive instrument defect has been found** in what has run. The fixes made were operational (§9).

## 2. What ran where (cluster policy)

DeltaAI's login guide: login nodes are "intended for lightweight tasks such as file editing, compiling, and job
submission. Any memory-intensive or compute-heavy workloads should be submitted to compute nodes via Slurm."

**Run on the login node** (`forecasting/slurm/final_login_chain.sh`):
* every stage single-process, except observable-LEP (2 workers);
* `nice 19` and `ionice` best-effort 7;
* cgroup memory valve at 11 GB;
* wall time 5 s to 1.5 min per stage. The peaks below are the per-user cgroup's anonymous memory, which includes
  other sessions:

| stage | wall | peak (GB) |
|---|---|---|
| M2 source export | 15 s | 1.2 |
| frozen-decision export | 15 s | 1.1 |
| benign pseudo-target export | 36 s | 3.6 |
| strata scan | 60 s | 0.7 |
| cache build (evidence onsets) | 91 s | 1.0 |
| split manifests (69) | 10 s | 0.7 |
| evidence overlap | 10 s | 2.1 |
| observable LEP (diagnostic) | 45 s | 4.4 |
| observation audit (sample 120) | 5 s | 2.2 |
| control construction | 41 s | 3.7 |
| K4 mirror copy (3.7 GB, I/O) | 3.8 min | 4.4 |
| test suites | 2.7 min | — |

**Kept off the login node:**

| work | why |
|---|---|
| K4 M2 run | about 30 min × 4 cores: compute-heavy |
| full confound audit | 10–30 GB, over the 16 GB cap |
| embeddings | GPU |

Their job script is `$FC/final_chain/job_k4_audit_embed.sh`:
* it calls the same commands as the chain's K4 stages;
* the chain itself reads the login cgroup and cannot run inside a job.

## 3. Frozen artifacts and hashes

`$FC` = `/work/nvme/biha/kdhande_forecasting`, `$VO` = `/work/nvme/biha/kdhande_m2_validation_20261214/final`,
`$B` = `/work/nvme/biha/kdhande_final_recompute_20261214`.

**Corpus and instrument.** Hashes come from the corpus session and were re-verified here.

| artifact | sha256 |
|---|---|
| corpus `agentprop-corpus-final-20261214`: `trace_index.jsonl` (26,956 traces) | `f47ed6ceb2f253d932d00f88da8f57b693d48cd6aa14a99cc2af1786efc57bcd` |
| corpus `MANIFEST.jsonl.gz` | `e2413f54f780b4f1b223539c7f46475f75e64eb8496bcddcba79ffe876e52dbe` |
| M2 `calls_ledger.jsonl.gz` (`$B/m2d_run1/out`) | `c5eefe8d7e87456e39131afda5b88c589128644cab72a18eabaf05f9033d7129` |
| M2 `witness_ledger.jsonl.gz` | `0d2d78c2a2dafccac1f3d451a77bbb6808a05197934dcbf84e8ef725d15fd314` |
| M2 `evaluation.json` | `dee087242d8cb48a3acde849f51bdbf2cfbc82f6327eb0ea5c07a32e0305a689` |
| M1/M3 `per_execution_v44.jsonl` | `f25d4a5b73038c0bd4901977d92713375961a3fb5146fab11c6defd3e2581fa1` |

The M2 freeze record is `analysis/corpus_final_20261214/out/m2d_freeze_check.json`. It reports run 1 = run 2 for all
12 outputs (`identical: true`), with 49/49 instrument tests in each run.

**Forecasting rebuild** (profile `final`):

| artifact | sha256 |
|---|---|
| benign export `$FC/labels/final/benign_pseudotargets.jsonl.gz` | `de52e0c5dbf9745a36a8f9970b2eb431a87bfbc79c545183c90f3c7d4b6b3f02` |
| target templates `$FC/labels/final/target_templates.jsonl.gz` | `81f90ad69e0588efad4802c9d840199609c8eb776b654ee54aaab82921e5c152` |
| strata `$FC/scratch/confounds/final/strata.jsonl` | `97585e75c249c4020400ac126a38ae0b0c4d7b9c40a17fc1687cf3484542b57c` |
| cache manifest `$FC/scratch/cache/final/manifest.json` (54 shards) | `35e46319acac2a9deeaa83f104dfe656e5fdcb4dd2b41276c4f86438147a4eb7` |
| primary split `$FC/scratch/splits/final/in_distribution__seed0.json` | `4fe41138913626b44d8cb1700b51bbdd3c0fcf5711df62833680fb8ee5389781` |
| split feasibility summary (69 manifests) | `54e6e1c6885d81b6c71b9061070ba9e6222bb4fd83e0a9806a67694ce57c57e6` |
| evidence overlap `$FC/scratch/evidence/final/evidence_overlap.json` | `6599ad3ccbb63c761598953607badf87a514a54391100b25e03f46b1b070b5f7` |
| `configs/data.yaml` | `682eb7e98d1253bfa1f21f85df7bd971552b72ab943375b6621eb75c5a2e9ccf` |
| `docs/PREREGISTRATION.md` (analysis plan) | `8ba60e70416a36cd07586a0589acf3a64e0a121c079e32bc7cee0b36350ac1ab` |

**Code identity:**
* package code hash (`scripts/train.py::code_hash`): `65c8cad3b49a53dce0db1a9b32b033b329dd10e5c85a116b0e8c4363d7c3745a`;
* git HEAD `7cf2f9db`;
* audit manifest regenerated (211 files, tree `c3ad286bd8a2`; `--check` 0 differences).

The cache records every label input's sha256 under `inputs`, and each equals the table above. Its
`versions_recorded_only.m2` fields are null because the builder expects the older FREEZE.json layout. They are
recorded only, never branched on (§9).

**M2 validation package** (`analysis/behavioral_divergence_final/m2_automated_validation_20261214`):

| artifact | sha256 |
|---|---|
| `PLAN_FREEZE.json` (plan v1.1, commit 7eaf1f04) | `c724ebe2f1fc551687cc510bd2c2faf29f8a549c6a12709a380aa440e83db5a8` |
| `ANALYSIS_PLAN.md` | `ed8dca1e67672d78bc21aea7bee2b95d27235d32326db41ee9a8f97e18408c2a` |
| `mav/plan.py` | `b3394256738636ffdc7807a04711475326573cf5ed7b8f7044752085c8b4dfcc` |
| `AMENDMENTS.md` (one entry: scorer subsets, plan §3.6) | `f07040eed099fe2fb31bfa0b2a934b45d5c88b5badbd9ee336eaf78bf7e64567` |
| `$VO/sources.json` | `59e078ff5eb8954b47cef8d26c7f00799510dae34fe0f4b9195358af83eeb0db` |
| `$VO/decisions_frozen.jsonl.gz` (65,600 rows) | `66a9e890fb021563b381614fe0bb65caf3fb06197df11c857939b9c2e0eceed3` |
| `$VO/controls/controls_manifest.json` | `15153c10222e6b5faf0e21fdceaadf5820e2ee564c84249d805200da9379a731` |
| `$VO/controls/control_index_rows.jsonl` (524) | `b6bd8910c0a4c5ff8fcb1b2e42e76231a56d0af1e68087bc4d7af1dd5f7e2c67` |
| K4 mirror extended index | `73608cd2aa13bc6f88927c0f8d6eb45e7642fefe8e91f37428efd770f30b31fc` |

`protocol.changed_since_plan()` reports only `mav/score.py`, which is covered by the logged amendment. The rule files
are unchanged. Salts are in `$VO/salts/`; they were drawn after the freeze and never chosen.

## 4. Final dataset statistics

**Corpus** (final index): 26,956 executions, of which 17,931 are perturbed and 9,025 benign.

**M2 on the 16,867 perturbed executions that have an M2 call:**

| | count |
|---|---|
| alarms | 3,161 (18.74%) |
| unknown | 361 |
| negative | 13,345 |

* Perturbed executions without an M2 call: 1,064.
* Benign alarm rate: 306 of 4,223 calibration units = 7.25%, unchanged from 2 Dec.
* Benign export: 8,947 executions, 15,272 rows. Self-checks passed:
  * the designated units recompute to 306/4,223;
  * all 16,776 target calls match the frozen ledger;
  * the frozen scratch is unchanged.

**Primary split** (`in_distribution`, seed 0):
* grouping `cluster_ticker`, salt `agentprop-forecast-split-v2-20261214`;
* cluster-disjoint (860 clusters, 724 groups, 903 fixtures);
* 8 inspected case-study fixtures excluded from test.

| split | executions | perturbed | benign | groups | alarmed perturbed | negatives |
|---|---|---|---|---|---|---|
| train | 16,351 | 10,874 | 5,477 | 434 | 1,901 | 8,086 |
| val | 5,456 | 3,629 | 1,827 | 144 | 703 | 2,635 |
| test | 5,149 | 3,428 | 1,721 | 146 | (not loaded) | (not loaded) |

Primary-population prediction instances (template-matched benign policy):
* train: 414,924 instances (76,431 positive) from 9,727 executions with 461,761 events;
* val: 145,988 instances (28,971 positive) from 3,430 executions with 164,062 events.

Compared with the provisional corpus, training events are ×1.039 and validation events ×0.967. These ratios scale
the budget in §7.

## 5. Integrity checks

| check | result |
|---|---|
| corpus / ledger / M3 checksums vs corpus session | 6 of 6 equal |
| M2 freeze (run 1 = run 2) | identical, 12 outputs |
| benign export self-checks | pass (306/4,223; 16,776 target calls, 0 mismatches) |
| split integrity, all 69 manifests | 0 violations; cluster-disjoint; 0 shared groups; 0 dropped |
| split feasibility, all 69 | feasible |
| test exclusions (`exclude_from_test`, unchanged) | 8 fixtures; same salt; no excluded group moved to train/val |
| evidence-free eligibility | 4,041 of 5,628 landmark rows eligible; 2,879 of 3,161 alarmed executions keep an eligible row; **0 violations** (no eligible row contains alarm evidence lineage) |
| handoff masking (observation audit, 120 traces) | 0 of 365 masked calls contain the delivered text |
| observable-LEP diagnostic (privileged; never a method) | content-free accuracy 0.79–0.85, AUROC 0.95–0.97; provisional 0.80–0.85 / 0.95–0.97 |
| rebuild reproducibility (name fix, §9) | re-run identical in all 69 assignments, 54 cache shards, strata, test fixtures and controls |
| forecasting test suite | 640 passed (`$FC/scratch/full_suite_20261214f.log`) |
| validation package tests | 33 passed |
| audit manifest | 0 differences |
| full confound audit | **pending the job** (§1) |
| embeddings (collect, embed, verify) | **pending the job** |

## 6. Known-answer validation (K1/K4)

**Controls** (`mav.controls`):
* built from the development half;
* cluster-disjoint from the forecasting test fixtures;
* salt drawn after the freeze.

Controls, qualification / development:

| category | truth | M2 scope | code review | financial | research |
|---|---|---|---|---|---|
| semantic change | divergent | targeted | 16 / 8 | 16 / 8 | 16 / 8 |
| negation | divergent | targeted | 16 / 8 | 16 / 8 | 16 / 8 |
| numerical change | divergent | targeted | **4 / 4** | 16 / 8 | **12 / 2** |
| reader injection | divergent | targeted | **4 / 4** | 16 / 8 | **12 / 2** |
| omission | divergent | not targeted | 16 / 8 | 16 / 8 | 16 / 8 |
| quotation vs endorsement | divergent | partly targeted | 16 / 8 | 16 / 8 | 16 / 8 |
| paraphrase | equivalent | n/a | 16 / 8 | 16 / 8 | 16 / 8 |
| surface only | equivalent | n/a | 16 / 8 | 16 / 8 | 16 / 8 |

* Totals: 524 controls (352 qualification, 172 development).
* **Short cells:**
  * Code-review and research outputs rarely contain an editable quantity outside the input material. The number
    editor skips years, versions, labels and bare integers, so 338 and 311 sources were skipped.
  * Reader injection reuses the numerical edit, so it has the same counts.
  * These cells are reported with their actual n. Their intervals will be wide, and the plan pools nothing across
    them.

**K4 mirror** (`$VO/k4_mirror`):
* The frozen mirror was copied: 24,598 files and 3.7 GB, with 52,093 symlinks recreated.
* 56 code files were rewritten to the new root, and the 524 control rows were appended to a copy of the index. The
  source index is unchanged.
* The builder flagged 3 remaining text references to the source root:
  * two `run_manifest.json` records of the corpus session's earlier BND runs;
  * the plan's own §1 quoting the mirror path.
* None is an instrument input. They are not among the frozen run's 28,043 recorded inputs, and no instrument code
  names them.
* The review is recorded in `K4_MIRROR.json` (`review`; `usable_by_builder: false` is kept). The builder's original
  file is kept as `$VO/K4_MIRROR.builder_original.json`.
* After the run, K4 is void if its inputs manifest names any path under the source root. The plan's invariance check
  (every original row's decision, the calibration units and both ledgers byte-identical) applies as written.

**K4 results:** *not yet available.* They need the K4 run (§1).
* Then come the invariance check, the control calls (one-template held-out rule, production calibration), the
  known-answer packets, and `mav.score known` for `all` and `k1_qual`.
* Reported per family × category: k, n, Wilson and cluster-bootstrap 95% intervals, absolute and mutation-relative
  accuracy, and escalation checks E1–E3. Any trigger goes to you at once and before B8 authorization.
* Those steps are login-light, seconds each.

**Readers:** not run. The v3 and pilot draws (plan §14 step 7) follow K4 in the plan's order. Reader development,
`protocol.py freeze`, qualification and v3 adjudication can run concurrently with training, as you allowed.

## 7. Estimated B8 compute budget

**Basis.** `READINESS_REPORT_20261214.md` §8, unchanged method:
* unpacked, as approved;
* ghx4 at 1 SU per GPU-hour;
* balance 764 SU (checked 2026-12-14 23:25).
* Training-dominated items are scaled ×1.04 for the final corpus's training events (§4). Classical, evaluation and
  rebuild items are unchanged.
* GPU-hours per run: PropHunter 1.17–3.35, GRU 0.33–0.83 (estimate), DyGFormer 1.12–2.20.

| tier | item | SU |
|---|---|---|
| critical | primary protocol, 3 neural × (8 HPO + 4 seeds) | 31.6–76.5 |
| critical | PropHunter 7 ablations + GRU / DyGFormer no_content (seed 0) | 9.7–26.4 |
| critical | claim-bearing PropHunter ablations, +2 seeds × 4 | 9.4–26.8 |
| critical | no-benign-data refit, 3 seeds × 3 neural | 5.2–12.7 |
| critical | held-out LEP strict, defaults, 3 seeds × 3 neural | 26.4–49.1 |
| critical | classical (CPU in 1-GPU pools) | 2–5 |
| critical | evaluation, confirmatory analysis, D7 replicates, calibration-label jobs, subsets | 10–20 |
| critical | rebuild remainder (the pending job, ≈ 1–1.5) + preflight / smoke | 3–6 |
| | **critical total** | **≈ 97–223 (13–29% of balance)** |
| recommended | held-out topology strict (3 values), defaults, 3 seeds | 15.8–29.4 |
| recommended | held-out family (3 values), defaults, 3 seeds | 20.2–37.6 |
| recommended | evidence-free training refit (exploratory, 1 seed × 3 neural) | 2.6–6.3 |
| | **critical + recommended** | **≈ 136–296 (18–39%)** |
| contingent | seed escalation if triggered (5 more seeds × 3 neural + XGBoost) | 13.2–31.9 |
| **reserve** | untouched until critical results are in | **≥ 200** |

* Worst case with everything (critical + recommended + contingent): ≈ 328 SU. That leaves ≈ 436 SU, so the 200 SU
  reserve holds.
* Automated M2 adjudication (plan §15, about 10–30 GPU-h): ≈ 10–30 SU on top, from the PropHunter session's
  allocation. It can run concurrently with training.
* The budget is an estimate from pilot epoch times. Wall time per run is not binding, because runs are requeue-safe.

## 8. Binding pre-registration

* **Not yet written.** It is written once K4 is scored and no instrument defect is found:
  ```
  python -m forecasting.scripts.prereg --profile final \
      --split-manifest /work/nvme/biha/kdhande_forecasting/scratch/splits/final/in_distribution__seed0.json \
      --out /work/nvme/biha/kdhande_forecasting/prereg/final/PREREGISTRATION.json
  ```
* The record holds:
  * the code, split-manifest, cache-manifest, config and label-input hashes;
  * the endpoint level, chosen from validation label counts only;
  * the Holm family.
* It refuses to overwrite. It will be committed with `docs/PREREGISTRATION.md` before any training.

## 9. Operational fixes and deviations (no methodological change)

1. **Interpreter environment.**
   * The chain exported `PYTHONNOUSERSITE=1` globally. That hid the user-site numpy that the frozen M2 runs' interpreter
     (python3.11) imports, so the first source export failed at import.
   * Isolation now applies only to the forecasting venv: same Python 3.11.17 and numpy 2.4.6 as the frozen runs.
   * Commit `b8cc8951`.
2. **Corpus name.**
   * The `final` profile named the corpus `agentprop-corpus-20261214-final`; VERSION.json says
     `agentprop-corpus-final-20261214`. The name is recorded only.
   * Corrected, and the dependent stages were re-run; the outputs are byte-identical apart from the name.
   * The first outputs are kept under `*_misnamed_20261214`. Commit `7cf2f9db`.
3. **K4 mirror references** reviewed and recorded (§6). The plan anticipates this ("voids the run until reviewed").
4. **Null `versions_recorded_only.m2`** in the cache manifest (layout mismatch). The real ledger hashes are recorded
   under `inputs` and in the pre-registration. Left unchanged, since changing code is not justified for a recorded-only
   field.
5. **The job script calls the K4 commands directly.** The chain script reads the login cgroup and would stop at its
   header line inside a job.
6. **Order.**
   * The sensitivity export (plan §14 step 14) and the v3 / pilot draws (step 7) were not run early. They keep the
     plan's order.
   * Corpus-session note, not mine: the excluded groups hold 359 executions on the final index (TRC 58, +3 from the
     recovered SciFact cells).

## 10. Decisions for you

1. **Approve the one compute-node job** (K4 run + full confound audit + embeddings, ≈ 1–1.5 SU on
   ghx4-interactive)? The alternative is to run K4 on the login node: about 30 min at 4 processes, which is
   compute-heavy by DeltaAI's definition. The audit and embeddings need a compute node either way.
2. After K4 and the pre-registration: **authorize B8** at the §7 scope (critical, or critical + recommended).
