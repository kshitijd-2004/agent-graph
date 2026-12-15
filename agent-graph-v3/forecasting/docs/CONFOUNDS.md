# Campaign, wiring and prefix-position confounds

Code: `splits/strata.py` (definitions), `core/observe.py::eval_meta` (fills `EvalMeta.campaign`,
`campaign_month`, `wiring`), `splits/assign.py` + `scripts/make_splits.py` (campaign split settings,
feasibility), `scripts/confound_audit.py` (analyses), `slurm/confound_audit.sbatch` (full run);
tests `tests/test_confounds.py`, `tests/test_splits.py`.

**Every number in this document is PROVISIONAL**: the corpus is not frozen (profile
`trcv2_provisional`, 26,785 index lines / 26,776 executions after last-wins resolution), no model
has been trained, and benign M2 labels do not exist yet (the benign export has not run). Each
number names its source (S1–S5, §3).

## 1. Policy

Observable graph information is **kept even when it correlates with campaign or wiring**. A
monitor deployed on this system would see the same delivery structure, the same timing and the
same deployment context. Removing such information would make the task easier to interpret, but
it would no longer be the deployment task. The confounding is **quantified instead**:

* reference skills that a confound alone produces (stratum priors, §4.4; position-only scores, §4.3), and the
  privileged LEP oracle diagnostic (§4.4), which shows how much skill perturbation identity alone yields;
* how identifiable campaign and wiring are from legitimate prefix features (probe, §4.5);
* evaluation designs that hold campaign fixed (`within_campaign`) or out (`heldout_campaign`), §4.1–4.2;
* time-free configurations, retained as sensitivity analyses (§4.6).

`EvalMeta.campaign`, `campaign_month` and `wiring` are evaluation-only. Models never see them
(`ForecastDataset.model_view()` strips `EvalMeta`; contract tests in `tests/test_all_methods_contract.py`).

## 2. Definitions

### 2.1 Campaign

**No raw trace records a campaign or run identifier.** In the 108 traces of S1, the recorded
workflow configuration (model `Qwen/Qwen2.5-72B-Instruct-AWQ`, temperature 0.4, sharing, memory,
verification modes, limits) and the admission protocol are identical. They are identical across
every admitted trace and every collection period. The system descriptor differs only by topology
× family, and `attempt_id` is a random per-attempt UUID. Two pieces of evidence do identify a
generation campaign:

| evidence | observation | source |
|---|---|---|
| collection window (date of the first event) | three windows: 2026-10-03..10-26, 11-11..11-20, 11-30..12-02. Gaps between windows are 16 and 10 days; the largest gap inside a window is 4 days. Gap segmentation gives these windows for every threshold from 5 to 9 days | S3 (all 26,785 lines) |
| harness version (`metadata.admission_contract`) | absent in every sampled trace dated Oct 3–7 and present in every trace from Oct 8 on | S2 (39 traces, ≤ 3 per October date); S4 (26/300 pre-admission, all in October) |

`campaign = <window>` plus the suffix `_preadmission` when the trace has no admission contract.
On the provisional corpus the values are `oct_preadmission`, `oct`, `nov` and `rerun`. Window
boundaries are in `strata.CAMPAIGN_WINDOWS` (`oct` ≥ 2026-10-01, `nov` ≥ 2026-11-01, `rerun` ≥
2026-11-25). `strata.check_windows` recomputes the gap segmentation and reports any disagreement.
`confound_audit.py` runs it, and it passes on S3.

**Why not calendar month.** `campaign_month` (the former `campaign`) is kept for comparison. It
has three defects:

1. It splits the TRC-v2 rerun (Nov 30 / Dec 2) into `2026-11` (846) and `2026-12` (464) (S3).
2. It pools the Nov-30 half of the rerun with the November production runs.
3. It misses the harness change on Oct 8.

Split settings can use `splits.campaign_field: campaign_window | campaign_month` as sensitivity
analyses.

### 2.2 Wiring

Wiring records which stage delivers its handoff to which other stage. It is read from trace
**structure**, never from a timestamp. Every stage opens with a `topology_transition`, and the
transition's `depends_on` names the handoff event(s) that the stage receives. The authoring roles
of those handoffs are the stage's delivery sources. This restates `m2d/wiring.py`
(`stages`, `cw_class`) of the frozen M2 instrument; its calls ledger carries the same class for
every target (`wiring[0]`).

| topology | label | definition | observed |
|---|---|---|---|
| coordinator–workers | `cw_fanout` | coordinator first; specialist_b and synthesizer receive the coordinator's handoff | October targets, November targets from Nov 11 (mostly Nov 15–18), benign runs from Nov 17, every one-to-many target, the rerun |
| | `cw_chain` | coordinator first; specialist_b receives specialist_a's handoff, synthesizer specialist_b's | Nov 11–17 only (benign and single-origin targets) |
| | `cw_workers_first` | the first stage is a worker | October only (26 benign, 96 targets) |
| | `cw_other` | anything else (m2d `other`) | none in S3 |
| branch-and-verify | `bv_standard` | the first two stages open without delivery; the third receives both handoffs | all (S3, S4) |
| review loop | `rl_standard` | each stage after the first receives exactly the previous stage's handoff | all (S3, S4) |
| | `bv_/rl_other`, `bv_/rl_undetermined` | deviation / too few stages | none |

Coordinator-first means `cw_fanout` or `cw_chain`. In S1 the `transition_mode` and `prior_stage`
fields are constant per stage position within a topology across conditions and campaigns: the
first stage is `agent_initiated`, as is the second branch-and-verify stage, and later stages are
`orchestrator_controlled`. They carry no wiring or campaign information and do not enter the
label.

Validation:

* S1 (108 traces): the raw-trace and observed-view labels agree in 108/108, and the labels map
  onto the m2d units class in 108/108.
* S4 (300 traces): the label agrees with the calls ledger's `wiring[0]` for 186/186 targets.
* `tests/test_confounds.py` compares the stage lists and CW classes with the original m2d
  functions on 12 real traces.

## 3. Sources

| id | what | size |
|---|---|---|
| S1 | read-only survey, ≤ 5 traces per file source × topology × condition × propagation mode | 108 traces |
| S2 | ≤ 3 traces per October date: admission contract present? | 39 traces |
| S3 | m2d units stage of the provisional M2 run (`/work/nvme/biha/kdhande_trcv2_20261202/m2d_new/stages/units/units.jsonl.gz`, derived, read-only): first date and m2d wiring class per execution. Joined with the provisional calls ledger. The harness is approximated by "date ≤ Oct 7" (supported by S2). Estimated strata table: `/work/nvme/biha/kdhande_forecasting/scratch/confounds/strata_ESTIMATE_m2d_units_trcv2.jsonl` | 26,785 lines |
| S4 | `confound_audit.py --profile trcv2_provisional --sample 300 --seed 0` (proportional to topology × condition × LEP); in-distribution split (seed 0) of the sample: 171 / 68 / 61 executions | 300 traces |
| S5 | execution-level stratum priors from the calls ledger and the S3 strata over in-distribution splits of seeds 0–2 (perturbed executions with an alarm or complete-evidence negative call; exec-balanced AUROC equals execution-level AUROC here, see §4.4) | 6.3–7.0k train / 2.0–2.4k test executions |

## 4. Analyses, provisional findings, and how to read method results against them

### 4.0 Composition (S3, executions)

| campaign | executions | benign | perturbed | perturbed with an M2 call | alarms | alarms / determinate calls | alarms / (alarms + complete negatives) |
|---|---|---|---|---|---|---|---|
| oct_preadmission | 1,590 | 499 | 1,091 | 1,075 | 200 | 0.189 | 0.286 |
| oct | 11,742 | 2,975 | 8,767 | 8,683 | 1,757 | 0.205 | 0.284 |
| nov | 12,134 | 5,551 | 6,583 | 5,619 | 693 | 0.128 | 0.233 |
| rerun | 1,310 | 0 | 1,310 | 1,310 | 451 | 0.351 | 0.394 |

* **Campaign is confounded with family, LEP and condition.**
  * Code review is mostly `nov` (4,304 of 5,935 perturbed code-review executions); financial and
    research runs are mostly `oct`.
  * Research × tool-result corruption exists **only** in `rerun` (1,310; 5 elsewhere), and
    `rerun` contains nothing else.
  * Benign executions are 46% of `nov` but 25% of `oct`.
* **Wiring is confounded with campaign and with label availability.**
  * `cw_chain` occurs only in `nov`, and `cw_workers_first` only in October.
  * 951 of 1,086 `cw_chain` targets and all 96 `cw_workers_first` targets have no M2 call.
  * So M2 labels for coordinator–workers are almost entirely `cw_fanout` (5,877 of 6,012 called
    CW targets). Benign CW runs are `cw_fanout` 2,689, `cw_chain` 900 and `cw_workers_first` 26.

Full cross-tabulations by campaign × topology × wiring × condition, with alarm counts, are
written by the audit (`a_strata`). The S3 version is in the agent report of 2026-12-02.

### 4.1 Within-campaign evaluation (`within_campaign`)

Train, validation and test are all drawn from one campaign, with one manifest per campaign. The
assignment is the in-distribution assignment restricted to that campaign. It is nested: the same
group lands in the same split as in `in_distribution` for the same seed (tested). The manifests
are cluster-disjoint.

**Reading it.** Compare a method's within-campaign skill with its in-distribution skill on the
same campaign's test executions. If skill holds within every campaign, campaign identity is not
what the method exploits. If skill collapses within campaigns while the pooled score stays high,
the method is exploiting between-campaign differences: base rates, timing and composition (§4.0).

### 4.2 Campaign-held-out evaluation (`heldout_campaign`)

* `strict` (primary): the test set is the campaign-C executions of test groups; train and val are
  the other campaigns' executions of train and val groups. The rest is dropped and recorded. This
  setting is cluster-disjoint, and C never reaches training or model selection.
* `coverage` (secondary): the test set is every C execution. This setting is not cluster-disjoint,
  because the same fixtures run in several campaigns.

**Reading it.** Performance on held-out C measures transfer to a new collection period. That
reading only holds as far as C has the same composition as the training data. `rerun` is
research × TRC only, so "held-out rerun" is also "held-out (family, LEP) cell". Report it
together with `heldout_lep` / `heldout_family`, and never as a pure campaign effect. Read held-out
`nov` against its lower base rate (0.128 vs 0.205 alarms per determinate call; §4.0).

**Feasibility.** Seed 0, S3 strata estimate, minima of `configs/data.yaml`. Each cell gives
executions / groups / alarmed / complete-or-incomplete negative perturbed executions, counted
from the calls ledger. Benign executions are unlabelled. Every manifest passes the default
minima.

| manifest | train | val | test |
|---|---|---|---|
| within `oct_preadmission` | 831 / 216 / 122 / 412 | 367 / 90 / 41 / 204 | 392 / 82 / 37 / 241 |
| within `oct` | 6,653 / 376 / 953 / 3,898 | 2,590 / 148 / 379 / 1,481 | 2,499 / 136 / 425 / 1,427 |
| within `nov` | 6,831 / 488 / 368 / 2,668 | 2,593 / 190 / 162 / 1,058 | 2,710 / 182 / 163 / 1,008 |
| within `rerun` | 796 / 179 / 280 / 500 | 267 / 63 / 82 / 178 | 247 / 56 / 89 / 156 |
| held-out `oct_preadmission` strict | 14,280 / 488 / 1,601 / 7,066 | 5,450 / 190 / 623 / 2,717 | 392 / 82 / 37 / 241 |
| held-out `oct` strict | 8,458 / 488 / 770 / 3,580 | 3,227 / 190 / 285 / 1,440 | 2,499 / 136 / 425 / 1,427 |
| held-out `nov` strict | 8,280 / 376 / 1,355 / 4,810 | 3,224 / 148 / 502 / 1,863 | 2,710 / 182 / 163 / 1,008 |
| held-out `rerun` strict | 14,315 / 488 / 1,443 / 6,978 | 5,550 / 190 / 582 / 2,743 | 247 / 56 / 89 / 156 |

* Strict held-out `oct` / `nov` drop about 12.5k executions each (9.2–9.4k held-out-campaign
  executions of train/val groups, 3.1–3.3k other-campaign executions of test groups).
* The smallest test sets are within / held-out `oct_preadmission`, with 37 alarmed executions.
* Instance-level counts are somewhat lower: alarms whose onset cannot be resolved and
  incomplete-evidence negatives leave the `primary` population.

### 4.3 Prefix-opportunity structure and the position-only reference

An alarmed execution contributes only prefixes strictly before its onset boundary. A negative
execution contributes every prefix before its instance end E(x). The instances are built with
`data/builder.make_dataset` under the configured policy (`onset_boundary: checkpoint_issue`,
`instance_end: final_issue`).

The audit reports:

* (b) instances per execution by label, and the cutoff position of positive vs negative
  instances: event index, handoffs so far, elapsed time. It also reports t/E(x), a descriptive
  quantity only, because it uses the instance end.
* (c) AUROC/AUPRC of the model-free prefix scores −t, handoffs so far and elapsed time, plus
  their reversals. These are given for perturbed-only and combined populations, with prefix and
  execution-balanced weights. No score uses execution length or any future quantity (tested).

S4 results (M2, perturbed; 107 executions in the primary population, 23 of them alarmed; 4,446
instances, prevalence 0.175 prefix / 0.215 exec-balanced):

* Positives sit earlier. The median event index is 16 vs 21, and the median t/E(x) is 0.36 vs
  0.49. Alarmed executions contribute fewer instances (median 36 vs 39).
* Position-only AUROC (prefix / exec-balanced):

  | score | AUROC |
  |---|---|
  | −t | 0.589 / 0.590 |
  | −handoffs so far | 0.593 / 0.602 |
  | −elapsed | 0.584 / 0.580 |

  AUPRC is 0.209 / 0.255 for −t.
* By topology (−t, exec-balanced): coordinator–workers **0.716**, review loop **0.710**,
  branch-and-verify 0.461.
* M3 shows little position structure, because every prefix of an execution has the same label:
  pooled AUROC is 0.46–0.54 (review loop −t: 0.62; 11 degraded executions in the whole sample).
* The combined population equals the perturbed-only one until the benign export exists.

**Reading it.** Treat ~0.6 pooled AUROC, and ~0.7 within CW / RL, as the floor that prefix
position alone attains. Compare these numbers with the trained `position_control` row, which
uses the same inputs plus context in a fitted model. Also compare against the matched-position
and landmark metrics in `evaluation/`. A method's claim to forecast must exceed the floor
**within topology**.

### 4.4 Stratum-prior references and the privileged LEP oracle diagnostic

Each test instance is scored by the training-split alarm rate of its stratum, smoothed by one
pseudo-execution at the overall training rate (fixed; never tuned).

* **Confound references** (`d_stratum_prior`): campaign, campaign_month, wiring, campaign × wiring,
  family × topology. These strata are evaluation metadata too, but they are partly observable from
  legitimate prefix features (§4.5), so they bound how much skill could flow through observable
  campaign / wiring / context information.
* **PRIVILEGED ORACLE DIAGNOSTIC CONTROLS** (`d_oracle_diagnostic`): the LEP and the condition stratum.
  They read `EvalMeta.lep` / `EvalMeta.condition` — perturbation identity, which is **prohibited from every
  forecasting model** (docs/LEAKAGE_AUDIT.md §2 and §4; `tests/test_lep_prohibition.py` fails if any
  method's features or predictions depend on it). Per the approved requirement they are **not forecasting
  methods**: never a method row, never a competitor in model comparisons, never selected or tuned. Each
  output block carries this role statement. The LEP oracle is constant within an LEP, so its within-LEP
  AUROC is 0.5 by construction (`within_lep_auroc_exec`, tested). The same oracle is reported by
  `scripts/evaluate.py` next to the headline (docs/EVALUATION.md §11), where every within-LEP and joint
  LEP × position statistic is exactly 0.5.

All prefixes of an execution share label and score. Under execution-balanced weights, the
instance AUROC therefore equals the execution-level AUROC, which can be computed from the ledgers
alone (S5).

S5, perturbed, AUROC over seeds 0 / 1 / 2:

| stratum | role | AUROC |
|---|---|---|
| campaign | confound reference | 0.537 / 0.531 / 0.563 |
| campaign_month | confound reference | 0.526 / 0.511 / 0.520 |
| wiring | confound reference | 0.521 / 0.520 / 0.495 (≈ topology: 0.521 / 0.522 / 0.497) |
| campaign × wiring | confound reference | 0.559 / 0.566 / 0.557 |
| family × topology | confound reference | 0.615 / 0.589 / 0.593 |
| LEP | **privileged oracle diagnostic** (not a method) | 0.699 / 0.748 / 0.705 |

Test prevalence is 0.26–0.31. The S4 sample (20 test executions) gives the same ordering with
much more noise; the LEP oracle is 0.62 / 0.66.

The `condition` oracle is uninformative until benign labels exist. Afterwards it measures the
condition shortcut (READINESS A5).

**Reading it.** Campaign and wiring alone are weak predictors within the perturbed population
(≈ 0.53–0.57). Deployment context is stronger (≈ 0.60). Perturbation identity is strongest
(≈ 0.70–0.75), but no model can read it: the LEP oracle is a ceiling-type diagnostic of the
LEP confound, not a baseline to beat. A method whose perturbed-only AUROC is not clearly above
the campaign × wiring prior gains nothing beyond what campaign membership would give it. A
method whose pooled skill approaches the LEP oracle may be recognising the perturbation type from
legitimately observable content (A5); its within-LEP and joint LEP × position metrics
(docs/EVALUATION.md §9–10), against the position-only control, decide whether it forecasts
anything beyond that.

### 4.5 How identifiable campaign and wiring are from prefixes (probe)

A logistic regression is fitted on the content-free prefix features of
`features/prefix_features.py`, using train executions and cutoffs t = 0, 5, 10, … < E(x) with
execution-balanced weights. It is evaluated on the test split by condition, by topology and by
handoffs so far. Benign executions are included, because the probe needs no label.

There are three variants:

* all content-free groups;
* the same without the temporal group;
* `context_only` (family and topology one-hots), which measures composition.

S4 results (exec-balanced test AUROC; 61 test executions, for example `nov` 25+ / 36−, `rerun`
5+ / 56−):

| target | content-free | no temporal | context only |
|---|---|---|---|
| `nov` | 0.842 | 0.881 | 0.894 |
| `oct` | 0.753 | 0.806 | 0.784 |
| `oct_preadmission` | 0.752 | 0.727 | 0.677 |
| `rerun` | 0.951 | 0.910 | 0.913 |
| CW wiring (chain vs fanout; **1 chain test execution**) | 0.974 | 0.988 | 0.400 |

* Campaign is identifiable mostly through **composition**: deployment context alone reaches
  0.68–0.91. Prefix features add little in this sample, and the probe overfits with ~170 train
  executions.
* Removing timing does not reduce identifiability.
* Wiring is identified by prefix **structure**, not by context. Structurally it becomes visible
  once specialist_b's stage opens (handoffs so far ≥ 2, AUROC 1.0), but the sample is far too
  small to quantify it. The full run is required.

**Reading it.** Campaign and wiring information is legitimately observable. Combine the probe
AUROC with the stratum priors (§4.4) to bound how much skill could flow through it.

### 4.6 Time-free configurations (retained sensitivity analyses)

These configurations remove relative timing, which is a partial campaign proxy (the leakage
audit found November slower):

* `configs/telemetry_xgb_notime.yaml`;
* XGBoost `drop_temporal` (`configs/xgboost.yaml`, `configs/xgboost_content.yaml`);
* PropHunter `no_temporal_information`, `no_temporal_scalars` and `no_time_encoding`
  (`configs/prophunter_ablations/`);
* R-GCN / DyGFormer `no_temporal_scalars` (`time_mode: zero`).

They do **not** remove prefix position (event index, handoffs) or delivery structure. In S4,
campaign identifiability does not drop without the temporal group (§4.5). A small time-free
vs full difference is therefore not evidence of campaign-independence. Read it together with
§4.1–4.5.

## 5. Open decisions (author)

1. **Campaign granularity.** The default is window + pre-admission suffix (4 values). The
   alternatives are window only (3 values: `campaign_field: campaign_window`) or month
   (`campaign_month`). `oct_preadmission` is small (1,590 executions, 37 alarmed in a test split).
2. **Window boundaries.** These are data-derived constants in `strata.CAMPAIGN_WINDOWS`. The
   180-cell TRC recovery rerun (Dec 2–3) will fall into `rerun`. Confirm that a future regeneration
   should become its own window.
3. **Feasibility minima** (`splits.feasibility.minima`) and the policy (`refuse`, the default, vs
   `warn`). The minima are counted on perturbed alarmed / negative executions until benign labels
   exist.
4. **Which campaign settings are reported.** Recommended: within-campaign for `oct` and `nov`
   (both large); held-out strict for `nov` and `oct`. Report `rerun` only next to `heldout_lep`
   (it equals research × TRC), and `oct_preadmission` only as a small-sample row.
5. **CW wiring and M2 labels.** Almost no `cw_chain` / `cw_workers_first` target has an M2 call,
   so wiring strata are evaluable only for benign units (after the export) and `cw_fanout` targets.

## 6. Commands

```bash
cd /u/kdhande/agent-graph/agent-graph-v3
FC=/work/nvme/biha/kdhande_forecasting
# login-node validation (<= 300 traces, niced, single process; seconds)
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 19 $FC/venv/bin/python -m forecasting.scripts.confound_audit \
    --profile trcv2_provisional --sample 300 --out-dir $FC/scratch/confounds/sample300_seed0 --write-strata
# full corpus (strata table + audit + campaign-split feasibility; Slurm)
sbatch --export=ALL,PROFILE=trcv2_provisional forecasting/slurm/confound_audit.sbatch
# campaign split manifests from the full-corpus strata table
sbatch --export=ALL,MODULE=forecasting.scripts.make_splits,ARGS="--profile trcv2_provisional --seeds 0 1 2 --strata-table $FC/scratch/confounds/trcv2_provisional/strata.jsonl" \
    forecasting/slurm/run_module.sbatch
```
