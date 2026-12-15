# Forecasting labels

Code: `forecasting/labels/` (`ledgers.py`, `m2.py`, `m3.py`, `instances.py`, `export_benign_pseudotargets.py`,
`split_local_calibration.py`, `m2d_bridge.py`, `benign_sensitivity.py`, `synthetic_ledgers.py`); policies in
`configs/data.yaml` (`policy:`). Tests: `tests/test_labels.py`, `tests/test_dataset.py`, `tests/test_benign_*.py`.

Items marked **AUTHOR DECISION** are scientific choices the implementation makes configurable rather than
settling silently. Section 9 lists every ambiguity with a recommended resolution.

## 1. Sources and invariants

* **The frozen measurement outputs are the only label source.** Nothing here recomputes M1, M2 or M3. The one
  exception is the benign export (Section 4), which re-runs the frozen m2d decision code on the frozen
  intermediates to persist values the run computed but never wrote out. It checks itself against the published
  ledgers.
* There are exactly three measurements. The forecasting targets are **M2** (primary) and **M3** (secondary).
  They are built by separate modules that never read each other's fields, and they are never merged. M1 is not
  a forecasting target. Within M2 the four dimensions are combined only by the instrument's own logical OR.
  The forecasting code never re-combines dimensions; it reads the execution-level call.
* **An M2 label is an operationally defined statistical anomaly.** It is a typed divergence at a non-perturbed
  agent that benign repetitions rarely reach. It has not been validated as semantic propagation, and a
  forecaster of M2 forecasts the instrument, not established propagation. A complete-evidence negative means
  only that no typed divergence was observed. It does not show that a perturbation had no effect.
* Inputs are configured paths. Version identifiers (e.g. `FREEZE.json:version`) are copied into the cache
  manifest under `versions_recorded_only` and never branched on. Corpus sizes are never hard-coded.

| Input | Default (`configs/data.yaml`) | Profile `trcv2_provisional` |
|---|---|---|
| trace index | `analysis/measurement_validation/.cache/trace_index.jsonl` | `/work/nvme/biha/kdhande_trcv2_20261202/corpus/trace_index.jsonl` |
| M2 calls / witness ledgers | `m2_deterministic_instrument_rc1_20261201/out/{calls,witness}_ledger.jsonl.gz` | `/work/nvme/biha/kdhande_trcv2_20261202/m2d_new/out/` |
| M2 benign export | `null` until exported (Section 4) | `null` until exported |
| M3 per-execution rows | `calibration_v3/out_v44/final/per_execution_v44.jsonl` | `.../mirror_new/agent-graph-v3/analysis/behavioral_divergence_final/calibration_v3/out_v44/final/per_execution_v44.jsonl` |

**Duplicate trace ids.** A few logical trace ids occur on several index lines. The frozen loaders resolve
each one to the LAST line (`m2r identity.frozen_resolution`), and so does `data/index.py::resolve`. The
shadowed lines are listed in the cache manifest.

## 2. Notation and the M2 target

An execution `x` has observed events `e_0 .. e_{T-1}` (0-based stream positions). The prefix at cutoff `t` is
`e_0 .. e_t` inclusive. `F(x)` is the position of the first `final_response`. Checkpoints (`core/checkpoints.py`,
which restates `m2d/evidence.py` and is tested against it) have:

* a key: `handoff:{role}#{n}` or `final`;
* an event position `pos(u)`;
* a cutoff `c(u)`. For a handoff, `c(u)` is `pos(u)` extended over the contiguous `topology_transition` events
  that immediately follow it. For `final`, `c(u) = pos(u)`;
* an issue position `iss(u)` (forecasting addition, not part of m2d). This is the position of the same agent's
  `handoff` / `submit_final` tool call that issues the checkpoint event, when that call immediately precedes
  `pos(u)`, and `pos(u)` otherwise. On the corpus, `iss(u) = pos(u) − 1` for every checkpoint (Section 3.1).

`E(x) = iss(final)` is the **instance end**: the `submit_final` call of the first final response, whose `summary`
already contains the final answer (`policy.instance_end = final_issue`, default; `final_event` = `F(x)` is the
legacy end).

For a perturbed execution, the frozen calls ledger gives `M2(x) ∈ {alarm, negative, unknown}`. For each alarmed
dimension `d`, the witness ledger gives a `reported_localization` key `k_d` (= `first_abnormal_prefix`). The
**localization** is the alarmed-dimension key with the earliest position in the execution's own stream:

    ℓ(x) = argmin_{k_d : d alarmed} pos(k_d)

**Onset boundary** `b(x)` (`policy.onset_boundary`, Section 3) is one of:

* `iss(ℓ)` (`checkpoint_issue`, **default, approved**);
* `pos(ℓ)` (`checkpoint_event`);
* `c(ℓ)` (`checkpoint_cutoff`, manuscript literal);
* `s(ℓ)` (`stage_start`).

**Eligible cutoffs:**

    T(x) = { t : 0 <= t < E(x) }                         negative executions
    T(x) = { t : 0 <= t < min(E(x), b(x)) }              alarmed executions

**Label:** `y_t(x) = 1[M2(x) = alarm]` for every `t ∈ T(x)`. Every eligible prefix of an alarmed execution is
positive, because a future alarm will occur. Prefixes at or after the boundary are detection, not forecasting,
and are excluded. Prefixes at or after the start of the final-answer act (`E(x)`) are excluded from both
classes.

**Unknown calls are excluded entirely; they are never negatives.** Executions without a call are also excluded
(`no_m2_call`): non-comparable executions, and traces absent from the ledger.

**Settings.** *Event level* (primary) uses all `t ∈ T(x)`. *Handoff level* (secondary) keeps the `t ∈ T(x)` that
are handoff-checkpoint cutoffs (`core.checkpoints.handoff_cutoffs`). Handoff-level instances are therefore a
subset of event-level ones, with identical labels and splits (tested).

**Lead-time fields** (positives only):

* `events_to_onset = b - t` (≥ 1);
* `checkpoints_to_onset = #{u : t < c(u) <= c(ℓ)}` (≥ 1; counts ℓ itself);
* `seconds_to_onset = t_rel(e_b) - t_rel(e_t)`.

**Weights.** Weights are execution-balanced: `w = 1/|instances of x in the selected set|`. They are recomputed
after every selection (population, level) by `instances.rebalance`.

**Localization edge cases** (`policy.onset_missing`):

* An alarm whose alarmed dimensions have no witness row, or no resolvable key, is excluded. The reasons are
  `alarm_without_witness`, `localization_missing` and `localization_key_not_in_trace`.
* If only SOME alarmed dimensions resolve, the default `exclude` drops the execution
  (`localization_partially_unresolved`). The unresolved dimension could localize earlier, and then
  post-onset prefixes would be labelled as forecasting positives. `earliest_available` is the permissive
  alternative.

**`final`-localized alarms.** When `ℓ = final`, `b = iss(final) = E(x)`. The alarmed execution then contributes
exactly the same cutoffs as a negative one, `t < E(x)`, and no prefix contains the answer. The forecaster must
anticipate a divergence that first becomes abnormal in the delivered answer. In the frozen rc1 ledgers, 1,746
of the 3,480 alarms have only `final` localizations (counted from `calls_ledger` and `witness_ledger`).

## 3. Forecasting cutoff — APPROVED (2026-12-02)

**Approved rule:** "Use prefixes strictly before the event containing the first alarming checkpoint. The alarming
handoff or final-response event itself must never appear in a positive forecasting prefix."

### 3.1 Exact event-index semantics (verified)

* **Prefix.** The instance at cutoff `t` sees `e_0 .. e_t` inclusive (`ObservedExecution.prefix(t)`; tested).
* **The checkpoint act.** Every checkpoint event is issued by the same agent's tool call immediately before it:
  * `tool_call handoff` → `agent_handoff` → `topology_transition`(s) → receiver `reasoning`;
  * `tool_call submit_final` → `final_response`.

  Evidence:
  * real-trace audit (`scripts/audit_observation.py`): 485/485 checkpoints in 120 stratified traces;
  * a further random 300 traces: 933/933 handoffs and 300/300 final responses;
  * `test_real_traces_issue_structure_and_final_answer_in_submit_call`.
* **The issuing call already carries the content.**
  * `submit_final.summary` is the final answer: its head or tail is in the observed `submit_final` call for
    113/120 sampled final responses (283/300 in the random sample).
  * `handoff.summary` is the sender-side handoff text. It is dropped from the default observation
    (`docs/OBSERVATION_MODEL.md`), and the sender-view sensitivity restores it.
* **Off-by-one found and fixed.** The previous implementation ended positives at `t < pos(ℓ)`, and every
  execution at `t < F(x)`. So the prefix ending at `F(x) − 1`, the `submit_final` call, was a forecasting
  instance: for `final`-localized alarms (1,746 of 3,480 frozen alarms) it was a *positive containing the final
  answer*, which is detection. M3 had the same problem, since M3 grades the final answer.
* **Implementation.** The default is now `onset_boundary = checkpoint_issue` (`t < iss(ℓ)`) and
  `instance_end = final_issue` (`t < iss(final)` for every execution and for M3).

  Consequences:
  * No positive prefix contains any event of the alarming checkpoint act: neither the issuing call nor the
    checkpoint event.
  * No prefix of any execution contains the final answer.
  * Handoff-level instances are cutoffs `c(u)` of earlier handoffs, all `< iss(ℓ)`.
  * Lead times count to `iss(ℓ)`.

  Tests: `tests/test_cutoff_semantics.py` (34 tests):
  * every checkpoint's issuing call;
  * the fallback when there is none;
  * windows for negative, handoff and final alarms, and M3;
  * handoff-level subsets;
  * lead times;
  * mode ordering;
  * the legacy leak;
  * the sender-view case;
  * real traces.

| Mode | Positives need | Meaning |
|---|---|---|
| `checkpoint_issue` (**default**) | `t < iss(ℓ)` | approved rule: no event of the alarming checkpoint act |
| `checkpoint_event` (sensitivity) | `t < pos(ℓ)` | may end on the issuing `handoff` call (routing arguments only under the default view). **Unsafe with the sender-view sensitivity**, where that call carries the message |
| `checkpoint_cutoff` (manuscript literal) | `t < c(ℓ)` | positives may contain the alarming handoff. Profile `sensitivity_manuscript_boundary` also sets `instance_end: final_event` (detection; report only as a sensitivity) |
| `stage_start` (sensitivity) | `t < s(ℓ)` | `s(ℓ)` = last `topology_transition` activating role `r(ℓ)` before `pos(ℓ)`: before the alarmed agent acts at all |

| `instance_end` | Every execution's prefixes need |
|---|---|
| `final_issue` (**default**) | `t < iss(final)` |
| `final_event` (legacy) | `t < F(x)`: one post-answer prefix per execution |

**Why `stage_start` exists.** M2's evidence surface at `u` includes the workspace artifacts that `r(u)` authored,
and an agent can write divergent content (e.g. `write_file`) before handing off. Under `checkpoint_issue` such
writes can be in a positive prefix. They are runtime-observable, so this is legitimate early warning relative to
the checkpoint, but it is closer to detecting the divergence than to anticipating it. Report `stage_start` as a
sensitivity.

**Manuscript note (not edited):** Eq. (forecast) should read `t < iss(ℓ)`: strictly before the event that issues
the first alarming checkpoint. The execution-level early-warning definition in `docs/EVALUATION.md` uses the same
`b(x)`.

## 4. Benign executions and pseudo-target calls — APPROVED (2026-12-02; selection rule D6, 2026-12-03)

**Decisions (author).**
* 2026-12-02: "Use deterministic, label-independent template selection from structurally eligible templates. A
  fixed hash is acceptable provided that selection cannot depend on the resulting alarm call, score, or future
  behavior."
* D6, 2026-12-03: "Make the matched benign template selection variant primary, provided matching remains
  strictly label-independent and does not introduce cross-split dependencies. Preserve fixed-hash selection as a
  sensitivity analysis. Document the exact matching algorithm, eligibility rules, and information used."

**Implemented.** `policy.benign_policy: template_matched` with `policy.benign_selection_seed: 0` (the defaults
in `configs/data.yaml` and `data/builder.py::label_policy`). The matching weights are **cluster-local and
partition-local** (Section 4.2): they count only the perturbed targets of the execution's own related-document
cluster in the execution's own partition. The earlier rule `single_template_hash` (seed 0, unchanged byte for
byte) is the sensitivity analysis (Section 4.4). The authoritative M2 instrument is not modified. Its per-row
benign calls are read from the read-only export, and the targets' templates from the same export's
`target_templates.jsonl.gz` (Section 4.5).

**What m2d computes.** Benign repetitions 0–2 of a fixture × topology form an early triple. Each repetition
`j` (the `rotation`) is scored as a pseudo-target against the other two under every eligible checkpoint
template (Section 4.1). This gives one frame row of `kind == 'benign'` per (execution, template). Benign
repetitions ≥ 3 are `kind == 'heldout'` rows. They are scored like targets against the primary early pair,
are never references or calibration units, and exist only for coordinator–workers. Every row gets a
three-valued call from the same `decide(F, bank, 'rc1')` as the targets (`dec['union'][rid]`). Calibration
units are ONE designated benign row per (template pool, related-document cluster), chosen by m2d's own
content-independent hash among rows with shape-matched references. **No published ledger persists the
per-row benign calls**, so `labels/export_benign_pseudotargets.py` exports them (Section 4.5).

**The forecaster cannot see the template.** Origin roles are perturbation information, and a benign execution
has none. A perturbed target is scored under exactly one template, its own. A benign execution has one call per
eligible template.

### 4.1 Which templates are eligible (frozen code)

Eligibility is the same under every policy. D6 changes only which eligible template is chosen.

`m2r` is `analysis/behavioral_divergence_final/m2_evidence_repair_20261201/`. Every m2d run regenerates it
from unmodified source in its `fable` stage (m2d `pipeline.py:35-38, 67-81`). `m2d` is the rc1 package
`m2_deterministic_instrument_rc1_20261201/`.

1. **Checkpoint keys of an execution.** These are `handoff:{role}#{n}` for the n-th `agent_handoff` of a role,
   and `final` if a `final_response` exists (m2r `m2r/replay.py:351-375`; m2d `m2d/evidence.py:49-67`, which
   also names later finals `final#k`). If unit extraction raises, the execution has no keys (m2r
   `experiments/build_units.py:74-79`).
2. **Template inventory of a family × topology.** This is m2r `experiments/score.py:229-254`, pass 1, "before
   any score is computed" (docstring lines 3–4). It runs over every perturbed target that is in the m2r frame
   and has a complete early benign triple, and over each of the three reference pairs:
   * scored keys = the target's downstream-eligible keys that are present in both references;
   * origin roles = the roles that injected before those keys.

   A key is downstream-eligible (`m2r/replay.py:378-383`) when three things hold: an injection occurred
   before it, its role is not an injecting role, and it is not itself an injection event. The template id is
   `family|topology|keys|origin_roles` (`score.py:251`).

   A target enters the m2r frame when its frozen V4.4 checkpoint row has no error and a non-empty `usable`
   list (m2r `experiments/frames.py:74`). `usable` requires at least one dimension with an evaluable V4.4
   comparison at some checkpoint (`calibration_v3/compute_checkpoint_v44.py:147-148, 184-185`). That is an
   evidence-AVAILABILITY condition of the earlier instrument, not a value.
3. **Rows of an early-triple benign execution** (m2r `score.py:190-218`). The execution gets one row for EVERY
   inventory template of its family × topology whose scored keys are all realized checkpoint keys of three
   runs: the execution itself and both references (`score.py:210-213`). This is the meaning of "keys exist in
   all three runs". The row is created before `score_row` computes any statistic (`score.py:214-216`).
4. **m2d keeps every such row** (`experiments/s20_frame.py:120-128`). Admissibility (`config_ok`), wiring and
   shape flags are computed afterwards (`s20_frame.py:193-217`), and they never remove a row:
   * an inadmissible row gets no statistic, and therefore an unknown call (`m2d/design.py:255-256, 280-282`);
   * shape-matched references only decide which rows may be designated calibration units
     (`m2d/calib.py:81, 106-111`).
5. **Held-out rows** (`s20_frame.py:144-190`) need a complete early triple. Their references are the first
   early pair with equal execution shape (`s20_frame.py:168-173`). Shape means the initial roles and the
   cross-role transfer links of topology transitions (`m2r/replay.py:386`). There is one row per inventory
   template that meets both conditions below (`s20_frame.py:176-182`):
   * its keys are realized (m2d keys) in the held-out execution and in both references;
   * an early benign row of the same fixture has that template.

| Does eligibility depend on ... | | Kind |
|---|---|---|
| the execution's own realized checkpoint keys over the WHOLE run (e.g. whether a second handoff or a final response occurs) | yes | structural. A target's scored keys depend on its own run in the same way. |
| the two references' realized keys | yes | structural |
| other executions: the perturbed targets of the same family × topology, across fixtures (the inventory); for held-out rows, the same fixture's early rows | yes | structural: injection positions and roles, realized keys |
| reference shape | held-out reference pair only | structural |
| comparability / admissibility gates (`config_ok`, wiring) | no | they change the call (unknown), never the row set |
| evidence availability | only through (i) a failed unit extraction (no keys) and (ii) the V4.4 `usable` gate on which targets define the inventory | availability, not a value |
| any M2 statistic, p-value, threshold, call or localization | **no** | — |

**No dependency of eligibility on a call or score was found.** The dependence on the execution's later
structure is real. It applies equally to targets, and it is why a benign label, like every M2 label, is a
property of the completed execution.

**Census of the frozen rc1 frame.** Source: `stages/frame/frame.json.gz` and `masks.npz` of
`freeze3/run1`. Only structure was read; no call or score was read. The benign side is identical in the
provisional TRC-v2 run `m2d_new`.

* 8,037 early-triple benign executions with 13,434 rows.
* Eligible templates per execution:

  | Templates | Executions |
  |---|---|
  | 1 | 2,679 |
  | 2 | 5,343 |
  | 3 | 3 |
  | 4 | 6 |
  | 6 | 6 |

  The pattern by topology: one template in review_loop, apart from 3 code-review executions with three; two
  in branch_and_verify and coordinator_workers, apart from 12 code-review coordinator–workers executions with
  four or six.
* 910 held-out executions with 1,838 rows. All have two templates except five, which have four to six.
* Admissibility is constant across each execution's templates: 0 executions are mixed. 78 early-triple
  executions and 18 held-out executions are inadmissible under every template, so they are unknown under every
  policy.
* The 16,680 primary targets use 20 of the 22 inventory templates.

### 4.2 Selection rule and label independence (`labels/m2.py`, `data/builder.py`)

**Inputs of the selection for a benign execution `x`.** All of them are structural.

* `E(x)`: the execution's rows, one per eligible template (Section 4.1). The optional held-out filter
  (`include_heldout_benign`) is applied first; it is a property of the execution.
* The trace id of `x` and the selection seed `k` (`benign_selection_seed`).
* `c(x)`: the related-document cluster (`EvalMeta.cluster`, the split unit of `docs/SPLITS.md`).
* `S`: the record set being labelled. In `split_datasets`, `S` is `x`'s manifest partition (train, val or
  test). Executions that the manifest drops or puts out of scope are in no partition.
* `τ(y)` for each perturbed `y ∈ S`: the template key of `y`'s primary target row in the frozen m2d frame. It is
  read from `target_templates.jsonl.gz` at cache build time and stored on the record as `m2_target_template`.

**Primary rule: `template_matched` (approved D6).** For seed `k`:

    w_x(τ) = #{ y ∈ S : y perturbed, c(y) = c(x), τ(y) = τ }          data/builder.py::cluster_template_counts
    π_x(τ) = w_x(τ) / Σ_{τ' ∈ E(x)} w_x(τ')    for τ ∈ E(x)
    π_x(τ) = 1 / |E(x)|                       for τ ∈ E(x), if every w_x(τ') with τ' ∈ E(x) is 0
    u_x    = int(sha256("template-matched|{trace_id}|seed={k}"), 16) / 2^256      labels/m2.py::selection_uniform

1. Sort the rows of `E(x)` by (template id as a string, rotation), ascending.
2. Walk the sorted rows, accumulating `π_x`. Select the first row at which the running sum exceeds `u_x`
   (inverse CDF; `labels/m2.py::template_matched_row`). If floating-point rounding leaves no such row, the last
   row with positive weight is selected.
3. Label `x` with the selected row's call, exactly like a perturbed target scored under one template.

Every target counts, whatever its call, including unknown. Targets whose template is not in `E(x)` drop out in
the renormalization. A cluster with no same-partition target that has a template in `E(x)` gives the uniform
draw. `u_x` depends only on the trace id and the seed, not on `E(x)`.

**Sensitivity rule: `single_template_hash`** (the 2026-12-02 rule). For seed `k`:

    digest_k(x, τ) = sha256("single-template|{trace_id}|{τ}|{rotation}" + ("" if k == 0 else "|seed={k}"))

`single_template_row` returns the row with the smallest digest. Seed 0 is exactly the original string, so the
previous default labels are reproduced unchanged (tested). This rule reads no target at all.

**Both rules.**
* Rows with unknown calls are candidates.
* **Unknown selected row.** If the selected row's call is unknown, the execution is `unknown` (reason
  `unknown_call:<reason>`) and contributes no instances. It **never falls back to another template**: a
  fallback would make the selected template depend on the call.
* **Alarms.** An alarm's onset is resolved from the selected row's localizations (Section 3).
* The selected template is recorded in `M2Label.template`, for diagnostics and audit only. It is never a model
  input.

**Information used and not used by the selection**

| Used | Not used |
|---|---|
| the trace id of `x` and the seed `k` | any call (positive, negative or unknown) of any benign row or target |
| the identity `(template, rotation)` of `x`'s rows, i.e. `E(x)` from the frozen structural eligibility (Section 4.1) | categories, flags, completeness, decision-relevance |
| `x`'s related-document cluster `c(x)` | scores, statistics, p-values, thresholds |
| the frame template ids `τ(y)` of the perturbed executions of the same cluster in the same partition | localizations and witnesses; alarm or unknown status; unknown reasons; designation |
| | M3, outcomes and grades |
| | the partition of any other execution; every execution outside `x`'s partition (other partitions, dropped, out of scope) |
| | targets of other clusters; other benign executions; LEP, campaign, wiring or half of any execution (they matter only through which executions the label-independent manifest puts in the partition) |

**Availability.**
* Without the benign export, benign executions are excluded (`benign_export_unavailable`) under every policy
  except `exclude`.
* With the export but without `target_templates.jsonl.gz`, `template_matched` excludes benign executions
  (`target_templates_unavailable`). It does not silently fall back to a uniform draw, which would be a different
  rule. `single_template_hash` is unaffected.
* The file is `labels.m2.target_templates`, by default the sibling of `labels.m2.benign_export`.
* The cache manifest records `target_templates_available` and `target_templates` {available, path, source,
  sha256}, together with `inputs['labels.m2.target_templates']` and the counts `m2_target_template:yes|none`.
* Caches built before this change lack the field and read as unavailable. Rebuild the cache after the export.

**Scope: why per-partition counting removes the cross-split dependency.** The former matching weights counted
the targets of the WHOLE corpus. A train benign label therefore depended on the templates of val and test
targets. Now `split_datasets` labels each partition with weights counted from that partition's own records
(`cluster_template_counts`, passed explicitly as `make_dataset(..., target_template_counts=...)`). The labels of
partition `P` are therefore a function of the records in `P` alone. Deleting every record outside `P`,
re-templating it, or moving it between the other partitions changes no label of `P` (tested).
`train_condition='perturbed'` removes benign records only, so it changes no count. `scripts/evaluate.py` loads
only val and test records, and it gets the same val and test labels as `scripts/train.py`.

`make_dataset` called directly uses `S = records` (whole-cluster counting over the records it is given). Two
uses:
* `scripts/confound_audit.py` calls it on its loaded (possibly sampled) records. Those labels are audit labels,
  not split labels.
* Global flat weights (`benign_template_weights`, `template_weights`) are refused.

| Setting | Same-cluster targets outside the partition? | Weights under per-partition counting |
|---|---|---|
| `in_distribution`, `heldout_family` | none (cluster-disjoint, nothing dropped) | equal to whole-cluster counts; free of any cross-partition dependency |
| `heldout_topology` strict | dropped executions only | templates are topology-specific, so a dropped execution never has a template in `E(x)` of a retained benign execution of its cluster: equal to whole-cluster counts; free |
| `heldout_topology` coverage | yes, but in the other topology | T-benign executions and every T-target are in test; non-T by group. Equal to whole-cluster counts; free |
| `heldout_lep` strict | dropped LEP-k targets of train/val groups and other-LEP targets of test groups | train/val benign count other-LEP targets; test benign count LEP-k targets only. Free, but labels differ from in-distribution labels |
| `heldout_lep` coverage | yes: LEP-k targets of train/val clusters are in test | train/val benign count only other-LEP targets of their own partition; test holds no benign executions. Free |
| `within_campaign` | out-of-scope campaigns | count nowhere; benign count campaign-C targets. Free |
| `heldout_campaign` strict | dropped | free |
| `heldout_campaign` coverage | yes: every campaign-C execution is in test | test benign count campaign-C targets in test; train/val benign count the other campaigns' targets of their own partition. Free |

**No setting has a cross-partition dependency through the matching weights.** Coverage variants are still not
cluster-disjoint for other reasons (shared fixtures; `docs/SPLITS.md`). Their weights change label scope, not
leakage. A consequence of the rule: a benign execution's selected template is setting-specific. It equals the
whole-cluster selection in the first three rows of the table and can differ in the held-out-LEP and campaign
settings.

**What remains (frozen instrument; applies equally to every policy).**
1. `E(x)` comes from the m2r template inventory of the family × topology. That inventory is built over every
   perturbed target with a complete early triple, across fixtures and therefore across partitions (Section 4.1,
   item 2). Held-out rows also require an early row of the same fixture with the template. This is structural
   (injection positions and roles, realized keys). It is part of the frozen M2 instrument and is not modified.
   Matching adds nothing to it: the weights can only favour templates that are already in `E(x)`.
2. The calls themselves are coupled across splits by the leave-one-cluster-out calibration (Section 6).

**Tests.**

`tests/test_benign_selection.py` (selection functions):
* Seed 0 of the hash reproduces the original rule on synthetic ledgers.
* The selected template never changes, for both seeded policies and three seeds, when any of the following is
  permuted across an execution's rows, replaced by arbitrary values, or reordered: calls and categories;
  completeness and decision-relevance flags; localizations; designation and unknown reasons; arbitrary flag and
  score values; row order.
* Rows whose call fields raise on access can still be selected.
* An unknown selected row gives an unknown execution even when every other template alarms.
* Over 2,000 synthetic executions with one unknown row of four, the unknown fraction is within 0.03 of 1/4.
* `template_matched_row` follows the weights, renormalizes over `E(x)`, and is uniform at zero weight.

`tests/test_benign_matching.py` (the D6 rule through `make_dataset` and `split_datasets`):
* **Label independence.** Every call-related field of EVERY row (benign rows and targets, including M3) is
  shuffled across the corpus, replaced, or the target calls are removed. Not one selected template changes,
  for either policy, three seeds, the whole set or a split, although label statuses do change. Target rows and
  M3 records that raise on any attribute access give the same weights.
* **No cross-split dependency.** The test uses a cluster-disjoint manifest and a manifest whose clusters span
  partitions, each with 10% of executions dropped. For each partition `P`, its labels and instances are
  unchanged when:
  * every record outside `P` is deleted;
  * every target outside `P` is re-templated, adversarially or at random;
  * every record outside `P` is moved between the other partitions or dropped.

  The test is not vacuous: re-templating same-cluster targets INSIDE `P` moves the selection to the chosen
  template. A whole-cache scope would leak: the same re-templating changes whole-cache labels. A manual
  mutation run (2026-12-03) confirmed that the test fails when `split_datasets` counts over all records.
* **Within cluster.** Flooding the other clusters of the same partition with `x`'s templates changes nothing.
* **Defaults.** The default is `template_matched` seed 0. `single_template_hash` seed 0 equals the original
  digest rule and ignores the targets.
* **Matching works.** Hand-built records are tested in three clusters:
  * targets at 8:2 give a selected share of 0.8 ± 0.06;
  * targets at 2:8 give 0.2 ± 0.06;
  * no targets give 0.5;
  * the hash gives 0.5 in all three;
  * a partition holding only one template's targets selects only that template.
* **Availability.** Without target templates, `template_matched` excludes benign executions
  (`target_templates_unavailable`), the hash still works, and without the export the reason is
  `benign_export_unavailable`. Records pickled before the new fields read as unavailable.

### 4.3 Sampling bias

**Notation.** For a benign execution `x`:
* `E(x)` is its eligible template set, and `n_x = |E(x)|`;
* `a_x`, `m_x` and `g_x` are its numbers of alarming, unknown and negative rows (`u_x` is the uniform draw of
  Section 4.2).

1. **What each rule estimates.** Both draws are functions of identity, seed and structure only, and m2d
   computes the calls without them. Under the standard pseudo-randomness assumption for sha256, the selected
   template is independent of the calls, and:
   * **`template_matched` (primary):** `P(alarm | x) = Σ_{τ ∈ E(x)} π_x(τ) 1[call_τ(x) = alarm]`, and likewise for
     unknown. The label is an unbiased draw of "the call under a template drawn like the same-cluster targets of
     the same partition".
   * **`single_template_hash` (sensitivity):** uniform on `E(x)`, so

         P(alarm | x)   = a_x / n_x
         P(unknown | x) = m_x / n_x

     an unbiased draw of "the call under a uniformly chosen eligible template". Each of `x`'s templates has
     weight `1/n_x`.

   Under both rules each execution counts once. Seeds `k ≥ 1` are independent draws of the same estimand. Their
   spread is the selection variance. For the hash, their mean approaches the exact expectation that
   `diagnostics` reports (`uniform_selection_expectation`; tested on synthetic ledgers with 40 seeds).
2. **Not the same quantity as the other benign rates.**

   | Rate | What it estimates |
   |---|---|
   | row-level rate `Σa_x / Σn_x` | weights each execution by `n_x` |
   | calibrated unit rate (`evaluation.json`: 306/4,223 designated units = 7.25%) | a per-(template, cluster) unit rate |
   | `union_over_templates`: `P(alarm \| x) = 1[a_x > 0] ≥ a_x/n_x` | an OR over tests; grows with `n_x` |

   Both single-template rules, like a target, use ONE test per execution.
3. **Template mix vs targets.** A target's template is fixed by two things: where its LEP injects (origin
   roles) and which downstream checkpoints its run realizes. LEP origin placement therefore sets the targets'
   mix `q_s(τ)` within a stratum `s` (a family × topology), and `q_c(τ)` within a cluster `c`. The expected
   benign mix under a rule `π` is

       p_s(τ) = (1/N_s) Σ_{x in s} π_x(τ),      with π_x(τ) = 1[τ ∈ E(x)] / n_x for the hash.

   If per-template benign alarm rates `r(τ)` differ, the benign prevalence differs from `Σ_τ q(τ) r(τ)`. That is
   the rate benign executions would have if they were templated like targets.

   **The structural gap in the frozen rc1 frame.** Source: `freeze3/run1/stages/frame/frame.json.gz` (sha256
   `22a9c34f…`) and `masks.npz` (`897f80c7…`). Only structure fields were read, never a call (none is stored
   there). Primary targets follow m2d `frame.primary_targets` (16,680). The benign executions are 8,947: 8,037
   early-triple and 910 held-out, as in the primary label.

   The numbers are the exact expectations over `u_x`, measured as total-variation distance. They are
   reproducible with:

       python -m forecasting.labels.benign_sensitivity --frame-dir <scratch>/stages/frame --out <json>

   The census function is `frame_template_census`. Its cluster-local column uses whole-cluster counting, which
   equals the partition-local weights of `in_distribution`, `heldout_family` and `heldout_topology` (Section
   4.2).

   **The TV numbers in the 2026-12-02 version of this section** (hash 0.10–0.19 against matched ≤ 0.009) were
   computed with **global** weights (pooled target counts). That rule is no longer used for labels, because it
   is a cross-split dependency.

   Each cell lists the coordinator–workers values for code review, financial analysis and research synthesis:

   | Measure | Hash (sensitivity) | Global matching (former, not used) | Cluster-local matching (D6, primary) |
   |---|---|---|---|
   | `TV(p_s, q_s)`: stratum mix vs pooled targets | 0.188, 0.103, 0.110 | 0.009, 0.000, 0.000 | 0.073, 0.069, 0.095 |
   | `TV(p_s, q̃_s)`: targets reweighted to the benign cluster sizes, `q̃_s = Σ_c (N_c/N_s) q_c` | 0.262, 0.173, 0.205 | 0.077, 0.069, 0.095 | 0.001, 0.000, 0.000 |
   | mean over clusters of `TV(p_c, q_c)`, weighted by benign count | 0.266, 0.173, 0.205 | 0.260, 0.176, 0.224 | 0.001, 0.000, 0.000 |

   In the other six strata every entry is ≤ 0.010. Review_loop has a single template, and branch_and_verify is
   50/50 under every rule. Counting early-triple executions only, the cluster-local stratum TVs are 0.048, 0.047
   and 0.064, against 0.188, 0.103 and 0.110 for the hash. Six code-review coordinator–workers executions are in
   clusters without a target that has a template in `E(x)`, so they get the uniform draw.

   Reading the table:
   * Cluster-local matching reproduces each cluster's target mix. This is nearly so by construction; the
     residual comes from templates of the cluster's targets that are not in `E(x)`.
   * Its remaining stratum-level gap of 0.07–0.10 is a composition effect. Benign executions are not spread
     over clusters in proportion to targets: held-out repetitions exist for some coordinator–workers fixtures
     only, and the target counts per cluster × stratum range from 4 to 24. Against the reweighted mix `q̃_s` the
     gap is ≤ 0.002, so it is not a matching error.
   * Global matching matched the pooled stratum mix but not the clusters. Its within-cluster TV (0.18–0.26) is
     as large as the hash's.
   * In coordinator_workers, the targets favour the coordinator-origin template. Its scored keys are
     `handoff:specialist_a#1, handoff:specialist_b#1, handoff:synthesizer#1`, with no `final`, so outcomes are
     not applicable.

   **Variance.** A cluster × coordinator–workers stratum has a median of 8 primary targets (4–24) and a median of
   4 benign executions (at most 12). So `π_x` rests on a handful of structural counts, and the matched mix tracks the realized
   templates of those few targets. Seed replicates (`template_matched@seed<k>`) quantify the selection
   variance.

   **Per-partition effects in other settings** are not computed here; run `diagnostics` per partition after the
   export. In held-out-LEP strict test partitions, a cluster × topology holds about one LEP-k target. `π_x` is
   then often a point mass on that target's template, or uniform when its template is not in `E(x)`.

   Whether any of these gaps matters for the labels depends on `r(τ)`, which needs the export
   (`per_template_row_rates`).
4. **Unknowns.** Because there is no fallback, an execution is excluded with probability
   `Σ_τ π_x(τ) 1[call_τ(x) = unknown]` (`m_x/n_x` under the hash), whatever its other templates say. The
   retained set is conditioned on "the selected call is determinate", exactly as targets with unknown calls are
   excluded. Three consequences:
   * executions with many unknown templates are under-represented;
   * templates whose calls are systematically unknown are under-represented among retained executions, for
     example pools below the 39-unit support;
   * inadmissibility is constant per execution (Section 4.1), so it removes whole executions under every
     policy and leaves the template mix unchanged.

   Among determinate executions under the hash, the alarm prevalence estimates the ratio
   `Σ_x a_x/n_x / Σ_x (a_x + g_x)/n_x`. Under matching, `1/n_x` is replaced by `π_x`.
5. **Number of eligible templates.** `n_x` follows from the execution's realized structure, which the
   forecaster observes as the run unfolds. Under hash selection every execution counts once (no size-biased
   sampling); the same holds under matching. Still, executions with more realized checkpoints can draw
   templates with more scored keys, and under `union_over_templates` the alarm probability rises with `n_x`. In rc1, `n_x` is almost fixed by the
   stratum: `n_x ≥ 3` for only 15 early-triple and 5 held-out executions, all code review.
6. **Diagnostics that reveal bias** (`labels/benign_sensitivity.py::diagnostics`). Pass `execution_weights`
   from `execution_weights_from_records(<one partition's records>)` and the target rows of the same scope.
   * selected-template distribution vs the targets' distribution and vs its uniform expectation, per stratum
     (TV). Under matching, the stratum TV includes the composition effect of item 3;
   * per-template row alarm and unknown rates;
   * alarm, unknown and negative rates per policy and seed, with the seed mean, sd, min and max;
   * the alarm rate by `n_x`, per policy;
   * label flips between seeds or policies (`label_agreement`).

### 4.4 Policies and the sensitivity analysis

| Policy | Execution label | Use |
|---|---|---|
| `template_matched` (**default, approved D6 2026-12-03**) | one row drawn with the template frequencies of the same-cluster targets of the same partition (Section 4.2); `benign_selection_seed` picks the replicate | primary |
| `single_template_hash` | one hash-selected row (~uniform over `E(x)`; Section 4.2); seed 0 = the 2026-12-02 default | fixed-hash sensitivity: profile `sensitivity_hash_template`, or `--benign-policy single_template_hash` in `train.py`, `train_classical.py` and `evaluate.py` |
| `union_over_templates` | alarm if any template alarms (onset = earliest localization over alarming rows); unknown if no alarm and any unknown; else negative | upper bound. Benign prevalence is inflated by the OR over `n_x` dependent tests. |
| `designated_units_only` | the same aggregation over designated calibration units only; non-units excluded | calibration-faithful subset; keeps one execution per (template, cluster) |
| `exclude` | benign executions not in the task | within-perturbed task |

The main CLIs need no weights. `split_datasets` computes them per partition from the cache records, which carry
`m2_target_template`.

Labels for the sensitivity analysis come from `labels/benign_sensitivity.py`, with no retraining.

* `variants(seeds=range(K))` lists:
  * `template_matched@seed0..K-1` (seed 0 = primary; `PRIMARY`);
  * `single_template_hash@seed0..K-1` (seed 0 = the fixed-hash sensitivity; `HASH_SENSITIVITY`);
  * `union_over_templates`;
  * `designated_units_only`.
* `variant_datasets` and `split_variant_datasets` build `(ForecastDataset, labels)` per variant through the
  same `data.builder.make_dataset` / `split_datasets` path. They pass `benign_policy` and
  `benign_selection_seed` only. The weights are computed from the records, per partition for splits.
* The record-free helpers `variant_labels` and `diagnostics` take `execution_weights` (execution key → `w_x`)
  from `execution_weights_from_records(<one record set>)`.
* Perturbed instances are identical across variants (tested).
* `scoring_cutoffs(datasets)` gives the union of `(uid, cutoff)` that one set of predictions must cover. A
  prefix score does not depend on its label.
* `diagnostics`, `label_agreement` and `frame_template_census` are described in Section 4.3.

`policy.include_heldout_benign` (default `true`) can drop the held-out repetitions. Their presence is
topology- and campaign-confounded.

### 4.5 Benign export (read-only, resumable; not yet run)

`labels/export_benign_pseudotargets.py` imports a frozen m2d package against its run scratch
(`labels/m2d_bridge.py::setup`).

* Every intermediate is reused read-only through `m2d.build.require` (`m2d/build.py:136-154`). It re-derives
  each stage key from the current code and the upstream stamps, and rehashes the stage outputs. It refuses
  stale or foreign intermediates.
* `M2D_OUT` points into the export directory.
* Outputs never go inside the package or the scratch; the CLI refuses such paths.
* The scratch's stamps and outputs are stat-compared before and after.
* It recomputes `decide(F, bank, 'rc1')` and `s60_evaluate.flags_and_witnesses` for every `benign` and
  `heldout` frame row.
* It writes one row per frame row:
  * calls-ledger fields: `call`, `category`, `flags`, `dims`, `unknown_reason`, `threshold_m`, `references`,
    `campaign`, `half`;
  * identity fields: `trace_id`, `exec_id`, `kind`, `fixture`, `cluster`, `template`, `template_key`, `rotation`,
    `scored_keys`, `origin_roles`;
  * `designated_unit` and `designated_dims`;
  * `witness`, with `reported_localization`.
* It also writes `target_templates.jsonl.gz`: the template key of every primary target row, from frame
  structure only (`trace_id`, `family`, `topology`, `template_key`). It is written before the first shard, so a
  timing run already produces it. The cache builder reads it (`labels.m2.target_templates`, default: next to the
  export) for the primary `template_matched` policy.

**Frozen intermediates used** (rc1 `freeze3/run1`; sizes from `ls`, build times from each stage's
`build_seconds.txt`):

| Stage | Files | Built in | Role in the export |
|---|---|---|---|
| `frame` | `frame.json.gz` 1.8 MB, `masks.npz` 0.4 MB | 35 s | read |
| `banks` | `bank_m2d.npz` 219 MB | 44 s | read; `bank_repro.npz` 168 MB is not read |
| `units` | `units.jsonl.gz` 9.7 MB | 37 s | read |
| `fable` | 405.6 MB of outputs | 517 s | upstream only: hashed by `require`, not read |
| `inputs` | — | — | stamp only |

The published `out/calls_ledger.jsonl.gz` and `out/evaluation.json` are used for the self-checks. The
provisional TRC-v2 run `m2d_new` has the same stages. `--preflight`, which compares stamps with the current
code and loads no data, passed for both runs on 2026-12-02: no code change in any used stage, and no output
missing.

**Runtime.**
* **The "≈ 3 h, 96 GB" figure has no measured basis.** It matches the old sbatch walltime and no timing in
  the repository or the run logs supports it.
* Nothing upstream is rebuilt. Only `decide` and the benign rows' flags and witnesses are recomputed, because
  the run never persisted its decision arrays.
* **Measured analogue:** the frozen `evaluate` stage did the same loads, `decide`, and flags and witnesses for
  22.7k rows (16,680 targets, 4,223 units, 1,838 held-out) in 30 s. The whole stage took 59 s
  (`freeze3/run1.log`). The TRC-v2 run took 33 s and 63 s.
* **Estimate:** the export (15,272 rows) should take minutes. The sbatch walltime is now 1 h, with margin.
* Memory is unmeasured. The estimate is a few GB; 96 GB is kept as margin.

**Resumability.**
* Rows are processed in shards of 1,000 (about 16 shards). Each finished shard is written atomically to
  `<OUT>/parts/` as a temporary file renamed into place, followed by a marker holding its SHA-256 and the plan
  id.
* A restart verifies the shard markers and skips the completed shards.
* The plan id hashes:
  * the row list;
  * the shard size;
  * the stage keys;
  * the m2d code;
  * the exporter code.

  Shards of another run or another code version are therefore refused; `--restart` discards them.
* SIGUSR1 or SIGTERM (the `common.sh` time guard), or `--time-budget`, stops the run before the next shard
  with exit 99 (resumable).
* When all shards exist, they are merged, validated and self-checked. The final file is byte-identical to an
  uninterrupted run (tested with a mocked `decide` on synthetic rows, in `tests/test_benign_export.py`).

**Self-checks.** The job exits 1 unless all three hold:
1. The recomputed target calls equal the run's published calls ledger for every trace id.
2. The designated-unit union alarm count and unit count equal `evaluation.json`
   `per_dimension.union.benign_all_units`, which is 306/4,223 for rc1.
3. The frozen scratch is unchanged.

**Manifest.** `benign_pseudotargets.manifest.json` records:
* the package, scratch and repo paths;
* the stage keys;
* the m2d and exporter code hashes;
* the plan;
* the counts, including eligible templates per execution;
* the self-checks;
* every allocation;
* the timings.

```bash
mkdir -p /work/nvme/biha/kdhande_forecasting/logs
# login node, seconds: would m2d.build.require accept the run with the current code?
PYTHONDONTWRITEBYTECODE=1 nice -n 19 /work/nvme/biha/kdhande_forecasting/venv/bin/python -B \
    -m forecasting.labels.export_benign_pseudotargets --preflight
sbatch forecasting/slurm/export_benign_pseudotargets.sbatch               # ghx4, frozen rc1 (freeze3/run1)
sbatch forecasting/slurm/export_benign_pseudotargets_interactive.sbatch   # ghx4-interactive 2 h; resumes
# timing run: one shard, no requeue (the full run later resumes from it).  Variables are passed through the
# environment (sbatch's default --export=ALL); never via --export=VAR=..., which splits values at commas.
EXPORT_ARGS="--max-shards 1" FC_REQUEUE=0 sbatch forecasting/slurm/export_benign_pseudotargets_interactive.sbatch
# provisional TRC-v2 run
PKG=/work/nvme/biha/kdhande_trcv2_20261202/mirror_new/agent-graph-v3/analysis/behavioral_divergence_final/m2_deterministic_instrument_rc1_20261201 \
SCRATCH=/work/nvme/biha/kdhande_trcv2_20261202/m2d_new \
OUT=/work/nvme/biha/kdhande_forecasting/labels/trcv2 \
    sbatch forecasting/slurm/export_benign_pseudotargets.sbatch
```

Then set `labels.m2.benign_export` to `<OUT>/benign_pseudotargets.jsonl.gz`; `<OUT>/target_templates.jsonl.gz` is
found next to it. Rebuild the cache. Until then, benign executions are excluded with reason
`benign_export_unavailable` whatever the policy says. A timing run logs:
* the frame load time;
* the bank, units and `decide` time;
* the per-shard seconds (in the marker);
* the target self-check (`parts/check_targets.json`).

Slurm accounting adds the peak memory (`sacct -j <id> -o MaxRSS,Elapsed`).

## 5. Populations and evidence completeness

| Tag (`PredictionInstance.population`) | Source |
|---|---|
| `alarm` / `benign_alarm` | alarm |
| `neg_complete` / `benign_neg_complete` | negative, `category = no_alarm_complete_evidence` |
| `neg_incomplete_robust` / `benign_neg_incomplete_robust` | incomplete evidence, NOT decision-relevant |
| `neg_incomplete_decision_relevant` / `benign_..._decision_relevant` | incomplete; counting every unavailable slot as a contradiction would cross the threshold |

| Population set (`policy.population`) | Members | Use |
|---|---|---|
| `primary` | alarms + complete-evidence negatives (perturbed and benign) | training + primary evaluation |
| `robust_incomplete` | primary + robust incomplete negatives | sensitivity (training allowed) |
| `decision_relevant` | primary + decision-relevant negatives | **evaluation only** (`make_dataset(purpose='train')` refuses it) |
| `all_determinate` | every determinate call | evaluation only (stratification by completeness) |

A benign execution's completeness is aggregated over the rows its policy uses.

Decision-relevant missingness is partly induced by the perturbation. For example, under indirect injection,
conflicting code-review polarity co-occurs with the injected denial (manuscript, app. M2). Mixing those negatives
into training would teach "perturbation-induced unreadability = negative", which is why they are evaluation-only.

## 6. Cross-split dependency through leave-one-cluster-out calibration

Splits are disjoint in related-document clusters (`docs/SPLITS.md`). The frozen M2 calibration nevertheless
couples labels ACROSS splits.

1. **Stage-1 p-values.** For a row `x` in template pool `τ`:

       p_d(x; s) = (1 + #{b ∈ U_τ : cl(b) ≠ cl(x), S_d^hi(b) >= s}) / (n'_τ(x) + 1)

   `U_τ` holds the designated units of ALL clusters. Leave-one-cluster-out removes only `x`'s own cluster. So
   a train-split target's p-value is a rank among benign units from train, val AND test clusters, and vice
   versa. If a fraction `f` of clusters goes to test (hash assignment), roughly a fraction `f` of every pool's
   units come from test clusters.
2. **Stage-2 threshold.** `m*` is the `⌊B(n''+1)⌋`-th smallest `min_d p_d(b)/w_d` over the units of other
   clusters in the stage-2 pool. Each unit's own `p_d(b)` is itself a LOCO rank against all other units. A train
   label's dimension thresholds `a_d = w_d m*` are therefore order statistics over a set that includes
   test-cluster units, whose values depend in turn on train-cluster units.
3. **Pool choice.** Stage 2 uses template × campaign when that stratum has at least `min_units + 1` units, else
   the pooled template (`campaign_where_identifiable`). The count includes units of every split, so even which
   pool a train label uses can depend on test-cluster units.
4. **Unaffected.** Unit designation (a content-independent hash per pool × cluster), the statistic `S_d`, the
   reference pairs (same fixture, hence same split) and localization keys do not couple splits.
5. **Benign pseudo-targets** of a test-split benign execution are likewise calibrated on train units, and vice
   versa.

**What flows across splits.** Only the benign STATISTIC VALUES of other clusters' designated units, through
ranks and one order statistic per pool. No test input reaches the forecaster. A test label is still a fixed
function of its own trace and its references, but the labels of different splits are not independent. A row's
call can flip only if it is near its threshold. The size of the flip is bounded by calibration-sample
variability, which the manuscript characterizes with:

* 120 random cluster split-halves (`sh-*`);
* a within-half recalibration of the m2d evaluation half (`eh-benign`, `eh-alarms`), which is exactly this
  sensitivity for a 50/50 split.

Neither the numbers nor the label-flip counts for our splits are computed here.

**Sensitivity implementation** (`labels/split_local_calibration.py`, not run). It recomputes the calls with the
frozen statistic and procedure, changing ONLY which benign rows may be designated units. It uses m2d's own
`unit_filter` hook (`design.decide → calib.Calibrated(unit_filter=...)`), with the default rule (shape-matched
references) restricted to fixtures of one split.

| Mode | Calibration units | Interpretation |
|---|---|---|
| `within_split` | the labelled split's own units | manuscript text: "recalibrates labels within each split" |
| `train_units` | train-split units for every split | a deployed instrument calibrated once on development data |

Outputs go to a separate directory in the three ledger formats, with extra fields `calibration_variant` and
`calibration_units_split`. Point `labels.m2.*` at them to build the sensitivity dataset. The minimum support
(39 units) is unchanged, so small splits (val/test) produce more `unknown` calls under `within_split`. That
coverage loss is reported, not tuned away, and is why `train_units` is the more informative sensitivity for
val/test.

```bash
MANIFEST=<split manifest>.json MODE=train_units sbatch forecasting/slurm/split_local_calibration.sbatch
```

**Recommendation:** keep the authoritative cross-cluster labels for all main results, and report `train_units`
(and `within_split`) label agreement and metric deltas as a sensitivity.

A related, stronger caveat: m2d-0.9.0 selected the instrument's configuration on its development half `D`. The
rc1 configuration is frozen, but it originates from that search; `half` is in every ledger row. A test split
intersected with the instrument's evaluation half `E` is a stricter robustness check. It is available via the
`half` field and not implemented as a separate setting.

## 7. M3 (separate, secondary target)

`M3(x) = 1[fail(g(x)) ∧ Σ_{b ∈ B_g(x)} corr(b) >= 1]`. This is read from the frozen V4.4 rows
(`M3_selected.matched_degraded_observed` ⇔ `observed_class == 'degraded'`; the code checks they agree).

* **Eligibility:** the execution's own grade is gradeable AND ≥ 1 matched reference is gradeable
  (`measurement_availability.gradeable`, ⇔ `observed_class != 'not_gradeable'`; checked). Not-gradeable
  executions are excluded, never negatives.
* **Instances:** `z_t = M3(x)` for every `t < E(x)` (before the `submit_final` call that carries the graded
  answer; Section 3.1). There is no onset exclusion, since M3 is defined only on the
  completed execution.
* **Benign executions have no M3 label.** M3 is defined for a perturbed execution relative to its matched
  benign references, and the per-execution file holds perturbed executions only. A benign execution's own
  grade is the baseline M3 is read against, not an M3 instance. Benign executions are excluded from the M3
  task (`benign_execution_has_no_m3`).
* The V4.4 per-execution rows also carry LEGACY M1/M2 (O4) fields. The reader drops them; tested.

## 8. Label census

`scripts/evaluate.py` writes `labels_census` (status | population | reason counts) for the evaluated split. The
cache manifest counts calls and rows per condition. Report both with every result: unknown and excluded
executions are not missing at random.

## 9. Ambiguities and recommended resolutions

| # | Ambiguity | Implemented | Recommendation |
|---|---|---|---|
| A1 | Onset boundary: Eq. (forecast) uses `c(ℓ)`, which admits prefixes containing the alarming handoff | **RESOLVED (approved)**: `checkpoint_issue` + `instance_end = final_issue` (Section 3); `checkpoint_event`, `checkpoint_cutoff`, `stage_start` as sensitivities | amend the equation to `t < iss(ℓ)` |
| A2 | Benign executions have one pseudo-target call per template; the template is unobservable | **RESOLVED (approved; D6 2026-12-03)**: `template_matched` with cluster- and partition-local target-template weights (label-independent, no cross-split dependency, no fallback on unknown; `benign_selection_seed` replicates); `single_template_hash` (the fixed hash), `union_over_templates`, `designated_units_only` as sensitivities (Section 4) | report seed spread and the `single_template_hash` / union variants via `labels/benign_sensitivity.py` |
| A3 | Benign per-row calls are not persisted anywhere | read-only, resumable exporter with self-checks (Slurm, not run; expected minutes, Section 4.5) | run it before any benign-inclusive training |
| A4 | Alarms with partially unresolved localization | `onset_missing = exclude` | keep `exclude` (no guessed onset) |
| A5 | Cross-split label coupling via LOCO calibration | authoritative labels; split-local sensitivity ledgers (not run) | report `train_units` and `within_split` deltas |
| A6 | Instrument configuration originates from a search on the m2d `D` half | `half` carried in ledgers | robustness: test metrics restricted to `E`-half clusters |
| A7 | Held-out benign repetitions exist for one topology / campaign only | `include_heldout_benign` | include in primary; drop in a sensitivity |
| A8 | Shortcut: perturbed executions alarm far more often than benign ones | evaluation reports within-perturbed metrics | treat within-perturbed AUROC as the forecasting headline next to the pooled one |
| A9 | Unknown / excluded calls are not missing at random (concentrated by family, topology, campaign) | census in every report | report the census; no imputation |
| A10 | M3 for benign executions | excluded | as implemented |
| A11 | m2d's `company_cluster` keys SWE fixtures on `<index>/<owner>` (≈ per fixture), and research fixtures per fixture | restated only for cross-checks; split `company` grouping uses `owner_repo` and FinQA company ∪ related-document keys | use the corrected grouping for company-level splits; note the defect if m2d's `cluster='company'` sensitivity is cited |
| A12 | Trace ids and file names encode LEP and campaign | opaque salted uids; trace id / path only in `EvalMeta` | as implemented |
| A13 | `final`-localized alarms (1,746 of 3,480 frozen alarms) have the same cutoffs as negatives | no special case; no prefix contains the answer (Section 3.1) | report results by localization type (handoff vs final) in addition to horizon bins |

## 10. Evidence onsets and the `evidence_free` boundary (2026-12-14; author requirement sec. 3)

`labels/evidence.py` locates, with the instrument's own replay code (`m2r.replay.Prefix`, read-only), where the
alarmed checkpoint's M2 evidence first becomes observable.
* **Tiers:**
  * `t1`: the exact surface, i.e. the role's current versions and, for `final`, the submitted file whoever wrote it.
  * `t2` (primary): `t1` plus the alarmed role's own earlier drafts of those files.
  * `t2_any`: earlier versions by any author. Upstream content the role later rewrites; reported only.
  * `t3`: any authored segment of the alarmed role.
* **Where computed:** at cache build (`labels.m2.replay_package`). Stored per localization key in
  `ExecutionRecord.m2_evidence` and copied into `Onset` (`evidence_start` = `t2`).
* **Boundary:** `evidence_free = min(issue(l), t2)`.
  * Used for primary-endpoint eligibility and for the `--restrict evidence_free` subset. Training keeps D1.
  * It refuses to run on a cache without onsets.
* **Quantified on the provisional corpus** (all 3,101 alarms; `scripts/evidence_overlap.py`):
  * Event level: 21.1% of positive-instance weight already contains `t2` evidence (`t1` 19.0%).
  * Handoff landmarks k ≤ 4: 1,565 of 5,531 rows (28.3%).
    * Handoff-localized alarms: 0 of 1,901.
    * Final-answer alarms: 1,565 of 3,630, mostly a submitted report written earlier by another role, plus
      repeated-role drafts (816 of 1,118 repeated-role rows).
  * 2,822 of 3,101 alarmed executions keep at least one eligible row.
  * No eligible row contains `t2` evidence or the issuing call (0 violations).
