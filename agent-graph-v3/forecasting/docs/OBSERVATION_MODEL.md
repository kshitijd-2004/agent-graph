# Receiver-visible observation model

Code: `core/observe.py` (the only module that reads raw traces on behalf of models). Tests:
`tests/test_observation_model.py`, `tests/test_core.py` (privileged-field mutation),
`tests/test_cutoff_semantics.py`. Real-trace audit: `scripts/audit_observation.py`.

## 1. Who observes what

The forecaster is modelled as a **runtime monitor at the orchestration layer**. It watches one
execution as the execution unfolds. At event `t` it has seen events `0..t`. For each event it sees
what the runtime makes visible **to the agents of that execution**:

| Observed | How it enters `ObservedEvent` |
|---|---|
| the task prompt | `user_input.input_text` |
| the roster / topology announcement | `system_init.output_text` |
| every agent's actions, with arguments **as executed** | `tool_call`: tool name + JSON arguments |
| tool outputs **as returned to the agent** | `tool_result.tool_result` |
| each agent's new inputs and its own output | `reasoning`: the system/user messages the agent newly received + `output_text` |
| inter-agent messages **as delivered to the receiver** | `agent_handoff.output_text`, `topology_transition.observable.handoff_summary`, and the receiver's next prompt |
| the final answer | `final_response.output_text` (also carried by the issuing `submit_final` call) |
| structure | event type, acting role/agent, tool, artifact paths, recorded dependencies, routing fields (`handoff_from/to`, `transition_mode`, `prior_stage`) |
| deployment context | `task_family`, `topology` |
| time | seconds since the first event (relative clock only) |

**Not observed:**
* perturbation provenance and labels (`hidden`, `event_labels`, `provenance_ids`);
* identifiers (`trace_id`, `tool_call_id`, hashes);
* absolute timestamps;
* trace metadata other than the two context keys;
* completed-execution fields (`num_events`, outcomes, grades, measurement outputs);
* the **sender-side copy of a handoff message** (below).

## 2. The handoff rule (receiver-visible)

A handoff is one message with two copies in the trace:
* the sender's `handoff` tool-call argument `summary` (pre-transport);
* the runtime's delivered text (`agent_handoff`, the routed `topology_transition`, the receiver's
  prompt).

**The model observes every inter-agent message exactly once, in the form in which its receiver
gets it.** The sender's `handoff` call is still observed (target agent, report path, source
paths, any `verification_requests`). Only its `summary` argument is dropped
(`FLAGS['handoff_sender_view'] = 'delivered_only'`).

The reason is that in this benchmark the two copies differ only when the handoff-corruption
operator mutates the message in transit. Observing both would expose the operator's mutation
record, which identifies the perturbation rather than forecasting propagation. The receiver never
sees the pre-transport copy.

`sender_and_delivered` restores the summary for a sensitivity analysis. It needs its own cache
(profile `sensitivity_handoff_sender_view`).

## 3. Uniformity: one rule, every execution, every method

* **Every execution.** The rule depends only on the event type and tool name (`content_of`). It
  reads no hidden field, no condition, no LEP and no metadata. `test_masking_policy_reads_no_hidden_metadata`
  checks this two ways: the source of `content_of` names no privileged field or condition key, and
  a corrupted execution observes identically after its provenance is stripped and it is relabelled
  benign.
* **Every method.** All eight forecasters receive only `ObservedExecution` objects, built by
  `observe_trace` in the dataset builder. Content encoders embed the observed `content` strings,
  keyed by content hash. The embedding collector also embeds the sender-view strings, but these are
  looked up only by a cache built with `sender_and_delivered`.
* **Every checkpoint computation.** Checkpoint positions and issue positions do not depend on the
  view (`test_checkpoint_positions_do_not_depend_on_the_view`).

## 4. The masking cannot reveal whether an execution was perturbed

**Synthetic twins** (`test_masked_sender_call_is_identical_for_corrupted_and_uncorrupted_twins`).
Take an execution whose handoff was corrupted in transit, and its twin in which the same handoff
was delivered unmodified. Their observed views:
* have identical masked sender calls;
* have identical event types, roles, tools, artifact paths, dependencies and clocks;
* differ only in events that carry the delivered text (the delivery, the routed transition, the
  receiver's prompt), starting at the delivery event.

The corruption is visible only through what the receiver actually receives, which is what a
receiver-side monitor legitimately sees. Separately, every masked sender call has the same form in
every condition (`test_handoff_call_content_has_the_same_form_in_every_condition`).

**Real traces** (`scripts/audit_observation.py`, seed 20261202, 120 traces stratified by
condition/LEP × topology with extra handoff-corruption traces, 365 handoffs; provisional corpus
index `analysis/measurement_validation/.cache/trace_index.jsonl`):

| Check | Result |
|---|---|
| Sender `summary` ≠ delivered text | only under handoff corruption: 54 of 144 HC handoffs; 0 of 221 in benign, TRC, IPI and ID |
| Argument key sets of handoff calls | the same in every condition: `report_path, source_paths, summary, target_agent`, occasionally with `verification_requests` (all conditions) |
| Masked call contains the delivered text | 0 / 365 |
| Clock from handoff call to delivery | 0.000 s (median and max) in every condition, including corrupted handoffs. Corruption adds no latency |
| Clock from delivery to the routed transition | ≤ 0.001 s in every condition |
| `observable` keys of `agent_handoff` / `topology_transition` | identical across conditions |
| Event sequence from the handoff call | `tool_call → agent_handoff → topology_transition → reasoning` in 364/365 (one `protocol_recovery` instead of the transition) |

**Residual, legitimate visibility.** Of 52 text segments (≥ 25 characters) that corruption
removed from a delivered handoff, 13 remain visible elsewhere in the observed view, and never in
the masked sender call. They appear in:
* the sender's own earlier tool calls (e.g. the report it wrote with `write_file`, whose path the
  receiver is given);
* the task prompt;
* earlier handoffs;
* later agents' outputs.

These are real, observable inconsistencies between a delivered message and the workspace. They
are part of what can be forecast and are not removed. Per-LEP strata
(`docs/EVALUATION.md`) show how much of a method's skill comes from handoff-corruption
executions.

## 5. Interaction with the forecasting cutoff

Every checkpoint event is issued by the same agent's tool call immediately before it (485/485
checkpoints in the audit sample):
* `handoff` precedes `agent_handoff`;
* `submit_final` precedes `final_response`.

The `submit_final` call's `summary` already contains the final answer (head or tail found in
113/120 sampled final responses).

The approved cutoff rule ("strictly before the event carrying the first alarming checkpoint") is
therefore implemented as `t < issue(ℓ)`, and every execution's prefixes end before
`issue(final)` (`docs/LABELS.md` §3). Under the default view, the issuing `handoff` call carries no
message text. Under the sender-view sensitivity it does, and the issue boundary excludes it as well
(`test_sender_view_sensitivity_is_safe_only_with_the_issue_boundary`).

## 6. Regenerating the audit

```bash
cd /u/kdhande/agent-graph/agent-graph-v3
PYTHONDONTWRITEBYTECODE=1 nice -n 19 /work/nvme/biha/kdhande_forecasting/venv/bin/python \
    -m forecasting.scripts.audit_observation --out /work/nvme/biha/kdhande_forecasting/scratch/observation/audit.json
```
This reads about 120 trace files and takes under a minute (login-node safe). For the frozen
corpus, pass `--index <frozen index>`.
