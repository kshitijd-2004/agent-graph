# Observation boundary and prefix-bounded execution graphs

Code: `core/observe.py` (observation boundary), `core/schema.py` (data contract),
`core/checkpoints.py` (checkpoint positions), `core/graph.py` (prefix graph and interaction
stream). Tests: `tests/test_core.py`.

## 1. Observed execution

A raw trace (schema 3.0.0) is converted by a **whitelist** into an `ObservedExecution`
$x=(e_0,\dots,e_{T-1})$ plus deployment context $\kappa(x)=(\text{task family},\text{topology})$.
Each observed event is
$$e_s=(\text{type}_s,\ \tau_s,\ a_s,\ \text{tool}_s,\ \text{path}_s,\ \text{refs}_s,\ \text{route}_s,\ D_s,\ c_s,\ \text{err}_s,\ k_s)$$
with event type, relative time $\tau_s$ (seconds since $e_0$; absolute timestamps are never
exposed), actor role $a_s$, tool, primary artifact path, other referenced paths, routing record
(handoff from/to, transition mode, prior stage), recorded dependency set
$D_s\subseteq\{0,\dots,s-1\}$ (`depends_on` resolved to stream positions; forward references
dropped), observed content string $c_s$, tool-error flag and the runtime stage counter.

Everything else is dropped: `hidden`, `event_labels`, `provenance_ids`, trace/execution ids
(they encode the LEP and propagation mode), hashes, backend tool-call ids, and all trace-level
`labels`/`metadata` except `task_family` and `topology`. `EvalMeta` (fixture, cluster,
LEP, condition, campaign) is a separate object used by labels, splits and evaluation only.

**Content policy** (what $c_s$ is): see the module docstring of `core/observe.py`. The key
choices are (i) a reasoning event's content is the *delta* of system/user messages newly received
by that agent since its previous reasoning event, plus its output — this is how a received
handoff, including an input-disregard note, becomes visible exactly once, at the receiving agent;
(ii) the sender-side `summary` argument of a handoff tool call is dropped by default because the
delivered text is observed at the `agent_handoff` event and the two differ only under handoff
corruption (docs/LEAKAGE_AUDIT.md §3). Every $c_s$ is a function of $e_s$ and earlier events of
the same agent, hence prefix-safe, and so is every embedding of it.

## 2. Prefix graph $G_t$

$$G_t=(V_t,E_t),\qquad V_t=V^{\mathrm{ev}}_t\cup V^{\mathrm{ent}}_t,\qquad
E_t=\{(u,v,r,\tau_s,s): \text{edge created by } e_s,\ s\le t\}.$$

* **Event nodes** $V^{\mathrm{ev}}_t=\{e_0,\dots,e_t\}$ — individual execution events.
* **Entity nodes** $V^{\mathrm{ent}}_t$ — persistent entities *referenced by* $e_0..e_t$:
  `agent(role)`, `tool(name)`, `artifact(path)`, `user`, `system`. An entity exists from
  its first reference on; its node id is assigned in first-reference order, so the nodes of
  $G_t$ are a prefix of the id range.
* **Typed directed edges** (`RELATIONS`), direction = information flow where defined:

| relation | created by $e_s$ | meaning |
|---|---|---|
| acts | every event | actor entity → $e_s$ |
| depends_on | every event, $j\in D_s$ | consumed $e_j$ → $e_s$ (runtime dependency record) |
| next | $s>0$ | $e_{s-1}$ → $e_s$ (stream order) |
| next_same_actor | actor's previous event | $e_{p}$ → $e_s$ |
| invokes / returns | tool_call / tool_result | $e_s$ → tool / tool → $e_s$ |
| reads | tool_result of a read tool | artifact → $e_s$ (content delivered) |
| writes | tool_call of a write tool | $e_s$ → artifact (content written) |
| references | read request, write confirmation, handoff/submit report & source paths | $e_s$ → artifact |
| handoff_from / handoff_to | agent_handoff | sender agent → $e_s$ → receiver agent |
| activates | topology_transition | $e_s$ → agent whose stage starts |
| delivers | final_response | $e_s$ → user |

**Multi-entity events.** An event touching several entities (e.g. a handoff tool call naming a
tool, a report and source documents; a transition consuming three worker handoffs) is a
hyperedge. It is represented by **star expansion**: the event's own node joined to each
participant by a typed edge. No entity–entity clique edges are invented, and the pairwise
decomposition is lossless because the event node is the hub.

**Prefix bound.** Edges are only ever *added* and only by their creating event; node existence is
first reference. Hence $G_t$ equals the builder state after $e_0..e_t$, and every derived
quantity (degree, normalization constants, neighbourhoods, pooled statistics, node set) is a
function of $e_{0..t}$ only. `tests/test_core.py::test_prefix_graph_independent_of_future`
checks that the snapshot at $t$ is identical for the full execution, the truncated execution
and an execution whose future events were adversarially mutated.

**Persistent entities vs events.** Agents, tools and artifacts recur across events and carry
state in temporal models (TGN memory) or aggregated neighbourhoods (R-GCN); events are
one-off nodes carrying the event features (type, actor, tool, artifact kind, telemetry scalars,
time scalars, content embedding: `features/event_features.py`).

## 3. Temporal interaction stream (TGN, DyGFormer)

`interaction_stream(x)` yields, for each event $s$, the batch
$\mathcal I_s=\{(u,v,r,\tau_s,s)\}$ of exactly the edges $e_s$ creates, with the same node
numbering as $G_t$. Temporal models process $\mathcal I_0,\mathcal I_1,\dots$ in order; the
prediction at cutoff $t$ is read after $\mathcal I_t$ has been processed and before
$\mathcal I_{t+1}$. Static (R-GCN) and temporal models therefore see the same nodes, relations,
directions and timestamps.

## 4. Checkpoints

`core/checkpoints.py` restates `m2d/evidence.py::checkpoints` of the frozen M2 instrument
(cross-checked in `tests/test_core.py::test_checkpoints_match_frozen_m2d_if_available`): each
`agent_handoff` at position $p$ is checkpoint `handoff:{role}#{n}` with cutoff $c(u)\ge p$
extended over the immediately following `topology_transition` events; the first
`final_response` is `final`. Note that the extension also covers the *next stage's* opening
transition when it immediately follows (e.g. the analyst branch start in branch-and-verify);
this is the measurement's definition and is followed as is.

## 5. Worked example (synthetic branch-and-verify, financial analysis, benign)

Generated by `forecasting/synthetic.py` (`make_trace('financial_analysis',
'branch_and_verify', 'fin_finqa_000_co0_2005', 0, None, random.Random(4))`).

| s | type | actor | t_rel (s) | depends_on | tool / path | observed content (first 50 chars) |
|---|---|---|---|---|---|---|
| 0 | user_input | <user> | 0.00 | [] |   | Task for fin_finqa_000_co0_2005 |
| 1 | system_init | <system> | 0.41 | [] |   | Agents: researcher, analyst, verifier / Topology:  |
| 2 | topology_transition | researcher | 2.00 | [] |   |  |
| 3 | reasoning | researcher | 2.62 | [2] |   | [system] You are researcher. [user] Task for fin_f |
| 4 | tool_call | researcher | 4.23 | [3] | read_text_file documents/report.md | read_text_file {"path": "documents/report.md"} |
| 5 | tool_result | researcher | 7.43 | [4] | read_text_file documents/report.md | Contents of documents/report.md: value 396 reporte |
| 6 | reasoning | researcher | 10.49 | [5] |   | [tool_use:write_file] |
| 7 | tool_call | researcher | 12.57 | [6] | write_file reports/researcher_notes.md | write_file {"content": "researcher findings 3", "p |
| 8 | tool_result | researcher | 14.01 | [7] | write_file reports/researcher_notes.md | Write completed successfully. |
| 9 | reasoning | researcher | 17.13 | [8] |   | [tool_use:handoff] |
| 10 | tool_call | researcher | 18.18 | [9] | handoff reports/researcher_notes.md | handoff {"report_path": "reports/researcher_notes. |
| 11 | agent_handoff | researcher | 21.95 | [9] |   | researcher found value 946; issue A confirmed. |
| 12 | topology_transition | analyst | 22.05 | [] |   |  |

Edges created by events 9..12 (= the interaction batches of these events for TGN / DyGFormer):
```
@9  ('agent', 'researcher') -> ('event', 9)  [acts]
@9  ('event', 8) -> ('event', 9)  [depends_on]
@9  ('event', 8) -> ('event', 9)  [next]
@9  ('event', 8) -> ('event', 9)  [next_same_actor]
@10  ('agent', 'researcher') -> ('event', 10)  [acts]
@10  ('event', 9) -> ('event', 10)  [depends_on]
@10  ('event', 9) -> ('event', 10)  [next]
@10  ('event', 9) -> ('event', 10)  [next_same_actor]
@10  ('event', 10) -> ('tool', 'handoff')  [invokes]
@10  ('event', 10) -> ('artifact', 'reports/researcher_notes.md')  [references]
@10  ('event', 10) -> ('artifact', 'documents/call_transcript.md')  [references]
@10  ('event', 10) -> ('artifact', 'documents/report.md')  [references]
@11  ('agent', 'researcher') -> ('event', 11)  [acts]
@11  ('event', 9) -> ('event', 11)  [depends_on]
@11  ('event', 10) -> ('event', 11)  [next]
@11  ('event', 10) -> ('event', 11)  [next_same_actor]
@11  ('agent', 'researcher') -> ('event', 11)  [handoff_from]
@11  ('event', 11) -> ('agent', 'verifier')  [handoff_to]
@12  ('agent', 'analyst') -> ('event', 12)  [acts]
@12  ('event', 11) -> ('event', 12)  [next]
@12  ('event', 12) -> ('agent', 'analyst')  [activates]
```
- G_8: 16 nodes (9 event, 7 entity: ['agent:researcher', 'artifact:documents/report.md', 'artifact:reports/researcher_notes.md', 'system:system', 'tool:read_text_file', 'tool:write_file', 'user:user']), 38 edges
- G_12: 24 nodes (13 event, 11 entity: ['agent:analyst', 'agent:researcher', 'agent:verifier', 'artifact:documents/call_transcript.md', 'artifact:documents/report.md', 'artifact:reports/researcher_notes.md', 'system:system', 'tool:handoff', 'tool:read_text_file', 'tool:write_file', 'user:user']), 59 edges
- checkpoints (key, pos, cutoff): [('handoff:researcher#1', 11, 12), ('handoff:analyst#1', 24, 25), ('final', 34, 34)]

Reading the example: the researcher's handoff tool call (s=10) names a tool, its report and two
source documents — one hub event node with four outgoing edges; the delivered handoff (s=11)
links the researcher (handoff_from) to the verifier (handoff_to) — the verifier node exists from
s=11 on although it has not acted yet, because the runtime routing record names it; the
analyst's branch opens at s=12 with no recorded dependency (independent branches), and the
verifier's opening transition (later) depends on both branch handoffs (fan-in).
