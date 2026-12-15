# PropHunter: specification

PropHunter is **Temporal Graph Networks (TGN)** (Rossi, Chamberlain, Frasca, Eynard, Monti,
Bronstein 2020, arXiv:2006.10637; an arXiv preprint presented at the ICML 2020 Workshop on Graph
Representation Learning and Beyond (GRL+), not part of the ICML 2020 main proceedings;
`REFERENCES.md` P5) adapted to the AgentProp forecasting task: from the observed
prefix $x_{0..t}$ of a multi-agent execution, predict whether a calibrated M2 alarm will occur
**later** (label $y_t$, `labels/`). It is not a separate model next to TGN, and it adds no new
learning mechanism. Every part of it is one of three kinds: an original TGN component, a necessary
adaptation to heterogeneous execution graphs, or a necessary adaptation from link prediction to
forecasting from a prefix (§10).

Code: `models/prophunter.py` (registered name `prophunter`). Configs: `configs/prophunter.yaml`,
`configs/prophunter_ablations/*.yaml`. Tests: `tests/test_prophunter.py`.

**Sources.** Official implementation `github.com/twitter-research/tgn`, revision
`d55bbe678acabb9fc3879c408fd1f2e15919667c` (21 Jun 2023), Apache License 2.0. A local clone is at
`/work/nvme/biha/kdhande_forecasting/official/tgn`. The transcribed components cite their official
file and lines in the code docstrings. The tests import the official modules from the clone by
explicit path (§13). Apache-2.0 allows the transcription; the attribution is kept in docstrings
and here. PyTorch Geometric's TGN components (`torch_geometric.nn.models.tgn`, PyG 2.8) were read
for reference but are not used: `TGNMemory` hard-codes the official previous-batch update
convention and a global (non-execution-local) memory.

---------------------------------------------------------------------------------------------------

## 1. Inputs and graph representation  [HET]

PropHunter's inputs are exactly those of R-GCN and DyGFormer:

* **Featurizer.** `features/event_features.py::EventFeaturizer` gives, for each event, the event
  type, actor role, tool and artifact-kind ids, standardized telemetry scalars, time scalars
  ($\log t_{\mathrm{rel}}$, $\log\Delta t_{\mathrm{prev}}$), the content embedding, raw $t_{\mathrm{rel}}$,
  and the deployment context (task family, topology). Every row $s$ is a function of
  $e_{0..s}$.
* **Node input encoder.** `models/graph_inputs.py::NodeInputEncoder` is shared with R-GCN and
  DyGFormer (read-only import). It encodes an event node as
  $v_{e_s}=\mathrm{ReLU}(W_{ev}[E_{type};E_{role};E_{tool};E_{art};\text{scalars};\text{time};W_c\,\text{content}])$
  and an entity node as $v_n=\mathrm{ReLU}(W_{ent}[E_{ntype}(n);E_{kind}(n)])$, all in $\mathbb R^d$.
  Context: $c(\kappa)=[E_{fam};E_{topo}]$ (`ContextEmbedding`).
* **Graph.** The prefix graph $G_t$ of `core/graph.py` (docs/GRAPH.md) has node types {event,
  agent, tool, artifact, user, system} and 13 directed relations. **Interaction stream:**
  $\mathcal I_s=\{(u_k\!\to\!v_k,r_k)\}$ is the set of interactions that event $e_s$ creates, at
  time $\tau_s$ = featurizer $t_{\mathrm{rel}}(s)$. `interaction_stream` builds it by star expansion,
  so every interaction has the event node $e_s$ as one endpoint. Node ids are the prefix-graph
  ids, identical to R-GCN and DyGFormer.
* **Entries.** Interaction $k$ yields two *entries*, one per endpoint: $(k,\text{out})$ owned by
  $u_k$ and $(k,\text{in})$ owned by $v_k$. An entry is both the message its owner receives in batch
  $s_k$ and a temporal neighbour of its owner from event $s_k$ on.
* **Edge (interaction) features.** The entry of interaction $k$ seen from side
  $\delta\in\{\text{out},\text{in}\}$ has the feature
  $$e_k^{\delta}=[\,\rho(r_k,\delta)\;;\;v_{e_{s_k}}\,]\in\mathbb R^{d_r+d}.$$
  $\rho$ is a learned embedding of the 26 (relation, direction) pairs. Official TGN gives an
  interaction the raw features of the interaction itself, for example the text features of a
  Wikipedia edit. Here the interaction is part of the hyperedge "event $e_s$", so it carries
  that event's encoding. Direction enters through $\rho$ because TGN's message function is
  symmetric in source and destination apart from the order of the two memories. **New nodes:**
  memory starts at $s_i=0$ and last update $t_i^{\mathrm{last}}=0$, as in TGN
  (`Memory.__init_memory__`). A type-conditioned initialization would add nothing: node identity
  already enters through $v_i$ in the embedding, and the event's features enter through $e$ in
  every message.

## 2. Memory  [TGN]

Each node has a memory $s_i(\tau)\in\mathbb R^d$ ($d$ = `hidden_dim` = memory dim = embedding
dim, tied as in the official code). Write $s(s^-)$ for the memory before batch $\mathcal I_s$ and
$s(s^+)$ for the memory after it.

**2.1 Messages** (official `tgn.py` l.256–276). For every $(u\!\to\!v,r)\in\mathcal I_s$:
$$m_u=\mathrm{msg}\big([s_u(s^-);s_v(s^-);e^{out};\varphi(\tau_s-t_u^{\mathrm{last}})]\big),\qquad
m_v=\mathrm{msg}\big([s_v(s^-);s_u(s^-);e^{in};\varphi(\tau_s-t_v^{\mathrm{last}})]\big).$$
$\mathrm{msg}$ is the identity (the paper's choice and the official CLI default) or the official
MLP $\mathbb R^{2d+d_e+d_t}\to\mathbb R^{(2d+d_e+d_t)/2}\to\mathbb R^{d_m}$. One message function
serves both sides, as in the official code.

**2.2 Aggregation** (official `message_aggregator.py`). The messages of node $i$ in batch $s$
form a list in the official storage order: all source-side messages in interaction order, then all
destination-side messages (official `tgn.py` l.166–178). The aggregate $\bar m_i(s)$ is the
**last** message or the **mean**.

**Order of message function and aggregation.** PropHunter applies $\mathrm{msg}$ to each raw
message and then aggregates (§2.1, then §2.2), as in the paper (Rossi et al. 2020, eqs. 1 and 3;
Algorithm 1 lines 5–6: `m ← msg(m_raw)`, `m̄ ← agg(m)`). The official code aggregates the raw
messages first and applies the message function to the aggregate (`model/tgn.py::TGN.update_memory`
and `get_updated_memory`). The two orders give identical results for the identity message function
(the paper's choice in all experiments, and our default) and for `last` (it selects one message, and
the message function acts row-wise). They differ only for `mean` + `mlp`
(`test_official_equivalence_prophunter.py::test_mean_aggregator_with_mlp_message_follows_paper_order`).

**Author decision D5 (2026-12-03): the `mean` + `mlp` cell is dropped.** It is excluded from the HPO
space (`hpo.space.exclude` in `configs/prophunter.yaml`, honoured by `training/hpo.py::sample_configs`)
and refused at construction by `PropHunter` and `PropHunterNet` (`models/prophunter.py::EXCLUDED_CELLS`,
`check_tgn_cell`), so no trial, ablation or manual config can run it. The three remaining cells —
(`last`, identity), (`last`, `mlp`), (`mean`, identity) — are order-invariant, so PropHunter equals
both the paper and the official reading of TGN in every cell it can run. Tested:
`test_prophunter.py::test_remaining_cells_are_order_invariant` (both orders computed, equal to 1e-6;
`mean` + `mlp` differs), `test_prophunter.py::test_mean_mlp_cell_is_refused_at_construction`, and the
end-to-end official comparison of all three cells (§13). No separate vanilla-TGN model was introduced
(§11).

**2.3 Choice of default aggregator.** Under star expansion the new event node $e_s$ is an endpoint
of every interaction in $\mathcal I_s$ (median about 5 per event on real traces), so `last` keeps
only one of the event's messages (actor, prior events, tool, artifacts). The default is therefore
`mean`, which is also an official option. Both are in the HPO space with equal budget.

**2.4 Memory update** (official `memory_updater.py`, GRU): for every node $i$ with messages in
batch $s$, $s_i(s^+)=\mathrm{GRU}(\bar m_i(s),s_i(s^-))$ and $t_i^{\mathrm{last}}\leftarrow\tau_s$.
All other nodes keep their memory.

**2.5 Time encoding** (official `time_encoding.py`): $\varphi(\Delta)=\cos(\Delta\,\omega+b)$, with
$\omega_j$ initialized to $10^{-9(j-1)/(d_t-1)}$, $b=0$, both learnable, and $d_t=d$ as in the
official code. It is always evaluated in float32, because under bf16 autocast $\Delta\omega$ would
lose its phase for $\Delta$ of hundreds of seconds.

## 4. Temporal embedding  [TGN]

Official `embedding_module.py::GraphAttentionEmbedding` and `temporal_attention.py`. At a cutoff
$t$ the embedding uses the memory $s(t^+)$ and the query time $\tau_t$.

$$h_i^{(0)}=s_i(t^+)+v_i,\qquad
h_i^{(l)}=\mathrm{Merge}_l\Big(\mathrm{MHA}_l\big(q=[h_i^{(l-1)};\varphi(0)],\;
K=V=\{[h_j^{(l-1)};e_{ij};\varphi(\tau_t-\tau_{ij})]\}_{j\in N_K(i,t)}\big),\;h_i^{(l-1)}\Big)$$

* $\mathrm{Merge}(a,b)=W_2\,\mathrm{ReLU}(W_1[a;b])$.
* $z_i(t)=h_i^{(L)}$. Neighbour embeddings are computed recursively at the same query time and
  memory, as in the official code.
* $N_K(i,t)$ is the $K$ **most recent entries** of $i$ created by events $\le t$, left-padded and
  masked (official `NeighborFinder`, `uniform=False`).
* A node without neighbours gets a zero attention output (official trick).
* `embedding_module='identity'` is official TGN's `IdentityEmbedding`: $z_i(t)=s_i(t^+)$.

## 5. Readout and objective  [FORECAST]

Let $U_t$ be the entity nodes (agents, user, system, tools, artifacts) that exist at $t$. Then
$$\mathrm{logit}_t=\mathrm{MLP}\big([\,\mathrm{mean}_{i\in U_t}z_i(t)\,;\,\max_{i\in U_t}z_i(t)\,;\,z_{e_t}(t)\,;\,c(\kappa)]\big),$$
with $\mathrm{MLP}=\mathrm{Linear}(3d+2d_c\to d)\to\mathrm{ReLU}\to\mathrm{Dropout}\to\mathrm{Linear}(d\to1)$,
the same head shape as R-GCN. Agents are a subset of $U_t$, and $z_{e_t}$ is the embedding of the
latest event node. This replaces TGN's link-prediction decoder (`MergeLayer` on a node pair); the
official node-classification decoder is an MLP on one node embedding.

The **objective** is the shared trainer's (`training/neural.py`): execution-balanced weighted BCE
over prefix instances $(x,t,y_{x,t},w_{x,t})$, AdamW, early stopping on validation
execution-balanced AUPRC. TGN is trained end to end on this loss. Official TGN's supervised node
classification freezes a self-supervised link-prediction encoder. Self-supervised pretraining is
not used here, so the training protocol matches R-GCN and DyGFormer.

**Event-level vs handoff-level.** Event-level risk is the readout after every event. Handoff-level
risk is the same readout at the handoff-checkpoint cutoffs $c(u)$
(`core.checkpoints.handoff_cutoffs`). There is no second model; which instances exist is decided
by `labels/` (tested: `test_handoff_level_is_same_readout`).

## 6. Event-processing order (re-derived) and prefix safety

**Requirement.** The score at cutoff $t$ may use $e_{0..t}$, including $e_t$, and nothing from
$e_{t+1..}$ (`core/schema.py`).

**Official convention.** With `memory_update_at_start=True` (the paper's setting), the raw
messages of batch $b$ are stored and applied only at the start of batch $b+1$. The memory used to
embed and score batch $b$ is therefore $s(b-1^+)$, and the neighbour finder returns interactions
strictly before $\tau_b$. The reason is that the interactions of batch $b$ are the
link-prediction targets: putting them in the memory would leak the answer. The convention also
gives the memory modules a gradient even though memory is detached between batches.

**Our setting.** The target is a future alarm, and $\mathcal I_t$ is observed input. Lagging would
discard $e_t$ from the memory at the very cutoff where it matters, for example the delivered
handoff at a handoff cutoff. Gradients also flow without the lag, because the recurrence is not
detached inside an execution. PropHunter therefore processes, for $s=0,1,\dots,\max C$:

1. $\mathcal I_s$ is one batch.
2. Messages are built from $s(s^-)$, aggregated per node, and the GRU updates the memory to
   $s(s^+)$.
3. If $s\in C$: the embeddings $z(s)$ are computed from $s(s^+)$ and $N_K(\cdot,s)$, using entries
   with event index $\le s$.
4. If $s\in C$: the readout gives $\mathrm{logit}_s$.

**Proof sketch of prefix safety.** By induction on $s$, $s(s^+)$ is a function of
$\mathcal I_{0..s}$, of $v$ and $e$ for events $\le s$, and of $\tau_{0..s}$:

* $\mathcal I_s$ is created by $e_s$ alone and depends on $e_{0..s}$ (graph contract).
* The featurizer rows are prefix-safe.
* $t^{\mathrm{last}}$ is a function of earlier batches.

The readout at $t$ reads only:

* the snapshot $s(t^+)$;
* entries with event index $\le t$, whose endpoints exist at $t$;
* nodes in $U_t\cup\{e_t\}$;
* $\tau_t$ and $c(\kappa)$.

Padded neighbour slots get attention weight exactly 0, or their output is zeroed in the
no-neighbour case. The plan is built from `ex.prefix(max C)`, so events after the last requested
cutoff are never read. When cutoffs $t<\max C$ share a forward pass, their computations sit inside
larger batched operations. Scores are bitwise identical for identical cutoff sets; across different
cutoff sets they can differ by float rounding of about $10^{-7}$.

**Tests.**
* `test_prefix_invariance_truncation_and_adversarial_future`: `core.leakage.check_prefix_invariance`
  for 7 configurations, including 2 layers, `last`+MLP, identity embedding, no memory and every
  model-side ablation.
* `test_score_at_t_includes_event_t_excludes_event_t_plus_1`: changing $e_t$ changes the score and
  the memory at $t$; changing $e_{t+1}$ changes nothing at $t$.
* `test_incremental_memory_equals_naive_rebuild`: the incremental memory at $t$ equals a naive
  from-scratch TGN on `ex.prefix(t)`.
* `test_official_previous_batch_convention_lags_one_event`: with `memory_update_at_start=True`,
  memory read at $s$ equals our memory at $s-1$ exactly, and changing $e_t$ leaves that memory
  unchanged. This shows the lag the official convention would introduce.
* `test_privileged_metadata_invariance`.

## 7. Execution-local memory and batching

The memory and $t^{\mathrm{last}}$ are created inside each forward call and never persist. Tests:
scoring A then B equals B alone (`test_memory_isolation_across_executions`).

**Gradient horizon.** The official training detaches memory every `backprop_every` batches, "so we
don't backpropagate to the start of time" (`train_self_supervised.py` l.231–234). Here time starts
at the execution (median 54 events on real traces), so gradients flow through the whole
in-execution recurrence. This is the untruncated case of the same official knob, not a change of
the function class.

`PropHunter.forward_batch` runs several executions in lock-step with a block-diagonal memory and
merged per-step schedules. It equals per-execution scoring to $10^{-6}$ in either order (tested).
The shared trainer calls `forward_execution` once per execution, so batching is not yet used in
training (requested hook, §14).

## 8. Complexity and measured cost

Per event $s$:
* $M_s=2|\mathcal I_s|$ messages, each of width $2d+d_e+d_t$.
* One GRU step on the $|R_s|\le M_s$ receivers: $O(|R_s|\,3d(d_m+d))$.

At a cutoff:
* $(|U_t|+1)K^L$ attention keys, each costing $O((d+d_t)(d+d_e+d_t))$.

Each event is processed once per forward, whatever the number of cutoffs (tested:
`test_each_event_processed_once`). Everything that does not depend on the recurrent state is
precomputed in numpy or in one batched op:
* the message schedule and aggregation indices;
* $\Delta t$ and neighbour tables;
* event encodings and edge features;
* $\varphi$ of every message.

The only sequential part is the per-event recurrence (about 10 small ops). Embeddings for all
cutoffs are one batched attention call over the stored memory snapshots. Memory cost is $N\times d$
per execution plus $|C|\times N\times d$ snapshots during training.

**Measured, CPU only.** Setup: 18 real traces, 2 per family × topology, untrained default model
with 384-d content, aarch64 Grace, 4 threads, `nice 19`. Forward only, no training on real data.

| quantity | median | max |
|---|---|---|
| events | 54 | 67 |
| nodes | 64 | 79 |
| entities | 12 | 13 |
| agents | 3 | 4 |
| interactions | 276 | 347 |

* Plan build: about 1 ms per execution.
* Forward over all cutoffs: 0.10 s median per execution (about 2 ms/event); the 0.63 s maximum is
  the first, warm-up call.
* Forward + backward of the longest execution: 0.26 s.

GPU and bf16 speed has not been measured.

## 9. Ablations

Ablations are config switches, run at the selected trial with no re-tuning (same protocol as
R-GCN and DyGFormer). The parameter count equals the full model's in every case (tested). Names
match R-GCN and DyGFormer where an ablation exists there.

| file | override | what changes | test |
|---|---|---|---|
| no_memory | `use_memory: false` | $s\equiv0$; embedding = graph attention over $v$ (official TGN without memory); GRU and message function unused | grads + invariance to memory-updater weights |
| no_temporal_neighbourhood | `embedding_module: identity` | $z_i=s_i(t^+)$ (official identity embedding); attention unused | grads |
| no_time_encoding | `use_time_encoding: false` | $\varphi\equiv0$ (width kept) in messages and attention; featurizer time scalars kept | grads |
| no_temporal_scalars | `time_mode: zero` | featurizer time scalars and $t_{\mathrm{rel}}$ zeroed, so every $\Delta t=0$ and $\varphi(\Delta t)=\varphi(0)$ is a constant | inputs |
| no_temporal_information | `use_time_encoding: false, time_mode: zero` | the lead's "without temporal encoding": no time input of any kind | scores invariant to all timestamps |
| no_relation_types | `relation_mode: untyped` | $\rho(r,\delta)\to\rho(0,\delta)$: 13 relations become one, direction kept | only rows 0/1 of $\rho$ get gradient |
| no_content | `content_mode: zero` | content embedding zeroed (width kept) | scores invariant to content |
| no_telemetry | `telemetry_mode: zero` | telemetry scalars zeroed (width kept) | featurizer arrays |
| no_dependency_edges | `drop_dependency_edges: true` | `depends_on` interactions removed from messages and neighbourhoods; the plan equals the full plan minus those entries. The featurizer's dependency counts are telemetry and are kept | plan equality; with telemetry also zeroed, scores ignore `depends_on` |

## 10. Component provenance

| component | kind | notes |
|---|---|---|
| per-node memory $s_i$, zero init, $t^{\mathrm{last}}$ | TGN | `Memory` |
| raw message $[s_{self};s_{other};e;\varphi(\Delta t)]$, identity / MLP message function | TGN | `tgn.py`, `message_function.py` |
| last / mean aggregation in official storage order | TGN | `message_aggregator.py` |
| GRU memory updater | TGN | `memory_updater.py` |
| time encoding $\cos(\Delta\omega+b)$, official init | TGN | `time_encoding.py` |
| graph-attention embedding, `MergeLayer`, most-recent neighbour sampling, empty-neighbourhood trick, identity embedding | TGN | `embedding_module.py`, `temporal_attention.py`, `utils.py` |
| shared node input encoder (event / entity), context embedding | HET | shared with R-GCN and DyGFormer |
| star-expanded interaction stream, prefix-graph node ids | HET | `core/graph.py` |
| interaction feature $[\rho(r,\delta);v_{e_s}]$, directed relation embedding | HET | replaces dataset edge features; carries direction |
| one batch = interactions of one event | HET/FORECAST | the natural atomic time step; official batches are 200 interactions |
| memory read after the event's batch; neighbours with event index $\le t$ | FORECAST | §6 (official lags by one batch) |
| execution-local memory; in-execution backprop horizon | FORECAST | §7 (official `backprop_every` truncation) |
| readout $[\mathrm{mean};\max]$ over $U_t$, latest event, context, MLP | FORECAST | replaces the link-prediction decoder |
| supervised end-to-end BCE (shared trainer) | FORECAST | the official node-classification head sits on a frozen pretrained encoder |
| — | NEW | **none** |

Settings that differ from official CLI defaults but stay inside TGN's design space:
* aggregator: `mean` instead of `last` (§2.3; both are tuned);
* `hidden_dim` 128 instead of 172 (172 was the Wikipedia feature width; 128 is the shared
  `NodeInputEncoder` width of all three neural models);
* lr 1e-3 and weight decay 1e-4 at trial 0 (official Adam lr 1e-4, no weight decay): the shared
  optimizer default of the three neural models, so the default trial is equal across competitors;
  1e-4 lies inside the searched lr range (§12).

## 11. Decision on a vanilla-TGN control

PropHunter contains no component beyond what is needed to adapt TGN to (i) heterogeneous,
directed, typed execution graphs and (ii) prefix-level forecasting (§10). A separate
"vanilla TGN" would be the same model under another name, so **none is implemented**. PropHunter is
the TGN entry of the benchmark. Manuscript note: `sec/prophunter.tex` currently lists "temporal
graph networks, with TGN as the primary and DyGFormer as an additional competitor" among the
baselines. Once PropHunter is described as the TGN adaptation, TGN should not also appear as a
separate baseline. The only optional switch that departs from the official ordering is
`memory_update_at_start=True`, which reproduces the official lag. It is diagnostic and appears in
no config. Confirmed by the author (D5, 2026-12-03): "Do not introduce a separate vanilla TGN model."

## 12. Hyperparameters, HPO and size

`configs/prophunter.yaml` (search protocol of requirement 6, 2026-12-03; `training/hpo.py`):
* `hpo.n_trials` = 8 (`NEURAL_N_TRIALS`) and `max_epochs` = 30, identical for the three neural methods
  (PropHunter, DyGFormer, R-GCN), with the same trainer patience (5); the classical CPU baselines get
  20 trials each, which is conservative for PropHunter;
* seeded random search; the first trial is the default, then 7 seeded draws;
* selection on perturbed-only validation; the final comparison refits the selected trial with seeds
  1–4 (5 training seeds in total, `FINAL_TRAINING_SEEDS`);
* `hpo.space.exclude: [{aggregator: mean, message_function: mlp}]` (D5): an excluded draw is re-drawn
  from the same seeded stream (same trial count, deterministic); a default matching an exclusion, or
  exclusions that empty the space, raise.

Default (trial 0) = the TGN default (official CLI `train_self_supervised.py` @ d55bbe6, l. 25–51):
`n_layers` 1 (`--n_layer`), `n_neighbors` 10 (`--n_degree`, most recent), `n_heads` 2 (`--n_head`,
not searched), `dropout` 0.1 (`--drop_out`), identity message function (`--message_function`), with the
documented deviations of §10 (`mean` aggregator, width 128, lr 1e-3, weight decay 1e-4).

| hyperparameter | search space |
|---|---|
| lr | log-uniform [1e-4, 3e-3] |
| weight_decay | log-uniform [1e-6, 1e-3] |
| hidden_dim | {64, 128, 256} (as R-GCN and DyGFormer) |
| n_layers | {1, 2} |
| n_neighbors | {5, 10, 20} |
| aggregator | {last, mean} |
| message_function | {identity, mlp} |
| excluded cell (D5) | aggregator `mean` with message_function `mlp` |
| dropout | {0, 0.1, 0.2} |

Parameter counts, from `build_module` on a synthetic vocabulary. Content width affects only the
shared encoder's content projection.

| config | content 0 | content 768 | content 1024 |
|---|---|---|---|
| PropHunter h=64 | 189,409 | 242,721 | 259,105 |
| PropHunter h=128 (default) | 721,825 | 779,233 | 795,617 |
| PropHunter h=256 | 2,818,849 | 2,884,449 | 2,900,833 |
| PropHunter h=128, MLP message, L=2 | 1,144,489 | 1,201,897 | 1,218,281 |
| R-GCN default (for reference) | 361,377 | 418,785 | 435,169 |
| DyGFormer default (for reference) | 1,076,135 | 1,133,543 | 1,149,927 |

Breakdown of the default (h=128, content 768):

| part | parameters |
|---|---|
| encoder | 71,680 |
| GRU | 252,672 |
| attention | 402,688 |
| head | 51,457 |
| relation embedding | 416 |
| time encoder | 256 |
| context | 64 |

## 13. Verification

Command:
`cd /u/kdhande/agent-graph/agent-graph-v3 && PYTHONDONTWRITEBYTECODE=1 nice -n 19 /work/nvme/biha/kdhande_forecasting/venv/bin/python -m pytest -q -p no:cacheprovider forecasting/tests/test_prophunter.py`.
Result: 37 tests (2026-12-03). Areas covered:
* training on synthetic data;
* leakage (§6);
* execution isolation;
* processing order;
* neighbour bounds against brute force;
* save/load, resume, determinism, bf16 autocast;
* configs and ablations;
* the D5 refusal of `mean` + `mlp` and the order invariance of the three remaining cells;
* the official comparisons below.

**Comparisons with the official code.** Official modules are imported from the clone, isolated in
`sys.modules`, and the clone revision is asserted. Weights are copied. Maximum absolute deviations:

| component | max deviation |
|---|---|
| `TimeEncode` (also identical init) | 0 |
| `LastMessageAggregator` / `MeanMessageAggregator` vs our schedule + aggregation | 0 |
| `MLPMessageFunction` | 0 |
| `Memory` + `GRUMemoryUpdater.update_memory` | 0 |
| `TemporalAttentionLayer`, incl. masked and empty neighbourhoods | 0 |
| end to end, `last` aggregator | ≤ 1.8e-7 |
| end to end, `mean` aggregator | ≤ 2.4e-7 |

**Trained path against the official model**
(`tests/test_official_equivalence_prophunter.py`, 5 tests, ≈ 4 s). PropHunter's own
`PropHunter.plan` + `PropHunterNet.forward_plans` run on a 58-event synthetic execution (57
batches built by `interaction_stream`, node inputs from the shared encoder, 10 cutoffs), and the
full official `TGN` class (its `Memory`, aggregator, message function, `GRUMemoryUpdater`,
`GraphAttentionEmbedding`, `NeighborFinder`) runs on the same stream with copied weights. Three
configurations, one per allowed (aggregator, message function) cell (D5): (`mean`, identity, 1 layer),
(`last`, identity, 1 layer) and (`last`, MLP, 2 layers), K = 3; a test asserts that they cover
`ALLOWED_CELLS` and that PropHunter refuses (`mean`, MLP).

| quantity | tolerance | observed max deviation |
|---|---|---|
| memory after every cutoff batch | rtol 1e-5, atol 2e-5 | 2.7e-7 |
| temporal embeddings of every readout node | rtol 1e-5, atol 2e-5 | 9.5e-7 |
| logits | rtol 1e-5, atol 2e-5 | 2.4e-7 |
| gradients of every TGN parameter (time encoder, GRU, message MLP, attention) after one backward pass | rtol 1e-4, atol 1e-5 | 1.9e-6 |
| dL/d(memory snapshot), dL/d(embeddings); gradients of encoder, relation embedding, head, context | rtol 1e-4, atol 1e-5 | ≤ 1e-6 |

Conventions are mapped, not patched: the official query time is the next float64 after $\tau_t$
(inclusive neighbourhoods, §6); the stored batch-$t$ messages are applied with the official
`TGN.update_memory` before the cutoff-$t$ query and memory is never detached (§6, §7); the two
direction rows of $\rho$ are tied because the official model uses one edge feature for both
endpoints (§1). Running our module with `memory_update_at_start=True` changes memory by 0.4–1.1
and logits by 0.06–0.35, so the comparison detects an off-by-one batch. Details:
`FIDELITY.md` §5.

**Earlier pieces-level checks.** The end-to-end check in `test_prophunter.py` runs the full
official `TGN` class (identity message, GRU, update at start, 1-layer graph attention,
`NeighborFinder`) over an 8-batch random stream. It compares memory before
every batch, all source / destination / negative embeddings, and the final memory. On our side it
uses `interaction_entries`, `message_schedule`, `memory_recurrence`, `TemporalNeighbourhood` and
`temporal_embedding`, the same functions the forecaster uses, queried at step $b-1$ and time
$\tau_b$ (the official lag).

## 14. Limitations, open points, requested changes

* **TGN batch semantics under star expansion.** Within a batch all messages use pre-batch
  memories, and the event node is new in its own batch. Entity nodes therefore receive event
  content through $e$ but never another node's memory through messages. Information moves across
  entities through event-node memories (via `next` / `depends_on` chains) and through the
  attention embedding. This was kept as TGN defines it: changing it would be a new mechanism.
* **Determinism.** Same-seed training is bitwise identical under
  `torch.use_deterministic_algorithms(True)` (no op of the forward or backward raises). By default,
  multithreaded CPU kernels give run-to-run differences of about 1e-6 in weights. The responsible
  kernel could not be isolated in a micro-benchmark.
* **Decided (D5, 2026-12-03): `mean` + `mlp` dropped.** Author: *"Drop the disputed
  mean-aggregation plus MLP-message-function search setting where the paper and official TGN
  implementation differ. Preserve the remaining faithful TGN configurations. Do not introduce a
  separate vanilla TGN model."* The cell is excluded from the HPO space and refused at construction;
  the three remaining cells are order-invariant (paper order = official order) and are each compared
  end to end with the official code (§2.2, §13). No vanilla-TGN model (§11).
* **Not done** (by instruction): GPU runs, training on real data, HPO.
* **Requested changes to `training/neural.py` — RESOLVED by the lead:**
  1. Mid-epoch resume: the trainer now stops only at gradient-accumulation boundaries and saves the
     in-epoch batch position, loss accumulators and RNG state; each epoch's shuffle is a function of
     (seed, epoch). `test_neural_trainer.py::test_mid_epoch_interrupt_and_resume_equals_uninterrupted`
     (grad_accum 1 and 2) compares the LAST checkpoint weights and loss history (≤ 1e-6).
  2. `forward_batch` hook added; `configs/prophunter.yaml` sets `lockstep_batch: true`.
     `tests/test_lockstep_training.py`: trajectory equal to per-execution training to 1e-5 with
     dropout 0 (with dropout, masks are drawn in a different order — equal in distribution).
  3. `deterministic: true` enables `torch.use_deterministic_algorithms(True)` and sets
     `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
* **Dependency** on `models/graph_inputs.py` (owned by the R-GCN/DyGFormer agent): PropHunter
  imports `NodeInputEncoder`, `ContextEmbedding`, `event_tensors`, `featurizer_dims` and
  `node_layout`. Changing their API breaks PropHunter, but keeps the input encoder identical
  across the three graph models.
