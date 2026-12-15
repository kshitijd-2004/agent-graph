"""GRU event-sequence baseline -- a primary baseline (approved N5a; author 2026-12-14: "establishes whether explicit
graph structure adds value beyond temporal sequence modelling").

Model (Cho et al., EMNLP 2014, arXiv:1406.1078, gated recurrent unit; PyTorch ``nn.GRU``, unchanged).

Inputs: EXACTLY the per-event information every graph model receives -- the shared EventFeaturizer rows encoded by
the shared NodeInputEncoder's event encoder (event type, acting role, tool, artifact kind, standardized telemetry
scalars incl. the two dependency-record counts, time scalars, content projection) and the deployment context
(task family, topology).  What it does NOT receive is the graph: no typed relations, no entity nodes, no
neighbourhoods, no dependency edges -- events are read in stream order.  So PropHunter vs GRU answers "does
explicit graph structure add predictive value beyond a sequence model with the same observable inputs";
PropHunter's ``no_dependency_information`` ablation answers the narrower "do the explicit dependency records
help, everything else fixed" (docs/PREREGISTRATION.md sec. 7).

Readout at cutoff t (same head shape as PropHunter / R-GCN):
    logit_t = MLP([ h_t ; mean_{s<=t} h_s ; max_{s<=t} h_s ; c(kappa) ]),  MLP = Linear -> ReLU -> Dropout -> Linear
The GRU is unidirectional and the pooled terms are cumulative, so logit_t depends only on events 0..t
(prefix-invariance tested).  Executions never interact: ``forward_batch`` pads and packs sequences
(``pack_padded_sequence``) and equals per-execution scoring (tested).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from ..core.content import ContentEmbeddings
from ..core.schema import ObservedExecution
from ..features.event_features import EventArrays
from ..training.neural import NeuralForecaster
from .base import register
from .graph_inputs import ContextEmbedding, NodeInputEncoder, event_tensors, featurizer_dims, fp32_head

GRU_DEFAULTS: Dict[str, Any] = {
    'input_dim': 128,          # NodeInputEncoder width (shared with PropHunter / R-GCN / DyGFormer)
    'hidden_dim': 128, 'num_layers': 1, 'dropout': 0.1,
    'cat_dim': 16, 'content_proj_dim': 64, 'context_dim': 8, 'use_context': True,
}


class GRUModule(nn.Module):
    def __init__(self, dims: Dict[str, int], cfg: Mapping[str, Any]):
        super().__init__()
        d_in, h = int(cfg['input_dim']), int(cfg['hidden_dim'])
        self.encoder = NodeInputEncoder(dims, d_in, int(cfg['cat_dim']), int(cfg['content_proj_dim']))
        nl = int(cfg['num_layers'])
        self.gru = nn.GRU(d_in, h, num_layers=nl, batch_first=True, dropout=float(cfg['dropout']) if nl > 1 else 0.0)
        self.dropout = nn.Dropout(float(cfg['dropout']))
        self.context = ContextEmbedding(dims, int(cfg['context_dim'])) if cfg['use_context'] else None
        hin = 3 * h + (self.context.out_dim if self.context is not None else 0)
        self.head = nn.Sequential(nn.Linear(hin, h), nn.ReLU(), nn.Dropout(float(cfg['dropout'])), nn.Linear(h, 1))

    def readout(self, hs: torch.Tensor, cutoffs: torch.Tensor, ctx: Optional[torch.Tensor]) -> torch.Tensor:
        """``hs``: [n, H] hidden states of events 0..n-1 of ONE execution."""
        hs = self.dropout(hs.float())
        n = hs.shape[0]
        mean = torch.cumsum(hs, 0) / torch.arange(1, n + 1, device=hs.device, dtype=hs.dtype).unsqueeze(1)
        mx = torch.cummax(hs, 0).values
        parts = [hs[cutoffs], mean[cutoffs], mx[cutoffs]]
        if ctx is not None:
            parts.append(ctx.float().unsqueeze(0).expand(len(cutoffs), -1))
        return fp32_head(self.head, torch.cat(parts, -1)).squeeze(-1)


@register
class GRUForecaster(NeuralForecaster):
    name = 'gru'

    def __init__(self, config: Mapping[str, Any], content: Optional[ContentEmbeddings] = None):
        cfg = dict(GRU_DEFAULTS)
        cfg.update(config or {})
        super().__init__(cfg, content)

    def build_module(self) -> nn.Module:
        return GRUModule(featurizer_dims(self.featurizer), self.config)

    def _inputs(self, module: GRUModule, arrays: EventArrays, n: int, device: torch.device):
        a = event_tensors(arrays, n, device)
        x = module.encoder.events(a)
        ctx = module.context(a['context']) if module.context is not None else None
        return x, ctx

    def forward_execution(self, module: GRUModule, ex: ObservedExecution, arrays: EventArrays,
                          cutoffs: torch.Tensor, device: torch.device) -> torch.Tensor:
        if len(cutoffs) == 0:
            return torch.zeros(0, device=device)
        n = int(cutoffs.max().item()) + 1                     # nothing after the last cutoff is read
        x, ctx = self._inputs(module, arrays, n, device)
        hs, _ = module.gru(x.unsqueeze(0))
        return module.readout(hs[0], cutoffs.to(device), ctx)

    def forward_batch(self, module: GRUModule, exs: Sequence[ObservedExecution], arrays: Sequence[EventArrays],
                      cutoffs: Sequence[torch.Tensor], device: torch.device) -> List[torch.Tensor]:
        ns = [int(c.max().item()) + 1 if len(c) else 0 for c in cutoffs]
        keep = [i for i, n in enumerate(ns) if n > 0]
        out: List[torch.Tensor] = [torch.zeros(0, device=device) for _ in exs]
        if not keep:
            return out
        xs, ctxs = [], []
        for i in keep:
            x, ctx = self._inputs(module, arrays[i], ns[i], device)
            xs.append(x)
            ctxs.append(ctx)
        lengths = torch.as_tensor([ns[i] for i in keep], dtype=torch.int64)
        packed = pack_padded_sequence(pad_sequence(xs, batch_first=True), lengths, batch_first=True, enforce_sorted=False)
        hp, _ = module.gru(packed)
        hs, _ = pad_packed_sequence(hp, batch_first=True)
        for j, i in enumerate(keep):
            out[i] = module.readout(hs[j, :ns[i]], cutoffs[i].to(device), ctxs[j])
        return out
