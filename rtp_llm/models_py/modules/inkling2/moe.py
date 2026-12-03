"""Inkling2 Mixture-of-Experts layer supporting NVFP4, MXFP8, and BF16 routed experts."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from rtp_llm.models.inkling2.config import Inkling2TextConfig
from rtp_llm.models.inkling2.weight import Inkling2W
from rtp_llm.models_py.modules.inkling2.ops.moe import (
    run_inkling2_experts,
    select_experts,
)


def _tp_all_reduce(x: torch.Tensor, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return x
    from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

    return all_reduce(x, group=Group.TP)


class Inkling2MoE(nn.Module):
    """Routed-only MoE layer with sigmoid+bias routing and softcapped SiTU experts."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        weights: Dict[str, torch.Tensor],
        expert_format: str,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        assert config.n_routed_experts % tp_size == 0
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.num_local_experts = config.n_routed_experts // tp_size
        self.expert_start = tp_rank * self.num_local_experts
        self.expert_end = self.expert_start + self.num_local_experts
        self.topk = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        self.expert_format = expert_format

        self.gate_weight = weights[Inkling2W.moe_gate_weight].contiguous()
        self.gate_bias = weights[Inkling2W.moe_gate_bias].contiguous()
        self.w13_weight = weights[Inkling2W.experts_w13_weight].contiguous()
        self.w2_weight = weights[Inkling2W.experts_w2_weight].contiguous()
        self.w13_scale: Optional[torch.Tensor] = weights.get(Inkling2W.experts_w13_scale)
        self.w2_scale: Optional[torch.Tensor] = weights.get(Inkling2W.experts_w2_scale)
        self.w13_amax: Optional[torch.Tensor] = weights.get(Inkling2W.experts_w13_amax)
        self.w13_denom: Optional[torch.Tensor] = weights.get(Inkling2W.experts_w13_denom)
        self.w2_amax: Optional[torch.Tensor] = weights.get(Inkling2W.experts_w2_amax)
        self.w2_denom: Optional[torch.Tensor] = weights.get(Inkling2W.experts_w2_denom)

        if self.w13_scale is not None:
            self.w13_scale = self.w13_scale.contiguous()
        if self.w2_scale is not None:
            self.w2_scale = self.w2_scale.contiguous()
        if self.w13_amax is not None:
            self.w13_amax = self.w13_amax.contiguous()
        if self.w13_denom is not None:
            self.w13_denom = self.w13_denom.contiguous()
        if self.w2_amax is not None:
            self.w2_amax = self.w2_amax.contiguous()
        if self.w2_denom is not None:
            self.w2_denom = self.w2_denom.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_ids, gammas = select_experts(
            x,
            self.gate_weight,
            self.gate_bias,
            self.topk,
            self.route_scale,
            expert_start=self.expert_start,
            expert_end=self.expert_end,
        )
        out = run_inkling2_experts(
            x,
            local_ids,
            gammas,
            expert_format=self.expert_format,
            w13_weight=self.w13_weight,
            w2_weight=self.w2_weight,
            w13_scale=self.w13_scale,
            w2_scale=self.w2_scale,
            w13_amax=self.w13_amax,
            w13_denom=self.w13_denom,
            w2_amax=self.w2_amax,
            w2_denom=self.w2_denom,
            gate_cap=self.gate_cap,
            up_cap=self.up_cap,
        )
        return _tp_all_reduce(out, self.tp_size)
