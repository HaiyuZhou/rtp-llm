"""Inkling2 relative-bias GQA attention layer with static/dynamic K/V short conv."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from rtp_llm.models.inkling2.config import Inkling2TextConfig
from rtp_llm.models.inkling2.weight import Inkling2W
from rtp_llm.models_py.modules.factory.attention.common import reshape_paged_kv_cache
from rtp_llm.models_py.modules.inkling2.metadata import (
    Inkling2BatchMetadata,
    Inkling2CacheGroupMeta,
)
from rtp_llm.models_py.modules.inkling2.ops.attention import (
    plan_decode_splits,
    rel_paged_attention,
)
from rtp_llm.models_py.modules.inkling2.ops.moe import linear_k_groups
from rtp_llm.models_py.modules.inkling2.ops.sconv import (
    attention_prologue,
    shift_rel_proj,
)


def _tp_all_reduce(x: torch.Tensor, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return x
    from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

    return all_reduce(x, group=Group.TP)


class Inkling2Attention(nn.Module):
    """Relative-bias GQA with short-conv K/V, L2-clipped q/k/r, output gate, and sinks."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        layer_id: int,
        weights: Dict[str, torch.Tensor],
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.is_local = config.is_local_layer(layer_id)
        self.tp_size = tp_size

        total_heads = (
            config.swa_num_attention_heads
            if self.is_local
            else config.num_attention_heads
        )
        total_kv_heads = (
            config.swa_num_key_value_heads
            if self.is_local
            else config.num_key_value_heads
        )
        assert total_heads % tp_size == 0 and total_kv_heads % tp_size == 0
        self.num_heads = total_heads // tp_size
        self.num_kv_heads = total_kv_heads // tp_size
        self.head_dim = config.swa_head_dim if self.is_local else config.head_dim
        self.d_rel = config.d_rel
        self.scaling = self.head_dim**-0.5
        self.sliding_window = config.sliding_window_size
        self.rel_extent = config.sliding_window_size if self.is_local else config.rel_extent
        self.qk_clip = config.qk_l2_clip_threshold
        self.rel_clip = config.rel_l2_clip_threshold
        self.eps = config.rms_norm_eps

        q_size = self.num_heads * self.head_dim
        r_size = self.num_heads * self.d_rel
        kv_size = self.num_kv_heads * self.head_dim
        self.split_sizes = [q_size, r_size, q_size, self.num_heads, kv_size, kv_size]
        self.q_side_size = sum(self.split_sizes[:4])

        # Fuse query-side + K + V projections for single-GEMM local layers and
        # sliced query-side + K + V GEMMs for full / looped layers.
        wq = weights[Inkling2W.wq]
        wr = weights[Inkling2W.wr]
        wgate = weights[Inkling2W.wgate]
        wsink = weights[Inkling2W.wsink]
        wk = weights[Inkling2W.wk]
        wv = weights[Inkling2W.wv]
        self.qkvr_weight = torch.cat([wq, wr, wgate, wsink, wk, wv], dim=0).contiguous()
        self.wo_weight = weights[Inkling2W.wo].contiguous()
        self.q_scale = weights[Inkling2W.q_scale].contiguous()
        self.r_scale = weights[Inkling2W.r_scale].contiguous()
        self.rel_logits_proj = weights[Inkling2W.rel_logits_proj].contiguous()
        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)

        if self.is_local:
            self.k_sconv_weight = weights[Inkling2W.k_sconv_weight].contiguous()
            self.v_sconv_weight = weights[Inkling2W.v_sconv_weight].contiguous()
            self.k_weight_proj: Optional[torch.Tensor] = None
            self.v_weight_proj: Optional[torch.Tensor] = None
        else:
            self.k_sconv_weight = weights[Inkling2W.k_sconv_static_w].contiguous()
            self.v_sconv_weight = weights[Inkling2W.v_sconv_static_w].contiguous()
            self.k_weight_proj = weights[Inkling2W.k_sconv_weight_proj].contiguous()
            self.v_weight_proj = weights[Inkling2W.v_sconv_weight_proj].contiguous()

    def _project(
        self, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor
    ) -> list[torch.Tensor]:
        if x_k is x_q and x_v is x_q:
            projected = F.linear(x_q, self.qkvr_weight)
            return list(projected.split(self.split_sizes, dim=-1))
        q_side = self.q_side_size
        kv_size = self.split_sizes[4]
        k_end = q_side + kv_size
        q_proj = F.linear(x_q, self.qkvr_weight[:q_side])
        k = F.linear(x_k, self.qkvr_weight[q_side:k_end])
        v = F.linear(x_v, self.qkvr_weight[k_end : k_end + kv_size])
        return [*q_proj.split(self.split_sizes[:4], dim=-1), k, v]

    def _dynamic_taps(
        self, x: torch.Tensor, weight_proj: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if weight_proj is None:
            return None
        if weight_proj.shape[1] >= 2560 and weight_proj.shape[0] not in (1, 2, 4):
            return linear_k_groups(x.contiguous(), weight_proj, x.dtype)
        return F.linear(x, weight_proj)

    def forward(
        self,
        inputs: Sequence[torch.Tensor],
        tau: Optional[torch.Tensor],
        batch_meta: Inkling2BatchMetadata,
        kv_cache_tensor: Optional[torch.Tensor],
        kv_group_meta: Optional[Inkling2CacheGroupMeta],
        conv_cache_tensor: Optional[torch.Tensor],
        conv_group_meta: Optional[Inkling2CacheGroupMeta],
        k_cache_offset: int,
        v_cache_offset: int,
    ) -> torch.Tensor:
        if len(inputs) == 1:
            x_q = x_k = x_v = inputs[0]
        else:
            x_q, x_k, x_v = inputs[0], inputs[1], inputs[2]

        q, r, gate, sinks, k, v = self._project(x_q, x_k, x_v)
        num_tokens = q.shape[0]
        output = torch.zeros_like(gate)

        if (
            num_tokens > 0
            and kv_cache_tensor is not None
            and kv_group_meta is not None
            and conv_cache_tensor is not None
            and conv_group_meta is not None
        ):
            # FULL MHA groups arrive as 5D [num_blocks, 2, local_kv_heads, page_size, head_dim];
            # SWA / hybrid MHA groups arrive as packed 2D [num_blocks, stride_elems].
            if kv_cache_tensor.dim() == 2:
                kv_5d = reshape_paged_kv_cache(
                    kv_cache_tensor,
                    self.num_kv_heads,
                    kv_group_meta.page_size,
                    self.head_dim,
                )
            else:
                kv_5d = kv_cache_tensor
            # Zero-copy view to [num_blocks, page_size, local_kv_heads, head_dim]
            key_cache = kv_5d[:, 0].transpose(1, 2)
            value_cache = kv_5d[:, 1].transpose(1, 2)
            conv_view = conv_cache_tensor.view(
                conv_cache_tensor.shape[0], conv_group_meta.page_size, -1
            )

            q_3d = q.view(num_tokens, self.num_heads, self.head_dim)
            r_3d = r.view(num_tokens, self.num_heads, self.d_rel)
            clipped_q = q_3d.new_empty(q_3d.shape)
            rel_logits = q_3d.new_empty(
                (num_tokens + 128, self.num_heads, self.rel_extent + 256)
            )
            layer_tau = None if self.is_local else tau

            attention_prologue(
                q_3d,
                r_3d,
                k,
                v,
                self.q_scale,
                self.r_scale,
                layer_tau,
                self.rel_proj_shifted,
                self.k_sconv_weight,
                self.v_sconv_weight,
                self._dynamic_taps(x_k, self.k_weight_proj),
                self._dynamic_taps(x_v, self.v_weight_proj),
                conv_view,
                k_cache_offset,
                v_cache_offset,
                batch_meta.positions,
                conv_group_meta.block_table,
                batch_meta.seq_idx,
                conv_group_meta.slot_mapping,
                batch_meta.query_start,
                key_cache,
                value_cache,
                kv_group_meta.slot_mapping,
                clipped_q,
                rel_logits,
                batch_meta.cu_seqlens_q,
                batch_meta.seq_lens,
                clip_threshold=self.qk_clip,
                rel_threshold=self.rel_clip,
                norm_eps=self.eps,
            )

            num_splits = (
                1
                if batch_meta.is_prefill
                else plan_decode_splits(
                    self.is_local,
                    batch_meta.num_reqs,
                    batch_meta.max_query_len,
                    self.num_heads,
                    self.num_kv_heads,
                    self.rel_extent,
                )
            )
            rel_paged_attention(
                clipped_q,
                key_cache,
                value_cache,
                rel_logits,
                gate,
                sinks,
                output,
                block_table=kv_group_meta.block_table,
                cache_seqlens=batch_meta.seq_lens,
                cu_seqlens_q=batch_meta.cu_seqlens_q,
                max_query_len=batch_meta.max_query_len,
                softmax_scale=self.scaling,
                window=self.sliding_window if self.is_local else 0,
                num_splits=num_splits,
            )

        out = F.linear(output, self.wo_weight)
        return _tp_all_reduce(out, self.tp_size)
