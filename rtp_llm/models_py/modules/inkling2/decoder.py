"""Inkling2 and Inkling2 Mini (looped) decoder layer and transformer backbone."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import torch
from torch import nn

from rtp_llm.models.inkling2.config import Inkling2TextConfig
from rtp_llm.models.inkling2.kv_cache import conv_cache_tag, kv_cache_tag
from rtp_llm.models.inkling2.weight import Inkling2W
from rtp_llm.models_py.modules.inkling2.attention import Inkling2Attention
from rtp_llm.models_py.modules.inkling2.metadata import (
    Inkling2BatchMetadata,
    Inkling2CacheGroupMeta,
)
from rtp_llm.models_py.modules.inkling2.moe import Inkling2MoE
from rtp_llm.models_py.modules.inkling2.ops.attention import compute_log_scaling_tau
from rtp_llm.models_py.modules.inkling2.ops.attn_res import attn_res
from rtp_llm.models_py.modules.inkling2.ops.loop import blend_rms_norm, pair_rms_norm
from rtp_llm.models_py.modules.inkling2.ops.norm import rms_norm
from rtp_llm.models_py.modules.inkling2.ops.sconv import short_conv


class Inkling2DecoderLayer(nn.Module):
    """Single Inkling2 decoder layer (optionally a loop core layer with controllers)."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        layer_id: int,
        weights: Dict[str, torch.Tensor],
        expert_format: str,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.is_local = config.is_local_layer(layer_id)
        self.num_attn_inputs = 1 if self.is_local else 3
        self.eps = config.rms_norm_eps

        self.attn = Inkling2Attention(config, layer_id, weights, tp_size=tp_size)
        self.mlp = Inkling2MoE(
            config, weights, expert_format=expert_format, tp_rank=tp_rank, tp_size=tp_size
        )

        self.attn_norm_weight = weights[Inkling2W.attn_norm].contiguous()
        self.mlp_norm_weight = weights[Inkling2W.mlp_norm].contiguous()
        self.attn_res_attn_query: Optional[torch.Tensor] = (
            weights[Inkling2W.attn_res_attn_query].contiguous()
            if Inkling2W.attn_res_attn_query in weights
            else None
        )
        self.attn_res_mlp_query = weights[Inkling2W.attn_res_mlp_query].contiguous()
        self.attn_sconv_weight = weights[Inkling2W.attn_sconv_weight].contiguous()
        self.mlp_sconv_weight = weights[Inkling2W.mlp_sconv_weight].contiguous()

        # Loop core message controllers stacked over (attn, k, v, mlp)
        self.controller_down: Optional[torch.Tensor] = (
            weights[Inkling2W.controller_down].contiguous()
            if Inkling2W.controller_down in weights
            else None
        )
        self.controller_gain_forget: Optional[torch.Tensor] = (
            weights[Inkling2W.controller_gain_forget].contiguous()
            if Inkling2W.controller_gain_forget in weights
            else None
        )

    def blend(
        self,
        streams: slice,
        dest: torch.Tensor,
        message: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Blend loop `message` into fp32 `dest` and apply RMSNorm -> bf16 `(S, T, D)`."""
        assert self.controller_down is not None and self.controller_gain_forget is not None
        pair = pair_rms_norm(dest, message)
        down = self.controller_down[streams]
        up = self.controller_gain_forget[streams]
        hidden = torch.bmm(pair, down.transpose(1, 2))
        gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
        return blend_rms_norm(dest, message, gain_forget, norm_weight, self.eps)


class Inkling2Backbone(nn.Module):
    """Full Inkling2 / Inkling2 Mini transformer backbone (prelude -> looped core -> coda)."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        global_weights: Dict[str, torch.Tensor],
        layer_weights: Sequence[Dict[str, torch.Tensor]],
        layer_expert_formats: Dict[int, str],
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.block_size = config.n_layers_per_attn_res_block
        self.normalize_values = config.attn_res_normalize_values
        self.eps = config.rms_norm_eps
        self.loop_core = config.loop_core_layers

        full_kv = config.num_key_value_heads * config.head_dim
        swa_kv = config.swa_num_key_value_heads * config.swa_head_dim
        max_kv = max(full_kv, swa_kv)
        self.k_cache_offset = 0
        self.v_cache_offset = max_kv
        self.attn_cache_offset = 2 * max_kv
        self.mlp_cache_offset = 2 * max_kv + config.hidden_size

        self.embed_norm_weight = global_weights[Inkling2W.embed_norm].contiguous()
        self.final_norm_weight = (
            global_weights[Inkling2W.final_norm].reshape(1, -1).contiguous()
        )
        self.output_query = global_weights[Inkling2W.attn_res_output_query].contiguous()

        self.layers = nn.ModuleList(
            [
                Inkling2DecoderLayer(
                    config,
                    layer_id=i,
                    weights=layer_weights[i],
                    expert_format=layer_expert_formats.get(i, "bfloat16"),
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                )
                for i in range(config.num_hidden_layers)
            ]
        )

        self.message_queries: Optional[torch.Tensor] = None
        if config.is_looped:
            raw_q = global_weights[Inkling2W.loop_cross_pass_queries].view(
                -1, 2, config.hidden_size
            )
            raw_kv = global_weights[Inkling2W.loop_cross_pass_kv_queries].view(
                -1, 2, config.hidden_size
            )
            # Stream order: (attn, k, v, mlp) = (q[0], kv[0], kv[1], q[1])
            stacked = torch.stack(
                (raw_q[:, 0], raw_kv[:, 0], raw_kv[:, 1], raw_q[:, 1]), dim=1
            )
            self.message_queries = (stacked.float() * (config.hidden_size**-0.5)).contiguous()

    def _max_blocks(self) -> int:
        if not self.config.is_looped:
            return -(-len(self.layers) // self.block_size)
        num_blocks = max_blocks = 0
        core = self.loop_core
        for i in [*range(core.start), *core, *range(core.stop, len(self.layers))]:
            num_blocks += int(i % self.block_size == 0)
            max_blocks = max(max_blocks, num_blocks)
        return max_blocks

    def _log_scaling_tau(self, positions: torch.Tensor) -> Optional[torch.Tensor]:
        if self.config.log_scaling_n_floor is None:
            return None
        return compute_log_scaling_tau(
            positions,
            self.config.log_scaling_n_floor,
            self.config.log_scaling_alpha,
        )

    def _layer_cache_views(
        self,
        kv_cache: Any,
        batch_meta: Inkling2BatchMetadata,
        layer_id: int,
        is_local: bool,
        pass_idx: int,
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[Inkling2CacheGroupMeta],
        Optional[torch.Tensor],
        Optional[Inkling2CacheGroupMeta],
    ]:
        if kv_cache is None:
            return None, None, None, None
        kv_pass = 0 if self.config.loop_share_cache else pass_idx
        kv_tag = kv_cache_tag(is_local, kv_pass)
        c_tag = conv_cache_tag(pass_idx)
        kv_layer = kv_cache.get_layer_cache(layer_id, kv_tag)
        conv_layer = kv_cache.get_layer_cache(layer_id, c_tag)
        kv_meta = batch_meta.groups.get(kv_tag)
        conv_meta = batch_meta.groups.get(c_tag)
        if batch_meta.num_tokens > 0 and (kv_meta is None or conv_meta is None):
            raise KeyError(
                f"Inkling2 layer {layer_id} pass {pass_idx} missing attention metadata for "
                f"kv_tag={kv_tag!r} or conv_tag={c_tag!r}; available={sorted(batch_meta.groups)}"
            )
        return (
            kv_layer.kv_cache_base,
            kv_meta,
            conv_layer.kv_cache_base,
            conv_meta,
        )

    def _run_sconv(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_cache_tensor: Optional[torch.Tensor],
        conv_group_meta: Optional[Inkling2CacheGroupMeta],
        batch_meta: Inkling2BatchMetadata,
        stream_offset: int,
        addend: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if conv_cache_tensor is None or conv_group_meta is None:
            if addend is not None:
                acc = addend.float() if residual is None else residual.float() + addend.float()
                res = (acc + x.to(addend.dtype).float()).to(addend.dtype)
                return res if out is None else out.copy_(res)
            return x if out is None else out.copy_(x)
        conv_view = conv_cache_tensor.view(
            conv_cache_tensor.shape[0], conv_group_meta.page_size, -1
        )
        return short_conv(
            x,
            weight,
            conv_view,
            batch_meta.positions,
            conv_group_meta.block_table,
            batch_meta.seq_idx,
            conv_group_meta.slot_mapping,
            batch_meta.query_start,
            stream_offset,
            addend=addend,
            residual=residual,
            out=out,
        )

    def _build_visits(self) -> list[tuple[int, int]]:
        num_layers = len(self.layers)
        if not self.config.is_looped:
            return [(i, 0) for i in range(num_layers)]
        core = self.loop_core
        num_passes = self.config.num_loop_passes
        visits = [(i, 0) for i in range(core.start)]
        visits += [(i, p) for p in range(num_passes) for i in core]
        visits += [(i, 0) for i in range(core.stop, num_layers)]
        return visits

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        batch_meta: Inkling2BatchMetadata,
        kv_cache: Any = None,
        aux_hidden_state_layers: Sequence[int] = (),
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        num_tokens, hidden = inputs_embeds.shape
        stack = inputs_embeds.new_empty((self._max_blocks() + 1, num_tokens, hidden))
        stack[0].copy_(inputs_embeds)
        tau = self._log_scaling_tau(batch_meta.positions)

        visits = self._build_visits()
        core = self.loop_core
        aux_set = set(aux_hidden_state_layers)
        aux_hidden_states: list[torch.Tensor] = []

        num_blocks = 0
        inputs: Optional[torch.Tensor] = None
        bank: Optional[torch.Tensor] = None
        prelude_blocks: Optional[int] = None
        prelude_partial: Optional[torch.Tensor] = None
        prelude_dests: Optional[torch.Tensor] = None
        out: Optional[torch.Tensor] = None

        for visit, (layer_id, pass_idx) in enumerate(visits):
            layer: Inkling2DecoderLayer = self.layers[layer_id]
            looped = pass_idx > 0

            if self.config.is_looped and layer_id == core.start:
                if not looped:
                    prelude_blocks = num_blocks
                    prelude_partial = stack[num_blocks].clone()
                else:
                    assert prelude_blocks is not None and prelude_partial is not None
                    bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()
                    num_blocks = prelude_blocks
                    stack[num_blocks].copy_(prelude_partial)
                    if prelude_dests is None:
                        assert layer.attn_res_attn_query is not None
                        prelude_dests = attn_res(
                            stack[:num_blocks],
                            prelude_partial,
                            None,
                            layer.attn_res_attn_query,
                            None,
                            0.0,
                            self.normalize_values,
                        )
                    inputs = prelude_dests

            partial = stack[num_blocks]
            if visit in aux_set:
                aux_hidden_states.append(partial.clone())

            messages: Optional[torch.Tensor] = None
            if looped:
                assert bank is not None and inputs is not None and self.message_queries is not None
                messages = attn_res(
                    bank[:-1],
                    bank[-1],
                    None,
                    self.message_queries[layer_id - core.start],
                    None,
                    0.0,
                    True,
                )
                dests = inputs
                norm_weight = layer.attn_norm_weight
                if layer.is_local:
                    dests = dests.expand(3, -1, -1)
                    norm_weight = norm_weight.expand(3, -1)
                attn_inputs: Sequence[torch.Tensor] = layer.blend(
                    slice(0, 3), dests, messages[:3], norm_weight
                )
            elif inputs is None:
                if num_blocks == 0:
                    attn_inputs = [
                        rms_norm(partial, layer.attn_norm_weight[j], self.eps, torch.bfloat16)
                        for j in range(layer.num_attn_inputs)
                    ]
                else:
                    assert layer.attn_res_attn_query is not None
                    attn_inputs = attn_res(
                        stack[:num_blocks],
                        partial,
                        None,
                        layer.attn_res_attn_query,
                        layer.attn_norm_weight,
                        self.eps,
                        self.normalize_values,
                    )
            else:
                attn_inputs = inputs

            kv_t, kv_m, conv_t, conv_m = self._layer_cache_views(
                kv_cache, batch_meta, layer_id, layer.is_local, pass_idx
            )

            attn_reduced = layer.attn(
                attn_inputs,
                tau,
                batch_meta,
                kv_t,
                kv_m,
                conv_t,
                conv_m,
                self.k_cache_offset,
                self.v_cache_offset,
            )
            attn_out = self._run_sconv(
                attn_reduced,
                layer.attn_sconv_weight,
                conv_t,
                conv_m,
                batch_meta,
                self.attn_cache_offset,
            )

            first = layer_id % self.block_size == 0
            mlp_norm_w = None if messages is not None else layer.mlp_norm_weight
            if first:
                mlp_in = attn_res(
                    stack[: num_blocks + 1],
                    attn_out,
                    None,
                    layer.attn_res_mlp_query,
                    mlp_norm_w,
                    self.eps,
                    self.normalize_values,
                )
            else:
                mlp_in = attn_res(
                    stack[:num_blocks],
                    partial,
                    attn_out,
                    layer.attn_res_mlp_query,
                    mlp_norm_w,
                    self.eps,
                    self.normalize_values,
                )
            if messages is not None:
                mlp_in = layer.blend(
                    slice(3, 4), mlp_in, messages[3:], layer.mlp_norm_weight
                )

            residual = None if first else partial
            if residual is None:
                num_blocks += 1

            moe_out = layer.mlp(mlp_in[0])
            self._run_sconv(
                moe_out,
                layer.mlp_sconv_weight,
                conv_t,
                conv_m,
                batch_meta,
                self.mlp_cache_offset,
                addend=attn_out,
                residual=residual,
                out=stack[num_blocks],
            )

            if visit + 1 == len(visits):
                out = attn_res(
                    stack[:num_blocks],
                    stack[num_blocks],
                    None,
                    self.output_query,
                    self.final_norm_weight,
                    self.eps,
                    self.normalize_values,
                )[0]
                inputs = None
            else:
                next_i, next_pass = visits[visit + 1]
                if self.config.is_looped and next_i == core.start and next_pass > 0:
                    inputs = None
                else:
                    next_layer: Inkling2DecoderLayer = self.layers[next_i]
                    assert next_layer.attn_res_attn_query is not None
                    next_norm = None if next_pass > 0 else next_layer.attn_norm_weight
                    inputs = attn_res(
                        stack[:num_blocks],
                        stack[num_blocks],
                        None,
                        next_layer.attn_res_attn_query,
                        next_norm,
                        self.eps,
                        self.normalize_values,
                    )

        assert out is not None
        if len(visits) in aux_set:
            aux_hidden_states.append(out.clone())
        return out, aux_hidden_states
