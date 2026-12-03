"""Inkling2 DSpark draft model runner (DFlare context KV + block attention + RNN Markov head)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2.config import Inkling2DSparkConfig
from rtp_llm.models.inkling2.dspark import (
    DSPARK_KV_FULL_TAG,
    DSPARK_KV_LOCAL_TAG,
    Inkling2DSparkW,
)
from rtp_llm.models.inkling2.weight import Inkling2W
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.base.common.embedding import Embedding, EmbeddingTorch
from rtp_llm.models_py.modules.inkling2.ops.attention import rel_paged_attention
from rtp_llm.models_py.modules.inkling2.ops.dspark import (
    add_softcap,
    build_rope_cos_sin_cache,
    markov_gate,
    mix_rmsnorm,
    qk_norm_rope_,
    rope_,
    silu_and_mul,
)
from rtp_llm.models_py.modules.inkling2.ops.norm import rms_norm
from rtp_llm.models_py.speculative.dspark_proposer_mixin import DSparkProposerMixin
from rtp_llm.ops import ParallelismConfig
from rtp_llm.utils.model_weight import W


def _tp_all_reduce(x: torch.Tensor, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return x
    from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

    return all_reduce(x, group=Group.TP)


def _write_paged_kv(
    kv_cache_base: torch.Tensor,
    block_table: torch.Tensor,
    req_ids: torch.Tensor,
    positions: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    page_size: int,
) -> None:
    """Write `k, v` `[T, local_kv_heads, head_dim]` into RTP-LLM MHA cache `[B, 2, H, P, D]`."""
    valid = (req_ids >= 0) & (positions >= 0)
    if not bool(valid.any()):
        return
    req = req_ids[valid].long()
    pos = positions[valid].long()
    blk = block_table[req, pos // page_size].long()
    slot = pos % page_size
    kv_cache_base[blk, 0, :, slot, :] = k[valid].to(kv_cache_base.dtype)
    kv_cache_base[blk, 1, :, slot, :] = v[valid].to(kv_cache_base.dtype)


class Inkling2DraftSelfAttention(nn.Module):
    def __init__(
        self,
        config: Inkling2DSparkConfig,
        is_local: bool,
        weights: Dict[str, torch.Tensor],
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.is_local = is_local
        self.tp_size = tp_size
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = config.num_key_value_heads // tp_size
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.eps = config.rms_norm_eps
        self.block = config.draft_block_size
        self.window = config.sliding_window_size + self.block if is_local else 0
        self.cache_tag = DSPARK_KV_LOCAL_TAG if is_local else DSPARK_KV_FULL_TAG

        self.qkv_weight = torch.cat(
            [
                weights[Inkling2DSparkW.q_proj],
                weights[Inkling2DSparkW.k_proj],
                weights[Inkling2DSparkW.v_proj],
            ],
            dim=0,
        ).contiguous()
        self.kv_ctx_weight = torch.cat(
            [weights[Inkling2DSparkW.k_proj_ctx], weights[Inkling2DSparkW.v_proj_ctx]],
            dim=0,
        ).contiguous()
        self.o_weight = weights[Inkling2DSparkW.o_proj].contiguous()
        self.q_norm_w = weights[Inkling2DSparkW.q_norm].contiguous()
        self.k_norm_w = weights[Inkling2DSparkW.k_norm].contiguous()
        self.k_norm_ctx_w = weights[Inkling2DSparkW.k_norm_ctx].contiguous()

    def store_context_kv(
        self,
        context: torch.Tensor,
        req_ids: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache_base: Optional[torch.Tensor],
        block_table: Optional[torch.Tensor],
        page_size: int,
    ) -> None:
        k, v = F.linear(context, self.kv_ctx_weight).split([self.kv_size, self.kv_size], dim=-1)
        k = rms_norm(k.reshape(-1, self.head_dim), self.k_norm_ctx_w, self.eps)
        k = k.view(-1, self.num_kv_heads, self.head_dim).contiguous()
        safe_pos = positions.clamp(min=0)
        rope_(k, safe_pos, cos_sin_cache)
        if kv_cache_base is not None and block_table is not None:
            _write_paged_kv(
                kv_cache_base,
                block_table,
                req_ids,
                positions,
                k,
                v.view(-1, self.num_kv_heads, self.head_dim),
                page_size,
            )

    def forward(
        self,
        x: torch.Tensor,
        req_ids: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache_base: Optional[torch.Tensor],
        block_table: Optional[torch.Tensor],
        cache_seqlens: Optional[torch.Tensor],
        cu_seqlens_q: Optional[torch.Tensor],
        page_size: int,
    ) -> torch.Tensor:
        qkv = F.linear(x, self.qkv_weight)
        qk_norm_rope_(
            qkv,
            positions.clamp(min=0),
            self.q_norm_w,
            self.k_norm_w,
            cos_sin_cache,
            self.num_heads,
            self.num_kv_heads,
            self.eps,
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        out = q.new_zeros((q.shape[0], self.q_size))
        if (
            kv_cache_base is not None
            and block_table is not None
            and cache_seqlens is not None
            and cu_seqlens_q is not None
        ):
            _write_paged_kv(
                kv_cache_base,
                block_table,
                req_ids,
                positions,
                k.view(-1, self.num_kv_heads, self.head_dim),
                v.view(-1, self.num_kv_heads, self.head_dim),
                page_size,
            )
            key_cache = kv_cache_base[:, 0].transpose(1, 2)
            value_cache = kv_cache_base[:, 1].transpose(1, 2)
            rel_paged_attention(
                q.view(-1, self.num_heads, self.head_dim),
                key_cache,
                value_cache,
                rel_logits=None,
                gate=None,
                sinks=None,
                output=out,
                block_table=block_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_query_len=self.block,
                softmax_scale=self.head_dim**-0.5,
                window=self.window,
                num_splits=1,
            )
        return _tp_all_reduce(F.linear(out, self.o_weight), self.tp_size)


class Inkling2DraftLayer(nn.Module):
    def __init__(
        self,
        config: Inkling2DSparkConfig,
        is_local: bool,
        weights: Dict[str, torch.Tensor],
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.eps = config.rms_norm_eps
        self.tp_size = tp_size
        self.input_ln_w = weights[Inkling2DSparkW.input_layernorm].contiguous()
        self.post_ln_w = weights[Inkling2DSparkW.post_attention_layernorm].contiguous()
        self.dflare_norm_w = weights[Inkling2DSparkW.dflare_norm].contiguous()
        self.self_attn = Inkling2DraftSelfAttention(config, is_local, weights, tp_size=tp_size)
        self.gate_up_weight = torch.cat(
            [weights[Inkling2DSparkW.gate_proj], weights[Inkling2DSparkW.up_proj]], dim=0
        ).contiguous()
        self.down_weight = weights[Inkling2DSparkW.down_proj].contiguous()

    def forward(
        self,
        x: torch.Tensor,
        req_ids: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache_base: Optional[torch.Tensor],
        block_table: Optional[torch.Tensor],
        cache_seqlens: Optional[torch.Tensor],
        cu_seqlens_q: Optional[torch.Tensor],
        page_size: int,
    ) -> torch.Tensor:
        residual = x
        normed = rms_norm(x, self.input_ln_w, self.eps)
        attn_out = self.self_attn(
            normed,
            req_ids,
            positions,
            cos_sin_cache,
            kv_cache_base,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            page_size,
        )
        x = residual + attn_out
        mlp_in = rms_norm(x, self.post_ln_w, self.eps)
        mlp_out = _tp_all_reduce(
            F.linear(silu_and_mul(F.linear(mlp_in, self.gate_up_weight)), self.down_weight),
            self.tp_size,
        )
        return x + mlp_out


class Inkling2MarkovHead(nn.Module):
    """Recurrent (`rnn_hidden`) Markov head correcting the draft's base logits."""

    def __init__(
        self,
        config: Inkling2DSparkConfig,
        global_weights: Dict[str, torch.Tensor],
    ) -> None:
        super().__init__()
        self.markov_rank = config.markov_rank
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.softcap = config.final_logit_softcapping
        self.eps = config.rms_norm_eps

        self.markov_w1 = global_weights[Inkling2DSparkW.markov_w1].contiguous()
        self.rnn_proj_w = global_weights[Inkling2DSparkW.markov_rnn_proj_w].contiguous()
        self.rnn_proj_b = global_weights[Inkling2DSparkW.markov_rnn_proj_b].contiguous()
        self.hidden_out_w = global_weights[Inkling2DSparkW.markov_hidden_out_w].contiguous()
        self.hidden_out_b = global_weights[Inkling2DSparkW.markov_hidden_out_b].contiguous()
        self.dflare_norm_w = global_weights[Inkling2DSparkW.markov_dflare_norm].contiguous()

        self.fold_weight: Optional[torch.Tensor] = None
        self.fold_bias: Optional[torch.Tensor] = None
        self.rnn_bias_f32: torch.Tensor = self.rnn_proj_b.float().contiguous()

    @torch.no_grad()
    def fold(self, lm_head_weight: torch.Tensor) -> None:
        proj = self.hidden_out_w.double()
        bias = self.hidden_out_b.double()
        num_rows = lm_head_weight.shape[0]
        self.fold_weight = lm_head_weight.new_empty((num_rows, self.markov_rank))
        self.fold_bias = lm_head_weight.new_empty((num_rows,))
        for start in range(0, num_rows, 4096):
            rows = slice(start, start + 4096)
            head = lm_head_weight[rows].double()
            self.fold_weight[rows].copy_(head @ proj)
            self.fold_bias[rows].copy_(head @ bias)

    def context(self, hidden: torch.Tensor, f_rnn: torch.Tensor) -> torch.Tensor:
        """fp32 `rnn_proj` bias + `[hidden, f_rnn]` term -> `(step, req, 3 * rank)`."""
        num_reqs, width = f_rnn.shape
        h = hidden.view(num_reqs, -1, width).transpose(0, 1)
        inputs = torch.cat([h, f_rnn.unsqueeze(0).expand_as(h)], dim=-1)
        w = self.rnn_proj_w[:, 2 * self.markov_rank :]
        out = torch.addmm(
            self.rnn_bias_f32,
            inputs.flatten(0, 1).float(),
            w.float().t(),
        )
        return out.view(h.shape[0], num_reqs, -1)

    def step(
        self, state: torch.Tensor, prev_tokens: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.fold_weight is not None and self.fold_bias is not None
        prev_emb = F.embedding(prev_tokens.long(), self.markov_w1)
        inputs = torch.cat([state, prev_emb], dim=-1)
        w = self.rnn_proj_w[:, : 2 * self.markov_rank]
        raw = torch.addmm(context, inputs.float(), w.float().t())
        new_state, latent = markov_gate(raw.contiguous(), state.contiguous())
        bias = torch.addmm(self.fold_bias, latent, self.fold_weight.t())
        return new_state, bias

    def apply_logits(self, base_logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        logits = add_softcap(base_logits, bias, self.softcap)
        if self.vocab_size < logits.shape[-1]:
            logits = logits[:, : self.vocab_size]
        return logits


class Inkling2DSparkModel(DSparkProposerMixin, GptModelBase):
    """Inkling2 DSpark draft runner implementing RTP-LLM's ``DSparkProposerMixin``."""

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        max_generate_batch_size: int,
        fmha_config: Any = None,
        py_hw_kernel_config: Any = None,
    ) -> None:
        super().__init__(
            config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        draft_cfg: Inkling2DSparkConfig = config.inkling2_dspark_config
        self.draft_config = draft_cfg
        self.tp_size = parallelism_config.get_attn_tp_size()
        self.eps = draft_cfg.rms_norm_eps

        self.init_dspark_proposer(
            width=draft_cfg.dspark_block_size,
            query_width=draft_cfg.draft_block_size,
            noise_token_id=draft_cfg.mask_token_id,
            aux_feature_dim=len(draft_cfg.target_layer_ids) * draft_cfg.hidden_size,
            hidden_dim=draft_cfg.hidden_size,
        )

        embed_w = weights.get_global_weight(W.embedding)
        self.embed_tokens: nn.Module = (
            Embedding(config, parallelism_config, embed_w)
            if self.tp_size > 1
            else EmbeddingTorch(embed_w)
        )
        self.embed_norm_w = weights.get_global_weight(Inkling2W.embed_norm).contiguous()
        self.final_norm_w = weights.get_global_weight(Inkling2DSparkW.final_norm).contiguous()
        self.mask_embed = weights.get_global_weight(Inkling2DSparkW.mask_embed).contiguous()
        fuse_w = weights.get_global_weight(Inkling2DSparkW.fuse_weight).float()
        self.fuse_alpha = torch.softmax(fuse_w, dim=-1).contiguous()

        local_set = set(draft_cfg.local_layer_ids)
        self.layers = nn.ModuleList(
            [
                Inkling2DraftLayer(
                    draft_cfg, i in local_set, weights.weights[i], tp_size=self.tp_size
                )
                for i in range(draft_cfg.num_hidden_layers)
            ]
        )
        self.markov_head = Inkling2MarkovHead(draft_cfg, weights.global_weights)
        lm_head_w = weights.global_weights.get(W.lm_head)
        if lm_head_w is not None:
            self.markov_head.fold(lm_head_w)

        max_pos = min(int(config.max_seq_len), int(draft_cfg.max_position_embeddings))
        self.cos_sin_cache = build_rope_cos_sin_cache(
            draft_cfg.head_dim,
            max_pos + draft_cfg.draft_block_size + 1,
            draft_cfg.rope_theta,
            self.mask_embed.device,
        )

    def prepare_fmha_impl(self, inputs, is_cuda_graph=False, cuda_graph_selection_mode=None):
        return None

    def mix_features(self, features: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        targets = features.view(features.shape[0], -1, self.draft_config.hidden_size)
        return mix_rmsnorm(targets, self.fuse_alpha[row], norm_w, self.eps)

    def combine_hidden_states(self, features: torch.Tensor) -> torch.Tensor:
        # Each draft layer mixes the raw target features with its own DFlare weights.
        return features

    def compute_f_rnn(self, features: torch.Tensor) -> torch.Tensor:
        return self.mix_features(features, -1, self.markov_head.dflare_norm_w)

    def _layer_cache(self, layer_id: int, tag: str, attention_inputs: Any):
        if self.kv_cache is None:
            return None, None, 64
        lc = self.kv_cache.get_layer_cache(layer_id, tag)
        attn_in = (
            attention_inputs[tag]
            if isinstance(attention_inputs, dict) and tag in attention_inputs
            else attention_inputs
        )
        bt = None
        for attr in (
            "kv_cache_kernel_block_id_device",
            "kv_cache_block_id_device",
            "kv_cache_kernel_block_id",
            "kv_cache_block_id",
        ):
            cand = getattr(attn_in, attr, None)
            if isinstance(cand, torch.Tensor) and cand.numel() > 0:
                bt = cand.to(device=self.mask_embed.device, dtype=torch.int32).contiguous()
                break
        page_size = int(getattr(lc, "seq_size_per_block", 0) or 64)
        return lc.kv_cache_base, bt, page_size

    def cuda_graph_input_hidden_size(self) -> int:
        return self._dspark_aux_feature_dim

    def commit_feature_rows(
        self,
        main_x: torch.Tensor,
        context_req_ids: torch.Tensor,
        context_positions: torch.Tensor,
        committed_ends: torch.Tensor,
        inputs: Any,
        commit_ctx: Any = None,
    ) -> None:
        del committed_ends, commit_ctx
        attention_inputs = getattr(inputs, "attention_inputs", inputs)
        for i, layer in enumerate(self.layers):
            context = self.mix_features(main_x, i, layer.dflare_norm_w)
            kv_base, bt, page_size = self._layer_cache(
                i, layer.self_attn.cache_tag, attention_inputs
            )
            layer.self_attn.store_context_kv(
                context,
                context_req_ids,
                context_positions,
                self.cos_sin_cache,
                kv_base,
                bt,
                page_size,
            )

    def embed_block(self, input_ids: torch.Tensor) -> torch.Tensor:
        block = self.draft_config.draft_block_size
        ids = input_ids.view(-1, block)
        x = self.mask_embed.expand(ids.shape[0], block, -1).clone()
        anchors = ids[:, 0].contiguous()
        anchor_emb = self.embed_tokens(
            anchors.long() if isinstance(self.embed_tokens, EmbeddingTorch) else anchors
        )
        x[:, 0] = rms_norm(anchor_emb, self.embed_norm_w, self.eps)
        return x.view(-1, self.draft_config.hidden_size)

    def forward_query_block(
        self,
        query_ids: torch.Tensor,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        inputs: Any,
        fmha_impl: Any,
    ) -> torch.Tensor:
        del fmha_impl
        batch = int(query_positions.shape[0])
        width = int(query_positions.shape[1])
        device = self.mask_embed.device
        if batch == 0:
            return torch.empty(
                (0, self.draft_config.hidden_size),
                dtype=self.mask_embed.dtype,
                device=device,
            )
        req_ids = (
            torch.arange(batch, dtype=torch.int32, device=device)
            .repeat_interleave(width)
        )
        positions = query_positions.reshape(-1).to(device=device, dtype=torch.int32)
        active = active_requests.to(device=device, dtype=torch.bool)
        live = active.repeat_interleave(width)
        req_ids = torch.where(live, req_ids, torch.full_like(req_ids, -1))
        positions = torch.where(live, positions, torch.full_like(positions, -1))

        cu_seqlens_q = (
            torch.arange(batch + 1, dtype=torch.int32, device=device) * width
        )
        cache_seqlens = torch.where(
            active,
            prefix_lengths.to(device=device, dtype=torch.int32) + width,
            torch.zeros(batch, dtype=torch.int32, device=device),
        ).contiguous()

        attention_inputs = getattr(inputs, "attention_inputs", inputs)
        x = self.embed_block(query_ids.reshape(-1))
        for i, layer in enumerate(self.layers):
            kv_base, bt, page_size = self._layer_cache(
                i, layer.self_attn.cache_tag, attention_inputs
            )
            x = layer(
                x,
                req_ids,
                positions,
                self.cos_sin_cache,
                kv_base,
                bt,
                cache_seqlens,
                cu_seqlens_q,
                page_size,
            )
        return rms_norm(x, self.final_norm_w, self.eps)

    def propose_block_hidden(
        self,
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        committed_lengths: torch.Tensor,
        attention_inputs: Any,
    ) -> torch.Tensor:
        block = self.draft_config.draft_block_size
        num_reqs = int(committed_lengths.numel())
        device = input_ids.device
        active = committed_lengths.to(device=device) > 0
        return self.forward_query_block(
            query_ids=input_ids.view(num_reqs, block),
            query_positions=positions.view(num_reqs, block),
            prefix_lengths=committed_lengths.to(device=device, dtype=torch.int32),
            active_requests=active,
            inputs=attention_inputs,
            fmha_impl=None,
        )

    @torch.inference_mode()
    def forward_commit(self, inputs: Any, fmha_impl: Any = None):
        del fmha_impl
        device = self.mask_embed.device
        if self.kv_cache is None:
            from rtp_llm.ops.compute_ops import PyModelOutputs

            return PyModelOutputs(
                torch.empty(
                    (0, self.draft_config.hidden_size),
                    dtype=self.mask_embed.dtype,
                    device=device,
                )
            )
        return self.run_commit_step(inputs, device)

    @torch.inference_mode()
    def forward_propose(self, inputs: Any, fmha_impl: Any = None):
        device = self.mask_embed.device
        if self.kv_cache is None:
            tokens = int(inputs.input_ids.numel())
            return self.dspark_empty_outputs(
                max(tokens // self._dspark_query_width, 1), device
            )
        return self.run_propose_step(inputs, fmha_impl, device)

    def forward(self, inputs: Any, fmha_impl: Any = None):
        hiddens = getattr(inputs, "input_hiddens", None)
        if isinstance(hiddens, torch.Tensor) and hiddens.numel() > 0:
            return self.forward_commit(inputs, fmha_impl)
        return self.forward_propose(inputs, fmha_impl)


__all__ = ["Inkling2DSparkModel", "Inkling2MarkovHead"]
