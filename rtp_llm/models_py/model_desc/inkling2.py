"""Inkling2 / Inkling2 Mini integration into RTP-LLM's ``GptModelBase`` framework."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2.config import Inkling2TextConfig
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.base.common.embedding import Embedding, EmbeddingTorch
from rtp_llm.models_py.modules.inkling2.decoder import Inkling2Backbone
from rtp_llm.models_py.modules.inkling2.metadata import build_inkling2_metadata
from rtp_llm.models_py.modules.inkling2.ops.norm import rms_norm
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


class Inkling2GptModel(GptModelBase):
    """Python model runner for ``Inkling2`` and ``Inkling2Loop`` (Inkling 2 Mini)."""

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
        text_cfg: Inkling2TextConfig = config.inkling2_text_config
        self.text_config = text_cfg
        self.tp_size = parallelism_config.get_attn_tp_size()
        self.tp_rank = parallelism_config.tp_rank

        embed_w = weights.get_global_weight(W.embedding)
        if self.tp_size > 1:
            self.embed_tokens: torch.nn.Module = Embedding(
                config, parallelism_config, embed_w
            )
        else:
            self.embed_tokens = EmbeddingTorch(embed_w)

        layer_formats = dict(getattr(config, "inkling2_layer_expert_formats", None) or {})
        self.backbone = Inkling2Backbone(
            text_cfg,
            global_weights=weights.global_weights,
            layer_weights=weights.weights,
            layer_expert_formats=layer_formats,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        # Inkling2 runs its own Triton relative-bias paged attention.
        return None

    def _embed_and_inject_mm(self, inputs: PyModelInputs) -> torch.Tensor:
        input_ids = inputs.input_ids
        embeds = self.embed_tokens(input_ids.long() if isinstance(self.embed_tokens, EmbeddingTorch) else input_ids)
        # Inkling2 normalizes raw token embeddings with embed_norm before
        # splicing vision embeddings (vision embeddings bypass embed_norm).
        embeds = rms_norm(
            embeds, self.backbone.embed_norm_weight, self.text_config.rms_norm_eps
        )
        mm_inputs = getattr(inputs, "multimodal_inputs", None)
        features = (
            getattr(mm_inputs, "multimodal_features", None)
            if mm_inputs is not None
            else None
        )
        if not features:
            return embeds
        locs = getattr(mm_inputs, "mm_features_locs", None)
        if locs is None or locs.numel() == 0:
            return embeds
        locs_list = locs.detach().cpu().tolist()
        total = embeds.shape[0]
        embeds = embeds.clone()
        for feat, loc in zip(features, locs_list):
            if loc < 0 or loc >= total:
                continue
            length = min(int(feat.shape[0]), total - loc)
            if length > 0:
                embeds[loc : loc + length].copy_(
                    feat[:length].to(device=embeds.device, dtype=embeds.dtype)
                )
        return embeds

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute FP32 logits with Inkling2 softcapping and unpadded vocab slicing."""
        lm_head_w = self.weight.get_global_weight(W.lm_head)
        logits = F.linear(
            hidden_states.to(lm_head_w.dtype), lm_head_w
        ).to(torch.float32)
        if self.tp_size > 1:
            from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

            gathered = all_gather(logits.contiguous(), group=Group.TP)
            logits = (
                gathered.reshape(self.tp_size, hidden_states.shape[0], -1)
                .transpose(0, 1)
                .contiguous()
                .reshape(hidden_states.shape[0], -1)
            )
        softcap = self.text_config.final_logit_softcapping
        if softcap is not None and softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        if self.text_config.unpadded_vocab_size < logits.shape[-1]:
            logits = logits[:, : self.text_config.unpadded_vocab_size]
        return logits

    @torch.inference_mode()
    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        device = inputs.input_ids.device
        inputs_embeds = self._embed_and_inject_mm(inputs)
        batch_meta = build_inkling2_metadata(inputs, self.kv_cache, device)

        aux_layers = tuple(self._mtp_aux_capture_layer_ids)
        hidden, aux_list = self.backbone(
            inputs_embeds,
            batch_meta,
            kv_cache=self.kv_cache,
            aux_hidden_state_layers=aux_layers,
        )
        outputs = PyModelOutputs(hidden_states=hidden)
        if aux_list:
            packed = torch.cat(aux_list, dim=-1)
            self._mtp_target_hidden_states = packed
            outputs.mtp_target_hidden_states = packed
        return outputs


__all__ = ["Inkling2GptModel"]
