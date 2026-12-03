"""Inkling2 and Inkling2 Mini (looped) model definitions and registration."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.inkling2.config import (
    INKLING2_ARCHITECTURE,
    INKLING2_LOOP_ARCHITECTURE,
    Inkling2DSparkConfig,
    Inkling2QuantInfo,
    Inkling2TextConfig,
    Inkling2VisionConfig,
    validate_inkling2_config_json,
)
from rtp_llm.models.inkling2.kv_cache import build_inkling2_kv_cache_spec_descs
from rtp_llm.models.inkling2.weight import Inkling2Weight
from rtp_llm.ops import HybridAttentionType


class Inkling2(BaseModel):
    """Inkling2 multimodal MoE model (``Inkling2ForConditionalGeneration``)."""

    _expect_loop: Optional[bool] = False

    def support_pp(self) -> bool:
        return False

    def support_cuda_graph(self) -> bool:
        return False

    @staticmethod
    def get_weight_cls():
        return Inkling2Weight

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.inkling2 import Inkling2GptModel

        self.py_model = Inkling2GptModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config_path = os.path.join(ckpt_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as reader:
            config_json = json.load(reader)
        return cls._create_config_from_json(ckpt_path, config_json)

    @classmethod
    def _create_config_from_json(
        cls, ckpt_path: str, config_json: Dict[str, Any]
    ) -> ModelConfig:
        text_cfg: Inkling2TextConfig = validate_inkling2_config_json(
            config_json, expect_loop=cls._expect_loop
        )
        quant_info = Inkling2QuantInfo.from_checkpoint(ckpt_path)

        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.model_type = "inkling2_loop" if text_cfg.is_looped else "inkling2"
        config.norm_type = "rmsnorm"
        config.activation_type = "SiGLU"
        config.has_pre_decoder_layernorm = False
        config.has_post_decoder_layernorm = True
        config.has_lm_head = True
        config.tie_word_embeddings = bool(text_cfg.tie_word_embeddings)

        # Vocabulary & dimensions: expose unpadded vocab size so the C++ sampler
        # and LM head never score/sample padded vocabulary rows (which hold
        # non-zero weights in real Inkling2 checkpoints).
        config.vocab_size = text_cfg.unpadded_vocab_size
        config.hidden_size = text_cfg.hidden_size
        config.num_layers = text_cfg.num_hidden_layers
        config.inter_size = text_cfg.intermediate_size
        config.max_seq_len = text_cfg.model_max_length
        config.layernorm_eps = text_cfg.rms_norm_eps
        config.config_dtype = text_cfg.torch_dtype or "bfloat16"

        # Attention geometry
        attn = config.attn_config
        attn.head_num = text_cfg.num_attention_heads
        attn.kv_head_num = text_cfg.num_key_value_heads
        attn.size_per_head = text_cfg.head_dim
        attn.sliding_window = text_cfg.sliding_window_size
        attn.is_causal = True
        attn.softmax_extra_scale = 1.0

        # MoE geometry
        config.expert_num = text_cfg.n_routed_experts
        config.moe_k = text_cfg.num_experts_per_tok
        config.moe_style = 1
        config.moe_layer_index = list(range(text_cfg.num_hidden_layers))
        config.scoring_func = 1  # sigmoid
        config.routed_scaling_factor = float(text_cfg.route_scale)

        # Special tokens
        eos_id = config_json.get(
            "eos_token_id",
            config_json.get("text_config", {}).get("eos_token_id", 1),
        )
        if isinstance(eos_id, list) and eos_id:
            eos_id = eos_id[0]
        if eos_id is not None:
            config.special_tokens.eos_token_id = int(eos_id)
        bos_id = config_json.get(
            "bos_token_id",
            config_json.get("text_config", {}).get("bos_token_id", 0),
        )
        if bos_id is not None:
            config.special_tokens.bos_token_id = int(bos_id)

        # Logit softcapping (plumb into C++ ModelConfig when available)
        softcap = float(text_cfg.final_logit_softcapping or 0.0)
        if hasattr(config, "final_logit_softcapping"):
            config.final_logit_softcapping = softcap

        # Attach structured Inkling2 configs onto ModelConfig
        config.inkling2_text_config = text_cfg
        config.inkling2_quant_info = quant_info
        config.inkling2_raw_config = config_json
        config.inkling2_layer_expert_formats = {}

        # Optional vision encoder metadata
        raw_vision = config_json.get("vision_config")
        if raw_vision is not None:
            vision_cfg = Inkling2VisionConfig.from_dict(raw_vision)
            config.inkling2_vision_config = vision_cfg
            config.mm_model_config.is_multimodal = True
            config.mm_related_params.config["ckpt_path"] = ckpt_path
            config.mm_related_params.config["vision_config"] = vision_cfg.to_dict()
            config.mm_related_params.config["text_hidden_size"] = text_cfg.hidden_size
            config.mm_related_params.special_tokens.update(
                {"default_mm_token": "<|content_image|>"}
            )
        else:
            config.inkling2_vision_config = None

        # Optional bundled DSpark draft metadata
        raw_mtp = config_json.get("mtp_config")
        if raw_mtp is not None:
            config.inkling2_dspark_config = Inkling2DSparkConfig.from_target(
                text_cfg, raw_mtp
            )
        else:
            config.inkling2_dspark_config = None

        # Hybrid attention metadata + explicit per-pass KV/conv cache descriptors
        config.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE
        ] * text_cfg.num_hidden_layers
        config.kv_cache_spec_descs = build_inkling2_kv_cache_spec_descs(text_cfg)
        return config

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        text_cfg = getattr(model_config, "inkling2_text_config", None)
        if text_cfg is not None:
            text_cfg.check_loop_options()
            model_config.kv_cache_spec_descs = build_inkling2_kv_cache_spec_descs(
                text_cfg
            )


class Inkling2Loop(Inkling2):
    """Looped Inkling2 Mini model (``Inkling2LoopForConditionalGeneration``)."""

    _expect_loop: Optional[bool] = True


register_model("inkling2", Inkling2, [INKLING2_ARCHITECTURE])
register_model("inkling2_loop", Inkling2Loop, [INKLING2_LOOP_ARCHITECTURE])
