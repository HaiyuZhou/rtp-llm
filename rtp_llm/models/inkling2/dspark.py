"""Inkling2 DSpark speculative draft model config, weights, and registration."""

from __future__ import annotations

import json
import os
from typing import Any, List

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
)
from rtp_llm.model_loader.weight_module import CustomAtomicWeight, WeightModule
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.inkling2.config import (
    INKLING2_DSPARK_ARCHITECTURE,
    Inkling2DSparkConfig,
    validate_inkling2_config_json,
)
from rtp_llm.models.inkling2.weight import Inkling2W
from rtp_llm.ops import HybridAttentionType
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    concat_0,
    identity,
    sp_0,
    sp_1,
    sp_id,
)

DSPARK_KV_FULL_TAG = "dspark_kv_full"
DSPARK_KV_LOCAL_TAG = "dspark_kv_local"


class Inkling2DSparkW:
    """Weight key namespace for Inkling2 DSpark draft (`mtp.safetensors`)."""

    # Global draft weights
    final_norm = "inkling2_dspark.norm"
    fuse_weight = "inkling2_dspark.fuse_weight"
    mask_embed = "inkling2_dspark.mask_embed"
    markov_w1 = "inkling2_dspark.markov_head.markov_w1"
    markov_rnn_proj_w = "inkling2_dspark.markov_head.rnn_proj.weight"
    markov_rnn_proj_b = "inkling2_dspark.markov_head.rnn_proj.bias"
    markov_hidden_out_w = "inkling2_dspark.markov_head.hidden_out.weight"
    markov_hidden_out_b = "inkling2_dspark.markov_head.hidden_out.bias"
    markov_dflare_norm = "inkling2_dspark.markov_head.dflare_norm"

    # Per-layer draft weights
    input_layernorm = "inkling2_dspark.input_layernorm"
    post_attention_layernorm = "inkling2_dspark.post_attention_layernorm"
    dflare_norm = "inkling2_dspark.dflare_norm"
    q_proj = "inkling2_dspark.self_attn.q_proj"
    k_proj = "inkling2_dspark.self_attn.k_proj"
    v_proj = "inkling2_dspark.self_attn.v_proj"
    k_proj_ctx = "inkling2_dspark.self_attn.k_proj_ctx"
    v_proj_ctx = "inkling2_dspark.self_attn.v_proj_ctx"
    o_proj = "inkling2_dspark.self_attn.o_proj"
    q_norm = "inkling2_dspark.self_attn.q_norm"
    k_norm = "inkling2_dspark.self_attn.k_norm"
    k_norm_ctx = "inkling2_dspark.self_attn.k_norm_ctx"
    gate_proj = "inkling2_dspark.mlp.gate_proj"
    up_proj = "inkling2_dspark.mlp.up_proj"
    down_proj = "inkling2_dspark.mlp.down_proj"


def build_inkling2_dspark_kv_cache_spec_descs(
    draft_cfg: Inkling2DSparkConfig,
) -> List[List[object]]:
    from rtp_llm.ops import (
        CacheGroupType,
        KVCacheSpecDesc,
        KVCacheSpecType,
        TpCacheTransferMode,
    )

    full_desc = KVCacheSpecDesc()
    full_desc.tag = DSPARK_KV_FULL_TAG
    full_desc.cache_type = KVCacheSpecType.MHA
    full_desc.group_type = CacheGroupType.FULL
    full_desc.tp_transfer_mode = TpCacheTransferMode.MHA_HEADS

    local_desc = KVCacheSpecDesc()
    local_desc.tag = DSPARK_KV_LOCAL_TAG
    local_desc.cache_type = KVCacheSpecType.MHA
    local_desc.group_type = CacheGroupType.SWA
    local_desc.tp_transfer_mode = TpCacheTransferMode.MHA_HEADS

    local_set = set(draft_cfg.local_layer_ids)
    return [
        [local_desc] if i in local_set else [full_desc]
        for i in range(draft_cfg.num_hidden_layers)
    ]


class Inkling2DSparkWeight(ModelDeployWeightInfo):
    """Weight loader descriptor for Inkling2's bundled DSpark draft."""

    def _process_meta(self, meta_dicts: Any, weight_keys: List[str]) -> None:
        self._draft_cfg: Inkling2DSparkConfig = self.model_config.inkling2_dspark_config

    def _get_weight_info(self) -> ModelWeightInfo:
        cfg: Inkling2DSparkConfig = getattr(
            self, "_draft_cfg", self.model_config.inkling2_dspark_config
        )
        global_weights: List[WeightModule] = [
            CustomAtomicWeight(
                Inkling2DSparkW.final_norm,
                [CkptWeightInfo("norm.weight", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2DSparkW.fuse_weight,
                [CkptWeightInfo("fuse_weight", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.float32,
            ),
            CustomAtomicWeight(
                Inkling2DSparkW.mask_embed,
                [CkptWeightInfo("mask_embed", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2DSparkW.markov_w1,
                [CkptWeightInfo("markov_head.markov_w1.weight", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2DSparkW.markov_rnn_proj_w,
                [CkptWeightInfo("markov_head.rnn_proj.weight", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2DSparkW.markov_rnn_proj_b,
                [CkptWeightInfo("markov_head.rnn_proj.bias", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2DSparkW.markov_hidden_out_w,
                [CkptWeightInfo("markov_head.hidden_out.weight", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2DSparkW.markov_hidden_out_b,
                [CkptWeightInfo("markov_head.hidden_out.bias", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2DSparkW.markov_dflare_norm,
                [CkptWeightInfo("markov_head.dflare_norm.weight", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
        ]

        layer_weights: List[List[WeightModule]] = []
        for i in range(cfg.num_hidden_layers):
            prefix = f"layers.{i}"
            lw: List[WeightModule] = []
            for key, suffix, split in (
                (Inkling2DSparkW.input_layernorm, "input_layernorm.weight", sp_id),
                (
                    Inkling2DSparkW.post_attention_layernorm,
                    "post_attention_layernorm.weight",
                    sp_id,
                ),
                (Inkling2DSparkW.dflare_norm, "dflare_norm.weight", sp_id),
                (Inkling2DSparkW.q_proj, "self_attn.q_proj.weight", sp_0),
                (Inkling2DSparkW.k_proj, "self_attn.k_proj.weight", sp_0),
                (Inkling2DSparkW.v_proj, "self_attn.v_proj.weight", sp_0),
                (Inkling2DSparkW.k_proj_ctx, "self_attn.k_proj_ctx.weight", sp_0),
                (Inkling2DSparkW.v_proj_ctx, "self_attn.v_proj_ctx.weight", sp_0),
                (Inkling2DSparkW.o_proj, "self_attn.o_proj.weight", sp_1),
                (Inkling2DSparkW.q_norm, "self_attn.q_norm.weight", sp_id),
                (Inkling2DSparkW.k_norm, "self_attn.k_norm.weight", sp_id),
                (Inkling2DSparkW.k_norm_ctx, "self_attn.k_norm_ctx.weight", sp_id),
                (Inkling2DSparkW.gate_proj, "mlp.gate_proj.weight", sp_0),
                (Inkling2DSparkW.up_proj, "mlp.up_proj.weight", sp_0),
                (Inkling2DSparkW.down_proj, "mlp.down_proj.weight", sp_1),
            ):
                lw.append(
                    CustomAtomicWeight(
                        key,
                        [CkptWeightInfo(f"{prefix}.{suffix}", identity)],
                        identity,
                        split_func=split,
                        data_type=torch.bfloat16,
                    )
                )
            layer_weights.append(lw)
        return ModelWeightInfo(layer_weights=layer_weights, weights=global_weights)


class Inkling2DSpark(BaseModel):
    """Bundled DSpark draft model for Inkling2 / Inkling2 Mini."""

    def support_pp(self) -> bool:
        return False

    def support_cuda_graph(self) -> bool:
        return False

    @staticmethod
    def get_weight_cls():
        return Inkling2DSparkWeight

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        del target_model, draft_model_config
        return (W.embedding, Inkling2W.embed_norm, W.lm_head)

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.inkling2_dspark import Inkling2DSparkModel

        self.py_model = Inkling2DSparkModel(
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
        text_cfg = validate_inkling2_config_json(config_json)
        draft_cfg = Inkling2DSparkConfig.from_target(
            text_cfg, config_json.get("mtp_config", {})
        )

        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.model_type = "inkling2_dspark"
        config.is_mtp = True
        config.norm_type = "rmsnorm"
        config.activation_type = "SiGLU"
        config.has_post_decoder_layernorm = True
        config.has_lm_head = True

        config.vocab_size = draft_cfg.padded_vocab_size
        config.hidden_size = draft_cfg.hidden_size
        config.num_layers = draft_cfg.num_hidden_layers
        config.inter_size = draft_cfg.intermediate_size
        config.max_seq_len = draft_cfg.max_position_embeddings
        config.layernorm_eps = draft_cfg.rms_norm_eps
        config.config_dtype = "bfloat16"

        attn = config.attn_config
        attn.head_num = draft_cfg.num_attention_heads
        attn.kv_head_num = draft_cfg.num_key_value_heads
        attn.size_per_head = draft_cfg.head_dim
        attn.sliding_window = draft_cfg.sliding_window_size
        attn.is_causal = False
        attn.rope_config.dim = draft_cfg.head_dim
        attn.rope_config.base = draft_cfg.rope_theta

        config.dspark_noise_token_id = draft_cfg.mask_token_id
        config.dspark_target_layer_ids = list(draft_cfg.target_layer_ids)
        config.dspark_markov_rank = draft_cfg.markov_rank
        config.dspark_sample_from_anchor = False
        config.dspark_share_target_lm_head = True
        config.inkling2_text_config = text_cfg
        config.inkling2_dspark_config = draft_cfg

        config.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE
        ] * draft_cfg.num_hidden_layers
        config.kv_cache_spec_descs = build_inkling2_dspark_kv_cache_spec_descs(draft_cfg)
        return config


register_model("inkling2_dspark", Inkling2DSpark, [INKLING2_DSPARK_ARCHITECTURE])
