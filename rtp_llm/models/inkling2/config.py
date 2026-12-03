"""Inkling2 and Inkling2 Mini (looped) configuration and quantization metadata."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

INKLING2_ARCHITECTURE = "Inkling2ForConditionalGeneration"
INKLING2_LOOP_ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
INKLING2_DSPARK_ARCHITECTURE = "Inkling2DSparkModel"
INKLING2_ARCHITECTURES = frozenset({INKLING2_ARCHITECTURE, INKLING2_LOOP_ARCHITECTURE})

_SUPPORTED_COMPUTE_DTYPES = frozenset({"float32", "bfloat16", "mxfp8", "nvfp4"})


@dataclass
class Inkling2TextConfig:
    """Text backbone configuration for Inkling2 and Inkling2 Mini."""

    vocab_size: int = 201024
    unpadded_vocab_size: Optional[int] = None
    hidden_size: int = 4608
    num_hidden_layers: int = 48
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: Optional[int] = None
    swa_num_key_value_heads: Optional[int] = None
    swa_head_dim: Optional[int] = None
    d_rel: int = 16
    rel_extent: int = 1024
    local_layer_ids: list[int] = field(default_factory=list)
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    rms_norm_eps: float = 1e-6
    model_max_length: int = 1048576
    log_scaling_n_floor: Optional[int] = 128000
    log_scaling_alpha: float = 0.1
    pre_norm_pre_affine: bool = False
    final_norm_pre_affine: bool = False
    use_value_norm_no_gamma: bool = True
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    n_layers_per_attn_res_block: int = 6
    attn_res_normalize_values: bool = True
    final_logit_softcapping: Optional[float] = 30.0
    n_routed_experts: int = 384
    num_experts_per_tok: int = 8
    n_shared_experts: int = 0
    intermediate_size: int = 2304
    mlp_gate_softcap: float = 0.0
    mlp_up_softcap: float = 0.0
    route_scale: float = 8.0
    use_gate_bias: bool = True
    loop_config: Optional[dict[str, Any]] = None
    loop_num_passes: Optional[int] = None
    loop_share_cache: bool = False
    tie_word_embeddings: bool = False
    torch_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.pre_norm_pre_affine or self.final_norm_pre_affine:
            raise ValueError("Inkling2 pre-affine norms are not supported")
        if not self.use_value_norm_no_gamma:
            raise ValueError("Inkling2 requires use_value_norm_no_gamma=True")
        if not self.use_gate_bias:
            raise ValueError("Inkling2 requires use_gate_bias=True")
        if self.n_shared_experts != 0:
            raise ValueError(
                f"Inkling2 requires n_shared_experts=0, got {self.n_shared_experts}"
            )

        self.padded_vocab_size = int(self.vocab_size)
        self.vocab_size = int(self.unpadded_vocab_size or self.padded_vocab_size)
        self.unpadded_vocab_size = self.vocab_size
        self.swa_num_attention_heads = int(
            self.swa_num_attention_heads or self.num_attention_heads
        )
        self.swa_num_key_value_heads = int(
            self.swa_num_key_value_heads or self.num_key_value_heads
        )
        self.swa_head_dim = int(self.swa_head_dim or self.head_dim)
        self.local_layer_ids = [int(i) for i in (self.local_layer_ids or [])]
        self.max_position_embeddings = int(self.model_max_length)

        if self.loop_config is not None:
            self._validate_loop_config(self.loop_config)
            self.check_loop_options()

    def _validate_loop_config(self, loop_config: Mapping[str, Any]) -> None:
        int_fields = {"core_start", "core_end", "num_passes", "gate_rank"}
        if (
            set(loop_config.keys()) != int_fields | {"is_varloop"}
            or any(type(loop_config[name]) is not int for name in int_fields)
            or type(loop_config["is_varloop"]) is not bool
        ):
            raise ValueError(
                f"loop_config requires integer fields {sorted(int_fields)} "
                "and a boolean is_varloop"
            )
        start, end = loop_config["core_start"], loop_config["core_end"]
        if not 0 < start < end <= self.num_hidden_layers:
            raise ValueError("loop_config core layers are out of range")
        if loop_config["gate_rank"] < 1:
            raise ValueError("loop_config gate_rank must be >= 1")
        if not self.attn_res_normalize_values:
            raise ValueError(
                "Loop K/V messages require attn_res_normalize_values=True"
            )

    def check_loop_options(self) -> None:
        loop = self.loop_config
        varloop = loop is not None and bool(loop["is_varloop"])
        if (self.loop_num_passes is not None or self.loop_share_cache) and not varloop:
            raise ValueError(
                "loop_num_passes and loop_share_cache need a checkpoint with "
                "loop_config.is_varloop=true"
            )
        if loop is not None and self.num_loop_passes < (1 if varloop else 2):
            raise ValueError(
                f"This loop checkpoint needs at least {1 if varloop else 2} passes, "
                f"got {self.num_loop_passes}"
            )

    @property
    def is_looped(self) -> bool:
        return self.loop_config is not None

    @property
    def loop_core_layers(self) -> range:
        loop = self.loop_config
        return range(0) if loop is None else range(loop["core_start"], loop["core_end"])

    @property
    def num_loop_passes(self) -> int:
        if self.loop_config is None:
            return 1
        if self.loop_num_passes is not None:
            return int(self.loop_num_passes)
        return int(self.loop_config["num_passes"])

    @property
    def num_layer_visits(self) -> int:
        extra_passes = self.num_loop_passes - 1
        return self.num_hidden_layers + extra_passes * len(self.loop_core_layers)

    def layer_visit_ids(self, layer_id: int) -> list[int]:
        core, passes = self.loop_core_layers, self.num_loop_passes
        if not core or layer_id < core.start:
            return [layer_id]
        if layer_id >= core.stop:
            return [layer_id + (passes - 1) * len(core)]
        return [layer_id + p * len(core) for p in range(passes)]

    def is_local_layer(self, layer_id: int) -> bool:
        return layer_id in self.local_layer_ids

    def layer_num_passes(self, layer_id: int) -> int:
        return self.num_loop_passes if layer_id in self.loop_core_layers else 1

    def layer_num_kv_caches(self, layer_id: int) -> int:
        if self.loop_share_cache:
            return 1
        return self.layer_num_passes(layer_id)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Inkling2TextConfig":
        if "n_layers_per_attnres_block" in raw:
            raise ValueError(
                "n_layers_per_attnres_block was renamed to n_layers_per_attn_res_block"
            )
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in known}
        if "dtype" in raw and "torch_dtype" not in filtered:
            filtered["torch_dtype"] = raw["dtype"]
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.padded_vocab_size,
            "unpadded_vocab_size": self.unpadded_vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "swa_num_attention_heads": self.swa_num_attention_heads,
            "swa_num_key_value_heads": self.swa_num_key_value_heads,
            "swa_head_dim": self.swa_head_dim,
            "d_rel": self.d_rel,
            "rel_extent": self.rel_extent,
            "local_layer_ids": list(self.local_layer_ids),
            "sliding_window_size": self.sliding_window_size,
            "sconv_kernel_size": self.sconv_kernel_size,
            "rms_norm_eps": self.rms_norm_eps,
            "model_max_length": self.model_max_length,
            "log_scaling_n_floor": self.log_scaling_n_floor,
            "log_scaling_alpha": self.log_scaling_alpha,
            "use_value_norm_no_gamma": self.use_value_norm_no_gamma,
            "qk_l2_clip_threshold": self.qk_l2_clip_threshold,
            "rel_l2_clip_threshold": self.rel_l2_clip_threshold,
            "n_layers_per_attn_res_block": self.n_layers_per_attn_res_block,
            "attn_res_normalize_values": self.attn_res_normalize_values,
            "final_logit_softcapping": self.final_logit_softcapping,
            "n_routed_experts": self.n_routed_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "n_shared_experts": self.n_shared_experts,
            "intermediate_size": self.intermediate_size,
            "mlp_gate_softcap": self.mlp_gate_softcap,
            "mlp_up_softcap": self.mlp_up_softcap,
            "route_scale": self.route_scale,
            "use_gate_bias": self.use_gate_bias,
            "loop_config": dict(self.loop_config) if self.loop_config else None,
            "loop_num_passes": self.loop_num_passes,
            "loop_share_cache": self.loop_share_cache,
            "tie_word_embeddings": self.tie_word_embeddings,
            "torch_dtype": self.torch_dtype,
        }


@dataclass
class Inkling2VisionConfig:
    """PE-Lang-style ViT configuration for Inkling2."""

    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    layer_norm_eps: float = 1e-5
    mlp_ratio: float = 4.0
    native_patch_size: int = 20
    adapter_merge_size: int = 2
    posemb_grid_size: int = 16
    projection_hidden_dim: int = 4096
    projector_bias: bool = True

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Inkling2VisionConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "layer_norm_eps": self.layer_norm_eps,
            "mlp_ratio": self.mlp_ratio,
            "native_patch_size": self.native_patch_size,
            "adapter_merge_size": self.adapter_merge_size,
            "posemb_grid_size": self.posemb_grid_size,
            "projection_hidden_dim": self.projection_hidden_dim,
            "projector_bias": self.projector_bias,
        }


@dataclass
class Inkling2DSparkConfig:
    """Bundled DSpark draft configuration parsed from `mtp_config`."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    max_position_embeddings: int = 1048576
    local_layer_ids: list[int] = field(default_factory=list)
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 64
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: list[int] = field(default_factory=list)
    vocab_size: int = 201024
    padded_vocab_size: int = 201024
    final_logit_softcapping: Optional[float] = 30.0
    mask_token_id: int = 0
    q_bias: bool = False
    o_bias: bool = False

    def __post_init__(self) -> None:
        self.draft_block_size = int(self.block_size)
        self.dspark_block_size = self.draft_block_size - 1
        self.sample_from_anchor = False
        self.is_causal = False
        self.local_layer_ids = [int(i) for i in (self.local_layer_ids or [])]
        self.target_layer_ids = [int(i) for i in (self.target_layer_ids or [])]

    @classmethod
    def from_target(
        cls, text_config: Inkling2TextConfig, mtp_config: Mapping[str, Any]
    ) -> "Inkling2DSparkConfig":
        if not mtp_config:
            raise ValueError("The Inkling2 checkpoint has no mtp_config")
        loop = text_config.loop_config
        if loop is not None and text_config.num_loop_passes != loop["num_passes"]:
            raise ValueError(
                "Inkling2 DSpark drafts read hidden states at fixed layer visits; "
                f"serve them at the checkpoint's {loop['num_passes']} loop passes"
            )
        features = list(mtp_config.get("target_layer_ids", []))
        if (
            len(features) < 2
            or features != sorted(set(features))
            or features[-1] != text_config.num_layer_visits
        ):
            raise ValueError(
                "Inkling2 MTP target_layer_ids must be sorted target layer visits "
                "followed by num_layer_visits (the final-norm output)"
            )
        if (
            int(mtp_config["hidden_size"]) != text_config.hidden_size
            or mtp_config.get("markov_head_type") != "rnn_hidden"
            or mtp_config.get("q_bias")
            or mtp_config.get("o_bias")
        ):
            raise ValueError("Unsupported Inkling2 mtp_config")
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {
            k: v
            for k, v in mtp_config.items()
            if k in known and k not in ("torch_dtype", "dtype", "architectures")
        }
        return cls(
            **filtered,
            vocab_size=text_config.vocab_size,
            padded_vocab_size=text_config.padded_vocab_size,
            final_logit_softcapping=text_config.final_logit_softcapping,
        )


class Inkling2QuantInfo:
    """Per-layer routed-expert precision metadata from `hf_quant_config.json`."""

    def __init__(
        self,
        mxfp8_weights: Optional[set[str]] = None,
        nvfp4_weights: Optional[set[str]] = None,
        bf16_weights: Optional[set[str]] = None,
    ) -> None:
        self.mxfp8_weights: set[str] = set(mxfp8_weights or ())
        self.nvfp4_weights: set[str] = set(nvfp4_weights or ())
        self.bf16_weights: set[str] = set(bf16_weights or ())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Inkling2QuantInfo":
        mxfp8: set[str] = set()
        nvfp4: set[str] = set()
        bf16: set[str] = set()
        groups = raw.get("model", {}).get("parameter_groups", [])
        for group in groups:
            compute = group["compute_dtype"]
            if compute not in _SUPPORTED_COMPUTE_DTYPES:
                raise ValueError(f"Unsupported Inkling2 compute dtype: {compute}")
            tensors = group.get("tensors", [])
            if compute == "mxfp8":
                mxfp8.update(tensors)
            elif compute == "nvfp4":
                nvfp4.update(tensors)
            elif compute == "bfloat16":
                bf16.update(tensors)
        return cls(mxfp8_weights=mxfp8, nvfp4_weights=nvfp4, bf16_weights=bf16)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str) -> Optional["Inkling2QuantInfo"]:
        quant_path = os.path.join(ckpt_path, "hf_quant_config.json")
        if not os.path.exists(quant_path):
            return None
        with open(quant_path, "r", encoding="utf-8") as reader:
            return cls.from_dict(json.load(reader))

    def layer_expert_format(
        self, layer_id: int, default: str = "nvfp4"
    ) -> str:
        name = f"model.llm.layers.{layer_id}.mlp.experts.w13_weight"
        if name in self.mxfp8_weights:
            return "mxfp8"
        if name in self.nvfp4_weights:
            return "nvfp4"
        if name in self.bf16_weights:
            return "bfloat16"
        return default

    def is_mxfp8_layer(self, layer_id: int) -> bool:
        return self.layer_expert_format(layer_id) == "mxfp8"


def validate_inkling2_config_json(
    config_json: Mapping[str, Any], *, expect_loop: Optional[bool] = None
) -> Inkling2TextConfig:
    """Parse and validate a checkpoint's top-level `config.json`."""
    raw_text = config_json.get("text_config", config_json)
    text_config = Inkling2TextConfig.from_dict(raw_text)
    model_type = config_json.get("model_type")
    if model_type in ("inkling2", "inkling2_loop"):
        if text_config.is_looped != (model_type == "inkling2_loop"):
            raise ValueError(
                "Looped Inkling2 checkpoints use model_type inkling2_loop with a "
                "loop_config; model_type inkling2 has none"
            )
    if expect_loop is not None and text_config.is_looped != expect_loop:
        raise ValueError(
            f"Expected is_looped={expect_loop}, got loop_config={text_config.loop_config!r}"
        )
    architectures: Optional[Sequence[str]] = config_json.get("architectures")
    if architectures is not None and model_type in ("inkling2", "inkling2_loop"):
        expected_arch = (
            INKLING2_LOOP_ARCHITECTURE
            if model_type == "inkling2_loop"
            else INKLING2_ARCHITECTURE
        )
        if list(architectures) != [expected_arch]:
            raise ValueError(
                f"model_type {model_type} checkpoints use architectures "
                f"[{expected_arch!r}], got {list(architectures)!r}"
            )
    return text_config
