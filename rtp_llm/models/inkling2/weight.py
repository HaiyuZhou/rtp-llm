"""Checkpoint weight descriptors for Inkling2 and Inkling2 Mini (looped)."""

from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional

import torch

from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
)
from rtp_llm.model_loader.weight_module import CustomAtomicWeight, WeightModule
from rtp_llm.models.inkling2.config import Inkling2QuantInfo, Inkling2TextConfig
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    sp_0,
    sp_1,
    sp_id,
    sp_neg1,
)

LOOP_STREAMS = ("attn", "k", "v", "mlp")


class Inkling2W:
    """Namespace of weight keys stored inside ``ModelWeights`` for Inkling2."""

    # Global weights (embedding uses W.embedding, unembed uses W.lm_head)
    embed_norm = "inkling2.embed_norm"
    final_norm = "inkling2.final_norm"
    attn_res_output_query = "inkling2.attn_res.output_query"
    loop_cross_pass_queries = "inkling2.loop.cross_pass_queries"
    loop_cross_pass_kv_queries = "inkling2.loop.cross_pass_kv_queries"

    # Per-layer norms and AttnRes queries
    attn_norm = "inkling2.attn_norm"
    mlp_norm = "inkling2.mlp_norm"
    attn_res_attn_query = "inkling2.attn_res.attn_query"
    attn_res_mlp_query = "inkling2.attn_res.mlp_query"

    # Per-layer attention projections & parameters
    wq = "inkling2.attn.wq"
    wr = "inkling2.attn.wr"
    wgate = "inkling2.attn.wgate"
    wsink = "inkling2.attn.wsink"
    wk = "inkling2.attn.wk"
    wv = "inkling2.attn.wv"
    wo = "inkling2.attn.wo"
    q_scale = "inkling2.attn.q_scale"
    r_scale = "inkling2.attn.r_scale"
    rel_logits_proj = "inkling2.attn.rel_logits_proj"

    # Per-layer short convolutions
    k_sconv_weight = "inkling2.attn.k_sconv.weight"
    v_sconv_weight = "inkling2.attn.v_sconv.weight"
    k_sconv_static_w = "inkling2.attn.k_sconv.static_w"
    k_sconv_weight_proj = "inkling2.attn.k_sconv.weight_proj"
    v_sconv_static_w = "inkling2.attn.v_sconv.static_w"
    v_sconv_weight_proj = "inkling2.attn.v_sconv.weight_proj"
    attn_sconv_weight = "inkling2.attn_sconv.weight"
    mlp_sconv_weight = "inkling2.mlp_sconv.weight"

    # Per-layer MoE router & experts
    moe_gate_weight = "inkling2.mlp.gate.weight"
    moe_gate_bias = "inkling2.mlp.gate.bias"
    experts_w13_weight = "inkling2.mlp.experts.w13_weight"
    experts_w13_scale = "inkling2.mlp.experts.w13_weight_scale"
    experts_w13_amax = "inkling2.mlp.experts.w13_weight_amax"
    experts_w13_denom = "inkling2.mlp.experts.w13_weight_outer_scale_denominator"
    experts_w2_weight = "inkling2.mlp.experts.w2_weight"
    experts_w2_scale = "inkling2.mlp.experts.w2_weight_scale"
    experts_w2_amax = "inkling2.mlp.experts.w2_weight_amax"
    experts_w2_denom = "inkling2.mlp.experts.w2_weight_outer_scale_denominator"

    # Per-core-layer loop message controllers
    controller_down = "inkling2.loop.controller_down"
    controller_gain_forget = "inkling2.loop.controller_gain_forget"


def _stack_norm(ts: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack([t.reshape(-1) for t in ts], dim=0).contiguous()


def _scale_query(ts: List[torch.Tensor], scale: float, rows: int) -> torch.Tensor:
    return (ts[0].to(torch.float32).reshape(rows, -1) * scale).contiguous()


def _squeeze_sconv(ts: List[torch.Tensor]) -> torch.Tensor:
    t = ts[0]
    if t.dim() == 3 and t.shape[1] == 1:
        t = t.squeeze(1)
    return t.contiguous()


def _stack_controller_down(ts: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack(ts, dim=0).contiguous()


def _stack_controller_gain_forget(ts: List[torch.Tensor]) -> torch.Tensor:
    # ts has [gain_0, forget_0, gain_1, forget_1, ...]
    pairs = [torch.cat([ts[2 * i], ts[2 * i + 1]], dim=0) for i in range(len(ts) // 2)]
    return torch.stack(pairs, dim=0).contiguous()


def _slice_vocab(ts: List[torch.Tensor], vocab_size: int) -> torch.Tensor:
    t = ts[0]
    if t.shape[0] > vocab_size:
        return t[:vocab_size].contiguous()
    return t.contiguous()


def _sp_vocab_0(t: torch.Tensor, tp: int, tp_rank: int, **kwargs: Any) -> torch.Tensor:
    del kwargs
    if tp <= 1:
        return t
    rem = t.shape[0] % tp
    if rem != 0:
        pad = torch.zeros(
            (tp - rem, *t.shape[1:]), dtype=t.dtype, device=t.device
        )
        t = torch.cat([t, pad], dim=0)
    return torch.split(t, t.shape[0] // tp, dim=0)[tp_rank].contiguous()


def _detect_layer_expert_format(
    layer_id: int,
    weight_keys: List[str],
    quant_info: Optional[Inkling2QuantInfo],
) -> str:
    """Resolve a layer's expert precision format: 'nvfp4', 'mxfp8', or 'bfloat16'."""
    if quant_info is not None:
        return quant_info.layer_expert_format(layer_id, default="nvfp4")
    prefix = f"model.llm.layers.{layer_id}.mlp.experts."
    if f"{prefix}w13_weight_amax" in weight_keys:
        return "nvfp4"
    if f"{prefix}w13_weight_scale" in weight_keys:
        return "mxfp8"
    return "bfloat16"


class Inkling2Weight(ModelDeployWeightInfo):
    """Weight loader mapping for Inkling2 and Inkling2 Mini checkpoints."""

    def _process_meta(self, meta_dicts: Any, weight_keys: List[str]) -> None:
        self._text_config: Inkling2TextConfig = self.model_config.inkling2_text_config
        self._quant_info: Optional[Inkling2QuantInfo] = getattr(
            self.model_config, "inkling2_quant_info", None
        )
        key_set = set(weight_keys)
        self._layer_expert_formats: Dict[int, str] = {
            layer_id: _detect_layer_expert_format(layer_id, key_set, self._quant_info)
            for layer_id in range(self._num_layers)
        }
        # Publish resolved per-layer expert formats back onto ModelConfig so the
        # Python model constructs matching expert modules.
        self.model_config.inkling2_layer_expert_formats = dict(
            self._layer_expert_formats
        )

    def _get_weight_info(self) -> ModelWeightInfo:
        cfg: Inkling2TextConfig = getattr(
            self, "_text_config", self.model_config.inkling2_text_config
        )
        formats: Dict[int, str] = getattr(
            self,
            "_layer_expert_formats",
            {
                i: (
                    self.model_config.inkling2_quant_info.layer_expert_format(i)
                    if getattr(self.model_config, "inkling2_quant_info", None)
                    is not None
                    else "bfloat16"
                )
                for i in range(cfg.num_hidden_layers)
            },
        )
        query_scale = cfg.hidden_size**-0.5

        global_weights: List[WeightModule] = [
            CustomAtomicWeight(
                W.embedding,
                [CkptWeightInfo("model.llm.embed.weight", identity)],
                functools.partial(_slice_vocab, vocab_size=cfg.unpadded_vocab_size),
                split_func=sp_neg1,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2W.embed_norm,
                [CkptWeightInfo("model.llm.embed_norm.weight", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                W.lm_head,
                [CkptWeightInfo("model.llm.unembed.weight", identity)],
                functools.partial(_slice_vocab, vocab_size=cfg.unpadded_vocab_size),
                split_func=_sp_vocab_0,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2W.final_norm,
                [CkptWeightInfo("model.llm.norm.weight", identity)],
                identity,
                split_func=sp_id,
                data_type=torch.bfloat16,
            ),
            CustomAtomicWeight(
                Inkling2W.attn_res_output_query,
                [CkptWeightInfo("model.llm.attn_res.output_query", identity)],
                functools.partial(_scale_query, scale=query_scale, rows=1),
                split_func=sp_id,
                data_type=torch.float32,
            ),
        ]

        if cfg.is_looped:
            global_weights.extend(
                [
                    CustomAtomicWeight(
                        Inkling2W.loop_cross_pass_queries,
                        [
                            CkptWeightInfo(
                                "model.llm.middle_cycle_cross_pass_queries", identity
                            )
                        ],
                        identity,
                        split_func=sp_id,
                        data_type=torch.float32,
                    ),
                    CustomAtomicWeight(
                        Inkling2W.loop_cross_pass_kv_queries,
                        [
                            CkptWeightInfo(
                                "model.llm.middle_cycle_cross_pass_kv_queries", identity
                            )
                        ],
                        identity,
                        split_func=sp_id,
                        data_type=torch.float32,
                    ),
                ]
            )

        layer_weights: List[List[WeightModule]] = []
        core = cfg.loop_core_layers
        for layer_id in range(cfg.num_hidden_layers):
            layer_weights.append(
                self._build_layer_weights(
                    cfg,
                    layer_id,
                    expert_format=formats.get(layer_id, "bfloat16"),
                    in_core=(layer_id in core),
                    query_scale=query_scale,
                )
            )
        return ModelWeightInfo(layer_weights=layer_weights, weights=global_weights)

    def _build_layer_weights(
        self,
        cfg: Inkling2TextConfig,
        layer_id: int,
        *,
        expert_format: str,
        in_core: bool,
        query_scale: float,
    ) -> List[WeightModule]:
        is_local = cfg.is_local_layer(layer_id)
        prefix = f"model.llm.layers.{layer_id}"
        weights: List[WeightModule] = []

        # Norms
        if is_local:
            weights.append(
                CustomAtomicWeight(
                    Inkling2W.attn_norm,
                    [CkptWeightInfo(f"{prefix}.attn_norm.weight", identity)],
                    _stack_norm,
                    split_func=sp_id,
                    data_type=torch.bfloat16,
                )
            )
        else:
            weights.append(
                CustomAtomicWeight(
                    Inkling2W.attn_norm,
                    [
                        CkptWeightInfo(f"{prefix}.q_input_norm.weight", identity),
                        CkptWeightInfo(f"{prefix}.k_input_norm.weight", identity),
                        CkptWeightInfo(f"{prefix}.v_input_norm.weight", identity),
                    ],
                    _stack_norm,
                    split_func=sp_id,
                    data_type=torch.bfloat16,
                )
            )
        weights.append(
            CustomAtomicWeight(
                Inkling2W.mlp_norm,
                [CkptWeightInfo(f"{prefix}.mlp_norm.weight", identity)],
                _stack_norm,
                split_func=sp_id,
                data_type=torch.bfloat16,
            )
        )

        # AttnRes pseudo-queries (pre-scaled by hidden_size**-0.5)
        if layer_id > 0:
            attn_rows = 1 if is_local else 3
            weights.append(
                CustomAtomicWeight(
                    Inkling2W.attn_res_attn_query,
                    [
                        CkptWeightInfo(
                            f"model.llm.attn_res.attn_queries.{layer_id - 1}", identity
                        )
                    ],
                    functools.partial(_scale_query, scale=query_scale, rows=attn_rows),
                    split_func=sp_id,
                    data_type=torch.float32,
                )
            )
        weights.append(
            CustomAtomicWeight(
                Inkling2W.attn_res_mlp_query,
                [
                    CkptWeightInfo(
                        f"model.llm.attn_res.mlp_queries.{layer_id}", identity
                    )
                ],
                functools.partial(_scale_query, scale=query_scale, rows=1),
                split_func=sp_id,
                data_type=torch.float32,
            )
        )

        # Attention projections (TP-sharded by head)
        for name, suffix in (
            (Inkling2W.wq, "attn.wq_du.weight"),
            (Inkling2W.wr, "attn.wr_du.weight"),
            (Inkling2W.wgate, "attn.gate_attn.weight"),
            (Inkling2W.wsink, "attn.attn_sink_proj.weight"),
            (Inkling2W.wk, "attn.wk_dv.weight"),
            (Inkling2W.wv, "attn.wv_dv.weight"),
            (Inkling2W.q_scale, "attn.q_l2_clip.scale"),
            (Inkling2W.r_scale, "attn.rel_l2_clip.scale"),
        ):
            weights.append(
                CustomAtomicWeight(
                    name,
                    [CkptWeightInfo(f"{prefix}.{suffix}", identity)],
                    identity,
                    split_func=sp_0,
                    data_type=torch.bfloat16,
                )
            )

        weights.extend(
            [
                CustomAtomicWeight(
                    Inkling2W.wo,
                    [CkptWeightInfo(f"{prefix}.attn.wo_ud.weight", identity)],
                    identity,
                    split_func=sp_1,
                    data_type=torch.bfloat16,
                ),
                CustomAtomicWeight(
                    Inkling2W.rel_logits_proj,
                    [CkptWeightInfo(f"{prefix}.attn.rel_logits_proj.proj", identity)],
                    identity,
                    split_func=sp_id,
                    data_type=torch.bfloat16,
                ),
            ]
        )

        # K/V short convolutions
        if is_local:
            for name, suffix in (
                (Inkling2W.k_sconv_weight, "attn.k_sconv.weight"),
                (Inkling2W.v_sconv_weight, "attn.v_sconv.weight"),
            ):
                weights.append(
                    CustomAtomicWeight(
                        name,
                        [CkptWeightInfo(f"{prefix}.{suffix}", identity)],
                        _squeeze_sconv,
                        split_func=sp_0,
                        data_type=torch.bfloat16,
                    )
                )
        else:
            for name, suffix, split in (
                (Inkling2W.k_sconv_static_w, "attn.k_sconv.static_w", sp_1),
                (Inkling2W.k_sconv_weight_proj, "attn.k_sconv.weight_proj", sp_0),
                (Inkling2W.v_sconv_static_w, "attn.v_sconv.static_w", sp_1),
                (Inkling2W.v_sconv_weight_proj, "attn.v_sconv.weight_proj", sp_0),
            ):
                weights.append(
                    CustomAtomicWeight(
                        name,
                        [CkptWeightInfo(f"{prefix}.{suffix}", identity)],
                        identity,
                        split_func=split,
                        data_type=torch.bfloat16,
                    )
                )

        # Output short convolutions (replicated)
        for name, suffix in (
            (Inkling2W.attn_sconv_weight, "attn_sconv.weight"),
            (Inkling2W.mlp_sconv_weight, "mlp_sconv.weight"),
        ):
            weights.append(
                CustomAtomicWeight(
                    name,
                    [CkptWeightInfo(f"{prefix}.{suffix}", identity)],
                    _squeeze_sconv,
                    split_func=sp_id,
                    data_type=torch.bfloat16,
                )
            )

        # MoE router
        weights.extend(
            [
                CustomAtomicWeight(
                    Inkling2W.moe_gate_weight,
                    [CkptWeightInfo(f"{prefix}.mlp.gate.weight", identity)],
                    identity,
                    split_func=sp_id,
                    data_type=torch.bfloat16,
                ),
                CustomAtomicWeight(
                    Inkling2W.moe_gate_bias,
                    [CkptWeightInfo(f"{prefix}.mlp.gate.bias", identity)],
                    identity,
                    split_func=sp_id,
                    data_type=torch.float32,
                ),
            ]
        )

        # MoE routed experts (sharded contiguously across TP ranks)
        if expert_format == "nvfp4":
            for proj, w_key, s_key, a_key, d_key in (
                (
                    "w13",
                    Inkling2W.experts_w13_weight,
                    Inkling2W.experts_w13_scale,
                    Inkling2W.experts_w13_amax,
                    Inkling2W.experts_w13_denom,
                ),
                (
                    "w2",
                    Inkling2W.experts_w2_weight,
                    Inkling2W.experts_w2_scale,
                    Inkling2W.experts_w2_amax,
                    Inkling2W.experts_w2_denom,
                ),
            ):
                weights.extend(
                    [
                        CustomAtomicWeight(
                            w_key,
                            [
                                CkptWeightInfo(
                                    f"{prefix}.mlp.experts.{proj}_weight", identity
                                )
                            ],
                            identity,
                            split_func=sp_0,
                            data_type=torch.uint8,
                        ),
                        CustomAtomicWeight(
                            s_key,
                            [
                                CkptWeightInfo(
                                    f"{prefix}.mlp.experts.{proj}_weight_scale",
                                    identity,
                                )
                            ],
                            identity,
                            split_func=sp_0,
                            data_type=torch.float8_e4m3fn,
                        ),
                        CustomAtomicWeight(
                            a_key,
                            [
                                CkptWeightInfo(
                                    f"{prefix}.mlp.experts.{proj}_weight_amax",
                                    identity,
                                )
                            ],
                            identity,
                            split_func=sp_0,
                            data_type=torch.float32,
                        ),
                        CustomAtomicWeight(
                            d_key,
                            [
                                CkptWeightInfo(
                                    f"{prefix}.mlp.experts.{proj}_weight_outer_scale_denominator",
                                    identity,
                                )
                            ],
                            identity,
                            split_func=sp_id,
                            data_type=torch.float32,
                        ),
                    ]
                )
        elif expert_format == "mxfp8":
            for proj, w_key, s_key in (
                ("w13", Inkling2W.experts_w13_weight, Inkling2W.experts_w13_scale),
                ("w2", Inkling2W.experts_w2_weight, Inkling2W.experts_w2_scale),
            ):
                weights.extend(
                    [
                        CustomAtomicWeight(
                            w_key,
                            [
                                CkptWeightInfo(
                                    f"{prefix}.mlp.experts.{proj}_weight", identity
                                )
                            ],
                            identity,
                            split_func=sp_0,
                            data_type=torch.float8_e4m3fn,
                        ),
                        CustomAtomicWeight(
                            s_key,
                            [
                                CkptWeightInfo(
                                    f"{prefix}.mlp.experts.{proj}_weight_scale",
                                    identity,
                                )
                            ],
                            identity,
                            split_func=sp_0,
                            data_type=torch.uint8,
                        ),
                    ]
                )
        elif expert_format == "bfloat16":
            for proj, w_key in (
                ("w13", Inkling2W.experts_w13_weight),
                ("w2", Inkling2W.experts_w2_weight),
            ):
                weights.append(
                    CustomAtomicWeight(
                        w_key,
                        [
                            CkptWeightInfo(
                                f"{prefix}.mlp.experts.{proj}_weight", identity
                            )
                        ],
                        identity,
                        split_func=sp_0,
                        data_type=torch.bfloat16,
                    )
                )
        else:
            raise ValueError(f"Unsupported Inkling2 expert format: {expert_format!r}")

        # Loop core message controllers (stacked over LOOP_STREAMS = attn, k, v, mlp)
        if in_core:
            weights.append(
                CustomAtomicWeight(
                    Inkling2W.controller_down,
                    [
                        CkptWeightInfo(
                            f"{prefix}.controllers.{stream}.down_weight", identity
                        )
                        for stream in LOOP_STREAMS
                    ],
                    _stack_controller_down,
                    split_func=sp_id,
                    data_type=torch.bfloat16,
                )
            )
            gf_ckpts: List[CkptWeightInfo] = []
            for stream in LOOP_STREAMS:
                gf_ckpts.append(
                    CkptWeightInfo(
                        f"{prefix}.controllers.{stream}.gain_weight", identity
                    )
                )
                gf_ckpts.append(
                    CkptWeightInfo(
                        f"{prefix}.controllers.{stream}.forget_weight", identity
                    )
                )
            weights.append(
                CustomAtomicWeight(
                    Inkling2W.controller_gain_forget,
                    gf_ckpts,
                    _stack_controller_gain_forget,
                    split_func=sp_id,
                    data_type=torch.bfloat16,
                )
            )

        return weights
