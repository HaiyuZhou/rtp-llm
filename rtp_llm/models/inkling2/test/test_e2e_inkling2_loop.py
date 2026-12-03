"""End-to-end GPU tests for Inkling2 and Inkling2Loop (Inkling 2 Mini):

- Synthetic safetensors checkpoint creation (`config.json`, `hf_quant_config.json`, `model.safetensors`)
- Real RTP-LLM weight loading via `Inkling2Weight` + `CkptDatabase` + `ModelLoader`
- Full-sequence PyTorch reference vs `Inkling2GptModel` numerical equivalence
- Prefill vs Chunked Prefill vs Incremental Decode exact equivalence across:
  * 3-pass looped Inkling 2 Mini (mixed NVFP4 + MXFP8 + BF16 experts, static + dynamic conv, local + full attn)
  * 1-pass varloop serving override (`loop_num_passes=1`)
  * Shared-cache serving override (`loop_share_cache=True`)
  * Mixed multi-request batch (prefill + decode in the same batch)
  * Non-looped Inkling 2
- Multimodal embedding injection & aux hidden state capture for DSpark
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.models.inkling2.config import Inkling2QuantInfo, Inkling2TextConfig
from rtp_llm.models.inkling2.inkling2 import Inkling2, Inkling2Loop
from rtp_llm.models.inkling2.kv_cache import (
    conv_cache_row_elems,
    conv_cache_tag,
    kv_cache_tag,
)
from rtp_llm.models.inkling2.test.test_core_ops import _pack_mxfp8, _pack_nvfp4
from rtp_llm.models.inkling2.weight import LOOP_STREAMS, Inkling2Weight
from rtp_llm.models_py.model_desc.inkling2 import Inkling2GptModel
from rtp_llm.models_py.modules.inkling2.ops.moe import (
    dequant_mxfp8_weight,
    dequant_nvfp4_weight,
)
from rtp_llm.ops import HWKernelConfig, KVCacheConfig, ParallelismConfig
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import W


class _MockLayerCache:
    def __init__(self, tensor: torch.Tensor, page_size: int) -> None:
        self.kv_cache_base = tensor
        self.seq_size_per_block = page_size


class _MockMultiTagKVCache:
    """Mimics RTP-LLM's multi-tag KVCache (`get_layer_cache(layer_id, tag)`)."""

    def __init__(
        self,
        cfg: Inkling2TextConfig,
        num_blocks: int,
        page_size: int,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.page_size = page_size
        self.num_blocks = num_blocks
        self.device = device
        self._caches: dict[tuple[int, str], _MockLayerCache] = {}

        row_elems = conv_cache_row_elems(cfg)
        for layer_id in range(cfg.num_hidden_layers):
            is_local = cfg.is_local_layer(layer_id)
            h_kv = cfg.swa_num_key_value_heads if is_local else cfg.num_key_value_heads
            hd = cfg.swa_head_dim if is_local else cfg.head_dim
            for p in range(cfg.layer_num_kv_caches(layer_id)):
                ktag = kv_cache_tag(is_local=is_local, pass_idx=p)
                kv_t = torch.zeros(
                    num_blocks, 2, h_kv, page_size, hd, device=device, dtype=torch.bfloat16
                )
                self._caches[(layer_id, ktag)] = _MockLayerCache(kv_t, page_size)
            for p in range(cfg.layer_num_passes(layer_id)):
                ctag = conv_cache_tag(pass_idx=p)
                conv_t = torch.zeros(
                    num_blocks, page_size * row_elems, device=device, dtype=torch.bfloat16
                )
                self._caches[(layer_id, ctag)] = _MockLayerCache(conv_t, page_size)

        self.group_tags: list[str] = sorted({tag for _, tag in self._caches.keys()})

    def get_seq_size_per_block(self, tag: str = "") -> int:
        del tag
        return self.page_size

    def get_layer_cache(self, layer_id: int, tag: str = "") -> _MockLayerCache:
        return self._caches[(layer_id, tag)]

    def zero_(self) -> None:
        for lc in self._caches.values():
            lc.kv_cache_base.zero_()


def _make_attention_inputs(
    *,
    seq_inputs: list[tuple[int, int, list[int]]],
    is_prefill: bool,
    kv_cache: _MockMultiTagKVCache,
    device: torch.device,
    num_decode_in_mixed: int = 0,
) -> dict[str, SimpleNamespace]:
    """Build RTP-LLM multi-tag `attention_inputs` dict matching C++ `PyAttentionInputs`."""
    max_blocks = max(len(b) for _, _, b in seq_inputs)
    bt = torch.zeros(len(seq_inputs), max_blocks, dtype=torch.int32, device=device)
    for i, (_, _, bids) in enumerate(seq_inputs):
        bt[i, : len(bids)] = torch.tensor(bids, dtype=torch.int32, device=device)

    input_lens = torch.tensor([il for il, _, _ in seq_inputs], dtype=torch.int32)
    if not is_prefill:
        seq_lens = torch.tensor([pl for _, pl, _ in seq_inputs], dtype=torch.int32)
        prefix_lens = torch.empty(0, dtype=torch.int32)
    else:
        d = num_decode_in_mixed
        seq_lens = torch.tensor([pl for _, pl, _ in seq_inputs[:d]], dtype=torch.int32)
        prefix_lens = torch.tensor([pl for _, pl, _ in seq_inputs[d:]], dtype=torch.int32)

    single = SimpleNamespace(
        is_prefill=is_prefill,
        input_lengths=input_lens,
        input_lengths_device=input_lens.to(device),
        prefix_lengths=prefix_lens,
        prefix_lengths_device=prefix_lens.to(device),
        sequence_lengths=seq_lens,
        sequence_lengths_device=seq_lens.to(device),
        kv_cache_block_id_device=bt,
        kv_cache_kernel_block_id_device=bt,
    )
    return {tag: single for tag in kv_cache.group_tags}


def _create_synthetic_checkpoint(
    tmpdir: str,
    *,
    looped: bool = True,
    seed: int = 7,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Create a tiny realistic Inkling2 / Inkling2Loop safetensors checkpoint on disk."""
    torch.manual_seed(seed)
    D = 128
    H = 4
    H_kv = 2
    HD = 64
    D_rel = 16
    rel_extent = 32
    sliding_window = 16
    W_conv = 4
    E = 4
    top_k = 2
    inter = 64
    vocab = 256
    num_layers = 4
    gate_rank = 16
    local_layer_ids = [0, 1]  # 0,1 local (static conv); 2,3 full (dynamic conv)

    text_cfg = {
        "vocab_size": vocab,
        "unpadded_vocab_size": vocab,
        "hidden_size": D,
        "num_hidden_layers": num_layers,
        "num_attention_heads": H,
        "num_key_value_heads": H_kv,
        "head_dim": HD,
        "swa_num_attention_heads": H,
        "swa_num_key_value_heads": H_kv,
        "swa_head_dim": HD,
        "d_rel": D_rel,
        "rel_extent": rel_extent,
        "local_layer_ids": local_layer_ids,
        "sliding_window_size": sliding_window,
        "sconv_kernel_size": W_conv,
        "rms_norm_eps": 1e-6,
        "model_max_length": 512,
        "log_scaling_n_floor": 16,
        "log_scaling_alpha": 0.1,
        "qk_l2_clip_threshold": 4.0,
        "rel_l2_clip_threshold": 3.0,
        "n_layers_per_attn_res_block": 2,
        "attn_res_normalize_values": True,
        "final_logit_softcapping": 30.0,
        "n_routed_experts": E,
        "num_experts_per_tok": top_k,
        "n_shared_experts": 0,
        "intermediate_size": inter,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 4.0,
        "use_gate_bias": True,
        "loop_config": (
            {
                "core_start": 1,
                "core_end": 3,
                "num_passes": 3,
                "gate_rank": gate_rank,
                "is_varloop": True,
            }
            if looped
            else None
        ),
    }
    config_json = {
        "model_type": "inkling2_loop" if looped else "inkling2",
        "architectures": [
            "Inkling2LoopForConditionalGeneration"
            if looped
            else "Inkling2ForConditionalGeneration"
        ],
        "text_config": text_cfg,
    }
    with open(os.path.join(tmpdir, "config.json"), "w") as f:
        json.dump(config_json, f)

    # Mix quantization schemes across layers:
    # layer 0: NVFP4, layer 1: NVFP4, layer 2: MXFP8, layer 3: BF16
    layer_schemes = {0: "nvfp4", 1: "nvfp4", 2: "mxfp8", 3: "bfloat16"}
    param_groups = []
    for sch in ("nvfp4", "mxfp8", "bfloat16"):
        tnames = []
        for li, lsch in layer_schemes.items():
            if lsch == sch:
                tnames.append(f"model.llm.layers.{li}.mlp.experts.w13_weight")
                tnames.append(f"model.llm.layers.{li}.mlp.experts.w2_weight")
        if tnames:
            param_groups.append({"compute_dtype": sch, "tensors": tnames})
    with open(os.path.join(tmpdir, "hf_quant_config.json"), "w") as f:
        json.dump({"model": {"parameter_groups": param_groups}}, f)

    def rbf(*shape, std=0.08):
        return (torch.randn(*shape, dtype=torch.float32) * std).to(torch.bfloat16)

    def normw(*shape):
        return (1.0 + torch.randn(*shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {}
    tensors["model.llm.embed.weight"] = rbf(vocab, D, std=0.2)
    tensors["model.llm.embed_norm.weight"] = normw(D)
    tensors["model.llm.unembed.weight"] = rbf(vocab, D, std=0.15)
    tensors["model.llm.norm.weight"] = normw(D)
    tensors["model.llm.attn_res.output_query"] = torch.randn(D, dtype=torch.float32) * 0.1

    if looped:
        n_core = 2  # layers 1, 2
        # cross_pass_queries: [n_core, 2, D] (attn + mlp), cross_pass_kv_queries: [n_core, 2, D] (k + v)
        tensors["model.llm.middle_cycle_cross_pass_queries"] = (
            torch.randn(n_core, 2, D, dtype=torch.float32) * 0.1
        )
        tensors["model.llm.middle_cycle_cross_pass_kv_queries"] = (
            torch.randn(n_core, 2, D, dtype=torch.float32) * 0.1
        )

    for li in range(num_layers):
        p = f"model.llm.layers.{li}"
        is_local = li in local_layer_ids
        ext = sliding_window if is_local else rel_extent

        if is_local:
            tensors[f"{p}.attn_norm.weight"] = normw(D)
        else:
            tensors[f"{p}.q_input_norm.weight"] = normw(D)
            tensors[f"{p}.k_input_norm.weight"] = normw(D)
            tensors[f"{p}.v_input_norm.weight"] = normw(D)
        tensors[f"{p}.mlp_norm.weight"] = normw(D)

        if li > 0:
            rows = 1 if is_local else 3
            tensors[f"model.llm.attn_res.attn_queries.{li - 1}"] = (
                torch.randn(rows, D, dtype=torch.float32) * 0.1
            )
        tensors[f"model.llm.attn_res.mlp_queries.{li}"] = (
            torch.randn(1, D, dtype=torch.float32) * 0.1
        )

        tensors[f"{p}.attn.wq_du.weight"] = rbf(H * HD, D)
        tensors[f"{p}.attn.wr_du.weight"] = rbf(H * D_rel, D)
        tensors[f"{p}.attn.gate_attn.weight"] = rbf(H * HD, D)
        tensors[f"{p}.attn.attn_sink_proj.weight"] = rbf(H, D)
        tensors[f"{p}.attn.wk_dv.weight"] = rbf(H_kv * HD, D)
        tensors[f"{p}.attn.wv_dv.weight"] = rbf(H_kv * HD, D)
        tensors[f"{p}.attn.wo_ud.weight"] = rbf(D, H * HD)
        tensors[f"{p}.attn.q_l2_clip.scale"] = normw(H, HD)
        tensors[f"{p}.attn.rel_l2_clip.scale"] = normw(H, D_rel)
        tensors[f"{p}.attn.rel_logits_proj.proj"] = rbf(D_rel, ext, std=0.1)

        if is_local:
            tensors[f"{p}.attn.k_sconv.weight"] = rbf(H_kv * HD, 1, W_conv, std=0.25)
            tensors[f"{p}.attn.v_sconv.weight"] = rbf(H_kv * HD, 1, W_conv, std=0.25)
        else:
            tensors[f"{p}.attn.k_sconv.static_w"] = rbf(W_conv, H_kv * HD, std=0.25)
            tensors[f"{p}.attn.k_sconv.weight_proj"] = rbf(H_kv * W_conv, D, std=0.05)
            tensors[f"{p}.attn.v_sconv.static_w"] = rbf(W_conv, H_kv * HD, std=0.25)
            tensors[f"{p}.attn.v_sconv.weight_proj"] = rbf(H_kv * W_conv, D, std=0.05)

        tensors[f"{p}.attn_sconv.weight"] = rbf(D, 1, W_conv, std=0.25)
        tensors[f"{p}.mlp_sconv.weight"] = rbf(D, 1, W_conv, std=0.25)

        tensors[f"{p}.mlp.gate.weight"] = rbf(E, D, std=0.15)
        # Rotated clear margin (>1.0 between top-2 and bottom-2) exercises all experts
        # across layers without spurious BF16-vs-FP32 router tie flips in the ref check.
        tensors[f"{p}.mlp.gate.bias"] = torch.tensor(
            [1.0, 0.5, -0.5, -1.0], dtype=torch.float32
        ).roll(li)

        w13_all = rbf(E, 2 * inter, D, std=0.12)
        w2_all = rbf(E, D, inter, std=0.12)
        sch = layer_schemes[li]
        if sch == "bfloat16":
            tensors[f"{p}.mlp.experts.w13_weight"] = w13_all
            tensors[f"{p}.mlp.experts.w2_weight"] = w2_all
        elif sch == "mxfp8":
            q13, s13 = _pack_mxfp8(w13_all)
            q2, s2 = _pack_mxfp8(w2_all)
            tensors[f"{p}.mlp.experts.w13_weight"] = q13
            tensors[f"{p}.mlp.experts.w13_weight_scale"] = s13
            tensors[f"{p}.mlp.experts.w2_weight"] = q2
            tensors[f"{p}.mlp.experts.w2_weight_scale"] = s2
        else:
            q13, s13, a13, d13 = _pack_nvfp4(w13_all)
            q2, s2, a2, d2 = _pack_nvfp4(w2_all)
            tensors[f"{p}.mlp.experts.w13_weight"] = q13
            tensors[f"{p}.mlp.experts.w13_weight_scale"] = s13
            tensors[f"{p}.mlp.experts.w13_weight_amax"] = a13
            tensors[f"{p}.mlp.experts.w13_weight_outer_scale_denominator"] = d13
            tensors[f"{p}.mlp.experts.w2_weight"] = q2
            tensors[f"{p}.mlp.experts.w2_weight_scale"] = s2
            tensors[f"{p}.mlp.experts.w2_weight_amax"] = a2
            tensors[f"{p}.mlp.experts.w2_weight_outer_scale_denominator"] = d2

        if looped and 1 <= li < 3:
            for stream in LOOP_STREAMS:
                tensors[f"{p}.controllers.{stream}.down_weight"] = rbf(gate_rank, 2 * D, std=0.05)
                tensors[f"{p}.controllers.{stream}.gain_weight"] = rbf(D, gate_rank, std=0.05)
                tensors[f"{p}.controllers.{stream}.forget_weight"] = rbf(D, gate_rank, std=0.05)

    save_file(tensors, os.path.join(tmpdir, "model.safetensors"))
    return config_json, tensors


def _ref_inkling2_forward(
    config_json: dict,
    tensors: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    loop_num_passes: int | None = None,
) -> torch.Tensor:
    """Independent pure-PyTorch FP32 reference for both non-looped Inkling2 and looped Inkling2 Mini."""
    tc = dict(config_json["text_config"])
    if loop_num_passes is not None:
        tc["loop_num_passes"] = loop_num_passes
    cfg = Inkling2TextConfig.from_dict(tc)
    D = cfg.hidden_size
    H = cfg.num_attention_heads
    H_kv = cfg.num_key_value_heads
    HD = cfg.head_dim
    D_rel = cfg.d_rel
    W_conv = cfg.sconv_kernel_size
    eps = cfg.rms_norm_eps
    L = int(input_ids.shape[0])

    def td(name: str) -> torch.Tensor:
        return tensors[name].to(device)

    def r_norm(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        if w is not None:
            y = y * w.float()
        return y

    def r_attn_res(
        stack_list: list[torch.Tensor],
        last: torch.Tensor,
        q: torch.Tensor,
        nw: torch.Tensor | None,
        normalize_values: bool,
    ) -> torch.Tensor:
        vals = torch.stack(stack_list + [last], dim=0).float()
        keys = vals * torch.rsqrt(vals.pow(2).mean(dim=-1, keepdim=True) + eps)
        logits = torch.einsum("ntd,qd->qnt", keys, q.float() * (D**-0.5))
        w = torch.softmax(logits, dim=1)
        src = keys if normalize_values else vals
        out = torch.einsum("qnt,ntd->qtd", w, src)
        if nw is not None:
            out = (
                out
                * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + eps)
                * nw.float()[:, None, :]
            )
        return out

    def r_sconv_static(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        wf = w.squeeze(1).float()
        out = xf.clone()
        for k_idx in range(W_conv):
            lag = W_conv - 1 - k_idx
            if lag == 0:
                out += xf * wf[:, k_idx]
            elif lag < L:
                out[lag:] += xf[:-lag] * wf[:, k_idx]
        return out * ((W_conv + 1) ** -0.5)

    def r_sconv_dynamic(x: torch.Tensor, static_w: torch.Tensor, dyn: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        wf = static_w.float()
        df = dyn.view(L, H_kv, W_conv).float()
        out = xf.clone()
        for t in range(L):
            for lag in range(W_conv):
                if t - lag >= 0:
                    wt = wf[lag] + df[t, :, lag].repeat_interleave(HD)
                    out[t] += xf[t - lag] * wt
        return out * ((2 * W_conv + 1) ** -0.5)

    def r_l2_clip(x: torch.Tensor, scale: torch.Tensor | None, thresh: float) -> torch.Tensor:
        xf = x.float()
        if scale is not None:
            xf = xf * scale.float()
        n = torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True))
        return xf * torch.clamp(thresh / (n + eps), max=1.0)

    def r_blend(
        li: int,
        stream_indices: range,
        dests: torch.Tensor,
        msgs: torch.Tensor,
        nw: torch.Tensor,
    ) -> list[torch.Tensor]:
        p = f"model.llm.layers.{li}"
        outs = []
        for idx, s_idx in enumerate(stream_indices):
            sname = LOOP_STREAMS[s_idx]
            d_t = dests[idx]
            m_t = msgs[idx]
            pair = torch.cat([r_norm(d_t, None), r_norm(m_t, None)], dim=-1)
            lat = F.linear(pair, td(f"{p}.controllers.{sname}.down_weight").float())
            gain = torch.tanh(F.linear(lat, td(f"{p}.controllers.{sname}.gain_weight").float()))
            forget = torch.tanh(F.linear(lat, td(f"{p}.controllers.{sname}.forget_weight").float()))
            x = (1.0 - forget) * d_t + gain * m_t
            outs.append(r_norm(x, nw[idx]))
        return outs

    # Build visits
    core = cfg.loop_core_layers
    if not cfg.is_looped:
        visits = [(i, 0) for i in range(cfg.num_hidden_layers)]
        msg_queries = None
    else:
        visits = (
            [(i, 0) for i in range(core.start)]
            + [(i, p) for p in range(cfg.num_loop_passes) for i in core]
            + [(i, 0) for i in range(core.stop, cfg.num_hidden_layers)]
        )
        # Match Inkling2Backbone message_queries layout: [n_core, 4, D] = [attn, k, v, mlp]
        cp = td("model.llm.middle_cycle_cross_pass_queries").float()  # [n_core, 2, D]
        cp_kv = td("model.llm.middle_cycle_cross_pass_kv_queries").float()  # [n_core, 2, D]
        msg_queries = torch.cat([cp[:, :1], cp_kv, cp[:, 1:]], dim=1)  # [n_core, 4, D]

    x0 = r_norm(
        F.embedding(input_ids.long(), td("model.llm.embed.weight").float()),
        td("model.llm.embed_norm.weight"),
    )
    stack = [x0]
    prelude_blocks = None
    prelude_partial = None
    bank = None

    for visit, (li, pass_idx) in enumerate(visits):
        p = f"model.llm.layers.{li}"
        is_local = cfg.is_local_layer(li)
        ext = cfg.sliding_window_size if is_local else cfg.rel_extent
        window = cfg.sliding_window_size if is_local else 0
        looped = pass_idx > 0

        if cfg.is_looped and li == core.start:
            if not looped:
                prelude_blocks = len(stack) - 1
                prelude_partial = stack[-1].clone()
            else:
                bank = [t.clone() for t in stack[prelude_blocks + 1 :]]
                stack = stack[:prelude_blocks] + [prelude_partial.clone()]

        partial = stack[-1]
        completed = stack[:-1]

        if is_local:
            attn_nw = td(f"{p}.attn_norm.weight").unsqueeze(0)
        else:
            attn_nw = torch.stack(
                [
                    td(f"{p}.q_input_norm.weight"),
                    td(f"{p}.k_input_norm.weight"),
                    td(f"{p}.v_input_norm.weight"),
                ],
                dim=0,
            )

        messages = None
        if looped:
            assert bank is not None and msg_queries is not None
            messages = r_attn_res(
                bank[:-1], bank[-1], msg_queries[li - core.start], None, normalize_values=True
            )
            dests = r_attn_res(
                completed,
                partial,
                td(f"model.llm.attn_res.attn_queries.{li - 1}"),
                None,
                cfg.attn_res_normalize_values,
            )
            if is_local:
                dests = dests.expand(3, -1, -1)
                nw_eff = attn_nw.expand(3, -1)
            else:
                nw_eff = attn_nw
            attn_ins = r_blend(li, range(0, 3), dests, messages[:3], nw_eff)
        elif len(completed) == 0:
            attn_ins = [r_norm(partial, attn_nw[j]) for j in range(attn_nw.shape[0])]
        else:
            attn_ins = list(
                r_attn_res(
                    completed,
                    partial,
                    td(f"model.llm.attn_res.attn_queries.{li - 1}"),
                    attn_nw,
                    cfg.attn_res_normalize_values,
                )
            )

        x_q = attn_ins[0]
        x_k = attn_ins[0] if len(attn_ins) == 1 else attn_ins[1]
        x_v = attn_ins[0] if len(attn_ins) == 1 else attn_ins[2]

        q = F.linear(x_q, td(f"{p}.attn.wq_du.weight").float()).view(L, H, HD)
        r = F.linear(x_q, td(f"{p}.attn.wr_du.weight").float()).view(L, H, D_rel)
        gate = F.linear(x_q, td(f"{p}.attn.gate_attn.weight").float()).view(L, H, HD)
        sinks = F.linear(x_q, td(f"{p}.attn.attn_sink_proj.weight").float())
        k = F.linear(x_k, td(f"{p}.attn.wk_dv.weight").float())
        v = F.linear(x_v, td(f"{p}.attn.wv_dv.weight").float())

        if is_local:
            k = r_sconv_static(k, td(f"{p}.attn.k_sconv.weight")).view(L, H_kv, HD)
            v = r_sconv_static(v, td(f"{p}.attn.v_sconv.weight")).view(L, H_kv, HD)
        else:
            kd = F.linear(x_k, td(f"{p}.attn.k_sconv.weight_proj").float())
            vd = F.linear(x_v, td(f"{p}.attn.v_sconv.weight_proj").float())
            k = r_sconv_dynamic(k, td(f"{p}.attn.k_sconv.static_w"), kd).view(L, H_kv, HD)
            v = r_sconv_dynamic(v, td(f"{p}.attn.v_sconv.static_w"), vd).view(L, H_kv, HD)

        k = r_l2_clip(k, None, cfg.qk_l2_clip_threshold)
        v = r_norm(v, None)
        q = r_l2_clip(q, td(f"{p}.attn.q_l2_clip.scale"), cfg.qk_l2_clip_threshold)
        r = r_l2_clip(r, td(f"{p}.attn.rel_l2_clip.scale"), cfg.rel_l2_clip_threshold)
        if not is_local and cfg.log_scaling_n_floor is not None:
            pos = torch.arange(L, device=device, dtype=torch.float32)
            tau = 1.0 + cfg.log_scaling_alpha * torch.log(
                torch.clamp((pos + 1.0) / cfg.log_scaling_n_floor, min=1.0)
            )
            q = q * tau[:, None, None]
            r = r * tau[:, None, None]

        k_rep = k.repeat_interleave(H // H_kv, dim=1)
        v_rep = v.repeat_interleave(H // H_kv, dim=1)
        scores = torch.einsum("thd,shd->hts", q, k_rep) * (HD**-0.5)
        qp = torch.arange(L, device=device)[:, None]
        kp = torch.arange(L, device=device)[None, :]
        dist = qp - kp
        vis = dist >= 0
        if window > 0:
            vis = vis & (dist < window)
        rel_all = torch.einsum("thd,de->hte", r, td(f"{p}.attn.rel_logits_proj.proj").float())
        bias = rel_all[:, torch.arange(L, device=device)[:, None], dist.clamp(0, ext - 1)]
        scores = scores + torch.where((vis & (dist < ext)).unsqueeze(0), bias, 0.0)
        scores = scores.masked_fill(~vis.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        attn_o = torch.einsum("hts,shd->thd", torch.softmax(scores, dim=-1), v_rep)
        attn_o = (
            attn_o * torch.sigmoid(gate) * torch.sigmoid(lse.t() - sinks).unsqueeze(-1)
        ).reshape(L, H * HD)
        o_proj = F.linear(attn_o, td(f"{p}.attn.wo_ud.weight").float())
        attn_out = r_sconv_static(o_proj, td(f"{p}.attn_sconv.weight"))

        first = li % cfg.n_layers_per_attn_res_block == 0
        mlp_nw = td(f"{p}.mlp_norm.weight").unsqueeze(0)
        mlp_q = td(f"model.llm.attn_res.mlp_queries.{li}")
        if first:
            mlp_dest = r_attn_res(
                stack,
                attn_out,
                mlp_q,
                None if messages is not None else mlp_nw,
                cfg.attn_res_normalize_values,
            )
        else:
            mlp_dest = r_attn_res(
                completed,
                partial + attn_out,
                mlp_q,
                None if messages is not None else mlp_nw,
                cfg.attn_res_normalize_values,
            )
        if messages is not None:
            mlp_in = r_blend(li, range(3, 4), mlp_dest, messages[3:], mlp_nw)[0]
        else:
            mlp_in = mlp_dest[0]

        rlogits = F.linear(mlp_in, td(f"{p}.mlp.gate.weight").float())
        rbias = td(f"{p}.mlp.gate.bias").float()
        top_ids = torch.topk(torch.sigmoid(rlogits) + rbias, cfg.num_experts_per_tok, dim=-1).indices
        rw = torch.softmax(F.logsigmoid(rlogits.gather(1, top_ids)), dim=-1) * cfg.route_scale

        if f"{p}.mlp.experts.w13_weight_amax" in tensors:
            w13 = dequant_nvfp4_weight(
                td(f"{p}.mlp.experts.w13_weight"),
                td(f"{p}.mlp.experts.w13_weight_scale"),
                td(f"{p}.mlp.experts.w13_weight_amax"),
                td(f"{p}.mlp.experts.w13_weight_outer_scale_denominator"),
            ).float()
            w2 = dequant_nvfp4_weight(
                td(f"{p}.mlp.experts.w2_weight"),
                td(f"{p}.mlp.experts.w2_weight_scale"),
                td(f"{p}.mlp.experts.w2_weight_amax"),
                td(f"{p}.mlp.experts.w2_weight_outer_scale_denominator"),
            ).float()
        elif f"{p}.mlp.experts.w13_weight_scale" in tensors:
            w13 = dequant_mxfp8_weight(
                td(f"{p}.mlp.experts.w13_weight"), td(f"{p}.mlp.experts.w13_weight_scale")
            ).float()
            w2 = dequant_mxfp8_weight(
                td(f"{p}.mlp.experts.w2_weight"), td(f"{p}.mlp.experts.w2_weight_scale")
            ).float()
        else:
            w13 = td(f"{p}.mlp.experts.w13_weight").float()
            w2 = td(f"{p}.mlp.experts.w2_weight").float()

        moe_out = torch.zeros_like(mlp_in)
        for t in range(L):
            for ki in range(cfg.num_experts_per_tok):
                eid = int(top_ids[t, ki])
                gu = F.linear(mlp_in[t : t + 1], w13[eid])
                g = cfg.mlp_gate_softcap * torch.tanh(gu[:, 0::2] / cfg.mlp_gate_softcap)
                u = cfg.mlp_up_softcap * torch.tanh(gu[:, 1::2] / cfg.mlp_up_softcap)
                moe_out[t] += F.linear((g * torch.sigmoid(gu[:, 0::2])) * u * rw[t, ki], w2[eid])[0]

        mlp_y = r_sconv_static(moe_out, td(f"{p}.mlp_sconv.weight"))
        if first:
            stack.append(attn_out + mlp_y)
        else:
            stack[-1] = partial + attn_out + mlp_y

    final_h = r_attn_res(
        stack[:-1],
        stack[-1],
        td("model.llm.attn_res.output_query").unsqueeze(0),
        td("model.llm.norm.weight").unsqueeze(0),
        cfg.attn_res_normalize_values,
    )[0]
    logits = F.linear(final_h, td("model.llm.unembed.weight").float())
    if cfg.final_logit_softcapping:
        cap = cfg.final_logit_softcapping
        logits = cap * torch.tanh(logits / cap)
    return logits


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2EndToEnd(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")

    def _load_model_from_dir(
        self,
        tmpdir: str,
        *,
        looped: bool,
        loop_num_passes: int | None = None,
        loop_share_cache: bool = False,
    ) -> tuple[Inkling2GptModel, Inkling2TextConfig, torch.Tensor]:
        with open(os.path.join(tmpdir, "config.json")) as f:
            raw = json.load(f)
        cls = Inkling2Loop if looped else Inkling2
        mcfg = cls._create_config_from_json(tmpdir, raw)
        mcfg.ckpt_path = tmpdir
        mcfg.phy2log_path = ""
        mcfg.data_type = "bf16"
        mcfg.enable_fp32_lm_head = False
        tc_dict = dict(raw["text_config"])
        if loop_num_passes is not None:
            tc_dict["loop_num_passes"] = loop_num_passes
        tc_dict["loop_share_cache"] = loop_share_cache
        tcfg = Inkling2TextConfig.from_dict(tc_dict)
        mcfg.inkling2_text_config = tcfg
        mcfg.inkling2_quant_info = Inkling2QuantInfo.from_checkpoint(tmpdir)
        pcfg = ParallelismConfig()
        weight_info = Inkling2Weight(mcfg, pcfg, HWKernelConfig(), KVCacheConfig())
        db = CkptDatabase(tmpdir)
        weight_info.process_meta_from_ckpt(db.pretrain_file_list)
        with patch.object(sys, "argv", ["test"]):
            loader = ModelLoader(mcfg, weight_info, None, db)
            weights = loader.load_weights("cuda:0")
        model = Inkling2GptModel(mcfg, pcfg, weights, max_generate_batch_size=8)
        lm_head_w = weights.get_global_weight(W.lm_head)
        return model, tcfg, lm_head_w

    def _compute_logits(
        self, hidden: torch.Tensor, lm_head_w: torch.Tensor, cap: float | None
    ) -> torch.Tensor:
        logits = F.linear(hidden.float(), lm_head_w.float())
        if cap:
            logits = cap * torch.tanh(logits / cap)
        return logits

    def test_looped_checkpoint_load_prefill_chunked_decode_and_modes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_json, tensors = _create_synthetic_checkpoint(tmpdir, looped=True, seed=11)

            for loop_num_passes, loop_share_cache in [
                (None, False),  # 3 passes, per-pass caches
                (1, False),     # 1 pass varloop override
                (None, True),   # 3 passes, shared KV cache + per-pass conv cache
            ]:
                model, tcfg, lm_head_w = self._load_model_from_dir(
                    tmpdir,
                    looped=True,
                    loop_num_passes=loop_num_passes,
                    loop_share_cache=loop_share_cache,
                )
                page_size = 8
                kv = _MockMultiTagKVCache(tcfg, num_blocks=32, page_size=page_size, device=self.device)
                model.kv_cache = kv

                seq = torch.tensor(
                    [5, 19, 42, 7, 103, 88, 12, 201, 33, 64, 9, 15, 77, 128, 3],
                    dtype=torch.int32,
                    device=self.device,
                )
                L = int(seq.shape[0])
                blocks_r0 = [0, 1, 2]

                # 1) Full prefill
                kv.zero_()
                attn_full = _make_attention_inputs(
                    seq_inputs=[(L, 0, blocks_r0)],
                    is_prefill=True,
                    kv_cache=kv,
                    device=self.device,
                )
                out_full = model.forward(SimpleNamespace(input_ids=seq, attention_inputs=attn_full))
                logits_full = self._compute_logits(
                    out_full.hidden_states, lm_head_w, tcfg.final_logit_softcapping
                )
                self.assertTrue(torch.isfinite(logits_full).all())

                # Compare against independent pure-PyTorch FP32 reference for per-pass caches!
                if not loop_share_cache:
                    ref_logits = _ref_inkling2_forward(
                        config_json,
                        tensors,
                        seq,
                        self.device,
                        loop_num_passes=loop_num_passes,
                    )
                    torch.testing.assert_close(logits_full, ref_logits, atol=1.5e-1, rtol=5e-2)
                    cos = F.cosine_similarity(logits_full, ref_logits, dim=-1).min().item()
                    self.assertGreater(cos, 0.999, f"Low cosine similarity {cos} vs FP32 ref")

                # 2) Chunked prefill (6 + 5) + incremental decode (4 single-token steps)
                kv.zero_()
                h_chunks = []
                attn_c1 = _make_attention_inputs(
                    seq_inputs=[(6, 0, blocks_r0)], is_prefill=True, kv_cache=kv, device=self.device
                )
                h_chunks.append(
                    model.forward(SimpleNamespace(input_ids=seq[:6], attention_inputs=attn_c1)).hidden_states
                )
                attn_c2 = _make_attention_inputs(
                    seq_inputs=[(5, 6, blocks_r0)], is_prefill=True, kv_cache=kv, device=self.device
                )
                h_chunks.append(
                    model.forward(SimpleNamespace(input_ids=seq[6:11], attention_inputs=attn_c2)).hidden_states
                )
                for pos in range(11, L):
                    attn_d = _make_attention_inputs(
                        seq_inputs=[(1, pos, blocks_r0)],
                        is_prefill=False,
                        kv_cache=kv,
                        device=self.device,
                    )
                    h_chunks.append(
                        model.forward(
                            SimpleNamespace(input_ids=seq[pos : pos + 1], attention_inputs=attn_d)
                        ).hidden_states
                    )

                logits_inc = self._compute_logits(
                    torch.cat(h_chunks, dim=0), lm_head_w, tcfg.final_logit_softcapping
                )

                if not loop_share_cache or tcfg.num_loop_passes == 1:
                    torch.testing.assert_close(logits_inc, logits_full, atol=8e-2, rtol=3e-2)
                    self.assertTrue(
                        torch.equal(logits_inc.argmax(dim=-1), logits_full.argmax(dim=-1)),
                        f"Greedy mismatch for passes={loop_num_passes}, share={loop_share_cache}",
                    )
                else:
                    torch.testing.assert_close(logits_inc[:6], logits_full[:6], atol=8e-2, rtol=3e-2)

    def test_non_looped_matches_reference_and_mixed_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_json, tensors = _create_synthetic_checkpoint(tmpdir, looped=False, seed=23)
            model, tcfg, lm_head_w = self._load_model_from_dir(tmpdir, looped=False)
            page_size = 8
            kv = _MockMultiTagKVCache(tcfg, num_blocks=32, page_size=page_size, device=self.device)
            model.kv_cache = kv

            seq0 = torch.tensor(
                [1, 22, 33, 44, 55, 66, 77, 88, 99, 111], dtype=torch.int32, device=self.device
            )
            seq1 = torch.tensor(
                [9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 20, 30], dtype=torch.int32, device=self.device
            )

            ref_logits0 = _ref_inkling2_forward(config_json, tensors, seq0, self.device)
            attn0 = _make_attention_inputs(
                seq_inputs=[(len(seq0), 0, [0, 1])],
                is_prefill=True,
                kv_cache=kv,
                device=self.device,
            )
            h0 = model.forward(SimpleNamespace(input_ids=seq0, attention_inputs=attn0)).hidden_states
            logits0 = self._compute_logits(h0, lm_head_w, tcfg.final_logit_softcapping)
            torch.testing.assert_close(logits0, ref_logits0, atol=1.5e-1, rtol=5e-2)
            self.assertGreater(F.cosine_similarity(logits0, ref_logits0, dim=-1).min().item(), 0.999)

            # Mixed batch: req0 decodes token 9 (after prefilling 0..9) + req1 prefills all 12 tokens
            kv.zero_()
            attn_r0_pre = _make_attention_inputs(
                seq_inputs=[(9, 0, [0, 1])], is_prefill=True, kv_cache=kv, device=self.device
            )
            model.forward(SimpleNamespace(input_ids=seq0[:9], attention_inputs=attn_r0_pre))

            attn_mix = _make_attention_inputs(
                seq_inputs=[(1, 9, [0, 1]), (len(seq1), 0, [4, 5])],
                is_prefill=True,
                kv_cache=kv,
                device=self.device,
                num_decode_in_mixed=1,
            )
            h_mix = model.forward(
                SimpleNamespace(
                    input_ids=torch.cat([seq0[9:10], seq1], dim=0), attention_inputs=attn_mix
                )
            ).hidden_states
            logits_mix = self._compute_logits(h_mix, lm_head_w, tcfg.final_logit_softcapping)
            ref_logits1 = _ref_inkling2_forward(config_json, tensors, seq1, self.device)

            torch.testing.assert_close(logits_mix[0:1], logits0[9:10], atol=8e-2, rtol=3e-2)
            self.assertEqual(int(logits_mix[0].argmax()), int(logits0[9].argmax()))
            torch.testing.assert_close(logits_mix[1:], ref_logits1, atol=1.5e-1, rtol=5e-2)
            self.assertGreater(
                F.cosine_similarity(logits_mix[1:], ref_logits1, dim=-1).min().item(), 0.999
            )

    def test_multimodal_injection_and_aux_hidden_capture(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_synthetic_checkpoint(tmpdir, looped=True, seed=31)
            model, tcfg, _ = self._load_model_from_dir(tmpdir, looped=True)
            page_size = 8
            kv = _MockMultiTagKVCache(tcfg, num_blocks=16, page_size=page_size, device=self.device)
            model.kv_cache = kv

            seq = torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.int32, device=self.device)
            attn = _make_attention_inputs(
                seq_inputs=[(6, 0, [0])], is_prefill=True, kv_cache=kv, device=self.device
            )

            # Aux hidden capture at target visits [0, 3, 7, 8] (total visits = 1 + 2*3 + 1 = 8; 8 = final output)
            model._mtp_aux_capture_layer_ids = (0, 3, 7, 8)
            out_text = model.forward(SimpleNamespace(input_ids=seq, attention_inputs=attn))
            aux = out_text.mtp_target_hidden_states
            self.assertIsNotNone(aux)
            self.assertEqual(aux.shape, (6, 4 * tcfg.hidden_size))
            self.assertTrue(torch.isfinite(aux).all())
            # Last captured slot (visit 8) must equal final hidden_states
            torch.testing.assert_close(
                aux[:, 3 * tcfg.hidden_size :], out_text.hidden_states, atol=1e-5, rtol=1e-5
            )

            # Multimodal injection: 2 image tokens starting at index 1
            kv.zero_()
            mm_feats = torch.randn(2, tcfg.hidden_size, device=self.device, dtype=torch.bfloat16) * 2.0
            mm_in = SimpleNamespace(
                multimodal_features=[mm_feats],
                mm_features_locs=torch.tensor([1], dtype=torch.int32, device=self.device),
            )
            out_mm = model.forward(
                SimpleNamespace(input_ids=seq, attention_inputs=attn, multimodal_inputs=mm_in)
            )
            self.assertTrue(torch.isfinite(out_mm.hidden_states).all())
            torch.testing.assert_close(
                out_mm.hidden_states[0], out_text.hidden_states[0], atol=1e-3, rtol=1e-3
            )
            self.assertGreater(
                float((out_mm.hidden_states[1:] - out_text.hidden_states[1:]).abs().max()), 1e-2
            )


if __name__ == "__main__":
    unittest.main()
