"""GPU numerical equivalence tests for Inkling2 Triton ops (norm, attn_res, loop, sconv, attention, MoE)."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.inkling2.ops.attention import (
    compute_log_scaling_tau,
    rel_paged_attention,
)
from rtp_llm.models_py.modules.inkling2.ops.attn_res import attn_res
from rtp_llm.models_py.modules.inkling2.ops.loop import blend_rms_norm, pair_rms_norm
from rtp_llm.models_py.modules.inkling2.ops.moe import (
    dequant_mxfp8_weight,
    dequant_nvfp4_weight,
    run_inkling2_experts,
    select_experts,
)
from rtp_llm.models_py.modules.inkling2.ops.norm import rms_norm
from rtp_llm.models_py.modules.inkling2.ops.sconv import (
    attention_prologue,
    shift_rel_proj,
    short_conv,
)


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * r
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _ref_attn_res(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    normalize_values: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    # stack: [N, T, D], last: [T, D], addend: [T, D] | None, queries: [Q, D]
    last_eff = last.float() if addend is None else (last.float() + addend.float())
    vals = torch.cat([stack.float(), last_eff.unsqueeze(0)], dim=0)  # [N+1, T, D]
    keys = vals * torch.rsqrt(vals.pow(2).mean(dim=-1, keepdim=True) + eps)
    logits = torch.einsum("ntd,qd->qnt", keys, queries.float())
    w = torch.softmax(logits, dim=1)
    src = keys if normalize_values else vals
    out = torch.einsum("qnt,ntd->qtd", w, src)
    if norm_weight is not None:
        out = (
            out
            * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
            * norm_weight.float()[:, None, :]
        )
        return out.to(last.dtype)
    return out


def _ref_l2_clip(x: torch.Tensor, scale: torch.Tensor | None, max_norm: float, eps: float) -> torch.Tensor:
    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    norm = torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True))
    fac = torch.clamp(max_norm / (norm + eps), max=1.0)
    return (xf * fac).to(x.dtype)


def _ref_short_conv_seq(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Reference Inkling2 causal short conv: `(x[t] + sum_{k=0..W-1} w[:, k] * x[t-(W-1-k)]) / sqrt(W+1)`."""
    L, C = x.shape
    W = w.shape[1]
    xf = x.float()
    wf = w.float()
    out = xf.clone()
    for k in range(W):
        lag = W - 1 - k
        if lag == 0:
            out += xf * wf[:, k]
        elif lag < L:
            out[lag:] += xf[:-lag] * wf[:, k]
    out = out * ((W + 1) ** -0.5)
    return out.to(x.dtype)


def _pack_nvfp4(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[E, N, K]` bf16 weights to Inkling2 NVFP4 `(packed_u8, scale_fp8, amax_f32, denom_f32)`."""
    E, N, K = w_bf16.shape
    assert K % 16 == 0
    wf = w_bf16.float()
    denom = torch.tensor(6.0 * 448.0, device=w_bf16.device, dtype=torch.float32)
    amax = wf.abs().amax(dim=(1, 2)).clamp(min=1e-6).to(torch.float32)  # [E]
    outer = amax / denom  # [E]
    blocks = wf.view(E, N, K // 16, 16)
    bmax = blocks.abs().amax(dim=-1)
    bscale = (bmax / (6.0 * outer[:, None, None])).clamp(min=1e-4, max=448.0)
    bscale_fp8 = bscale.to(torch.float8_e4m3fn)
    eff_scale = bscale_fp8.float() * outer[:, None, None]
    normed = blocks / eff_scale.unsqueeze(-1).clamp(min=1e-12)

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w_bf16.device, dtype=torch.float32
    )
    sign = (normed < 0).to(torch.uint8)
    idx = (normed.abs().unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
    nibbles = ((sign << 3) | idx).view(E, N, K // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return packed.contiguous(), bscale_fp8.contiguous(), amax.contiguous(), denom


def _pack_mxfp8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[E, N, K]` bf16 weights to MXFP8 `(w_fp8_e4m3, scale_e8m0_uint8)`."""
    E, N, K = w_bf16.shape
    assert K % 32 == 0
    wf = w_bf16.float().view(E, N, K // 32, 32)
    bmax = wf.abs().amax(dim=-1).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(bmax / 240.0)).clamp(min=-120, max=120).to(torch.int32)
    e8m0 = (exp + 127).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(bmax), exp)
    q = (wf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(E, N, K).contiguous(), e8m0.contiguous()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2CoreOps(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_rms_norm(self):
        for shape in [(1, 128), (17, 512), (65, 2304)]:
            x = torch.randn(shape, device=self.device, dtype=torch.bfloat16)
            w = torch.randn(shape[-1], device=self.device, dtype=torch.bfloat16)
            y = rms_norm(x, w, 1e-6)
            ref = _ref_rms_norm(x, w, 1e-6)
            torch.testing.assert_close(y, ref, atol=2e-2, rtol=2e-2)

            y_nw = rms_norm(x, None, 1e-6)
            ref_nw = _ref_rms_norm(x, None, 1e-6)
            torch.testing.assert_close(y_nw, ref_nw, atol=2e-2, rtol=2e-2)

    def test_attn_res(self):
        D = 256
        eps = 1e-6
        for n_stack in (0, 1, 2, 5):
            for T in (1, 17, 96):
                stack = torch.randn(n_stack, T, D, device=self.device, dtype=torch.bfloat16)
                last = torch.randn(T, D, device=self.device, dtype=torch.bfloat16)
                queries = torch.randn(3, D, device=self.device, dtype=torch.float32) * (D**-0.5)
                nw = torch.randn(3, D, device=self.device, dtype=torch.bfloat16)
                addend = torch.randn(T, D, device=self.device, dtype=torch.bfloat16)

                # Plain fp32 without norm
                out = attn_res(stack, last, None, queries, None, eps, False)
                ref = _ref_attn_res(stack, last, None, queries, None, eps, False)
                torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

                # With norm -> bf16
                out_n = attn_res(stack, last, None, queries, nw, eps, False)
                ref_n = _ref_attn_res(stack, last, None, queries, nw, eps, False)
                torch.testing.assert_close(out_n, ref_n, atol=3e-2, rtol=2e-2)

                # With normalize_values + addend
                out_nv = attn_res(stack, last, addend, queries, nw, eps, True)
                ref_nv = _ref_attn_res(stack, last, addend, queries, nw, eps, True)
                torch.testing.assert_close(out_nv, ref_nv, atol=3e-2, rtol=2e-2)

    def test_loop_pair_and_blend_rms_norm(self):
        S, T, D = 3, 19, 256
        eps = 1e-6
        dest = torch.randn(S, T, D, device=self.device, dtype=torch.float32)
        msg = torch.randn(S, T, D, device=self.device, dtype=torch.float32)
        out = pair_rms_norm(dest, msg)
        ref = torch.cat(
            [
                _ref_rms_norm(dest, None, eps).to(torch.bfloat16),
                _ref_rms_norm(msg, None, eps).to(torch.bfloat16),
            ],
            dim=-1,
        )
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        gf = torch.randn(S, T, 2 * D, device=self.device, dtype=torch.float32)
        nw = torch.randn(S, D, device=self.device, dtype=torch.bfloat16)
        y = blend_rms_norm(dest, msg, gf, nw, eps)
        gain = torch.tanh(gf[..., :D])
        forget = torch.tanh(gf[..., D:])
        blended = (1.0 - forget) * dest + gain * msg
        ref_y = (
            blended
            * torch.rsqrt(blended.pow(2).mean(dim=-1, keepdim=True) + eps)
            * nw.float()[:, None, :]
        ).to(torch.bfloat16)
        torch.testing.assert_close(y, ref_y, atol=3e-2, rtol=2e-2)

    def test_short_conv_prefill_chunked_and_decode(self):
        C = 192
        W = 4
        page_size = 16
        seq_lens = [11, 21]
        row_elems = C * 2
        offset = 32

        w = torch.randn(C, W, device=self.device, dtype=torch.bfloat16) * 0.5
        xs = [torch.randn(L, C, device=self.device, dtype=torch.bfloat16) for L in seq_lens]
        res_s = [torch.randn(L, C, device=self.device, dtype=torch.bfloat16) for L in seq_lens]
        add_s = [torch.randn(L, C, device=self.device, dtype=torch.bfloat16) for L in seq_lens]
        refs = [_ref_short_conv_seq(x, w) for x in xs]
        refs_fused = [
            ((r.float() + a.float()) + y.float()).to(torch.bfloat16)
            for r, a, y in zip(res_s, add_s, refs)
        ]

        block_table = torch.tensor([[2, 5], [1, 4]], device=self.device, dtype=torch.int32)
        cache = torch.zeros(8, page_size, row_elems, device=self.device, dtype=torch.bfloat16)

        def make_slots(req_idx: int, start: int, end: int) -> torch.Tensor:
            pos = torch.arange(start, end, device=self.device, dtype=torch.int64)
            blks = block_table[req_idx, pos // page_size].to(torch.int64)
            return blks * page_size + (pos % page_size)

        # 1) Full prefill of both sequences
        x_cat = torch.cat(xs, dim=0)
        res_cat = torch.cat(res_s, dim=0)
        add_cat = torch.cat(add_s, dim=0)
        pos_cat = torch.cat(
            [torch.arange(L, device=self.device, dtype=torch.int32) for L in seq_lens]
        )
        seq_idx_cat = torch.cat(
            [torch.full((L,), r, device=self.device, dtype=torch.int32) for r, L in enumerate(seq_lens)]
        )
        qstart_cat = torch.cat(
            [
                torch.full((seq_lens[0],), 0, device=self.device, dtype=torch.int32),
                torch.full((seq_lens[1],), seq_lens[0], device=self.device, dtype=torch.int32),
            ]
        )
        slots_cat = torch.cat([make_slots(r, 0, L) for r, L in enumerate(seq_lens)])

        y_full = short_conv(
            x_cat, w, cache, pos_cat, block_table, seq_idx_cat, slots_cat, qstart_cat, offset
        )
        torch.testing.assert_close(y_full, torch.cat(refs, dim=0), atol=2e-2, rtol=2e-2)

        # Fused residual + addend path
        cache.zero_()
        y_fused = short_conv(
            x_cat,
            w,
            cache,
            pos_cat,
            block_table,
            seq_idx_cat,
            slots_cat,
            qstart_cat,
            offset,
            addend=add_cat,
            residual=res_cat,
        )
        torch.testing.assert_close(y_fused, torch.cat(refs_fused, dim=0), atol=2e-2, rtol=2e-2)

        # 2) Chunked prefill + single-token decode must match full prefill!
        cache_inc = torch.zeros_like(cache)
        outs = [[], []]
        xc = torch.cat([xs[0][0:5], xs[1][0:9]], dim=0)
        pc = torch.cat(
            [
                torch.arange(0, 5, device=self.device, dtype=torch.int32),
                torch.arange(0, 9, device=self.device, dtype=torch.int32),
            ]
        )
        sic = torch.cat(
            [
                torch.full((5,), 0, device=self.device, dtype=torch.int32),
                torch.full((9,), 1, device=self.device, dtype=torch.int32),
            ]
        )
        qsc = torch.cat(
            [
                torch.full((5,), 0, device=self.device, dtype=torch.int32),
                torch.full((9,), 5, device=self.device, dtype=torch.int32),
            ]
        )
        sc = torch.cat([make_slots(0, 0, 5), make_slots(1, 0, 9)])
        yc = short_conv(xc, w, cache_inc, pc, block_table, sic, sc, qsc, offset)
        outs[0].append(yc[:5])
        outs[1].append(yc[5:])

        cursors = [5, 9]
        while cursors[0] < seq_lens[0] or cursors[1] < seq_lens[1]:
            step_x, step_p, step_s, step_bt, active = [], [], [], [], []
            for r in range(2):
                if cursors[r] < seq_lens[r]:
                    t = cursors[r]
                    step_x.append(xs[r][t : t + 1])
                    step_p.append(torch.tensor([t], device=self.device, dtype=torch.int32))
                    step_s.append(make_slots(r, t, t + 1))
                    step_bt.append(block_table[r : r + 1])
                    active.append(r)
                    cursors[r] += 1
            n_act = len(active)
            si_s = torch.arange(n_act, device=self.device, dtype=torch.int32)
            qs_s = torch.arange(n_act, device=self.device, dtype=torch.int32)
            ys = short_conv(
                torch.cat(step_x, dim=0),
                w,
                cache_inc,
                torch.cat(step_p, dim=0),
                torch.cat(step_bt, dim=0),
                si_s,
                torch.cat(step_s, dim=0),
                qs_s,
                offset,
            )
            for idx, r in enumerate(active):
                outs[r].append(ys[idx : idx + 1])

        for r in range(2):
            torch.testing.assert_close(torch.cat(outs[r], dim=0), refs[r], atol=2e-2, rtol=2e-2)

    def test_attention_prologue_and_rel_paged_attention(self):
        H, H_kv, D, D_rel = 8, 2, 64, 16
        E = 64
        W = 4
        page_size = 16
        qkr_clip = 4.0
        rel_clip = 3.0
        eps = 1e-6

        for is_local in (False, True):
            for dynamic_conv in (False, True):
                window = 32 if is_local else 0
                extent = 32 if is_local else E
                seq_lens = [19, 37]
                total_t = sum(seq_lens)
                max_q = max(seq_lens)

                q_in = torch.randn(total_t, H, D, device=self.device, dtype=torch.bfloat16)
                k_in = torch.randn(total_t, H_kv * D, device=self.device, dtype=torch.bfloat16)
                v_in = torch.randn(total_t, H_kv * D, device=self.device, dtype=torch.bfloat16)
                r_in = torch.randn(total_t, H, D_rel, device=self.device, dtype=torch.bfloat16)
                q_scale = (1.0 + 0.1 * torch.randn(H, D, device=self.device)).to(torch.bfloat16)
                r_scale = (1.0 + 0.1 * torch.randn(H, D_rel, device=self.device)).to(torch.bfloat16)
                gate = torch.randn(total_t, H * D, device=self.device, dtype=torch.bfloat16)
                sinks = torch.randn(total_t, H, device=self.device, dtype=torch.bfloat16)

                if dynamic_conv:
                    # Dynamic weight shape: [W, H_kv * D], dyn shape: [T, H_kv * W]
                    k_conv_w = torch.randn(W, H_kv * D, device=self.device, dtype=torch.bfloat16) * 0.3
                    v_conv_w = torch.randn(W, H_kv * D, device=self.device, dtype=torch.bfloat16) * 0.3
                    k_dyn = torch.randn(total_t, H_kv * W, device=self.device, dtype=torch.bfloat16) * 0.2
                    v_dyn = torch.randn(total_t, H_kv * W, device=self.device, dtype=torch.bfloat16) * 0.2
                else:
                    k_conv_w = torch.randn(H_kv * D, W, device=self.device, dtype=torch.bfloat16) * 0.3
                    v_conv_w = torch.randn(H_kv * D, W, device=self.device, dtype=torch.bfloat16) * 0.3
                    k_dyn = None
                    v_dyn = None

                # rel_proj shape: [D_rel, extent]
                rel_proj = torch.randn(D_rel, extent, device=self.device, dtype=torch.bfloat16) * 0.2
                rel_proj_shifted = shift_rel_proj(rel_proj, is_local)

                block_table = torch.tensor(
                    [[0, 3, 6], [1, 4, 7]], device=self.device, dtype=torch.int32
                )
                kv_cache = torch.zeros(
                    10, 2, H_kv, page_size, D, device=self.device, dtype=torch.bfloat16
                )
                key_cache = kv_cache[:, 0].transpose(1, 2)
                value_cache = kv_cache[:, 1].transpose(1, 2)
                conv_cache = torch.zeros(
                    10, page_size, 2 * H_kv * D, device=self.device, dtype=torch.bfloat16
                )

                pos = torch.cat(
                    [torch.arange(L, device=self.device, dtype=torch.int32) for L in seq_lens]
                )
                seq_idx = torch.cat(
                    [torch.full((L,), r, device=self.device, dtype=torch.int32) for r, L in enumerate(seq_lens)]
                )
                qstart = torch.cat(
                    [
                        torch.full((seq_lens[0],), 0, device=self.device, dtype=torch.int32),
                        torch.full((seq_lens[1],), seq_lens[0], device=self.device, dtype=torch.int32),
                    ]
                )
                slots = []
                for r, L in enumerate(seq_lens):
                    p = torch.arange(L, device=self.device, dtype=torch.int64)
                    slots.append(block_table[r, p // page_size].long() * page_size + (p % page_size))
                slot_mapping = torch.cat(slots)
                cu = torch.tensor([0, seq_lens[0], total_t], device=self.device, dtype=torch.int32)
                cache_seqlens = torch.tensor(seq_lens, device=self.device, dtype=torch.int32)
                tau = None if is_local else compute_log_scaling_tau(pos, 16, 0.1)

                q_out = torch.empty_like(q_in)
                rel_out = torch.empty(
                    (total_t + 128, H, extent + 256), device=self.device, dtype=torch.bfloat16
                )
                attention_prologue(
                    q_in,
                    r_in,
                    k_in,
                    v_in,
                    q_scale,
                    r_scale,
                    tau,
                    rel_proj_shifted,
                    k_conv_w,
                    v_conv_w,
                    k_dyn,
                    v_dyn,
                    conv_cache,
                    0,
                    H_kv * D,
                    pos,
                    block_table,
                    seq_idx,
                    slot_mapping,
                    qstart,
                    key_cache,
                    value_cache,
                    slot_mapping,
                    q_out,
                    rel_out,
                    cu,
                    cache_seqlens,
                    clip_threshold=qkr_clip,
                    rel_threshold=rel_clip,
                    norm_eps=eps,
                    clip_eps=eps,
                )

                out = torch.empty(total_t, H * D, device=self.device, dtype=torch.bfloat16)
                rel_paged_attention(
                    q_out,
                    key_cache,
                    value_cache,
                    rel_out,
                    gate,
                    sinks,
                    out,
                    block_table=block_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu,
                    max_query_len=max_q,
                    softmax_scale=D**-0.5,
                    window=window,
                    num_splits=1,
                )

                # Reference in FP32
                ref_outs = []
                offset_t = 0
                conv_scale = (W * (2 if dynamic_conv else 1) + 1) ** -0.5
                for r_i, L in enumerate(seq_lens):
                    sl = slice(offset_t, offset_t + L)
                    offset_t += L
                    qs = _ref_l2_clip(q_in[sl], q_scale, qkr_clip, eps).float()
                    rs = _ref_l2_clip(r_in[sl], r_scale, rel_clip, eps).float()
                    if tau is not None:
                        qs = qs * tau[sl, None, None]
                        rs = rs * tau[sl, None, None]
                    ks_raw = k_in[sl].float()
                    vs_raw = v_in[sl].float()
                    ks_conv = ks_raw.clone()
                    vs_conv = vs_raw.clone()
                    for t in range(L):
                        for k_idx in range(W):
                            lag = k_idx if dynamic_conv else (W - 1 - k_idx)
                            src_t = t - lag
                            if src_t >= 0:
                                if dynamic_conv:
                                    kd = k_dyn[sl][t].view(H_kv, W)[:, lag].repeat_interleave(D).float()
                                    vd = v_dyn[sl][t].view(H_kv, W)[:, lag].repeat_interleave(D).float()
                                    wk = k_conv_w[lag].float() + kd
                                    wv = v_conv_w[lag].float() + vd
                                else:
                                    wk = k_conv_w[:, k_idx].float()
                                    wv = v_conv_w[:, k_idx].float()
                                ks_conv[t] += ks_raw[src_t] * wk
                                vs_conv[t] += vs_raw[src_t] * wv
                    ks_conv = (ks_conv * conv_scale).to(torch.bfloat16)
                    vs_conv = (vs_conv * conv_scale).to(torch.bfloat16)
                    ks = _ref_l2_clip(ks_conv.view(L, H_kv, D), None, qkr_clip, eps).float()
                    vs = _ref_rms_norm(vs_conv.view(L, H_kv, D), None, eps).float()
                    ks_rep = ks.repeat_interleave(H // H_kv, dim=1)
                    vs_rep = vs.repeat_interleave(H // H_kv, dim=1)

                    scores = torch.einsum("thd,shd->hts", qs, ks_rep) * (D**-0.5)
                    q_pos = torch.arange(L, device=self.device)[:, None]
                    k_pos = torch.arange(L, device=self.device)[None, :]
                    dist = q_pos - k_pos
                    visible = dist >= 0
                    if window > 0:
                        visible = visible & (dist < window)
                    rel_full = torch.einsum("thd,de->hte", rs, rel_proj.float())
                    in_ext = visible & (dist < extent)
                    dist_clamped = dist.clamp(0, extent - 1)
                    bias = rel_full[:, torch.arange(L, device=self.device)[:, None], dist_clamped]
                    scores = scores + torch.where(in_ext.unsqueeze(0), bias, 0.0)
                    scores = scores.masked_fill(~visible.unsqueeze(0), float("-inf"))
                    lse = torch.logsumexp(scores, dim=-1)
                    probs = torch.softmax(scores, dim=-1)
                    attn_o = torch.einsum("hts,shd->thd", probs, vs_rep)
                    g = torch.sigmoid(gate[sl].view(L, H, D).float())
                    sk = torch.sigmoid(lse.t() - sinks[sl].float()).unsqueeze(-1)
                    ref_outs.append((attn_o * g * sk).reshape(L, H * D).to(torch.bfloat16))

                ref_cat = torch.cat(ref_outs, dim=0)
                torch.testing.assert_close(out, ref_cat, atol=4e-2, rtol=3e-2)

                # Multi-split decode must match single-split on the last token of each seq
                last_idx = [seq_lens[0] - 1, total_t - 1]
                q_dec = torch.stack([q_in[i] for i in last_idx], dim=0)
                k_dec = torch.stack([k_in[i] for i in last_idx], dim=0)
                v_dec = torch.stack([v_in[i] for i in last_idx], dim=0)
                r_dec = torch.stack([r_in[i] for i in last_idx], dim=0)
                pos_dec = torch.tensor(
                    [seq_lens[0] - 1, seq_lens[1] - 1], device=self.device, dtype=torch.int32
                )
                si_dec = torch.tensor([0, 1], device=self.device, dtype=torch.int32)
                qs_dec = torch.tensor([0, 1], device=self.device, dtype=torch.int32)
                slots_dec = torch.tensor(
                    [slot_mapping[i] for i in last_idx], device=self.device, dtype=torch.int64
                )
                cu_dec = torch.tensor([0, 1, 2], device=self.device, dtype=torch.int32)
                tau_dec = None if is_local else compute_log_scaling_tau(pos_dec, 16, 0.1)
                q_dec_out = torch.empty_like(q_dec)
                rel_dec_out = torch.empty(
                    (2 + 128, H, extent + 256), device=self.device, dtype=torch.bfloat16
                )
                attention_prologue(
                    q_dec,
                    r_dec,
                    k_dec,
                    v_dec,
                    q_scale,
                    r_scale,
                    tau_dec,
                    rel_proj_shifted,
                    k_conv_w,
                    v_conv_w,
                    (
                        torch.stack([k_dyn[i] for i in last_idx], dim=0) if dynamic_conv else None
                    ),
                    (
                        torch.stack([v_dyn[i] for i in last_idx], dim=0) if dynamic_conv else None
                    ),
                    conv_cache,
                    0,
                    H_kv * D,
                    pos_dec,
                    block_table,
                    si_dec,
                    slots_dec,
                    qs_dec,
                    key_cache,
                    value_cache,
                    slots_dec,
                    q_dec_out,
                    rel_dec_out,
                    cu_dec,
                    cache_seqlens,
                    clip_threshold=qkr_clip,
                    rel_threshold=rel_clip,
                    norm_eps=eps,
                    clip_eps=eps,
                )
                gate_dec = torch.stack([gate[i] for i in last_idx], dim=0)
                sink_dec = torch.stack([sinks[i] for i in last_idx], dim=0)
                out_s1 = torch.empty(2, H * D, device=self.device, dtype=torch.bfloat16)
                out_s4 = torch.empty(2, H * D, device=self.device, dtype=torch.bfloat16)
                rel_paged_attention(
                    q_dec_out,
                    key_cache,
                    value_cache,
                    rel_dec_out,
                    gate_dec,
                    sink_dec,
                    out_s1,
                    block_table=block_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_dec,
                    max_query_len=1,
                    softmax_scale=D**-0.5,
                    window=window,
                    num_splits=1,
                )
                rel_paged_attention(
                    q_dec_out,
                    key_cache,
                    value_cache,
                    rel_dec_out,
                    gate_dec,
                    sink_dec,
                    out_s4,
                    block_table=block_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_dec,
                    max_query_len=1,
                    softmax_scale=D**-0.5,
                    window=window,
                    num_splits=4,
                )
                expected_dec = torch.stack([out[i] for i in last_idx], dim=0)
                torch.testing.assert_close(out_s1, expected_dec, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(out_s4, expected_dec, atol=2e-2, rtol=2e-2)

    def test_moe_bf16_mxfp8_nvfp4(self):
        E, top_k, D, inter = 8, 2, 128, 128
        route_scale = 8.0
        gate_cap = 4.0
        up_cap = 25.0

        for scheme in ("bfloat16", "mxfp8", "nvfp4"):
            w13_bf16 = torch.randn(E, 2 * inter, D, device=self.device, dtype=torch.bfloat16) * 0.2
            w2_bf16 = torch.randn(E, D, inter, device=self.device, dtype=torch.bfloat16) * 0.2
            gate_w = torch.randn(E, D, device=self.device, dtype=torch.bfloat16) * 0.2
            bias = torch.randn(E, device=self.device, dtype=torch.float32) * 0.3

            if scheme == "bfloat16":
                w13, w13_s, w13_a, w13_d = w13_bf16, None, None, None
                w2, w2_s, w2_a, w2_d = w2_bf16, None, None, None
                w13_ref, w2_ref = w13_bf16.float(), w2_bf16.float()
            elif scheme == "mxfp8":
                w13, w13_s = _pack_mxfp8(w13_bf16)
                w2, w2_s = _pack_mxfp8(w2_bf16)
                w13_a = w13_d = w2_a = w2_d = None
                w13_ref = dequant_mxfp8_weight(w13, w13_s).float()
                w2_ref = dequant_mxfp8_weight(w2, w2_s).float()
            else:
                w13, w13_s, w13_a, w13_d = _pack_nvfp4(w13_bf16)
                w2, w2_s, w2_a, w2_d = _pack_nvfp4(w2_bf16)
                w13_ref = dequant_nvfp4_weight(w13, w13_s, w13_a, w13_d).float()
                w2_ref = dequant_nvfp4_weight(w2, w2_s, w2_a, w2_d).float()

            for T in (1, 9, 37):
                x = torch.randn(T, D, device=self.device, dtype=torch.bfloat16)
                ids, weights = select_experts(x, gate_w, bias, top_k, route_scale)
                out = run_inkling2_experts(
                    x,
                    ids,
                    weights,
                    expert_format=scheme,
                    w13_weight=w13,
                    w2_weight=w2,
                    w13_scale=w13_s,
                    w2_scale=w2_s,
                    w13_amax=w13_a,
                    w13_denom=w13_d,
                    w2_amax=w2_a,
                    w2_denom=w2_d,
                    gate_cap=gate_cap,
                    up_cap=up_cap,
                )

                # Reference MoE in FP32
                router_logits = F.linear(x.float(), gate_w.float())
                scores = torch.sigmoid(router_logits) + bias
                ref_ids = torch.topk(scores, top_k, dim=-1).indices
                sel_logits = router_logits.gather(1, ref_ids)
                ref_w = torch.softmax(F.logsigmoid(sel_logits), dim=-1) * route_scale
                torch.testing.assert_close(weights, ref_w, atol=1e-4, rtol=1e-4)

                ref_out = torch.zeros(T, D, device=self.device, dtype=torch.float32)
                xf = x.float()
                for t in range(T):
                    for k_i in range(top_k):
                        eid = int(ref_ids[t, k_i])
                        rw = ref_w[t, k_i]
                        gu = F.linear(xf[t : t + 1], w13_ref[eid]).to(torch.bfloat16).float()
                        g = gu[:, 0::2]
                        u = gu[:, 1::2]
                        g_c = gate_cap * torch.tanh(g / gate_cap)
                        u_c = up_cap * torch.tanh(u / up_cap)
                        act = ((g_c * torch.sigmoid(g)) * u_c * rw).to(torch.bfloat16).float()
                        dn = F.linear(act, w2_ref[eid]).to(torch.bfloat16).float()
                        ref_out[t] += dn[0]

                torch.testing.assert_close(
                    out,
                    ref_out.to(torch.bfloat16),
                    atol=5e-2,
                    rtol=3e-2,
                    msg=f"MoE mismatch for scheme={scheme}, T={T}",
                )


if __name__ == "__main__":
    unittest.main()
