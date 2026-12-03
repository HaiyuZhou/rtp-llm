"""Inkling2 short convolution and attention prologue Triton kernels.

Conv-state cache layout: ``[num_blocks, page_size, conv_row_elems]`` in BF16.
Per token slot, streams sit at contiguous column offsets:
  * K: ``[k_offset, k_offset + local_kv_size)``
  * V: ``[v_offset, v_offset + local_kv_size)``
  * ATTN: ``[attn_offset, attn_offset + hidden_size)``
  * MLP: ``[mlp_offset, mlp_offset + hidden_size)``

Static convolution (fp32 accumulate, oldest tap first)::

    y = (sum_k w[c, k] * x[t - (W - 1) + k] + x[t]) * (W + 1) ** -0.5

Dynamic convolution (newest tap first, per-token per-head tap weights)::

    y = (sum_l (static_w[l, c] + dyn[t, head(c), l]) * x[t - l] + x[t])
        * (2 * W + 1) ** -0.5
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.inkling2.ops.norm import qr_clip_rel_tokens, rsqrt

_SHIFT_PAD = 512


@triton.jit
def _cached_taps(
    cache_ptr,
    cache_col,
    stride_c_blk,
    stride_c_n,
    N,
    c_mask,
    block_table_ptr,
    stride_bt,
    max_blocks,
    req,
    src,
    cached,
):
    safe_src = tl.maximum(src, 0)
    lblk = tl.minimum(safe_src // N, max_blocks - 1)
    blk = tl.load(block_table_ptr + req * stride_bt + lblk, mask=cached, other=0)
    return tl.load(
        cache_ptr
        + blk.to(tl.int64)[:, None] * stride_c_blk
        + (safe_src % N)[:, None] * stride_c_n
        + cache_col[None, :],
        mask=c_mask[None, :] & cached[:, None],
        other=0.0,
    ).to(tl.float32)


@triton.jit
def _tap_sum(
    x_ptr,
    stride_x,
    cache_ptr,
    cache_col,
    stride_c_blk,
    stride_c_n,
    N,
    weight_ptr,
    stride_w0,
    stride_w1,
    block_table_ptr,
    stride_bt,
    max_blocks,
    toff,
    coff,
    c_mask,
    tc_mask,
    pos,
    req,
    qstart,
    valid,
    cur,
    W: tl.constexpr,
    dyn_ptr,
    stride_dyn,
    HEAD_DIM: tl.constexpr,
    READ_CACHE: tl.constexpr = True,
):
    dtype = cache_ptr.dtype.element_ty
    acc = tl.zeros(cur.shape, dtype=tl.float32)
    for k in tl.static_range(W):
        lag = k if dyn_ptr is not None else W - 1 - k
        src = pos - lag
        row = toff - lag
        in_win = valid & (src >= 0)
        intra = in_win & (row >= qstart)
        cached = in_win & (row < qstart)
        xt = (
            tl.load(
                x_ptr + tl.maximum(row, 0)[:, None] * stride_x + coff[None, :],
                mask=c_mask[None, :] & intra[:, None],
                other=0.0,
            )
            .to(dtype)
            .to(tl.float32)
        )
        if READ_CACHE:
            xt += _cached_taps(
                cache_ptr,
                cache_col,
                stride_c_blk,
                stride_c_n,
                N,
                c_mask,
                block_table_ptr,
                stride_bt,
                max_blocks,
                req,
                src,
                cached,
            )
        if dyn_ptr is not None:
            w = tl.load(
                weight_ptr + lag * stride_w0 + coff * stride_w1, mask=c_mask, other=0
            ).to(tl.float32)
            dyn = tl.load(
                dyn_ptr
                + toff[:, None] * stride_dyn
                + (coff // HEAD_DIM)[None, :] * W
                + lag,
                mask=tc_mask,
                other=0,
            ).to(tl.float32)
            w = w[None, :] + dyn
        else:
            w = tl.load(
                weight_ptr + coff * stride_w0 + k * stride_w1, mask=c_mask, other=0
            )
            w = w.to(dtype).to(tl.float32)[None, :]
        acc = xt * w if dyn_ptr is not None and k == 0 else tl.fma(xt, w, acc)
    return acc


@triton.jit
def _conv(
    x_ptr,
    stride_x,
    cache_ptr,
    cache_col,
    stride_c_blk,
    stride_c_n,
    N,
    weight_ptr,
    stride_w0,
    stride_w1,
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    stride_bt,
    max_blocks,
    qstart_ptr,
    scale,
    toff,
    coff,
    t_mask,
    c_mask,
    W: tl.constexpr,
    dyn_ptr=None,
    stride_dyn=0,
    HEAD_DIM: tl.constexpr = 1,
    SKIP_IDLE_CACHE: tl.constexpr = False,
    tile_reads_cache=True,
):
    tc_mask = t_mask[:, None] & c_mask[None, :]
    slot = tl.load(slot_ptr + toff, mask=t_mask, other=-1)
    valid = slot >= 0
    pos = tl.load(pos_ptr + toff, mask=t_mask, other=0)
    req = tl.load(seq_idx_ptr + toff, mask=t_mask, other=0)
    qstart = tl.load(qstart_ptr + toff, mask=t_mask, other=0)

    dtype = cache_ptr.dtype.element_ty
    cur = tl.load(x_ptr + toff[:, None] * stride_x + coff[None, :], mask=tc_mask)
    cur = cur.to(dtype)
    safe_slot = tl.maximum(slot, 0)
    dst = (
        cache_ptr
        + (safe_slot // N)[:, None] * stride_c_blk
        + (safe_slot % N)[:, None] * stride_c_n
        + cache_col[None, :]
    )
    tl.store(dst, cur, mask=tc_mask & valid[:, None])

    if not SKIP_IDLE_CACHE or tile_reads_cache:
        acc = _tap_sum(
            x_ptr,
            stride_x,
            cache_ptr,
            cache_col,
            stride_c_blk,
            stride_c_n,
            N,
            weight_ptr,
            stride_w0,
            stride_w1,
            block_table_ptr,
            stride_bt,
            max_blocks,
            toff,
            coff,
            c_mask,
            tc_mask,
            pos,
            req,
            qstart,
            valid,
            cur,
            W,
            dyn_ptr,
            stride_dyn,
            HEAD_DIM,
            READ_CACHE=True,
        )
    else:
        acc = _tap_sum(
            x_ptr,
            stride_x,
            cache_ptr,
            cache_col,
            stride_c_blk,
            stride_c_n,
            N,
            weight_ptr,
            stride_w0,
            stride_w1,
            block_table_ptr,
            stride_bt,
            max_blocks,
            toff,
            coff,
            c_mask,
            tc_mask,
            pos,
            req,
            qstart,
            valid,
            cur,
            W,
            dyn_ptr,
            stride_dyn,
            HEAD_DIM,
            READ_CACHE=False,
        )
    return (acc + cur.to(tl.float32)) * scale


@triton.jit
def _sconv_kernel(
    x_ptr,
    cache_ptr,
    weight_ptr,
    out_ptr,
    res_ptr,
    addend_ptr,
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    T,
    C,
    stride_x,
    stride_c_blk,
    stride_c_n,
    stride_w0,
    stride_w1,
    stride_bt,
    max_blocks,
    N,
    scale,
    OFF,
    W: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SKIP_IDLE_CACHE: tl.constexpr,
):
    first = tl.program_id(0) * BT
    tile_reads_cache = True
    if SKIP_IDLE_CACHE:
        last = tl.minimum(first + BT, T) - 1
        tile_reads_cache = tl.load(qstart_ptr + last) > first - (W - 1)
    toff = first + tl.arange(0, BT)
    coff = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_mask = toff < T
    c_mask = coff < C
    y = _conv(
        x_ptr,
        stride_x,
        cache_ptr,
        OFF + coff,
        stride_c_blk,
        stride_c_n,
        N,
        weight_ptr,
        stride_w0,
        stride_w1,
        pos_ptr,
        seq_idx_ptr,
        slot_ptr,
        block_table_ptr,
        stride_bt,
        max_blocks,
        qstart_ptr,
        scale,
        toff,
        coff,
        t_mask,
        c_mask,
        W,
        SKIP_IDLE_CACHE=SKIP_IDLE_CACHE,
        tile_reads_cache=tile_reads_cache,
    ).to(out_ptr.dtype.element_ty)
    offs = toff[:, None] * C + coff[None, :]
    mask = t_mask[:, None] & c_mask[None, :]
    if HAS_ADDEND:
        acc = tl.load(addend_ptr + offs, mask, other=0).to(tl.float32)
        if HAS_RES:
            acc = tl.load(res_ptr + offs, mask, other=0).to(tl.float32) + acc
        y = (acc + y.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, y, mask=mask)


def short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Insert `x` into `cache [num_blocks, page_size, row_elems]` and run static conv.

    With `addend`, returns `(residual + addend) + y` accumulated in fp32
    (`residual` may alias `out`).
    """
    num_tokens, channels = x.shape
    if out is None:
        out = torch.empty((num_tokens, channels), dtype=cache.dtype, device=x.device)
    if num_tokens == 0:
        return out
    assert x.stride(1) == 1 and cache.stride(2) == 1 and out.is_contiguous()
    assert residual is None or addend is not None
    width = weight.shape[1]
    prefill = num_tokens > 256
    if num_tokens <= 8:
        block_t, block_c = 1, 1024
    else:
        block_t, block_c = (4, 256) if prefill else (2, 512)
    block_c = min(triton.next_power_of_2(channels), block_c)
    grid = (triton.cdiv(num_tokens, block_t), triton.cdiv(channels, block_c))
    _sconv_kernel[grid](
        x,
        cache,
        weight,
        out,
        residual if residual is not None else out,
        addend if addend is not None else out,
        positions,
        seq_idx,
        slot_mapping,
        block_table,
        query_start,
        num_tokens,
        channels,
        x.stride(0),
        cache.stride(0),
        cache.stride(1),
        weight.stride(0),
        weight.stride(1),
        block_table.stride(0),
        block_table.shape[1],
        cache.shape[1],
        (width + 1) ** -0.5,
        stream_offset,
        W=width,
        HAS_RES=residual is not None,
        HAS_ADDEND=addend is not None,
        BT=block_t,
        BLOCK_C=block_c,
        SKIP_IDLE_CACHE=prefill,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def shift_rel_proj(rel_proj: torch.Tensor, is_local: bool) -> torch.Tensor:
    """Return `(8, d_rel + 1, extent + 512)` shifted relative projection table."""
    d_rel, extent = rel_proj.shape
    shift = torch.arange(8, device=rel_proj.device)[:, None]
    y = torch.arange(extent + _SHIFT_PAD, device=rel_proj.device)
    dist = shift + extent + 256 - y
    outside = (dist < 0) | (dist >= extent)
    proj = rel_proj[:, dist.clamp(0, extent - 1)].transpose(0, 1)
    pad = (dist >= extent) if is_local else torch.zeros_like(outside)
    pad = (dist < 0) | pad
    pad = torch.zeros_like(proj[:, :1]).masked_fill(pad[:, None], float("-inf"))
    return torch.cat([proj.masked_fill(outside[:, None], 0), pad], 1).contiguous()


@triton.jit
def _kv_conv_tile(
    k_ptr,
    v_ptr,
    wk_ptr,
    wv_ptr,
    dk_ptr,
    dv_ptr,
    cache_ptr,
    key_cache_ptr,
    value_cache_ptr,
    kv_slot_ptr,
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    T,
    stride_k,
    stride_v,
    stride_w0,
    stride_w1,
    stride_dk,
    stride_dv,
    stride_c_blk,
    stride_c_n,
    k_cache_off,
    v_cache_off,
    stride_kv_blk,
    stride_kv_n,
    stride_kv_h,
    kv_block_size,
    stride_bt,
    max_blocks,
    N,
    scale,
    clip_threshold,
    clip_eps,
    norm_eps,
    W: tl.constexpr,
    D: tl.constexpr,
    DYNAMIC: tl.constexpr,
    BT: tl.constexpr,
):
    toff = tl.program_id(0) * BT + tl.arange(0, BT)
    head = tl.program_id(1)
    is_v = tl.program_id(2) == 1
    d_idx = tl.arange(0, D)
    coff = head * D + d_idx
    t_mask = toff < T
    if is_v:
        x_ptr = v_ptr
        w_ptr = wv_ptr
        dyn_ptr = dv_ptr
        stride_x = stride_v
        stride_dyn = stride_dv
        stream_off = v_cache_off
    else:
        x_ptr = k_ptr
        w_ptr = wk_ptr
        dyn_ptr = dk_ptr
        stride_x = stride_k
        stride_dyn = stride_dk
        stream_off = k_cache_off

    y = _conv(
        x_ptr,
        stride_x,
        cache_ptr,
        stream_off + coff,
        stride_c_blk,
        stride_c_n,
        N,
        w_ptr,
        stride_w0,
        stride_w1,
        pos_ptr,
        seq_idx_ptr,
        slot_ptr,
        block_table_ptr,
        stride_bt,
        max_blocks,
        qstart_ptr,
        scale,
        toff,
        coff,
        t_mask,
        d_idx < D,
        W,
        dyn_ptr if DYNAMIC else None,
        stride_dyn,
        D,
    )
    y = y.to(k_ptr.dtype.element_ty).to(tl.float32)
    sum_sq = tl.sum(y * y, axis=1)
    if is_v:
        y = y * rsqrt(tl.div_rn(sum_sq, D) + norm_eps)[:, None]
        cache = value_cache_ptr
    else:
        norm = tl.where(sum_sq > 0, sum_sq * rsqrt(sum_sq), 0.0)
        y = y * tl.minimum(tl.div_rn(clip_threshold, norm + clip_eps), 1.0)[:, None]
        cache = key_cache_ptr
    kv_slot = tl.load(kv_slot_ptr + toff, mask=t_mask, other=-1)
    safe = tl.maximum(kv_slot, 0)
    dst = (
        cache
        + (safe // kv_block_size)[:, None] * stride_kv_blk
        + (safe % kv_block_size)[:, None] * stride_kv_n
        + head * stride_kv_h
        + d_idx[None, :]
    )
    tl.store(dst, y.to(cache.dtype.element_ty), mask=(kv_slot >= 0)[:, None])


@triton.jit
def _attn_prologue_kernel(
    k_ptr,
    v_ptr,
    wk_ptr,
    wv_ptr,
    dk_ptr,
    dv_ptr,
    cache_ptr,
    key_cache_ptr,
    value_cache_ptr,
    kv_slot_ptr,
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    T,
    stride_k,
    stride_v,
    stride_w0,
    stride_w1,
    stride_dk,
    stride_dv,
    stride_c_blk,
    stride_c_n,
    k_cache_off,
    v_cache_off,
    stride_kv_blk,
    stride_kv_n,
    stride_kv_h,
    kv_block_size,
    stride_bt,
    max_blocks,
    N,
    scale,
    clip_threshold,
    clip_eps,
    norm_eps,
    q_ptr,
    r_ptr,
    q_scale_ptr,
    r_scale_ptr,
    tau_ptr,
    rel_proj_ptr,
    q_out_ptr,
    rel_out_ptr,
    cu_seqlens_q_ptr,
    seq_lens_ptr,
    stride_q,
    stride_r,
    rel_threshold,
    W: tl.constexpr,
    D: tl.constexpr,
    DYNAMIC: tl.constexpr,
    BT: tl.constexpr,
    HQ: tl.constexpr,
    D_REL: tl.constexpr,
    E: tl.constexpr,
    SHIFT_W: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_E: tl.constexpr,
    QR_TOKENS: tl.constexpr,
    FUSE_QR: tl.constexpr,
):
    if FUSE_QR and tl.program_id(2) >= 2:
        if tl.program_id(1) * QR_TOKENS < BT:
            qr_clip_rel_tokens(
                tl.program_id(0) * BT + tl.program_id(1) * QR_TOKENS,
                QR_TOKENS,
                tl.program_id(2) - 3,
                T,
                q_ptr,
                r_ptr,
                q_scale_ptr,
                r_scale_ptr,
                tau_ptr,
                rel_proj_ptr,
                q_out_ptr,
                rel_out_ptr,
                seq_idx_ptr,
                cu_seqlens_q_ptr,
                seq_lens_ptr,
                stride_q,
                stride_r,
                clip_threshold,
                rel_threshold,
                clip_eps,
                HQ,
                D,
                D_REL,
                E,
                SHIFT_W,
                HAS_TAU,
                BLOCK_HQ,
                BLOCK_E,
            )
    else:
        _kv_conv_tile(
            k_ptr,
            v_ptr,
            wk_ptr,
            wv_ptr,
            dk_ptr,
            dv_ptr,
            cache_ptr,
            key_cache_ptr,
            value_cache_ptr,
            kv_slot_ptr,
            pos_ptr,
            seq_idx_ptr,
            slot_ptr,
            block_table_ptr,
            qstart_ptr,
            T,
            stride_k,
            stride_v,
            stride_w0,
            stride_w1,
            stride_dk,
            stride_dv,
            stride_c_blk,
            stride_c_n,
            k_cache_off,
            v_cache_off,
            stride_kv_blk,
            stride_kv_n,
            stride_kv_h,
            kv_block_size,
            stride_bt,
            max_blocks,
            N,
            scale,
            clip_threshold,
            clip_eps,
            norm_eps,
            W,
            D,
            DYNAMIC,
            BT,
        )


@triton.jit
def _qr_rel_kernel(
    q_ptr,
    r_ptr,
    q_scale_ptr,
    r_scale_ptr,
    tau_ptr,
    rel_proj_ptr,
    q_out_ptr,
    rel_out_ptr,
    seq_idx_ptr,
    cu_seqlens_q_ptr,
    seq_lens_ptr,
    T,
    stride_q,
    stride_r,
    clip_threshold,
    rel_threshold,
    clip_eps,
    HQ: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    E: tl.constexpr,
    SHIFT_W: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_E: tl.constexpr,
    QR_TOKENS: tl.constexpr,
):
    qr_clip_rel_tokens(
        tl.program_id(0) * QR_TOKENS,
        QR_TOKENS,
        tl.program_id(1) - 1,
        T,
        q_ptr,
        r_ptr,
        q_scale_ptr,
        r_scale_ptr,
        tau_ptr,
        rel_proj_ptr,
        q_out_ptr,
        rel_out_ptr,
        seq_idx_ptr,
        cu_seqlens_q_ptr,
        seq_lens_ptr,
        stride_q,
        stride_r,
        clip_threshold,
        rel_threshold,
        clip_eps,
        HQ,
        D,
        D_REL,
        E,
        SHIFT_W,
        HAS_TAU,
        BLOCK_HQ,
        BLOCK_E,
    )


_PROLOGUE_SPLIT_MIN_TOKENS = 2048


def attention_prologue(
    q: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    rel_proj: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
    conv_cache: torch.Tensor,
    k_cache_offset: int,
    v_cache_offset: int,
    positions: torch.Tensor,
    conv_block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    conv_slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    q_out: torch.Tensor,
    rel_out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    clip_threshold: float,
    rel_threshold: float,
    norm_eps: float,
    clip_eps: float = 1e-6,
) -> None:
    """Fused Inkling2 attention prologue: K/V short conv + K clip + V norm + Q/R clip + sheared rel logits."""
    num_tokens = kv_slot_mapping.shape[0]
    if num_tokens == 0:
        return
    num_heads, head_dim = key_cache.shape[2:]
    num_q_heads, d_rel = r.shape[1:]
    extent = rel_proj.shape[2] - _SHIFT_PAD
    assert rel_proj.shape[:2] == (8, d_rel + 1)
    assert k.stride(1) == v.stride(1) == 1 and conv_cache.stride(2) == 1
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert k_weight.stride() == v_weight.stride()
    assert q.shape[1:] == (num_q_heads, head_dim)
    assert q_out.shape == q.shape
    assert rel_out.shape == (q.shape[0] + 128, num_q_heads, extent + 256)
    assert q.stride(2) == 1 and q.stride(1) == head_dim
    assert r.stride(2) == 1 and r.stride(1) == d_rel
    assert q_out.is_contiguous() and rel_out.is_contiguous()
    assert q_scale.is_contiguous() and r_scale.is_contiguous()
    assert rel_proj.is_contiguous() and d_rel >= 16
    block_e = min(extent, 256)
    assert extent % block_e == 0

    dynamic = k_dynamic is not None
    if dynamic:
        assert k_dynamic is not None and v_dynamic is not None
        width = k_weight.shape[0]
        assert k_dynamic.stride(1) == v_dynamic.stride(1) == 1
        dyn_strides = (k_dynamic.stride(0), v_dynamic.stride(0))
    else:
        width = k_weight.shape[1]
        dyn_strides = (0, 0)

    block_t = 8 if num_tokens >= _PROLOGUE_SPLIT_MIN_TOKENS else 4
    qr_tokens = 8 if num_tokens >= _PROLOGUE_SPLIT_MIN_TOKENS else 0
    qr_blocks = 1 + (extent + 256) // block_e
    grid = (
        triton.cdiv(num_tokens, block_t),
        num_heads,
        2 + (0 if qr_tokens else qr_blocks),
    )
    tau_ptr = tau if tau is not None else positions
    _attn_prologue_kernel[grid](
        k,
        v,
        k_weight,
        v_weight,
        k_dynamic if dynamic else k_weight,
        v_dynamic if dynamic else v_weight,
        conv_cache,
        key_cache,
        value_cache,
        kv_slot_mapping,
        positions,
        seq_idx,
        conv_slot_mapping,
        conv_block_table,
        query_start,
        num_tokens,
        k.stride(0),
        v.stride(0),
        k_weight.stride(0),
        k_weight.stride(1),
        *dyn_strides,
        conv_cache.stride(0),
        conv_cache.stride(1),
        k_cache_offset,
        v_cache_offset,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.shape[1],
        conv_block_table.stride(0),
        conv_block_table.shape[1],
        conv_cache.shape[1],
        (width * (2 if dynamic else 1) + 1) ** -0.5,
        clip_threshold,
        clip_eps,
        norm_eps,
        q,
        r,
        q_scale,
        r_scale,
        tau_ptr,
        rel_proj,
        q_out,
        rel_out,
        cu_seqlens_q,
        seq_lens,
        q.stride(0),
        r.stride(0),
        rel_threshold,
        W=width,
        D=head_dim,
        DYNAMIC=dynamic,
        BT=block_t,
        HQ=num_q_heads,
        D_REL=d_rel,
        E=extent,
        SHIFT_W=rel_proj.shape[2],
        HAS_TAU=tau is not None,
        BLOCK_HQ=max(triton.next_power_of_2(num_q_heads), 16),
        BLOCK_E=block_e,
        QR_TOKENS=triton.cdiv(block_t, num_heads),
        FUSE_QR=not qr_tokens,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if qr_tokens:
        _qr_rel_kernel[(triton.cdiv(num_tokens, qr_tokens), qr_blocks)](
            q,
            r,
            q_scale,
            r_scale,
            tau_ptr,
            rel_proj,
            q_out,
            rel_out,
            seq_idx,
            cu_seqlens_q,
            seq_lens,
            num_tokens,
            q.stride(0),
            r.stride(0),
            clip_threshold,
            rel_threshold,
            clip_eps,
            HQ=num_q_heads,
            D=head_dim,
            D_REL=d_rel,
            E=extent,
            SHIFT_W=rel_proj.shape[2],
            HAS_TAU=tau is not None,
            BLOCK_HQ=max(triton.next_power_of_2(num_q_heads), 16),
            BLOCK_E=block_e,
            QR_TOKENS=qr_tokens,
            num_warps=4,
            enable_fp_fusion=False,
        )
