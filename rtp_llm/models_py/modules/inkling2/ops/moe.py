"""Inkling2 MoE ops: exact router, softcapped SiTU activation, and NVFP4/MXFP8/BF16 expert GEMMs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as tldevice
except ImportError:
    from triton.language import math as tldevice

_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def linear_k_groups(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """`x @ weight.T` accumulated in fp32 over ordered 1024-wide K groups."""
    hidden = x.shape[-1]
    if hidden <= 1024:
        out = torch.mm(x.float(), weight.float().t())
        return out.to(out_dtype)
    total = None
    for k0 in range(0, hidden, 1024):
        k1 = min(k0 + 1024, hidden)
        part = torch.mm(x[:, k0:k1].float(), weight[:, k0:k1].float().t())
        total = part if total is None else total + part
    assert total is not None
    return total.to(out_dtype)


def select_experts(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    topk: int,
    route_scale: float,
    expert_start: int = 0,
    expert_end: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Inkling2 router: sigmoid + bias top-k (lower index breaks ties),
    log-sigmoid softmax renormalization scaled by `route_scale`.

    Returns:
        local_ids: int32 `[T, topk]` local expert index in `[0, local_E)`, or -1 if non-local.
        weights: float32 `[T, topk]` routing weights (gammas).
    """
    num_experts = gate_weight.shape[0]
    if expert_end is None:
        expert_end = num_experts
    logits = linear_k_groups(x.contiguous(), gate_weight, out_dtype=torch.float32)
    selection = torch.sigmoid(logits) + gate_bias.float()
    # torch.topk with sorted=True breaks ties by smallest index on stable inputs;
    # match Inkling2's exact key order by taking topk on fp32 selection scores.
    _, ids = torch.topk(selection, k=topk, dim=-1, largest=True, sorted=True)
    selected_logits = logits.gather(-1, ids)
    log_probs = torch.nn.functional.logsigmoid(selected_logits)
    weights = torch.softmax(log_probs, dim=-1) * route_scale
    local_ids = torch.where(
        (ids >= expert_start) & (ids < expert_end),
        ids - expert_start,
        torch.full_like(ids, -1),
    ).to(torch.int32)
    return local_ids, weights


@triton.jit
def _softcap(x, CAP: tl.constexpr):
    if CAP > 0:
        x = CAP * tldevice.tanh(tl.div_rn(x, CAP))
    return x


@triton.jit
def _situ_kernel(
    GateUp,
    Gammas,
    Out,
    N: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < N
    gate = tl.load(GateUp + row * (2 * N) + 2 * col, mask, other=0).to(tl.float32)
    up = tl.load(GateUp + row * (2 * N) + 2 * col + 1, mask, other=0).to(tl.float32)
    gamma = tl.load(Gammas + row)
    sig = tl.div_rn(1.0, 1.0 + tldevice.exp(-gate))
    gate_c = _softcap(gate, GATE_CAP)
    up_c = _softcap(up, UP_CAP)
    val = ((gate_c * sig) * up_c) * gamma
    tl.store(Out + row * N + col, val.to(tl.bfloat16), mask)


def softcap_swiglu(
    gate_up: torch.Tensor,
    gammas: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Interleaved `(gate, up)` softcapped SwiGLU times routing weight `gammas`."""
    rows, width = gate_up.shape
    n = width // 2
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=gate_up.device)
    if rows == 0:
        return out
    block = min(triton.next_power_of_2(n), 256)
    _situ_kernel[(rows, triton.cdiv(n, block))](
        gate_up.contiguous(),
        gammas.contiguous(),
        out,
        N=n,
        GATE_CAP=gate_cap,
        UP_CAP=up_cap,
        BLOCK=block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def dequant_nvfp4_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    amax: torch.Tensor,
    denominator: torch.Tensor,
) -> torch.Tensor:
    """Dequantize Inkling2 NVFP4 weights `[..., N, K//2]` to float32 `[..., N, K]`."""
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=weight.device)
    lo = lut[(weight & 0xF).long()]
    hi = lut[((weight >> 4) & 0xF).long()]
    vals = torch.stack([lo, hi], dim=-1).flatten(-2)
    outer = (amax.float() / denominator.float()).reshape(*amax.shape, 1, 1)
    return vals * scale.float().repeat_interleave(16, dim=-1) * outer


def dequant_mxfp8_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize Inkling2 MXFP8 weights `[..., N, K]` with UE8M0 scales to float32."""
    exp_u32 = scale.to(torch.int32)
    scale_f32 = torch.where(exp_u32 == 0, 0x00400000, exp_u32 << 23).view(torch.float32)
    return weight.float() * scale_f32.repeat_interleave(32, dim=-1)


@triton.jit
def _e2m1_decode(nibble):
    """Decode unsigned 4-bit E2M1 nibble [0..15] to float32."""
    sign = tl.where((nibble & 8) != 0, -1.0, 1.0)
    mag = nibble & 7
    val = tl.where(
        mag == 0,
        0.0,
        tl.where(
            mag == 1,
            0.5,
            tl.where(
                mag == 2,
                1.0,
                tl.where(
                    mag == 3,
                    1.5,
                    tl.where(
                        mag == 4,
                        2.0,
                        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return sign * val


@triton.jit
def _nvfp4_expert_gemm_kernel(
    A,
    W,
    WScale,
    WAmax,
    WDenom,
    Out,
    SortedTokenIds,
    TileExpert,
    TileRowStart,
    TileRowEnd,
    NumTiles,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile_id = tl.program_id(0)
    if tile_id >= tl.load(NumTiles):
        return
    n_tile = tl.program_id(1)
    expert = tl.load(TileExpert + tile_id).to(tl.int64)
    row_start = tl.load(TileRowStart + tile_id)
    row_end = tl.load(TileRowEnd + tile_id)

    rm = row_start + tl.arange(0, BM)
    r_mask = rm < row_end
    tok_ids = tl.load(SortedTokenIds + rm, mask=r_mask, other=0).to(tl.int64)

    cn = n_tile * BN + tl.arange(0, BN)
    n_mask = cn < N

    outer = tl.load(WAmax + expert) / tl.load(WDenom)
    w_base = W + expert * N * (K // 2)
    ws_base = WScale + expert * N * (K // 16)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    HALF_BK: tl.constexpr = BK // 2
    GROUPS_BK: tl.constexpr = BK // 16
    for k0 in range(0, K, BK):
        kp_lo = k0 + 2 * tl.arange(0, HALF_BK)
        kp_hi = kp_lo + 1
        a_lo = tl.load(
            A + tok_ids[:, None] * K + kp_lo[None, :],
            mask=r_mask[:, None] & (kp_lo[None, :] < K),
            other=0.0,
        ).to(tl.bfloat16)
        a_hi = tl.load(
            A + tok_ids[:, None] * K + kp_hi[None, :],
            mask=r_mask[:, None] & (kp_hi[None, :] < K),
            other=0.0,
        ).to(tl.bfloat16)

        pk = (k0 // 2) + tl.arange(0, HALF_BK)
        w_packed = tl.load(
            w_base + cn[:, None].to(tl.int64) * (K // 2) + pk[None, :],
            mask=n_mask[:, None] & (pk[None, :] < K // 2),
            other=0,
        ).to(tl.int32)
        gk = (k0 // 16) + tl.arange(0, GROUPS_BK)
        ws = tl.load(
            ws_base + cn[:, None].to(tl.int64) * (K // 16) + gk[None, :],
            mask=n_mask[:, None] & (gk[None, :] < K // 16),
            other=0.0,
        ).to(tl.float32)
        # Broadcast group-16 scale across 8 pairs per group
        ws_pair = tl.reshape(
            tl.broadcast_to(ws[:, :, None], (BN, GROUPS_BK, 8)), (BN, HALF_BK)
        )
        w_lo = (_e2m1_decode(w_packed & 0xF) * ws_pair).to(tl.bfloat16)
        w_hi = (_e2m1_decode((w_packed >> 4) & 0xF) * ws_pair).to(tl.bfloat16)

        acc = tl.dot(a_lo, tl.trans(w_lo), acc)
        acc = tl.dot(a_hi, tl.trans(w_hi), acc)

    acc = acc * outer
    tl.store(
        Out + rm[:, None].to(tl.int64) * N + cn[None, :],
        acc.to(tl.bfloat16),
        mask=r_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _mxfp8_expert_gemm_kernel(
    A,
    W,
    WScale,
    Out,
    SortedTokenIds,
    TileExpert,
    TileRowStart,
    TileRowEnd,
    NumTiles,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile_id = tl.program_id(0)
    if tile_id >= tl.load(NumTiles):
        return
    n_tile = tl.program_id(1)
    expert = tl.load(TileExpert + tile_id).to(tl.int64)
    row_start = tl.load(TileRowStart + tile_id)
    row_end = tl.load(TileRowEnd + tile_id)

    rm = row_start + tl.arange(0, BM)
    r_mask = rm < row_end
    tok_ids = tl.load(SortedTokenIds + rm, mask=r_mask, other=0).to(tl.int64)

    cn = n_tile * BN + tl.arange(0, BN)
    n_mask = cn < N

    w_base = W + expert * N * K
    ws_base = WScale + expert * N * (K // 32)
    GROUPS_BK: tl.constexpr = BK // 32

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        a = tl.load(
            A + tok_ids[:, None] * K + kk[None, :],
            mask=r_mask[:, None] & (kk[None, :] < K),
            other=0.0,
        ).to(tl.bfloat16)
        w_raw = tl.load(
            w_base + cn[:, None].to(tl.int64) * K + kk[None, :],
            mask=n_mask[:, None] & (kk[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        gk = (k0 // 32) + tl.arange(0, GROUPS_BK)
        exps = tl.load(
            ws_base + cn[:, None].to(tl.int64) * (K // 32) + gk[None, :],
            mask=n_mask[:, None] & (gk[None, :] < K // 32),
            other=0,
        ).to(tl.uint32)
        sc = tl.where(exps == 0, 0x00400000, exps << 23).to(tl.float32, bitcast=True)
        sc_full = tl.reshape(tl.broadcast_to(sc[:, :, None], (BN, GROUPS_BK, 32)), (BN, BK))
        w = (w_raw * sc_full).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)

    tl.store(
        Out + rm[:, None].to(tl.int64) * N + cn[None, :],
        acc.to(tl.bfloat16),
        mask=r_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _bf16_expert_gemm_kernel(
    A,
    W,
    Out,
    SortedTokenIds,
    TileExpert,
    TileRowStart,
    TileRowEnd,
    NumTiles,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile_id = tl.program_id(0)
    if tile_id >= tl.load(NumTiles):
        return
    n_tile = tl.program_id(1)
    expert = tl.load(TileExpert + tile_id).to(tl.int64)
    row_start = tl.load(TileRowStart + tile_id)
    row_end = tl.load(TileRowEnd + tile_id)

    rm = row_start + tl.arange(0, BM)
    r_mask = rm < row_end
    tok_ids = tl.load(SortedTokenIds + rm, mask=r_mask, other=0).to(tl.int64)

    cn = n_tile * BN + tl.arange(0, BN)
    n_mask = cn < N
    w_base = W + expert * N * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        a = tl.load(
            A + tok_ids[:, None] * K + kk[None, :],
            mask=r_mask[:, None] & (kk[None, :] < K),
            other=0.0,
        ).to(tl.bfloat16)
        w = tl.load(
            w_base + cn[:, None].to(tl.int64) * K + kk[None, :],
            mask=n_mask[:, None] & (kk[None, :] < K),
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)

    tl.store(
        Out + rm[:, None].to(tl.int64) * N + cn[None, :],
        acc.to(tl.bfloat16),
        mask=r_mask[:, None] & n_mask[None, :],
    )


def _plan_expert_tiles(
    local_ids: torch.Tensor,
    num_local_experts: int,
    block_m: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Group valid local `(token, slot)` assignments into expert-homogeneous tiles."""
    device = local_ids.device
    num_tokens, topk = local_ids.shape
    flat_ids = local_ids.reshape(-1)
    valid_mask = flat_ids >= 0
    valid_flat_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    num_valid = int(valid_flat_pos.numel())
    if num_valid == 0:
        empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        return (
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            torch.zeros(1, dtype=torch.int32, device=device),
            0,
        )

    valid_experts = flat_ids[valid_flat_pos]
    order = torch.argsort(valid_experts, stable=True)
    sorted_experts = valid_experts[order]
    sorted_flat_pos = valid_flat_pos[order]
    sorted_token_ids = (sorted_flat_pos // topk).to(torch.int32)

    counts = torch.bincount(sorted_experts, minlength=num_local_experts)
    starts = torch.cumsum(counts, dim=0) - counts
    counts_cpu = counts.tolist()
    starts_cpu = starts.tolist()

    tile_experts = []
    tile_starts = []
    tile_ends = []
    for e, (s, c) in enumerate(zip(starts_cpu, counts_cpu)):
        if c == 0:
            continue
        for off in range(0, c, block_m):
            tile_experts.append(e)
            tile_starts.append(s + off)
            tile_ends.append(s + min(off + block_m, c))

    num_tiles = len(tile_experts)
    tile_expert_t = torch.tensor(tile_experts, dtype=torch.int32, device=device)
    tile_start_t = torch.tensor(tile_starts, dtype=torch.int32, device=device)
    tile_end_t = torch.tensor(tile_ends, dtype=torch.int32, device=device)
    num_tiles_t = torch.tensor([num_tiles], dtype=torch.int32, device=device)
    return (
        sorted_token_ids,
        sorted_flat_pos.to(torch.int64),
        tile_expert_t,
        tile_start_t,
        tile_end_t,
        num_tiles_t,
        num_tiles,
    )


def run_inkling2_experts(
    x: torch.Tensor,
    local_ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    expert_format: str,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    w13_amax: torch.Tensor | None = None,
    w13_denom: torch.Tensor | None = None,
    w2_amax: torch.Tensor | None = None,
    w2_denom: torch.Tensor | None = None,
    gate_cap: float = 0.0,
    up_cap: float = 0.0,
) -> torch.Tensor:
    """Execute local routed experts (NVFP4, MXFP8, or BF16) and combine in fp32 -> bf16."""
    num_tokens, hidden_size = x.shape
    num_local_experts = w13_weight.shape[0]
    out = torch.zeros((num_tokens, hidden_size), dtype=x.dtype, device=x.device)
    if num_tokens == 0:
        return out

    block_m = 16 if num_tokens <= 32 else 32 if num_tokens <= 256 else 64
    (
        sorted_token_ids,
        sorted_flat_pos,
        tile_expert,
        tile_start,
        tile_end,
        num_tiles_t,
        num_tiles,
    ) = _plan_expert_tiles(local_ids, num_local_experts, block_m)
    num_valid = int(sorted_token_ids.numel())
    if num_valid == 0:
        return out

    n13 = w13_weight.shape[1]
    inter = n13 // 2
    n2 = w2_weight.shape[1]
    gate_up = torch.empty((num_valid, n13), dtype=torch.bfloat16, device=x.device)
    down = torch.empty((num_valid, n2), dtype=torch.bfloat16, device=x.device)
    identity_rows = torch.arange(num_valid, dtype=torch.int32, device=x.device)
    sorted_gammas = weights.reshape(-1)[sorted_flat_pos].contiguous()

    bn = 64
    if expert_format == "nvfp4":
        assert (
            w13_scale is not None
            and w2_scale is not None
            and w13_amax is not None
            and w13_denom is not None
            and w2_amax is not None
            and w2_denom is not None
        )
        bk13 = 128 if hidden_size % 128 == 0 else 64
        _nvfp4_expert_gemm_kernel[(num_tiles, triton.cdiv(n13, bn))](
            x.contiguous(),
            w13_weight,
            w13_scale,
            w13_amax,
            w13_denom,
            gate_up,
            sorted_token_ids,
            tile_expert,
            tile_start,
            tile_end,
            num_tiles_t,
            N=n13,
            K=hidden_size,
            BM=block_m,
            BN=bn,
            BK=bk13,
            num_warps=4,
            num_stages=2,
        )
        activated = softcap_swiglu(gate_up, sorted_gammas, gate_cap, up_cap)
        bk2 = 128 if inter % 128 == 0 else 64
        _nvfp4_expert_gemm_kernel[(num_tiles, triton.cdiv(n2, bn))](
            activated,
            w2_weight,
            w2_scale,
            w2_amax,
            w2_denom,
            down,
            identity_rows,
            tile_expert,
            tile_start,
            tile_end,
            num_tiles_t,
            N=n2,
            K=inter,
            BM=block_m,
            BN=bn,
            BK=bk2,
            num_warps=4,
            num_stages=2,
        )
    elif expert_format == "mxfp8":
        assert w13_scale is not None and w2_scale is not None
        bk13 = 128 if hidden_size % 128 == 0 else 64
        _mxfp8_expert_gemm_kernel[(num_tiles, triton.cdiv(n13, bn))](
            x.contiguous(),
            w13_weight,
            w13_scale,
            gate_up,
            sorted_token_ids,
            tile_expert,
            tile_start,
            tile_end,
            num_tiles_t,
            N=n13,
            K=hidden_size,
            BM=block_m,
            BN=bn,
            BK=bk13,
            num_warps=4,
            num_stages=2,
        )
        activated = softcap_swiglu(gate_up, sorted_gammas, gate_cap, up_cap)
        bk2 = 128 if inter % 128 == 0 else 64
        _mxfp8_expert_gemm_kernel[(num_tiles, triton.cdiv(n2, bn))](
            activated,
            w2_weight,
            w2_scale,
            down,
            identity_rows,
            tile_expert,
            tile_start,
            tile_end,
            num_tiles_t,
            N=n2,
            K=inter,
            BM=block_m,
            BN=bn,
            BK=bk2,
            num_warps=4,
            num_stages=2,
        )
    elif expert_format == "bfloat16":
        bk13 = 64
        _bf16_expert_gemm_kernel[(num_tiles, triton.cdiv(n13, bn))](
            x.contiguous(),
            w13_weight,
            gate_up,
            sorted_token_ids,
            tile_expert,
            tile_start,
            tile_end,
            num_tiles_t,
            N=n13,
            K=hidden_size,
            BM=block_m,
            BN=bn,
            BK=bk13,
            num_warps=4,
            num_stages=2,
        )
        activated = softcap_swiglu(gate_up, sorted_gammas, gate_cap, up_cap)
        bk2 = 64
        _bf16_expert_gemm_kernel[(num_tiles, triton.cdiv(n2, bn))](
            activated,
            w2_weight,
            down,
            identity_rows,
            tile_expert,
            tile_start,
            tile_end,
            num_tiles_t,
            N=n2,
            K=inter,
            BM=block_m,
            BN=bn,
            BK=bk2,
            num_warps=4,
            num_stages=2,
        )
    else:
        raise ValueError(f"Unsupported Inkling2 expert format: {expert_format!r}")

    # Accumulate routed expert contributions per token in fp32, round once to bf16.
    acc = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=x.device)
    acc.index_add_(0, sorted_token_ids.to(torch.int64), down.float())
    return acc.to(x.dtype)
