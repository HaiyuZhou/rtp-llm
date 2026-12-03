"""Batch and per-cache-group metadata extraction for Inkling2 on RTP-LLM."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass
class Inkling2CacheGroupMeta:
    """Block table and per-token flat slot mapping for one cache group tag."""

    block_table: torch.Tensor  # int32 [num_reqs, max_blocks]
    slot_mapping: torch.Tensor  # int64 [num_tokens] (-1 => skip)
    page_size: int


@dataclass
class Inkling2BatchMetadata:
    """Common per-step sequence geometry shared across Inkling2 layers."""

    num_reqs: int
    num_tokens: int
    max_query_len: int
    is_prefill: bool
    positions: torch.Tensor  # int32 [num_tokens]
    cu_seqlens_q: torch.Tensor  # int32 [num_reqs + 1]
    seq_lens: torch.Tensor  # int32 [num_reqs] total KV length incl. current tokens
    seq_idx: torch.Tensor  # int32 [num_tokens] owning request index
    query_start: torch.Tensor  # int32 [num_tokens] first token row of owning request
    groups: Dict[str, Inkling2CacheGroupMeta]


def _as_attention_map(attention_inputs: Any, kv_cache: Any) -> Dict[str, Any]:
    if attention_inputs is None:
        return {}
    if isinstance(attention_inputs, Mapping):
        return {str(k): v for k, v in attention_inputs.items()}
    tags = list(getattr(kv_cache, "group_tags", ()) or ()) if kv_cache is not None else []
    tag = str(tags[0]) if len(tags) == 1 else "default"
    return {tag: attention_inputs}


def _block_table_for(attn_in: Any, device: torch.device) -> Optional[torch.Tensor]:
    for attr in (
        "kv_cache_kernel_block_id_device",
        "kv_cache_block_id_device",
        "kv_cache_kernel_block_id",
        "kv_cache_block_id",
    ):
        bt = getattr(attn_in, attr, None)
        if isinstance(bt, torch.Tensor) and bt.numel() > 0:
            if bt.device != device or bt.dtype != torch.int32:
                bt = bt.to(device=device, dtype=torch.int32)
            return bt.contiguous()
    return None


def _page_size_for(kv_cache: Any, tag: str, layer_cache_fallback: Any = None) -> int:
    if kv_cache is not None:
        for fn in ("get_kernel_seq_size_per_block", "get_seq_size_per_block"):
            getter = getattr(kv_cache, fn, None)
            if callable(getter):
                try:
                    val = int(getter(tag))
                    if val > 0:
                        return val
                except Exception:
                    pass
    if layer_cache_fallback is not None:
        val = int(getattr(layer_cache_fallback, "seq_size_per_block", 0))
        if val > 0:
            return val
    return 64


def build_inkling2_metadata(
    inputs: Any,
    kv_cache: Any,
    device: torch.device,
) -> Inkling2BatchMetadata:
    """Build unified per-token and per-group paged metadata from `PyModelInputs`.

    Handles:
      * Pure decode (`is_prefill=False`, `sequence_lengths` = past token counts)
      * Target verify (`is_prefill=False`, `input_lengths` >= 1 per request)
      * Fresh prefill, chunked prefill, prefix-cached prefill (`is_prefill=True`)
      * Mixed decode + prefill batches (`is_prefill=True`, leading decodes then prefills)
    """
    attn_map = _as_attention_map(getattr(inputs, "attention_inputs", None), kv_cache)
    primary = next(iter(attn_map.values())) if attn_map else None

    num_tokens = int(inputs.input_ids.numel())
    if primary is None:
        positions = torch.arange(num_tokens, dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
        seq_idx = torch.zeros(num_tokens, dtype=torch.int32, device=device)
        query_start = torch.zeros(num_tokens, dtype=torch.int32, device=device)
        return Inkling2BatchMetadata(
            num_reqs=1 if num_tokens > 0 else 0,
            num_tokens=num_tokens,
            max_query_len=num_tokens,
            is_prefill=True,
            positions=positions,
            cu_seqlens_q=cu_seqlens,
            seq_lens=seq_lens,
            seq_idx=seq_idx,
            query_start=query_start,
            groups={},
        )

    is_prefill = bool(getattr(primary, "is_prefill", False))
    seq_lens_past_t = getattr(primary, "sequence_lengths", None)
    input_lens_t = getattr(primary, "input_lengths", None)
    prefix_lens_t = getattr(primary, "prefix_lengths", None)

    num_decode = (
        int(seq_lens_past_t.numel())
        if isinstance(seq_lens_past_t, torch.Tensor)
        else 0
    )
    input_lens_list = (
        [int(v) for v in input_lens_t.detach().cpu().tolist()]
        if isinstance(input_lens_t, torch.Tensor) and input_lens_t.numel() > 0
        else []
    )
    decode_past_list = (
        [int(v) for v in seq_lens_past_t.detach().cpu().tolist()]
        if isinstance(seq_lens_past_t, torch.Tensor) and num_decode > 0
        else []
    )
    prefix_lens_list = (
        [int(v) for v in prefix_lens_t.detach().cpu().tolist()]
        if isinstance(prefix_lens_t, torch.Tensor) and prefix_lens_t.numel() > 0
        else []
    )

    if not is_prefill:
        num_reqs = num_decode if num_decode > 0 else len(input_lens_list)
        # In RTP-LLM's PyWrappedModel, decode batches carry the original prompt
        # lengths in `input_lengths`, while each decode request executes exactly
        # 1 query token (matching `decode_cu_seqlens = arange(0, num_reqs + 1)`).
        # Target-verify arrives with `is_prefill=True` (`context_batch_size > 0`).
        q_lens = [1] * num_reqs
        past_lens = (
            decode_past_list[:num_reqs]
            if len(decode_past_list) >= num_reqs
            else [0] * num_reqs
        )
    else:
        num_reqs = len(input_lens_list)
        num_context = max(0, num_reqs - num_decode)
        if len(prefix_lens_list) < num_context:
            prefix_lens_list = prefix_lens_list + [0] * (
                num_context - len(prefix_lens_list)
            )
        q_lens = [1] * num_decode + list(input_lens_list[num_decode:])
        past_lens = decode_past_list[:num_decode] + prefix_lens_list[:num_context]

    total_actual_tokens = sum(q_lens)
    if num_reqs == 0 and num_tokens > 0:
        num_reqs = 1
        q_lens = [num_tokens]
        past_lens = [0]
        total_actual_tokens = num_tokens

    cu_q_list = [0]
    kv_lens_list = []
    pos_chunks = []
    seq_idx_chunks = []
    qstart_chunks = []
    for r, (ql, past) in enumerate(zip(q_lens, past_lens)):
        start = cu_q_list[-1]
        cu_q_list.append(start + ql)
        kv_lens_list.append(past + ql)
        pos_chunks.append(torch.arange(past, past + ql, dtype=torch.int32, device=device))
        seq_idx_chunks.append(torch.full((ql,), r, dtype=torch.int32, device=device))
        qstart_chunks.append(torch.full((ql,), start, dtype=torch.int32, device=device))

    if pos_chunks:
        positions = torch.cat(pos_chunks, dim=0)
        seq_idx = torch.cat(seq_idx_chunks, dim=0)
        query_start = torch.cat(qstart_chunks, dim=0)
    else:
        positions = torch.empty(0, dtype=torch.int32, device=device)
        seq_idx = torch.empty(0, dtype=torch.int32, device=device)
        query_start = torch.empty(0, dtype=torch.int32, device=device)

    # Pad trailing rows if input_ids includes CUDA-graph padding tokens.
    if num_tokens > total_actual_tokens:
        pad = num_tokens - total_actual_tokens
        positions = torch.cat(
            [positions, torch.zeros(pad, dtype=torch.int32, device=device)], dim=0
        )
        seq_idx = torch.cat(
            [seq_idx, torch.zeros(pad, dtype=torch.int32, device=device)], dim=0
        )
        query_start = torch.cat(
            [query_start, torch.full((pad,), total_actual_tokens, dtype=torch.int32, device=device)],
            dim=0,
        )

    cu_seqlens_q = torch.tensor(cu_q_list, dtype=torch.int32, device=device)
    seq_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device=device)
    max_query_len = max(q_lens) if q_lens else 0

    # Build per-cache-group block tables and flat slot mappings.
    groups: Dict[str, Inkling2CacheGroupMeta] = {}
    if kv_cache is not None and num_reqs > 0:
        valid_tok = torch.arange(num_tokens, device=device) < total_actual_tokens
        for tag, tagged_in in attn_map.items():
            bt = _block_table_for(tagged_in, device)
            if bt is None:
                continue
            page_size = _page_size_for(kv_cache, tag)
            max_blocks = bt.shape[1]
            lblk = (positions.long() // page_size).clamp(0, max_blocks - 1)
            pblk = bt[seq_idx.long().clamp(0, bt.shape[0] - 1), lblk].long()
            slots = pblk * page_size + (positions.long() % page_size)
            slots = torch.where(valid_tok, slots, torch.full_like(slots, -1))
            groups[tag] = Inkling2CacheGroupMeta(
                block_table=bt[:num_reqs].contiguous(),
                slot_mapping=slots.contiguous(),
                page_size=page_size,
            )

    return Inkling2BatchMetadata(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        max_query_len=max_query_len,
        is_prefill=is_prefill,
        positions=positions,
        cu_seqlens_q=cu_seqlens_q,
        seq_lens=seq_lens,
        seq_idx=seq_idx,
        query_start=query_start,
        groups=groups,
    )
