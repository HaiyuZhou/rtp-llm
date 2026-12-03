"""Inkling2 and Inkling2 Mini KV-cache and short-conv cache spec descriptors.

Each decoder layer owns:
  * Per-pass attention KV caches (``kv_local_p{p}`` SWA MHA or ``kv_full_p{p}`` FULL MHA),
    where ``p in range(layer_num_kv_caches)``. When ``loop_share_cache=True``, all
    loop passes of a core layer share pass 0's KV cache.
  * Per-pass paged short-conv state caches (``conv_p{p}`` SWA OPAQUE_KV), storing
    each token's 4 conv inputs ``[K, V, attn_out, mlp_out]`` in BF16. Conv states
    always remain per-pass (even when ``loop_share_cache=True``), matching vLLM's
    ``Inkling2LoopDecoderLayer``.
"""

from __future__ import annotations

from typing import List

from rtp_llm.models.inkling2.config import Inkling2TextConfig

KV_FULL_TAG_PREFIX = "kv_full_p"
KV_LOCAL_TAG_PREFIX = "kv_local_p"
CONV_TAG_PREFIX = "conv_p"


def kv_cache_tag(is_local: bool, pass_idx: int = 0) -> str:
    prefix = KV_LOCAL_TAG_PREFIX if is_local else KV_FULL_TAG_PREFIX
    return f"{prefix}{pass_idx}"


def conv_cache_tag(pass_idx: int = 0) -> str:
    return f"{CONV_TAG_PREFIX}{pass_idx}"


def conv_cache_row_elems(text_config: Inkling2TextConfig) -> int:
    """TP-invariant BF16 element width per token in the paged conv-state cache.

    Layout per token: ``[K (max_kv_size), V (max_kv_size), ATTN (H), MLP (H)]``.
    Keeping the width TP-invariant ensures OpaqueKV specs are uniform across TP
    ranks and compatible with PD cache transfer.
    """
    full_kv = text_config.num_key_value_heads * text_config.head_dim
    swa_kv = text_config.swa_num_key_value_heads * text_config.swa_head_dim
    max_kv = max(full_kv, swa_kv)
    return 2 * max_kv + 2 * text_config.hidden_size


def build_inkling2_kv_cache_spec_descs(
    text_config: Inkling2TextConfig,
) -> List[List[object]]:
    """Build per-layer ``KVCacheSpecDesc`` lists for Inkling2 / Inkling2 Mini."""
    from rtp_llm.ops import (
        CacheGroupType,
        CacheReusePolicyDesc,
        DataType,
        KVCacheSpecDesc,
        KVCacheSpecType,
        OpaqueBlockEntryCountMode,
        TpCacheTransferMode,
    )

    conv_elems = conv_cache_row_elems(text_config)
    local_set = set(text_config.local_layer_ids)
    max_passes = text_config.num_loop_passes

    kv_full_descs: dict[int, KVCacheSpecDesc] = {}
    kv_local_descs: dict[int, KVCacheSpecDesc] = {}
    conv_descs: dict[int, KVCacheSpecDesc] = {}

    for p in range(max_passes):
        full_desc = KVCacheSpecDesc()
        full_desc.tag = kv_cache_tag(False, p)
        full_desc.cache_type = KVCacheSpecType.MHA
        full_desc.group_type = CacheGroupType.FULL
        full_desc.tp_transfer_mode = TpCacheTransferMode.MHA_HEADS
        kv_full_descs[p] = full_desc

        local_desc = KVCacheSpecDesc()
        local_desc.tag = kv_cache_tag(True, p)
        local_desc.cache_type = KVCacheSpecType.MHA
        local_desc.group_type = CacheGroupType.SWA
        local_desc.tp_transfer_mode = TpCacheTransferMode.MHA_HEADS
        kv_local_descs[p] = local_desc

        conv_desc = KVCacheSpecDesc()
        conv_desc.tag = conv_cache_tag(p)
        conv_desc.cache_type = KVCacheSpecType.OPAQUE_KV
        conv_desc.is_state_cache = False
        conv_desc.group_type = CacheGroupType.SWA
        conv_desc.dtype = DataType.TYPE_BF16
        conv_desc.entry_dtype = DataType.TYPE_BF16
        conv_desc.entry_elems = conv_elems
        conv_desc.entry_count_mode = OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
        conv_desc.compression_ratio = 1
        reuse = CacheReusePolicyDesc()
        reuse.enable_prefix_reuse = True
        conv_desc.reuse = reuse
        conv_desc.tp_transfer_mode = TpCacheTransferMode.REPLICATED
        conv_descs[p] = conv_desc

    layer_descs: List[List[object]] = []
    for layer_id in range(text_config.num_hidden_layers):
        is_local = layer_id in local_set
        num_kv = text_config.layer_num_kv_caches(layer_id)
        num_conv = text_config.layer_num_passes(layer_id)
        descs: List[object] = []
        kv_table = kv_local_descs if is_local else kv_full_descs
        for p in range(num_kv):
            descs.append(kv_table[p])
        for p in range(num_conv):
            descs.append(conv_descs[p])
        layer_descs.append(descs)
    return layer_descs
