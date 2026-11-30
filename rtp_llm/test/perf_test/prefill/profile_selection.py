"""Deterministic plan-time case selection for inline prefill timeline profiling."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from rtp_llm.test.perf_test.errors import PlanningError


def inline_profiling_enabled(profiling: Optional[Mapping[str, Any]]) -> bool:
    """Return True when inline prefill profiling is configured."""
    if not isinstance(profiling, Mapping):
        return False
    return profiling.get("normalized_grid") is not None or bool(
        profiling.get("case_ids")
    )


def case_token_totals(identity: Mapping[str, Any]) -> Tuple[int, int, int]:
    """Return (batch_size, total_input_tokens, total_cache_tokens) for a case."""
    if "request_groups" in identity:
        groups = identity["request_groups"]
        if not isinstance(groups, (list, tuple)) or not groups:
            raise PlanningError("prefill case request_groups must be a non-empty array")
        batch_size = 0
        total_input = 0
        total_cache = 0
        for group in groups:
            count = int(group["count"])
            input_len = int(group["input_len"])
            cache_len = int(group["cache_len"])
            batch_size += count
            total_input += count * input_len
            total_cache += count * cache_len
        return batch_size, total_input, total_cache
    batch_size = int(identity["batch_size"])
    input_len = int(identity["input_len"])
    cache_len = int(identity["cache_len"])
    return batch_size, batch_size * input_len, batch_size * cache_len


def compute_input_positions(
    inputs: Sequence[int], scale: str = "quantile"
) -> List[float]:
    """Normalize per-case total input tokens into [0.0, 1.0] within a batch group."""
    count = len(inputs)
    if count == 0:
        return []
    min_val = min(inputs)
    max_val = max(inputs)
    if count == 1 or min_val == max_val:
        return [0.5] * count
    if scale == "linear":
        span = float(max_val - min_val)
        return [(float(value) - float(min_val)) / span for value in inputs]
    if scale == "log":
        if min_val <= 0:
            raise PlanningError(
                "normalized_grid input_scale='log' requires positive total input tokens"
            )
        lo = math.log(float(min_val))
        hi = math.log(float(max_val))
        span = hi - lo
        if span <= 0.0:
            return [0.5] * count
        return [(math.log(float(value)) - lo) / span for value in inputs]
    if scale != "quantile":
        raise PlanningError(f"unsupported normalized_grid input_scale: {scale!r}")

    # Average-rank (mid-rank) quantile position so cases sharing the exact same
    # total_input_tokens receive the exact same x-coordinate regardless of order.
    sorted_vals = sorted(inputs)
    first_index: Dict[int, int] = {}
    last_index: Dict[int, int] = {}
    for index, value in enumerate(sorted_vals):
        if value not in first_index:
            first_index[value] = index
        last_index[value] = index
    denom = float(count - 1)
    return [
        (first_index[value] + last_index[value]) / (2.0 * denom) for value in inputs
    ]


def _grid_target_points(grid: Mapping[str, Any]) -> Tuple[Tuple[float, float], ...]:
    points = grid.get("points") or ()
    if points:
        return tuple((float(pair[0]), float(pair[1])) for pair in points)
    input_positions = grid.get("input_positions") or ()
    cache_hit_ratios = grid.get("cache_hit_ratios") or ()
    return tuple(
        (float(x), float(y)) for x in input_positions for y in cache_hit_ratios
    )


def _extract_case_entry(
    case: Union[Any, Mapping[str, Any]],
) -> Tuple[str, Mapping[str, Any]]:
    if hasattr(case, "case_id") and hasattr(case, "identity"):
        return str(case.case_id), case.identity
    if isinstance(case, Mapping) and "case_id" in case:
        identity = case.get("identity", case)
        return str(case["case_id"]), identity
    raise PlanningError("prefill case entry must provide case_id and identity")


def select_prefill_profile_cases(
    cases: Sequence[Any],
    profiling: Optional[Mapping[str, Any]],
) -> Tuple[Tuple[str, ...], List[Dict[str, Any]]]:
    """Select deterministic case IDs for inline prefill timeline profiling.

    Returns ``(selected_case_ids, selection_records)``.
    """
    if not inline_profiling_enabled(profiling):
        return (), []
    assert profiling is not None

    entries: List[Tuple[str, Mapping[str, Any]]] = [
        _extract_case_entry(case) for case in cases
    ]
    by_id = {cid: identity for cid, identity in entries}
    selected_order: List[str] = []
    selected_set = set()
    records: List[Dict[str, Any]] = []

    explicit_ids = tuple(profiling.get("case_ids") or ())
    for cid in explicit_ids:
        if cid not in by_id:
            raise PlanningError(f"unknown profiling case_id: {cid}")
        if cid not in selected_set:
            batch_size, total_input, total_cache = case_token_totals(by_id[cid])
            hit_ratio = (total_cache / total_input) if total_input > 0 else 0.0
            selected_set.add(cid)
            selected_order.append(cid)
            records.append(
                {
                    "case_id": cid,
                    "source": "case_id",
                    "batch_size": batch_size,
                    "total_input_tokens": total_input,
                    "total_cache_tokens": total_cache,
                    "cache_hit_ratio": round(hit_ratio, 6),
                }
            )

    grid = profiling.get("normalized_grid")
    if grid is not None:
        target_points = _grid_target_points(grid)
        if not target_points:
            raise PlanningError("normalized_grid produced no target points")
        scale = str(grid.get("input_scale", "quantile"))
        requested_batches = tuple(grid.get("batch_sizes") or ())

        by_batch: Dict[int, List[Tuple[str, int, int, float]]] = {}
        for cid, identity in entries:
            batch_size, total_input, total_cache = case_token_totals(identity)
            hit_ratio = (total_cache / total_input) if total_input > 0 else 0.0
            by_batch.setdefault(batch_size, []).append(
                (cid, total_input, total_cache, hit_ratio)
            )

        if requested_batches:
            missing_batches = [bs for bs in requested_batches if bs not in by_batch]
            if missing_batches:
                raise PlanningError(
                    "normalized_grid.batch_sizes contains batch sizes absent from "
                    f"planned cases: {missing_batches}"
                )
            active_batches = sorted(set(requested_batches))
        else:
            active_batches = sorted(by_batch)

        for batch_size in active_batches:
            group = sorted(by_batch[batch_size], key=lambda item: item[0])
            positions = compute_input_positions(
                [item[1] for item in group], scale=scale
            )
            candidates = [
                (cid, total_input, total_cache, pos, hit_ratio)
                for (cid, total_input, total_cache, hit_ratio), pos in zip(
                    group, positions
                )
            ]
            # Greedy assignment without replacement within the batch group so
            # distinct grid targets map to distinct real cases whenever possible.
            picked_in_group = {
                cid for cid, _, _, _, _ in candidates if cid in selected_set
            }
            for tx, ty in target_points:
                available = [
                    item for item in candidates if item[0] not in picked_in_group
                ]
                if not available:
                    break
                chosen = min(
                    available,
                    key=lambda item: (
                        math.hypot(item[3] - tx, item[4] - ty),
                        abs(item[3] - tx),
                        abs(item[4] - ty),
                        item[0],
                    ),
                )
                cid, total_input, total_cache, actual_x, actual_y = chosen
                picked_in_group.add(cid)
                if cid not in selected_set:
                    selected_set.add(cid)
                    selected_order.append(cid)
                records.append(
                    {
                        "case_id": cid,
                        "source": "normalized_grid",
                        "batch_size": batch_size,
                        "input_scale": scale,
                        "target": [tx, ty],
                        "actual": [round(actual_x, 6), round(actual_y, 6)],
                        "distance": round(math.hypot(actual_x - tx, actual_y - ty), 6),
                        "total_input_tokens": total_input,
                        "total_cache_tokens": total_cache,
                        "cache_hit_ratio": round(actual_y, 6),
                    }
                )

    if not selected_order:
        raise PlanningError("inline prefill profiling matched no planned cases")
    return tuple(selected_order), records
