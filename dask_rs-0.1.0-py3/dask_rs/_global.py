"""L4 两阶段全局归约模板（最小实现）：分块局部结果 -> 树状归并。"""

from __future__ import annotations

from typing import Callable, Optional

import dask.array as da
import numpy as np


def two_stage_reduce(
    arr: da.Array,
    chunk_fn: Callable,
    aggregate_fn: Callable,
    dtype,
    *,
    mask: Optional[da.Array] = None,
    split_every: int = 8,
) -> da.Array:
    """对分块数组执行两阶段归约。

    chunk_fn: 局部结果（如 (局部和, 局部计数) 或局部直方图）；
    aggregate_fn: 归并局部结果得到全局结果。
    mask 非空时先逐像元屏蔽（无效值排除）。
    """
    if mask is not None:
        arr = da.where(mask, arr, 0)
    return da.reduction(
        arr,
        chunk=chunk_fn,
        aggregate=aggregate_fn,
        dtype=dtype,
        axis=None,
        keepdims=False,
        split_every=split_every,
    )


def _pair_sum(x, axis=None, keepdims=False, **kw):
    return np.sum(np.asarray(x), axis=axis, keepdims=keepdims)


def global_sum_int(arr: da.Array, mask: Optional[da.Array] = None) -> da.Array:
    """整型两阶段求和（加法顺序无关，可与整图结果精确一致）。"""
    return two_stage_reduce(arr, _pair_sum, _pair_sum, arr.dtype, mask=mask)


def integer_sum_global(arr, params):
    """整型精确求和：int64累计，构图时按输入dtype及像元数验证最坏溢出界。

    所有输入元素都参与；不隐式排除0/nodata。超出可证明安全的范围时拒绝。
    """
    if arr.dtype.kind not in "biu":
        raise TypeError("integer_sum仅接受bool/整型输入")
    info = np.iinfo(arr.dtype) if arr.dtype.kind != "b" else None
    lo, hi = (int(info.min), int(info.max)) if info else (0, 1)
    limit = np.iinfo(np.int64)
    if lo * int(arr.size) < limit.min or hi * int(arr.size) > limit.max:
        raise ValueError("输入dtype与像元数的最坏求和范围超过int64；请缩小支持域或显式安全转换")
    value = two_stage_reduce(arr.astype(np.int64), _pair_sum, _pair_sum, np.int64,
                             split_every=int(params.get("split_every", 8)))
    return {"sum": value}
