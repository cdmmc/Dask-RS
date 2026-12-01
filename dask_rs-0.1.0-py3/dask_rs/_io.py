# -*- coding: utf-8 -*-
"""核外 I/O：流式写出、缓存释放、便捷物化。

面向“单接口封装”的算-出质量：逐块 compute → 窗口写盘，不整幅物化、不经 memmap 中转；
长任务可配合 ``drop_cache`` 释放输入页缓存，避免内存累计（依据前置/后置实验）。
"""
from __future__ import annotations

import os
from typing import Iterator, Optional

import numpy as np


def iter_row_slices(shape, step: int) -> Iterator[tuple[int, int]]:
    """按行步长切分 (H 维) 的行区间。"""
    h = shape[-2]
    for r0 in range(0, h, step):
        yield r0, min(r0 + step, h)


def drop_cache(path: str) -> None:
    """丢弃某文件的页缓存（posix_fadvise DONTNEED）；失败静默。"""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def _profile(count, dtype, height, width, meta, blocksize, compress):
    import rasterio

    prof = dict(driver="GTiff", height=int(height), width=int(width), count=int(count),
                dtype=str(np.dtype(dtype)), tiled=True,
                blockxsize=int(blocksize), blockysize=int(blocksize),
                compress=compress, BIGTIFF="IF_SAFER")
    if meta is not None:
        if getattr(meta, "crs", None) is not None:
            prof["crs"] = meta.crs
        if getattr(meta, "transform", None) is not None:
            prof["transform"] = meta.transform
        if getattr(meta, "nodata", None) is not None:
            prof["nodata"] = meta.nodata
    return prof


def store_streaming(arr, path, meta=None, *, dtype=None, blocksize: int = 512,
                    compress: str = "DEFLATE", step: Optional[int] = None,
                    drop_input_paths=(), window_shape=None) -> str:
    """把 (C,H,W) 或 (H,W) 的 dask 数组逐块写为 tiled GTiff（核外，不整幅物化）。

    arr: dask.array.Array；meta: GeoMeta（可选，提供 crs/transform/nodata）；
    返回输出路径。
    """
    import rasterio
    from rasterio.windows import Window

    ndim = arr.ndim
    if ndim == 2:
        count, height, width = 1, arr.shape[0], arr.shape[1]
    elif ndim == 3:
        count, height, width = arr.shape[0], arr.shape[1], arr.shape[2]
    else:
        raise ValueError(f"仅支持 2D/3D 数组，收到 {ndim}D")
    dtype = np.dtype(dtype or arr.dtype)
    if window_shape is not None and step is not None:
        raise ValueError("step与window_shape不能同时指定")
    if window_shape is not None:
        tile_h, tile_w = map(int, window_shape)
        if tile_h <= 0 or tile_w <= 0:
            raise ValueError("window_shape必须为两个正整数")
        row_chunks = [min(tile_h, height - r) for r in range(0, height, tile_h)]
        col_chunks = [min(tile_w, width - c) for c in range(0, width, tile_w)]
    elif step is not None:
        if int(step) <= 0:
            raise ValueError("step必须为正整数")
        row_chunks = [min(int(step), height - r) for r in range(0, height, int(step))]
        # 兼容显式行步长，但按计算列块写，避免整幅条带物化。
        col_chunks = list(arr.chunks[-1])
    else:
        # 默认按实际计算块遍历，使每个核心块只触发一次compute。
        row_chunks, col_chunks = arr.chunks[-2:]

    prof = _profile(count, dtype, height, width, meta, blocksize, compress)
    drop_input_paths = tuple(drop_input_paths)
    with rasterio.open(str(path), "w", **prof) as dst:
        r0 = 0
        for hs in row_chunks:
            c0 = 0
            for ws in col_chunks:
                view = arr[..., r0:r0 + hs, c0:c0 + ws]
                blk = view.compute()
                out = blk if ndim == 3 else blk[None, :, :]
                dst.write(np.asarray(out, dtype=dtype), window=Window(c0, r0, ws, hs))
                del blk, out
                c0 += ws
            r0 += hs
            for p in drop_input_paths:
                drop_cache(p)
    return str(path)


def compute(geo, *, scheduler: Optional[str] = None, num_workers: Optional[int] = None, **kwargs):
    """便捷物化：对 GeoArray 或 dask 数组执行 compute()。

    scheduler: "threads"（默认）/ "processes" / "single"；rasterio/GDAL 等持 GIL 后端建议 "processes"。
    """
    import dask

    data = getattr(geo, "data", geo)
    sched = {"single": "single-threaded"}.get(scheduler, scheduler)
    cfg = {}
    if sched is not None:
        cfg["scheduler"] = sched
    if num_workers is not None:
        cfg["num_workers"] = int(num_workers)
    if cfg:
        with dask.config.set(**cfg):
            return data.compute(**kwargs)
    return data.compute(**kwargs)
