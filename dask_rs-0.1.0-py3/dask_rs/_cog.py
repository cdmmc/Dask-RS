# -*- coding: utf-8 -*-
"""COG 写出：staging tiled GTiff（核外窗口写）→ gdal.Translate(format='COG')。

后置写出是端到端的主导成本（依据前置/后置实验）；本模块提供“算完直接落 COG”的一等接口，
窗口写降低峰值内存，并对结果做 COG 校验。
"""
from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np

try:  # GDAL 只用于 COG/GTiff 写出；核心封装不应因缺少 osgeo 而导入失败。
    from osgeo import gdal
except ImportError:  # pragma: no cover - 取决于运行环境
    gdal = None

if gdal is not None:
    gdal.UseExceptions()

from ._io import store_streaming  # noqa: E402


def _require_gdal():
    if gdal is None:
        raise ImportError(
            "COG/GTiff 写出与校验需要 GDAL（osgeo）；"
            "仅做数组自动封装时不需要安装 GDAL"
        )


def verify_cog(path: str) -> bool:
    """判断文件是否为 COG（gdal LAYOUT==COG）。"""
    _require_gdal()
    ds = gdal.Open(str(path))
    if ds is None:
        return False
    ok = ds.GetMetadataItem("LAYOUT", "IMAGE_STRUCTURE") == "COG"
    ds = None
    return bool(ok)


def write_cog(geo_or_array, path: str, *, meta=None, blocksize: int = 512,
              compress: str = "DEFLATE", overviews: str = "AUTO",
              resampling: str = "AVERAGE", temp_dir: Optional[str] = None,
              drop_input_paths=(), num_threads="ALL_CPUS") -> dict:
    """把 GeoArray（或 dask 数组 + meta）写出为 COG。

    返回 {path, size_gb, is_cog, seconds}。
    """
    _require_gdal()
    data = getattr(geo_or_array, "data", geo_or_array)
    if meta is None:
        meta = getattr(geo_or_array, "meta", None)

    path = str(path)
    staging = os.path.join(temp_dir or os.path.dirname(path) or ".",
                           os.path.basename(path) + ".staging.tif")
    t0 = time.perf_counter()
    store_streaming(data, staging, meta, dtype=data.dtype, blocksize=blocksize,
                    compress=compress, drop_input_paths=drop_input_paths)
    staging_seconds = time.perf_counter() - t0
    staging_bytes = os.path.getsize(staging)
    conversion_start = time.perf_counter()

    copt = [f"COMPRESS={compress}", f"BLOCKSIZE={int(blocksize)}",
            f"RESAMPLING={resampling}", "BIGTIFF=IF_SAFER", f"NUM_THREADS={num_threads}"]
    if overviews:
        copt.append(f"OVERVIEWS={overviews}")
    try:
        gdal.Translate(path, staging, format="COG",
                       creationOptions=copt)
    finally:
        try:
            os.remove(staging)
        except OSError:
            pass

    seconds = time.perf_counter() - t0
    size = os.path.getsize(path) if os.path.exists(path) else 0
    return {"path": path, "size_gb": round(size / 1e9, 4),
            "is_cog": verify_cog(path), "seconds": round(seconds, 3),
            "staging_seconds": staging_seconds,
            "conversion_seconds": time.perf_counter() - conversion_start,
            "staging_bytes": staging_bytes, "output_bytes": size,
            "num_threads": str(num_threads), "write_window_policy": "array_spatial_chunks"}


def write_gtiff(geo_or_array, path: str, *, meta=None, blocksize: int = 512,
                compress: str = "DEFLATE", drop_input_paths=()) -> dict:
    """单遍写分块 GTiff（不做 COG 转换）；用于对比 COG 转换开销。"""
    _require_gdal()
    data = getattr(geo_or_array, "data", geo_or_array)
    if meta is None:
        meta = getattr(geo_or_array, "meta", None)
    path = str(path)
    t0 = time.perf_counter()
    store_streaming(data, path, meta, dtype=data.dtype, blocksize=blocksize,
                    compress=compress, drop_input_paths=drop_input_paths)
    seconds = time.perf_counter() - t0
    size = os.path.getsize(path) if os.path.exists(path) else 0
    return {"path": path, "size_gb": round(size / 1e9, 4),
            "is_cog": verify_cog(path), "seconds": round(seconds, 3)}
