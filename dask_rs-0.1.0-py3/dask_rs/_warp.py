"""L3 输出网格模板：把分块数组按目标网格重采样/重投影（逐输出块延迟计算）。

与 map_blocks（逐像元 1:1）/ map_overlap（带 halo 的 1:1）不同，输出网格型的
"输出块 ↔ 源窗口"不是 1:1：每个输出块先按逆变换反算所需源像素窗口，再从惰性
源数组切片、物化该小块，调用后端重投影函数，最后用 from_delayed 拼回目标网格。
因此整条链路仍是 dask 延迟任务图（由调度器并行执行），无需整幅物化。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import dask
import dask.array as da
import numpy as np

from ._geo import Extent, GeoMeta, TargetGrid


def _resampling_enum(name: str):
    from rasterio.enums import Resampling

    return getattr(Resampling, str(name))


def reproject_block(src: np.ndarray, src_transform, src_crs,
                    dst_shape: Tuple[int, int], dst_transform, dst_crs,
                    resampling: str, src_nodata, dst_nodata) -> np.ndarray:
    """把一个源数组（H,W 或 C,H,W）重采样到 dst_shape，返回同维数数组。"""
    import warnings

    import rasterio.warp

    band_axis = src.ndim == 3
    bands = src.shape[0] if band_axis else 1
    dh, dw = int(dst_shape[0]), int(dst_shape[1])
    fill = dst_nodata if dst_nodata is not None else np.nan
    out = np.full((bands, dh, dw), fill, dtype=np.float32)
    for b in range(bands):
        s = src[b] if band_axis else src
        with warnings.catch_warnings():
            # 源/目标 CRS 相同时 rasterio 会打印"无 geotransform"的良性告警（实际使用传入 transform）
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            rasterio.warp.reproject(
                source=np.ascontiguousarray(s, dtype=np.float32),
                destination=out[b],
                src_transform=src_transform, src_crs=src_crs,
                dst_transform=dst_transform, dst_crs=dst_crs,
                src_nodata=src_nodata,
                dst_nodata=fill,
                resampling=_resampling_enum(resampling),
            )
    return out if band_axis else out[0]


def _source_window(meta: GeoMeta, grid: TargetGrid, dst_transform, dh: int, dw: int):
    """由输出块的地理范围反算源像素窗口（含 2px 余量）。"""
    from rasterio.warp import transform_bounds

    ext = Extent.from_transform(dst_transform, dh, dw)
    if (meta.crs is not None and grid.crs is not None and meta.crs != grid.crs):
        minx, miny, maxx, maxy = transform_bounds(
            grid.crs, meta.crs, ext.minx, ext.miny, ext.maxx, ext.maxy, densify_pts=21)
    else:
        minx, miny, maxx, maxy = ext.minx, ext.miny, ext.maxx, ext.maxy
    tr = meta.transform
    cols = [(minx - tr.c) / tr.a, (maxx - tr.c) / tr.a]
    rows = [(miny - tr.f) / tr.e, (maxy - tr.f) / tr.e]
    c0 = int(math.floor(min(cols))) - 2
    c1 = int(math.ceil(max(cols))) + 2
    r0 = int(math.floor(min(rows))) - 2
    r1 = int(math.ceil(max(rows))) + 2
    return r0, r1, c0, c1


def _clipped_transform(tr, c0: int, r0: int):
    from affine import Affine

    return Affine(tr.a, tr.b, tr.c + c0 * tr.a, tr.d, tr.e, tr.f + r0 * tr.e)


def _default_grid_meta(meta: Optional[GeoMeta], grid: TargetGrid) -> GeoMeta:
    ext = Extent.from_transform(grid.transform, grid.height, grid.width)
    nodata = grid.nodata if grid.nodata is not None else getattr(meta, "nodata", None)
    return GeoMeta(transform=grid.transform, crs=grid.crs, nodata=nodata,
                   bands=getattr(meta, "bands", ()) or (), extent=ext,
                   celltype=getattr(meta, "celltype", None))


def _reproject_slice(src_col, clipped, src_crs, dst_shape, dst_transform, dst_crs,
                     resampling, src_nodata, dst_nodata, fn, extra):
    """延迟任务：源小块（已物化）-> 该输出块（fn 默认 reproject_block）。"""
    src_np = np.asarray(src_col)
    return fn(src_np, clipped, src_crs, dst_shape, dst_transform,
              dst_crs, resampling, src_nodata, dst_nodata, **extra)


def _axis_edges(total: int, step: int):
    starts = list(range(0, total, step))
    sizes = [min(step, total - s) for s in starts]
    return starts, sizes


def template_target_grid(spec, arr: da.Array, params: dict, meta: Optional[GeoMeta] = None):
    """输出网格模板：返回 (out_dask_array, out_GeoMeta)。"""
    if meta is None or getattr(meta, "transform", None) is None:
        raise ValueError("输出网格型接口需要输入携带空间元数据（GeoArray.transform）")
    grid: TargetGrid = spec.target_grid(meta, arr.shape, params)
    if "resampling" in params:
        grid = TargetGrid(grid.crs, grid.transform, grid.width, grid.height,
                          resampling=params["resampling"], nodata=grid.nodata)
    band = arr.ndim == 3
    lead_chunks = arr.chunks[0] if band else None
    dst_chunk = int(params.get("dst_chunks", 512))
    r_starts, r_sizes = _axis_edges(grid.height, dst_chunk)
    c_starts, c_sizes = _axis_edges(grid.width, dst_chunk)
    src_nodata = getattr(meta, "nodata", None)
    dst_nodata = grid.nodata if grid.nodata is not None else src_nodata
    fn = getattr(spec, "grid_block_func", None) or reproject_block
    _reserved = ("scale", "resampling", "dst_chunks", "target_grid")
    extra = {k: v for k, v in params.items() if k not in _reserved}

    rows = []
    for r0, rh in zip(r_starts, r_sizes):
        cols = []
        for c0, cw in zip(c_starts, c_sizes):
            dt = _block_transform(grid.transform, c0, r0)
            sr0, sr1, sc0, sc1 = _source_window(meta, grid, dt, rh, cw)
            sr0c, sc0c = max(0, sr0), max(0, sc0)
            sr1c = min(arr.shape[-2], sr1)
            sc1c = min(arr.shape[-1], sc1)
            shape = (arr.shape[0], rh, cw) if band else (rh, cw)
            if sr1c <= sr0c or sc1c <= sc0c:
                fill = dst_nodata if dst_nodata is not None else np.nan
                block = np.full((rh, cw), fill, dtype=np.float32)
                if band:
                    block = np.repeat(block[None], arr.shape[0], axis=0)
                d = dask.delayed(lambda x=block: x)()
                cols.append(da.from_delayed(d, shape=shape, dtype=np.float32))
            else:
                src_col = arr[:, sr0c:sr1c, sc0c:sc1c] if band else arr[sr0c:sr1c, sc0c:sc1c]
                clipped = _clipped_transform(meta.transform, sc0c, sr0c)
                d = dask.delayed(_reproject_slice)(
                    src_col, clipped, meta.crs, (rh, cw), dt, grid.crs,
                    grid.resampling, src_nodata, dst_nodata, fn, extra)
                cols.append(da.from_delayed(d, shape=shape, dtype=np.float32))
        rows.append(da.concatenate(cols, axis=-1))
    out = da.concatenate(rows, axis=-2)
    if band:
        out = out.rechunk({0: lead_chunks})
    out_meta = spec.meta_rule(meta, grid) if getattr(spec, "meta_rule", None) else None
    if out_meta is None:
        out_meta = _default_grid_meta(meta, grid)
    return out, out_meta


def _block_transform(tr, c0: int, r0: int):
    from affine import Affine

    return tr * Affine.translation(c0, r0)
