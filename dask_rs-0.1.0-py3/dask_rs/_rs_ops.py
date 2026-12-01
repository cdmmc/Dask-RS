"""L4 全局归约遥感接口的便捷函数：分区统计（zonal statistics）。

两阶段分组归约：按矢量分区把像元分组，逐分区对"分块局部量"做树状归约（本实现用 dask
的并行归约对每个分区的掩膜数组求和/计数/极值，再派生 mean/std）。跨块结果一致（容差）。
"""
from __future__ import annotations

import numpy as np
import dask.array as da
import dask

from ._geo import GeoArray

_INHERIT_NODATA = object()


def _zone_ids(meta, shape, geometry):
    import rasterio.features
    from ._interfaces import _norm_geoms
    geoms = _norm_geoms(geometry)
    shapes = [(g, i + 1) for i, g in enumerate(geoms)]
    return rasterio.features.rasterize(shapes, out_shape=tuple(shape),
                                       transform=meta.transform, fill=0, dtype=np.int32)


def zonal_statistics(geo: GeoArray, geometry, *, nodata=_INHERIT_NODATA,
                     stats=("count", "sum", "mean", "min", "max", "std")):
    """矢量分区统计。重叠区采用输入顺序的后者覆盖，空区保留，std为总体标准差。

    默认继承nodata；显式None仅禁用数值nodata过滤，显式valid_mask始终参与有效域。
    当前会生成整幅zone id栅格并逐区触发归约，不作为严格核外实现。
    """
    from ._interfaces import _norm_geoms
    geometry = _norm_geoms(geometry)
    allowed = {"count", "sum", "mean", "min", "max", "std"}
    if not set(stats).issubset(allowed):
        raise ValueError(f"未知统计项：{set(stats) - allowed}")
    if not geometry:
        return []
    arr = geo.data
    if arr.ndim == 3:
        arr = arr[0]
    meta = geo.meta
    h, w = arr.shape[-2], arr.shape[-1]
    nd = meta.nodata if nodata is _INHERIT_NODATA else nodata
    zid = da.from_array(_zone_ids(meta, (h, w), geometry), chunks=arr.chunks)
    valid = (zid > 0) & np.isfinite(arr)
    if nd is not None:
        valid = valid & (arr != nd)
    if meta.valid_mask is not None:
        mask = meta.valid_mask
        if mask.ndim == 3:
            mask = mask[0]
        valid = valid & mask
    # 保留完全位于栅格外的空分区，不能用栅格上出现的最大id推断输入分区数。
    nz = len(geometry)
    out = []
    for z in range(1, nz + 1):
        m = valid & (zid == z)
        count = int(m.sum().compute())
        if count == 0:
            out.append({"zone": z, "count": 0, "sum": None, "mean": None,
                        "min": None, "max": None, "std": None})
            continue
        vals = da.where(m, arr, 0.0)
        s, mn, mx = map(float, dask.compute(vals.astype(np.float64).sum(),
                            da.where(m, arr, np.inf).min(), da.where(m, arr, -np.inf).max()))
        mean = s / count
        # 二遍中心化方差，避免大偏置小方差下E[x²]-E[x]²的灾难性消减。
        var = float(da.where(m, (arr.astype(np.float64) - mean) ** 2, 0.0).sum().compute()) / count
        out.append({"zone": z, "count": count, "sum": s, "mean": mean,
                    "min": mn, "max": mx, "std": float(np.sqrt(max(var, 0.0)))})
    return [{"zone": row["zone"], **{key: row[key] for key in stats}} for row in out]


def label_connected(geo: GeoArray, structure=None):
    """两阶段连通域标记（分区等价）：分块局部标记 + 接面并查集合并。

    返回 (labels ndarray(int32), n)。判据为 partition_equiv（标签数一致 + 区域双射）。
    """
    from ._label import label_two_stage
    x = geo.data
    if x.ndim == 3:
        x = x[0]
    return label_two_stage(x, structure=structure)


def regionprops(geo_or_labels, intensity=None):
    """区域属性表（连通域面积/质心/bbox 等），判据 partition_equiv。"""
    from skimage.measure import regionprops_table
    lab = geo_or_labels
    if isinstance(lab, GeoArray):
        lab, _ = label_connected(lab)
    lab = np.asarray(lab)
    if lab.ndim == 3:
        lab = lab[0]
    return regionprops_table(lab.astype(np.int32),
                             properties=("label", "area", "bbox", "centroid"))

