"""携带空间元数据的延迟分块影像对象（对应专利中的"携带空间元数据的分块数组"）。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import dask
import dask.array as da
import numpy as np

from ._celltype import cell_type_of


@dataclass(frozen=True)
class Extent:
    """轴对齐地理范围（借鉴 GeoTrellis 的 Extent）。"""

    minx: float
    miny: float
    maxx: float
    maxy: float

    @property
    def width(self) -> float:
        return self.maxx - self.minx

    @property
    def height(self) -> float:
        return self.maxy - self.miny

    @classmethod
    def from_transform(cls, transform, height: int, width: int) -> "Extent":
        corners = [transform * (c, r) for c, r in
                   ((0, 0), (width, 0), (0, height), (width, height))]
        xs, ys = zip(*corners)
        return cls(min(xs), min(ys), max(xs), max(ys))


@dataclass
class GeoMeta:
    transform: Any = None
    crs: Any = None
    nodata: Any = None
    bands: tuple = ()
    extent: Optional[Extent] = None      # 由 transform + (H,W) 推导（轻量增强）
    celltype: Any = None                 # 轻量 CellType（由 dtype/nodata 规范）
    valid_mask: Any = None               # 有效性掩膜（Dask 布尔分块数组；由 nodata 推导或显式提供）


def valid_mask_for(data, nodata):
    """由明确的 nodata 构造掩膜；没有 nodata 时不擅自排除有效零值。"""
    if nodata is None:
        return None
    if np.isscalar(nodata) and np.isnan(nodata):
        return ~da.isnan(data)
    return data != nodata


def result_meta(meta, data):
    """为输出创建独立元数据；波段数变化时清除失效的原波段与掩膜标识。"""
    bands = meta.bands
    count = data.shape[0] if data.ndim == 3 else 1
    changed = bool(bands) and len(bands) != count
    mask = meta.valid_mask
    if mask is not None and mask.ndim == 3 and data.ndim == 2:
        mask = mask[0] if mask.shape[0] == 1 else None
    if mask is not None and tuple(mask.shape[-2:]) != tuple(data.shape[-2:]):
        mask = None
    return replace(meta, celltype=cell_type_of(data.dtype),
                   bands=() if changed else bands,
                   valid_mask=None if changed else mask)


class GeoArray:
    """data: dask array，约定 (C, H, W) 或 (H, W)；meta: 地理元数据。"""

    def __init__(self, data: da.Array, meta: Optional[GeoMeta] = None):
        self.data = data
        self.meta = meta or GeoMeta()

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def compute(self, **kwargs):
        return self.data.compute(**kwargs)


@dataclass(frozen=True)
class TargetGrid:
    """目标输出网格规格（L3）：由 (crs, transform, width, height) 唯一确定。"""

    crs: Any
    transform: Any
    width: int
    height: int
    resampling: str = "nearest"
    nodata: Any = None

    @property
    def extent(self) -> "Extent":
        return Extent.from_transform(self.transform, self.height, self.width)

    @classmethod
    def from_meta(cls, meta: "GeoMeta", in_shape=None, factor: int = 1,
                  resampling: str = "nearest") -> "TargetGrid":
        """以输入 meta 为基准，按整数倍 factor 缩放得到目标网格。"""
        from affine import Affine

        tr = getattr(meta, "transform", None)
        if tr is None:
            raise ValueError("目标网格推导需要输入影像携带 transform（GeoMeta）")
        if in_shape is not None:
            h0, w0 = int(in_shape[-2]), int(in_shape[-1])
        else:
            ext = meta.extent
            w0 = int(round(ext.width / abs(tr.a)))
            h0 = int(round(ext.height / abs(tr.e)))
        factor = max(1, int(factor))
        new_tr = Affine(tr.a * factor, tr.b, tr.c, tr.d, tr.e * factor, tr.f)
        return cls(crs=meta.crs, transform=new_tr,
                   width=int(round(w0 / factor)), height=int(round(h0 / factor)),
                   resampling=resampling,
                   nodata=getattr(meta, "nodata", None))

    scaled = from_meta  # 别名

    @classmethod
    def from_raster(cls, path) -> "TargetGrid":
        """以参考影像网格为目标网格。"""
        import rasterio

        with rasterio.open(path) as s:
            return cls(crs=s.crs, transform=s.transform, width=s.width,
                       height=s.height, nodata=s.nodata)


@dataclass
class GlobalResult:
    """全局归约型接口的非影像结果容器（标量/表）。"""

    value: Any                      # dask 标量/数组（或已物化的 numpy）
    keys: tuple = ()                # 各分量名称（表结构）
    kind: str = "scalar"            # scalar | table

    def compute(self, **kwargs):
        if hasattr(self.value, "compute"):
            return self.value.compute(**kwargs)
        return self.value



def _read_window(path: str, indexes: Sequence[int], window):
    import rasterio

    with rasterio.open(path) as src:
        return src.read(indexes, window=window)


def read_raster(
    path: str,
    chunks: tuple[int, int] = (512, 512),
    indexes: Optional[Sequence[int]] = None,
) -> GeoArray:
    """按空间窗口把影像文件惰性读取为携带空间元数据的 dask 分块数组。

    每个窗口一个 delayed 读取任务；外层（封装模板）需要重叠数据时，
    dask 通过重新读取相邻窗口对应的任务来提供，保证读取本身零冗余。
    """
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(path) as src:
        n_band = src.count
        h, w = src.height, src.width
        dtype = src.dtypes[0]
        transform = src.transform
        crs = src.crs
        nodata = src.nodata
        if indexes is None:
            indexes = tuple(range(1, n_band + 1))

    row_edges = list(range(0, h, chunks[0])) + [h]
    col_edges = list(range(0, w, chunks[1])) + [w]
    rows = []
    for r0, r1 in zip(row_edges[:-1], row_edges[1:]):
        cols = []
        for c0, c1 in zip(col_edges[:-1], col_edges[1:]):
            win = Window(c0, r0, c1 - c0, r1 - r0)
            delayed = dask.delayed(_read_window)(path, tuple(indexes), win)
            arr = da.from_delayed(
                delayed, shape=(len(indexes), r1 - r0, c1 - c0), dtype=dtype
            )
            cols.append(arr)
        rows.append(da.concatenate(cols, axis=2))
    data = da.concatenate(rows, axis=1)
    data = data.rechunk({0: len(indexes), 1: chunks[0], 2: chunks[1]})
    vm = valid_mask_for(data, nodata)
    meta = GeoMeta(transform=transform, crs=crs, nodata=nodata, bands=tuple(indexes),
                   extent=Extent.from_transform(transform, h, w),
                   celltype=cell_type_of(dtype), valid_mask=vm)
    return GeoArray(data, meta)


def from_array(data: np.ndarray, meta: Optional[GeoMeta] = None, chunks=None) -> GeoArray:
    d = da.from_array(data, chunks=chunks) if chunks else da.from_array(data)
    meta = replace(meta) if meta is not None else GeoMeta()
    if getattr(meta, "extent", None) is None and getattr(meta, "transform", None) is not None:
        meta.extent = Extent.from_transform(meta.transform, data.shape[-2], data.shape[-1])
    if getattr(meta, "celltype", None) is None:
        meta.celltype = cell_type_of(data.dtype)
    if getattr(meta, "valid_mask", None) is None and getattr(meta, "nodata", None) is not None:
        meta.valid_mask = valid_mask_for(d, meta.nodata)
    return GeoArray(d, meta)


def _array_meta_like(x: np.ndarray) -> np.ndarray:
    return np.empty((), dtype=x.dtype)
