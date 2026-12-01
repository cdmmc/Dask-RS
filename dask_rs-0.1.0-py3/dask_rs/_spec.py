"""处理语义规格与统一分派注册表（对应专利权项中的语义规格/注册表/分派）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional
import numpy as np


class SpaceDep(str, Enum):
    """空间依赖类型。"""

    ELEMENTWISE = "elementwise"        # 逐像元独立型 -> 逐像元块映射封装模板
    NEIGHBORHOOD = "neighborhood"      # 邻域依赖型 -> 重叠块映射封装模板
    TARGET_GRID = "target_grid"        # 输出网格型 -> 目标网格重采样封装模板（L3）
    GLOBAL_REDUCE = "global_reduce"    # 全局归约型 -> 两阶段归约/归约后映射模板（L4）
    MOSAIC = "mosaic"                  # 多数据集镶嵌型 -> 并集网格拼接模板（多输入）
    SEQUENTIAL = "sequential"          # 顺序依赖型 -> 整幅一次调用（显式降级，不并行）


def _default_depth(params: dict) -> tuple[int, ...]:
    raise NotImplementedError


@dataclass
class InterfaceDef:
    """遥感影像处理接口的处理语义规格 + 底层实现适配器。

    block_func 为逐块后端函数（接收一个 numpy 块及调用参数）；
    whole_func 为整幅串行参考实现（用于正确性对比）。
    """

    name: str
    library: str                      # scipy / opencv / gdal / rasterio ...
    dep: SpaceDep
    arity: int = 1                    # 输入数组个数（>1 为多输入接口）
    derive_depth: Callable[[dict], tuple[int, int]] = _default_depth
    block_func: Optional[Callable] = None
    whole_func: Optional[Callable] = None
    dtype_rule: str = "same"          # same / float32 / uint8 ...
    channel_axis: Optional[int] = None  # cv2 布局为 (H, W, C) 时取 2
    block2d: bool = False             # 后端只接受 2D（单波段）数组时置 True
    needs_block_info: bool = False    # 地理感知逐块算子：注入 block_info 与全局 transform
    needs_pixel_size: bool = False    # 需要像元尺寸（如 GDAL DEM slope/hillshade）
    # ---- 输出网格型（TARGET_GRID）----
    target_grid: Optional[Callable] = None   # (meta, in_shape, params) -> TargetGrid
    changes_grid: bool = False               # 是否改变 CRS/transform/extent
    meta_rule: Optional[Callable] = None     # (meta_in, grid) -> GeoMeta（几何迁移规则）
    grid_block_func: Optional[Callable] = None  # TARGET_GRID 每块采样函数（默认 reproject_block）
    # ---- 全局归约型（GLOBAL_REDUCE）----
    chunk_fn: Optional[Callable] = None      # 纯归约：块 -> 局部结果
    aggregate_fn: Optional[Callable] = None  # 纯归约：局部结果 -> 全局结果
    global_fn: Optional[Callable] = None     # (dask_arr, params) -> {名: dask标量}（整幅前提量）
    post_fn: Optional[Callable] = None       # (dask_arr, params+全局量) -> dask_arr（归约后逐像元映射）
    output_kind: str = "raster"              # raster | scalar | table
    # ---- 输出通道与判据 ----
    out_channels: Optional[int] = None       # 逐像元算子输出波段数（None=与输入同）
    exactness: str = "bitwise"               # bitwise | tolerance | partition_equiv
    tolerance: Optional[dict] = None         # {"rtol":..,"atol":..}
    # ---- 多输入扩展 ----
    needs_vector: bool = False               # 需要矢量/几何输入（预留）
    valid_mask: bool = False                 # 有效性掩膜随 meta 传播（预留）
    notes: str = ""


class InterfaceRegistry:
    """统一分派注册表：登记接口与语义规格，并按块类型分派后端实现。"""

    def __init__(self):
        self._items: dict[str, InterfaceDef] = {}

    def register(self, spec: InterfaceDef) -> InterfaceDef:
        if spec.name in self._items:
            raise KeyError(f"接口已存在: {spec.name}")
        self._items[spec.name] = spec
        return spec

    def get(self, name: str) -> InterfaceDef:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"统一分派注册表中不存在接口: {name}") from None

    def names(self):
        return sorted(self._items)


def derive_depth_ksize(params: dict) -> tuple[int, int]:
    """核尺寸/原点类算子：重叠宽度 = 核半宽 + |origin|（空间两轴）。"""
    size = params.get("size") or params.get("ksize")
    if size is None:
        raise KeyError("缺少核尺寸参数 (size/ksize)")
    origin = params.get("origin", 0)
    if np.isscalar(size):
        size = (size, size)
    if np.isscalar(origin):
        origin = (origin, origin)
    return tuple(sz // 2 + abs(og) for sz, og in zip(size, origin))


def derive_depth_sigma_truncate(params: dict) -> tuple[int, int]:
    """高斯类算子：重叠宽度 = ceil(sigma * truncate)。"""
    sigma = params["sigma"]
    truncate = params.get("truncate", 4.0)
    if np.isscalar(sigma):
        sigma = (sigma, sigma)
    return tuple(int(np.ceil(s * truncate)) for s in sigma)
