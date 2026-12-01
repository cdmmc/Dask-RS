"""通用适配框架（试点）：调用形态适配器 + 正交原语 + 注册分派。

设计目标：把"每接口手写后端适配"提升为"每调用形态一个适配器 + 正交原语组合"，
使新增库族只需提供少量适配器（或复用），接口只做最小声明。

三层结构：
  框架层（本模块 + _wrap）      —— 语义规格 / 模板匹配 / 参数推导 / 调度
     └─ 布局原语（build_block_func）—— 通道轴(CHW↔HWC)、单波段(3D→2D)、维度还原
          └─ 后端适配器（BackendAdapter）—— 把库原生调用形态统一为"逐块数组→数组"
                └─ 后端库函数（scipy/cv2/GDAL/rasterio）

调用形态（calling_form）：
  - ARRAY2ARRAY      : 数组→数组（scipy.ndimage、OpenCV）
  - DATASET2DATASET  : 数据集/文件→数据集（GDAL DEMProcessing 等，需经内存数据集）
  - ARRAY_MASK       : 数组+掩膜→数组（rasterio.fill.fillnodata）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

# ---------------- 调用形态 ----------------
ARRAY2ARRAY = "array->array"
DATASET2DATASET = "dataset->dataset"
ARRAY_MASK = "array+mask->array"


@dataclass
class BackendAdapter:
    """一个库族/调用形态的后端适配器（试点：以元数据 + 后端入口描述适配）。

    backend: 统一的"逐块后端入口"（接收块数组/掩膜/几何，返回数组）。
    primitives: 正交原语声明（布局/数据类型/多输入/空间信息/纯函数等）。
    """
    library: str
    calling_form: str
    backend: Optional[Callable] = None
    arity: int = 1
    primitives: dict = field(default_factory=dict)
    description: str = ""

    def describe(self) -> dict:
        return {"library": self.library, "calling_form": self.calling_form,
                "arity": self.arity, "primitives": dict(self.primitives),
                "description": self.description}


# 库族级适配器注册表（试点）
_REGISTRY: dict[str, BackendAdapter] = {}


def register_adapter(adapter: BackendAdapter) -> BackendAdapter:
    _REGISTRY[adapter.library.lower()] = adapter
    return adapter


def get_adapter(library: str) -> Optional[BackendAdapter]:
    return _REGISTRY.get((library or "").lower())


def list_adapters() -> list[dict]:
    return [a.describe() for a in _REGISTRY.values()]


def resolve_adapter(spec: Any) -> BackendAdapter:
    """按语义规格的特征判定其"调用形态"，返回对应适配器描述（供框架分派/记录）。"""
    lib = (getattr(spec, "library", "") or "").lower()
    arity = int(getattr(spec, "arity", 1) or 1)
    if arity > 1:
        form = ARRAY_MASK
    else:
        form = ARRAY2ARRAY
    prim = getattr(spec, "primitives", None)
    primitives = dict(prim) if prim else {}
    return BackendAdapter(library=getattr(spec, "library", ""), calling_form=form,
                          backend=getattr(spec, "block_func", None), arity=arity,
                          primitives=primitives, description=f"auto resolved for {lib}")


def build_block_func(spec: Any):
    """布局原语：把 (C,H,W)/(H,W,C)/(H,W) 块规整为后端要求的形式，算完再还原。

    与 _wrap._layout_wrapped 行为一致（此处为框架的"布局原语"实现，_wrap 委托本函数）。
    """
    func = spec.block_func

    def adapted(*blocks, **kw):
        if len(blocks) > 1:
            if spec.block2d:
                bs = [b[0] if b.ndim == 3 else b for b in blocks]
                r = func(*bs, **kw)
                return np.expand_dims(r, 0) if r.ndim == 2 and blocks[0].ndim == 3 else r
            if spec.channel_axis is not None:
                ts = [b.transpose(1, 2, 0) if b.ndim == 3 else b for b in blocks]
                r = func(*ts, **kw)
                if r.ndim == 3 and blocks[0].ndim == 3:
                    return r.transpose(2, 0, 1)
                if r.ndim == 2 and blocks[0].ndim == 3 and blocks[0].shape[0] == 1:
                    return r[None]
                return r
            return func(*blocks, **kw)
        block = blocks[0]
        if spec.block2d and block.ndim == 3:
            b2 = block[0]
            r = func(b2, **kw)
            return np.expand_dims(r, 0)
        if spec.channel_axis is not None and block.ndim == 3:
            hwc = block.transpose(1, 2, 0)
            r = func(hwc, **kw)
            if r.ndim == 3:
                return r.transpose(2, 0, 1)
            if r.ndim == 2 and block.shape[0] == 1:
                return r[None]
            return r
        return func(block, **kw)

    return adapted
