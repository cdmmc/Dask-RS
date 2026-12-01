# -*- coding: utf-8 -*-
"""轻量 CellType / NoData 与 dtype 解析（借鉴 GeoTrellis 的 CellType 概念，不做宏体系）。

作用：统一 (dtype, nodata) 的规范化与 dtype_rule 解析，供 GeoMeta.celltype 与封装模板使用。
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

import numpy as np


class CellType(str, Enum):
    BOOL = "bool"
    UINT8 = "uint8"
    INT16 = "int16"
    UINT16 = "uint16"
    INT32 = "int32"
    FLOAT32 = "float32"
    FLOAT64 = "float64"


_DTYPE = {
    CellType.BOOL: np.bool_,
    CellType.UINT8: np.uint8,
    CellType.INT16: np.int16,
    CellType.UINT16: np.uint16,
    CellType.INT32: np.int32,
    CellType.FLOAT32: np.float32,
    CellType.FLOAT64: np.float64,
}

# 约定俗成的常量 NoData（借鉴 GeoTrellis）
_DEFAULT_NODATA = {
    CellType.UINT8: 0,
    CellType.INT16: -32768,
    CellType.UINT16: 0,
    CellType.INT32: -2147483648,
    CellType.FLOAT32: float("nan"),
    CellType.FLOAT64: float("nan"),
}

_NP_TO_CT = {np.dtype(v): k for k, v in _DTYPE.items()}

# dtype_rule 白名单（与语义规格一致）
_RULE_DTYPE = {
    "float32": np.float32,
    "float64": np.float64,
    "uint8": np.uint8,
    "bool": bool,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "int64": np.int64,
    "uint64": np.uint64,
}


def cell_type_of(dtype) -> Optional[CellType]:
    """由 numpy dtype 反查 CellType（未知返回 None）。"""
    return _NP_TO_CT.get(np.dtype(dtype))


def resolve_dtype(rule: Optional[str], in_dtype) -> np.dtype:
    """按 dtype_rule 解析输出 dtype：same/None -> 同输入；未知规则回退输入。"""
    if not rule or rule == "same":
        return np.dtype(in_dtype)
    if rule not in _RULE_DTYPE:
        raise ValueError(f"不支持的dtype_rule：{rule}")
    return np.dtype(_RULE_DTYPE[rule])


def constant_nodata(ct: CellType) -> Any:
    """某 CellType 的约定常量 NoData 值。"""
    return _DEFAULT_NODATA.get(ct)
