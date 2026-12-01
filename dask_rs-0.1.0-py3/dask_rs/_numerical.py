"""滑动均值的原生累积顺序：沿完整轴求值，避免块起点重启导致舍入改变。

保持SciPy原生轴顺序；这是条带策略，内存随完整轴长度增长，不声称严格二维块上界。
"""
import numpy as np
import scipy.ndimage as ndi


def uniform_native_order(arr, params, one_d=False):
    params = dict(params)
    if "output" in params:
        raise TypeError("顺序保持均值当前不支持output参数；请在结果上显式转换dtype")
    allowed = {"size", "axis", "axes", "mode", "cval", "origin"}
    unknown = set(params) - allowed
    if unknown:
        raise TypeError(f"均值接口不支持参数: {sorted(unknown)}")
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[0] != 1):
        raise ValueError("SciPy二维均值适配只支持二维或单波段CHW输入")
    if one_d and ("axes" in params or int(params.get("axis", -1)) not in (-2, -1, 0, 1)):
        raise ValueError("一维均值仅支持二维空间axis，不接受axes")
    if not one_d and "axis" in params:
        raise TypeError("二维均值使用axes而不是axis")
    declared_axes = params.get("axes")
    axes = (int(params.get("axis", -1)) % 2,) if one_d else tuple((0, 1) if declared_axes is None else declared_axes)
    if not axes:
        return arr.copy()
    if any(a not in (-2, -1, 0, 1) for a in axes):
        raise ValueError("仅支持二维空间轴")
    axes = tuple(a % 2 for a in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("axes不能重复")
    def values(value):
        vals = [value] * len(axes) if np.isscalar(value) else list(value)
        if len(vals) != len(axes):
            raise ValueError("参数长度与axes不一致")
        return vals
    sizes = values(params.get("size", 3))
    if one_d and any(int(s) < 1 for s in sizes):
        raise ValueError("size必须为正数")
    origins = values(params.get("origin", 0))
    modes = values(params.get("mode", "reflect"))
    original = arr.chunks
    out = arr
    for axis, size, origin, mode in zip(axes, sizes, origins, modes):
        if int(size) <= 1:
            continue
        daxis = out.ndim - 2 + axis
        out = out.rechunk({daxis: -1})
        out = out.map_blocks(ndi.uniform_filter1d, size=size, axis=daxis, origin=origin,
                             mode=mode, cval=params.get("cval", 0.0), dtype=arr.dtype,
                             meta=np.empty((), dtype=arr.dtype))
        out = out.rechunk(original)
    return out
