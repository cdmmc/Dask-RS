"""自动封装框架（工程版）：库族模板 + dask_rs.wrap() 公开 API。

设计：调用方提供"库函数对象 + 可选库族声明"，框架按库族模板自动：
  1) 定深（已知函数的参数语义规则、GDAL 固定规则；未知函数要求显式规格）；
  2) 生成 InterfaceDef 并调用 auto_wrap 得到可并行调用的新接口；
  3) 新接口返回 dask 延迟结果，正确性由一致性门禁保证。
"""

from __future__ import annotations

import uuid
from typing import Callable, Optional

import numpy as np

from ._spec import InterfaceDef, SpaceDep
from ._wrap import auto_wrap, library

_UNSET = object()


def _probe_radius_2d(fn, params, size=96):
    zero = np.zeros((size, size), dtype=np.float32)
    imp = zero.copy()
    imp[size // 2, size // 2] = 1000.0
    try:
        base = fn(zero, **params)
        out = fn(imp, **params)
    except Exception:
        return 0
    diff = np.abs(out.astype(np.float64) - base.astype(np.float64))
    if diff.max() <= 0:
        return 0
    yy, xx = np.nonzero(diff > 0)
    if len(yy) == 0:
        return 0
    return int(max(np.abs(yy - size // 2).max(), np.abs(xx - size // 2).max()))


def _probe_radius_hwc(fn, params, size=96):
    zero = np.zeros((size, size, 3), dtype=np.float32)
    imp = zero.copy()
    imp[size // 2, size // 2, :] = 255.0
    try:
        base = fn(zero, **params)
        out = fn(imp, **params)
    except Exception:
        return 0
    diff = np.abs(out.astype(np.float64) - base.astype(np.float64))
    mask = diff > 0
    if mask.ndim == 3:
        mask = mask.any(axis=-1)
    yy, xx = np.nonzero(mask)
    if len(yy) == 0:
        return 0
    return int(max(np.abs(yy - size // 2).max(), np.abs(xx - size // 2).max()))


def _rule_depth(params, passes=1):
    for key in ("size", "ksize"):
        v = params.get(key)
        if v is None:
            continue
        k = v[0] if isinstance(v, (tuple, list)) else v
        return int(k) // 2 * passes
    raise KeyError(f"未找到邻域参数(size/ksize): {params}")


# cv2 已知函数 -> 通用适配器（库族模板的一部分，不针对具体调用手写）
KNOWN_CV2 = {}


def _register_known_cv2():
    from ._interfaces import (  # noqa: F401
        _cv2_add_weighted_block, _cv2_blur_block, _cv2_boxfilter_block,
        _cv2_dilate_block, _cv2_erode_block, _cv2_gaussian_block,
        _cv2_laplacian_block, _cv2_median_block, _cv2_sobel_block,
        _cv2_threshold_block,
    )

    KNOWN_CV2.update({
        "GaussianBlur": _cv2_gaussian_block,
        "medianBlur": _cv2_median_block,
        "blur": _cv2_blur_block,
        "boxFilter": _cv2_boxfilter_block,
        "Sobel": _cv2_sobel_block,
        "Laplacian": _cv2_laplacian_block,
        "erode": _cv2_erode_block,
        "dilate": _cv2_dilate_block,
        "threshold": _cv2_threshold_block,
        "addWeighted": _cv2_add_weighted_block,
    })


def _infer_family(fn) -> str:
    mod = getattr(fn, "__module__", None) or ""
    name = getattr(fn, "__name__", "")
    # cv2 的 builtin 函数 __module__ 可能为 None；只对已知 cv2 名称加载适配表，
    # 避免 scipy/generic 路径因为 osgeo/rasterio 缺失而失败。
    cv2_names = {"GaussianBlur", "medianBlur", "blur", "boxFilter", "Sobel",
                 "Laplacian", "erode", "dilate", "threshold", "addWeighted"}
    if mod.startswith("cv2") or (not mod and name in cv2_names):
        _register_known_cv2()
    if name in KNOWN_CV2:
        return "cv2"
    if mod.startswith("scipy.ndimage"):
        return "scipy2"
    if mod.startswith("osgeo.gdal") and name == "DEMProcessing":
        return "gdal-dem"
    if mod.startswith("rasterio.fill") and name == "fillnodata":
        return "rasterio-fillnodata"
    if mod.startswith("torch.nn.functional") and name in ("conv2d", "avg_pool2d", "max_pool2d"):
        return "torch"
    if mod.startswith("skimage.filters"):
        return "skimage"
    raise ValueError(
        f"无法推断库族：{mod}.{name}；请显式指定 family="
        f"('scipy2' | 'cv2' | 'gdal-dem' | 'rasterio-fillnodata' | 'torch' | 'skimage')"
    )


def _family_flags(family: str):
    if family == "scipy2":
        return dict(block2d=True, channel_axis=None, dtype_rule="same", depth_hint=None)
    if family == "cv2":
        return dict(block2d=False, channel_axis=2, dtype_rule="same", depth_hint=None)
    if family == "gdal-dem":
        return dict(block2d=True, channel_axis=None, dtype_rule="float32",
                    depth_hint="fixed1")
    if family == "rasterio-fillnodata":
        return dict(block2d=True, channel_axis=None, dtype_rule="same",
                    depth_hint="fillnodata")
    if family == "torch":
        return dict(block2d=True, channel_axis=None, dtype_rule="same",
                    depth_hint=None)
    if family == "skimage":
        return dict(block2d=True, channel_axis=None, dtype_rule="same",
                    depth_hint=None)
    if family == "generic2d":
        return dict(block2d=True, channel_axis=None, dtype_rule="same",
                    depth_hint=None)
    raise ValueError(f"未知库族: {family}")


def _cv2_adapter(fn):
    _register_known_cv2()
    name = getattr(fn, "__name__", "")
    if name in KNOWN_CV2:
        return KNOWN_CV2[name]
    if fn.__module__ != "cv2":      # 传入的是自定义/适配器函数
        return fn
    raise ValueError(f"cv2 函数 {name} 暂无可自动复用的适配模板；请提供适配器函数")


def _gdal_dem_adapter(fn):
    from ._interfaces import _gdal_dem_block

    if getattr(fn, "__name__", "") == "DEMProcessing":
        def adapter(block, **kw):
            processing = kw.pop("processing", "slope")
            return _gdal_dem_block(block, processing=processing, **kw)
        return adapter
    return fn


def _torch_adapter(fn):
    from ._interfaces import _torch_conv2d_block, _torch_pool_block

    name = getattr(fn, "__name__", "")
    if name == "conv2d":
        return _torch_conv2d_block
    if name == "avg_pool2d":
        return lambda block, **kw: _torch_pool_block(block, kind="avg", **kw)
    if name == "max_pool2d":
        return lambda block, **kw: _torch_pool_block(block, kind="max", **kw)
    if getattr(fn, "__module__", "").startswith("torch"):
        raise ValueError(f"torch 函数 {name} 暂无可复用的适配模板；请提供适配器函数")
    return fn


def _skimage_adapter(fn):
    from ._interfaces import _skimage_median_block, _skimage_rank_percentile_block

    name = getattr(fn, "__name__", "")
    if name == "median":
        return _skimage_median_block
    if name == "percentile":
        return _skimage_rank_percentile_block
    if getattr(fn, "__module__", "").startswith("skimage"):
        raise ValueError(f"skimage 函数 {name} 暂无可复用的适配模板；请提供适配器函数")
    return fn


def _depth_for(family, fn, params):
    """兼容旧调用的标量上界；真实封装使用逐轴的 _depth_info。"""
    return max(_depth_info(family, fn, params)["depth"])


def _depth_info(family, fn, params):
    """规则优先的逐轴深度及来源；有限脉冲不作为未知函数的可靠性证明。"""
    name = getattr(fn, "__name__", "")
    if family == "generic2d":
        # 任意库族的通用规则：size/ksize -> 半宽，sigma -> truncate*sigma，
        # axis -> 1；都没有时必须显式给 JSON 的 depth。
        if "size" in params or "ksize" in params:
            value = params.get("size", params.get("ksize"))
            sizes = (value, value) if np.isscalar(value) else tuple(value)
            if len(sizes) != 2 or any(int(s) <= 0 for s in sizes):
                raise ValueError("generic2d 窗口必须是两个正整数")
            return {"depth": tuple(int(s) // 2 for s in sizes),
                    "source": "generic_rule", "rule": "generic2d:window"}
        if "sigma" in params:
            sigma = params["sigma"]
            sigmas = (sigma, sigma) if np.isscalar(sigma) else tuple(sigma)
            truncate = float(params.get("truncate", 4.0))
            return {"depth": tuple(int(np.ceil(float(s) * truncate)) for s in sigmas),
                    "source": "generic_rule", "rule": "generic2d:sigma"}
        if "radius" in params:
            radius = params["radius"]
            radii = (radius, radius) if np.isscalar(radius) else tuple(radius)
            return {"depth": tuple(int(r) for r in radii),
                    "source": "generic_rule", "rule": "generic2d:radius"}
        if "axis" in params:
            return {"depth": (1, 1), "source": "generic_rule", "rule": "generic2d:axis"}
        raise ValueError(
            f"{name} 没有 depth/size/sigma/radius 规则；请在 JSON 中显式给出 depth"
        )
    if family == "gdal-dem":
        return {"depth": (1, 1), "source": "fixed_rule", "rule": "gdal_dem_3x3"}
    if family == "cv2" and name in ("medianBlur", "_cv2_median_block"):
        size = params.get("ksize", 3)
        if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 1 or size % 2 == 0:
            raise ValueError("medianBlur ksize 必须为正奇数")
        return {"depth": (size // 2, size // 2), "source": "semantic_rule", "rule": "cv2:median"}
    if family == "scipy2":
        one_d = name.endswith("1d")
        axis = int(params.get("axis", -1))
        if one_d and axis not in (-2, -1, 0, 1):
            raise ValueError("当前自动定深仅支持二维空间轴")
        axes = (axis % 2,) if one_d else tuple((0, 1) if params.get("axes") is None else params["axes"])
        if len(set(axes)) != len(axes) or any(a not in (0, 1, -1, -2) for a in axes):
            raise ValueError("当前自动定深仅支持二维空间轴")
        axes = tuple(a % 2 for a in axes)
        if len(set(axes)) != len(axes):
            raise ValueError("axes不能重复指定同一空间轴")
        def values(v):
            result = [v] * len(axes) if np.isscalar(v) else list(v)
            if len(result) != len(axes):
                raise ValueError("邻域参数长度与axes不一致")
            return result
        if name.startswith("gaussian_"):
            if "radius" in params and params["radius"] is not None:
                radii = values(params["radius"])
            else:
                sigmas = values(params["sigma"])
                radii = [int(float(s) * float(params.get("truncate", 4.0)) + 0.5) for s in sigmas]
        elif name in {"sobel", "prewitt", "laplace"}:
            radii = [1] * len(axes)
        elif name in {"median_filter", "minimum_filter", "maximum_filter", "uniform_filter",
                      "percentile_filter", "rank_filter", "minimum_filter1d", "maximum_filter1d",
                      "uniform_filter1d", "convolve", "correlate", "convolve1d", "correlate1d"}:
            if "weights" in params:
                sizes = list(np.asarray(params["weights"]).shape)
            elif params.get("footprint") is not None:
                sizes = list(np.asarray(params["footprint"]).shape)
            elif params.get("size") is not None:
                sizes = values(params["size"])
            else:
                raise ValueError(f"{name}缺少size/footprint/weights")
            if len(sizes) != len(axes):
                raise ValueError("核维度与axes不一致")
            radii = [int(s) // 2 + abs(int(o)) for s, o in zip(sizes, values(params.get("origin", 0)))]
        else:
            raise ValueError(f"{name}没有可靠定深规则，请显式提供InterfaceDef；单脉冲探测不能保证未知函数支持域")
        depth = [0, 0]
        for axis, radius in zip(axes, radii):
            if not isinstance(radius, (int, np.integer)) or radius < 0:
                raise ValueError("邻域半径必须是非负整数")
            depth[axis] = int(radius)
        return {"depth": tuple(depth), "source": "semantic_rule", "rule": name}
    # 已支持调用适配器的窗口规则；不把结果称作脉冲探测。
    if "size" in params or "ksize" in params:
        value = params.get("size", params.get("ksize"))
        sizes = (value, value) if np.isscalar(value) else tuple(value)
        if family == "cv2":
            sizes = sizes[::-1]  # OpenCV核尺寸为(width,height)，空间深度为(row,col)。
        if len(sizes) != 2 or any(int(s) <= 0 for s in sizes):
            raise ValueError("窗口必须是两个正整数")
        multiplier = int(params.get("iterations", 1)) if family == "cv2" else 1
        depth = tuple(int(s) // 2 * multiplier for s in sizes)
        return {"depth": depth, "source": "family_rule", "rule": family + ":window"}
    # 零窗口自动高斯仅在已知适配器上有明确sigma规则。
    if family == "cv2" and "sigma" in params:
        d = int(np.ceil(4 * float(params["sigma"])))
        return {"depth": (d, d), "source": "family_rule", "rule": "cv2:sigma_upper_bound"}
    raise ValueError(f"{family}/{name}缺少可靠定深规则；请提供InterfaceDef")


def _legacy_probe_depth(family, fn, params):
    """仅保留探测研究实现，不用于生成可靠接口。"""
    flags = _family_flags(family)
    hint = flags["depth_hint"]
    if hint == "fixed1":
        return 1
    if hint == "none":
        return 0
    if family == "scipy2":
        pr = _probe_radius_2d(fn, params)
    elif family == "cv2":
        adapter = _cv2_adapter(fn)
        pr = _probe_radius_hwc(adapter, params)
    elif family == "torch":
        adapter = _torch_adapter(fn)
        pr = _probe_radius_2d(adapter, params)
    elif family == "skimage":
        adapter = _skimage_adapter(fn)
        pr = _probe_radius_2d(adapter, params)
    else:
        pr = 0
    if pr > 0:
        return pr
    return _rule_depth(params)


def _coerce_depth(depth):
    """JSON depth -> (d_row, d_col); None means infer."""
    if depth is None:
        return None
    if isinstance(depth, (int, np.integer)) and not isinstance(depth, bool):
        if int(depth) < 0:
            raise ValueError("depth 必须是非负整数")
        return (int(depth), int(depth))
    if isinstance(depth, (tuple, list)) and len(depth) == 2:
        d = tuple(int(x) for x in depth)
        if any(x < 0 for x in d):
            raise ValueError("depth 必须是非负整数")
        return d
    raise ValueError("depth 必须是整数或 [d_row,d_col]")


def wrap(
    fn: Callable | InterfaceDef | str,
    family: Optional[str] = None,
    *,
    name: Optional[str] = None,
    dtype_rule: Optional[str] = None,
    passes: int = 1,
    register: bool = False,
    spatial_dependency: Optional[str] = None,
    arity: int = 1,
    block2d: Optional[bool] = None,
    channel_axis=_UNSET,
    needs_block_info: bool = False,
    needs_pixel_size: Optional[bool] = None,
    depth=None,
):
    """把库函数自动封装为基于 dask 的并行接口。

    示例：
        wrapped = dask_rs.wrap(scipy.ndimage.gaussian_filter)          # 自动推断 scipy2
        wrapped = dask_rs.wrap("rasterio_features_rasterize")         # 已登记复杂接口的简单入口
        wrapped = dask_rs.wrap(cv2.GaussianBlur)                       # cv2 已知族
        wrapped = dask_rs.wrap(gdal.DEMProcessing, family="gdal-dem")
        wrapped = dask_rs.wrap(rasterio.fill.fillnodata)               # 自动推断 rasterio 族
        out = wrapped(geo, sigma=2.0, truncate=4.0, mode="reflect")
    """
    if isinstance(fn, str):
        # 名称只解析已有规格，不推断未知接口，也不隐藏新增适配工作。
        from . import _interfaces  # noqa: F401；首次名称调用加载内置规格
        fn = library.get(fn)
    if isinstance(fn, InterfaceDef):
        if spatial_dependency is not None and spatial_dependency != fn.dep.value:
            raise ValueError("声明的空间依赖与 InterfaceDef 不一致")
        from dataclasses import replace
        return auto_wrap(replace(fn, name=name or fn.name), register=register)
    if spatial_dependency not in (None, "elementwise", "neighborhood"):
        raise ValueError("函数对象入口仅支持 elementwise/neighborhood；其他类型请传入 InterfaceDef 或通过 JSON registry 引用")
    if not isinstance(arity, int) or isinstance(arity, bool) or arity < 1:
        raise ValueError("arity 必须为正整数")
    if not isinstance(passes, int) or passes < 1:
        raise ValueError("passes 必须为正整数")
    if family is None:
        try:
            family = _infer_family(fn)
        except ValueError:
            family = "generic2d"
    depth_override = _coerce_depth(depth)
    pointwise_threshold = family == "cv2" and getattr(fn, "__name__", "") == "threshold"
    if pointwise_threshold and spatial_dependency is None:
        spatial_dependency = "elementwise"
    if family == "cv2" and getattr(fn, "__name__", "") == "addWeighted" and spatial_dependency is None:
        spatial_dependency = "elementwise"
    if family == "rasterio-fillnodata":
        display_name = name or "dask_rs.rasterio.fillnodata"
        return _fillnodata_wrapper(register=register, name=display_name, dtype_rule=dtype_rule)
    flags = _family_flags(family)
    if block2d is not None:
        flags["block2d"] = block2d
    if channel_axis is not _UNSET:
        flags["channel_axis"] = channel_axis
    pixel_size_flag = family == "gdal-dem" if needs_pixel_size is None else needs_pixel_size
    if family == "cv2":
        block_fn = _cv2_adapter(fn)
        if (spatial_dependency == "elementwise" and block_fn in KNOWN_CV2.values()
                and getattr(fn, "__name__", "") not in ("threshold", "addWeighted")):
            raise ValueError(f"{fn.__name__} 需要邻域，不能声明为 elementwise")
    elif family == "gdal-dem":
        block_fn = _gdal_dem_adapter(fn)
    elif family == "torch":
        block_fn = _torch_adapter(fn)
    elif family == "skimage":
        block_fn = _skimage_adapter(fn)
    else:
        block_fn = fn
    dtype_rule = dtype_rule or flags["dtype_rule"]
    # 命名规范 A：dask_rs.<family>.<fn>（保留原信息 + 可辨识）
    display_name = name or f"dask_rs.{family}.{getattr(fn, '__name__', 'fn')}"
    if spatial_dependency == "elementwise":
        dep = SpaceDep.ELEMENTWISE
    else:
        dep = SpaceDep.NEIGHBORHOOD

    # register=True 时“即时登记”语义规格（规范名），便于用户随后 library.get(name) 取回
    reg_spec = None
    if register:
        if dep == SpaceDep.ELEMENTWISE:
            def _derive(p, _passes=passes):
                return (0, 0)
        else:
            def _derive(p, _fn=block_fn, _fam=family, _passes=passes):
                base = depth_override if depth_override is not None else _depth_info(_fam, _fn, p)["depth"]
                return tuple(d * _passes for d in base)
        reg_spec = InterfaceDef(
            name=display_name, library=f"{family}(auto)", dep=dep, arity=int(arity),
            derive_depth=_derive, block_func=block_fn, block2d=flags["block2d"],
            channel_axis=flags["channel_axis"], dtype_rule=dtype_rule,
            needs_pixel_size=pixel_size_flag, needs_block_info=needs_block_info)
        if display_name not in library._items:
            library.register(reg_spec)

    def wrapped(*inputs, **params):
        if pointwise_threshold and int(params.get("type", 0)) & (8 | 16):
            raise ValueError("cv2.threshold的OTSU/TRIANGLE需要全局阈值；当前函数入口只支持固定阈值")
        spec = reg_spec
        # GDAL hillshade原生为Byte；其余DEM输出为Float32。
        call_dtype = "uint8" if family == "gdal-dem" and params.get("processing", "slope") == "hillshade" else dtype_rule
        if spec is not None and spec.dtype_rule != call_dtype:
            from dataclasses import replace
            spec = replace(spec, dtype_rule=call_dtype)
        if spec is None:                          # register=False：按调用参数建临时规格
            depth = ((0, 0) if dep == SpaceDep.ELEMENTWISE else
                     (depth_override if depth_override is not None
                      else _depth_info(family, block_fn, params)["depth"]))
            if passes > 1:                        # 复合形态学等：内部传递次数扩展
                depth = tuple(d * passes for d in depth)
            spec = InterfaceDef(
                name=f"{display_name}_{uuid.uuid4().hex[:8]}",
                library=f"{family}(auto)", dep=dep, arity=int(arity),
                derive_depth=lambda p, d=depth: d, block_func=block_fn,
                block2d=flags["block2d"], channel_axis=flags["channel_axis"],
                dtype_rule=call_dtype, needs_pixel_size=pixel_size_flag,
                needs_block_info=needs_block_info)
        return auto_wrap(spec, register=False)(*inputs, **params)

    wrapped.__name__ = display_name
    wrapped.__qualname__ = display_name
    wrapped._family = family
    wrapped.execution_info = {"strategy": "full_axis_stripes" if dep == SpaceDep.NEIGHBORHOOD and getattr(fn, "__name__", "") in ("uniform_filter", "uniform_filter1d") and family == "scipy2" else dep.value,
                              "spatial_dependency": dep.value,
                              "source": "已知函数语义规则与后端适配；未知函数需显式规格"}
    def depth_info(**p):
        if dep == SpaceDep.ELEMENTWISE:
            return {"depth": (0, 0), "source": "elementwise", "rule": "none"}
        if depth_override is not None:
            info = {"depth": depth_override, "source": "json_depth", "rule": "explicit"}
        else:
            info = _depth_info(family, block_fn, p)
        return {**info, "depth": tuple(d * passes for d in info["depth"])}
    wrapped.depth_info = depth_info
    wrapped.__doc__ = (f"[dask_rs.wrap] 自动封装接口：{display_name} "
                       f"(family={family}, dtype_rule={dtype_rule})")
    return wrapped


def _fillnodata_wrapper(register: bool = False, name: str = "dask_rs.rasterio.fillnodata", dtype_rule=None):
    """rasterio.fill.fillnodata 的库族模板封装（双输入：影像 + 掩膜）。

    走标准 auto_wrap 路径：以注册表中登记的 rasterio_fillnodata 语义规格为
    模板生成并行化新接口（重叠块映射，双输入共享重叠宽度）；
    重叠宽度 = ceil(最大搜索距离) + 余量，由语义规格的定深规则自动推导。
    register=True 时按规范名即时登记（便于 library.get(name) 取回）。
    """
    from dataclasses import replace as _dc_replace

    from ._interfaces import library as _library

    base_spec = _library.get("rasterio_fillnodata")
    if dtype_rule is not None and dtype_rule != base_spec.dtype_rule:
        raise ValueError("fillnodata保持输入dtype，不支持覆盖dtype_rule")
    if register and name not in library._items:
        library.register(_dc_replace(base_spec, name=name, library="rasterio-fillnodata(auto)"))

    def wrapped(image_input, mask_input, **params):
        spec = _dc_replace(
            base_spec,
            name=f"rasterio_fillnodata_{uuid.uuid4().hex[:8]}",
            library="rasterio-fillnodata(auto)",
        )
        return auto_wrap(spec, register=False)(image_input, mask_input, **params)

    wrapped.__name__ = name
    wrapped.__qualname__ = name
    wrapped._family = "rasterio-fillnodata"
    wrapped.execution_info = {"strategy": SpaceDep.NEIGHBORHOOD.value}
    wrapped.depth_info = lambda **p: {"depth": base_spec.derive_depth(p), "source": "registry",
                                     "rule": base_spec.name}
    wrapped.__doc__ = ("[dask_rs.wrap] rasterio.fill.fillnodata 自动封装"
                       "（双输入重叠块映射，重叠宽度由搜索距离推导）")
    return wrapped


def wrap_rasterio_fillnodata():
    return _fillnodata_wrapper()
