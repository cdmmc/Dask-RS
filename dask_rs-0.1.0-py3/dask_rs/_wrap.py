"""自动封装：模板匹配、参数推导、并行化新接口生成与接口库管理。"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Optional

import dask.array as da
import numpy as np

from ._celltype import resolve_dtype
from ._geo import GeoArray, GeoMeta, result_meta
from ._spec import InterfaceDef, InterfaceRegistry, SpaceDep

library = InterfaceRegistry()


def _depth_to_dask(spatial_depth: tuple[int, int], ndim: int) -> dict:
    """把空间两轴的重叠宽度转为 dask 各轴 depth；波段/通道轴为 0。"""
    if len(spatial_depth) != 2 or any(
            not isinstance(d, (int, np.integer)) or d < 0 for d in spatial_depth):
        raise ValueError("空间 depth 必须是两个非负整数")
    if ndim == 2:
        axes = (0, 1)
    elif ndim == 3:
        axes = (1, 2)  # (C,H,W) 或 (H,W,C)，轴0 不重叠
    else:
        raise ValueError(f"不支持 {ndim} 维数组")
    return {ax: d for ax, d in zip(axes, spatial_depth)}


def _template_elementwise(spec: InterfaceDef, arr: da.Array, params: dict,
                          meta=None) -> da.Array:
    dtype = _out_dtype(spec, arr.dtype)
    if getattr(spec, "needs_block_info", False):
        transform = getattr(meta, "transform", None) if meta is not None else None
        if transform is None:
            raise ValueError(
                f"接口 {spec.name} 为地理感知逐块算子，输入必须携带空间元数据"
                "（GeoArray，例如 read_raster(...) 或 "
                "from_array(..., meta=GeoMeta(transform=...))）")
        call_params = dict(params)
        call_params["transform"] = transform

        def _geo_aware(block, block_info=None, **kw):
            # 显式声明 block_info 形参：dask 按函数签名检测并注入块位置信息
            return spec.block_func(block, block_info=block_info, **kw)

        return da.map_blocks(
            _geo_aware,
            arr,
            dtype=dtype,
            meta=np.empty((), dtype=dtype),
            **call_params,
        )
    return da.map_blocks(
        spec.block_func,
        arr,
        dtype=dtype,
        meta=np.empty((), dtype=dtype),
        **_out_chunks_kw(spec, arr),
        **params,
    )


def _out_chunks_kw(spec: InterfaceDef, arr: da.Array) -> dict:
    """逐像元算子输出波段数变化时，显式声明输出分块。"""
    oc = getattr(spec, "out_channels", None)
    if oc and arr.ndim >= 3:
        return {"chunks": (int(oc),) + tuple(arr.chunks[1:])}
    return {}


def _template_global_reduce(spec: InterfaceDef, arr: da.Array, params: dict,
                            meta=None):
    """全局归约型封装模板（L4）。

    - 纯归约（chunk_fn/aggregate_fn）：两阶段归约 -> GlobalResult（标量/表）；
    - 归约后逐像元映射（global_fn + post_fn）：先求整幅前提量，再逐块映射 -> GeoArray。
    """
    from ._geo import GlobalResult
    from ._global import two_stage_reduce

    if getattr(spec, "global_fn", None) is not None:
        gvars = spec.global_fn(arr, params)
        if getattr(spec, "post_fn", None) is not None:
            out = spec.post_fn(arr, {**params, **gvars})
            return GeoArray(out, result_meta(meta or GeoMeta(), out))
        keys = tuple(gvars.keys())
        vals = [gvars[k] for k in keys]
        value = vals[0] if len(vals) == 1 else da.stack(vals)
        return GlobalResult(value=value, keys=keys, kind=spec.output_kind)
    if getattr(spec, "chunk_fn", None) is not None:
        dtype = _out_dtype(spec, arr.dtype)
        value = two_stage_reduce(arr, spec.chunk_fn, spec.aggregate_fn, dtype)
        return GlobalResult(value=value, kind=spec.output_kind)
    raise NotImplementedError(f"全局归约型接口 {spec.name} 未声明 global_fn/chunk_fn")


def _template_elementwise_multi(spec: InterfaceDef, arrays, params: dict) -> da.Array:
    """多输入逐像元模板：要求各输入同形状、同分块、同空间元数据。"""
    dtype = _out_dtype(spec, arrays[0].dtype)
    return da.map_blocks(
        spec.block_func,
        *arrays,
        dtype=dtype,
        meta=np.empty((), dtype=dtype),
        **params,
    )


def overlap_boundary(params):
    # 边界模式映射：wrap 需要 dask 周期边界提供影像对侧数据，后端函数改用常量模式
    # （常量模式只在超出周期 halo 的“不可能到达”区域被使用，对裁剪后输出无影响）。
    call_params = dict(params)
    boundary = "none"
    if call_params.get("mode") in ("wrap", "grid-wrap"):
        boundary = "periodic"
        call_params["mode"] = "constant"
        call_params.setdefault("cval", 0.0)
    return boundary, call_params


def _template_overlap(spec: InterfaceDef, arr: da.Array, params: dict,
                      meta=None) -> da.Array:
    """重叠块映射封装模板：自动推导重叠宽度并把边界处理交给后端函数。"""
    spatial_depth = spec.derive_depth(params)
    depth = _depth_to_dask(spatial_depth, arr.ndim)
    if all(d == 0 for d in spatial_depth):
        return _template_elementwise(spec, arr, params, meta=meta)
    dtype = _out_dtype(spec, arr.dtype)
    boundary, call_params = overlap_boundary(params)
    result = arr.map_overlap(
        spec.block_func,
        depth=depth,
        boundary=boundary,
        dtype=dtype,
        meta=np.empty((), dtype=dtype),
        **call_params,
    )
    return result


def _template_overlap_multi(spec: InterfaceDef, arrays, params: dict,
                            meta=None) -> da.Array:
    """多输入重叠块映射封装模板：各输入同形状同分块，共享同一重叠宽度。"""
    spatial_depth = spec.derive_depth(params)
    depth = _depth_to_dask(spatial_depth, arrays[0].ndim)
    if all(d == 0 for d in spatial_depth):
        return _template_elementwise_multi(spec, arrays, params)
    dtype = _out_dtype(spec, arrays[0].dtype)
    boundary, call_params = overlap_boundary(params)
    return da.map_overlap(
        spec.block_func,
        *arrays,
        depth=depth,
        boundary=boundary,
        dtype=dtype,
        meta=np.empty((), dtype=dtype),
        **call_params,
    )


def _template_mosaic(spec: InterfaceDef, arrays, params: dict, metas):
    """多数据集镶嵌模板（MOSAIC）：按参考网格对齐，把各数据集贴到并集网格上。

    适用于分辨率相同、网格对齐的多瓦片拼接（integer 对齐）；overlap 采用“先者优先”
    （与 rasterio.merge 默认 method='first' 一致）。返回 (out_dask, out_meta)。
    """
    import math

    from ._geo import Extent, GeoMeta

    ref = metas[0]
    tr = ref.transform
    if tr is None:
        raise ValueError("镶嵌接口需要各输入携带 transform（GeoMeta）")
    ext = []
    for a, m in zip(arrays, metas):
        e = getattr(m, "extent", None)
        if e is None:
            e = Extent.from_transform(m.transform, a.shape[-2], a.shape[-1])
        ext.append(e)
    xs0 = min(e.minx for e in ext); ys0 = min(e.miny for e in ext)
    xs1 = max(e.maxx for e in ext); ys1 = max(e.maxy for e in ext)
    c0 = math.floor((xs0 - tr.c) / tr.a); c1 = math.ceil((xs1 - tr.c) / tr.a)
    r0 = math.floor((ys1 - tr.f) / tr.e); r1 = math.ceil((ys0 - tr.f) / tr.e)
    H, W = int(r1 - r0), int(c1 - c0)
    union_tr = tr * _affine_translation(int(c0), int(r0))
    nodata = params.get("nodata", ref.nodata if ref.nodata is not None else 0.0)
    dtype = arrays[0].dtype

    fill = nodata if nodata is not None else 0
    out = da.full((H, W), fill, dtype=dtype, chunks=(min(H, 1024), min(W, 1024)))
    resampling = params.get("resampling", "nearest")
    from ._warp import reproject_block
    for a, m in zip(arrays, metas):
        tm = m.transform
        fo_c = (tm.c - union_tr.c) / union_tr.a
        fo_r = (tm.f - union_tr.f) / union_tr.e
        ic, ir = int(round(fo_c)), int(round(fo_r))
        aligned = (abs(fo_c - ic) < 1e-6 and abs(fo_r - ir) < 1e-6
                   and abs(tm.a - union_tr.a) < 1e-9 and abs(tm.e - union_tr.e) < 1e-9)
        if aligned:
            sub = a
            out[ir:ir + sub.shape[-2], ic:ic + sub.shape[-1]] = sub
        else:
            # 跨网格：把源重采样到其并集槽位（容差判据）
            import math
            se = getattr(m, "extent", None) or Extent.from_transform(tm, a.shape[-2], a.shape[-1])
            hs = int(round(se.height / abs(union_tr.e)))
            ws = int(round(se.width / abs(union_tr.a)))
            dc0, dr0 = int(math.floor(fo_c)), int(math.floor(fo_r))
            dtr = union_tr * _affine_translation(dc0, dr0)
            src = np.asarray(a.compute())
            blk = reproject_block(src, tm, ref.crs, (hs, ws), dtr, ref.crs, resampling, nodata, nodata)
            out[dr0:dr0 + hs, dc0:dc0 + ws] = np.asarray(blk)
    out_meta = GeoMeta(transform=union_tr, crs=ref.crs, nodata=nodata,
                       bands=getattr(ref, "bands", ()), extent=Extent.from_transform(union_tr, H, W),
                       celltype=getattr(ref, "celltype", None))
    return out, out_meta


def _affine_translation(c, r):
    from affine import Affine
    return Affine.translation(c, r)


def _out_dtype(spec: InterfaceDef, in_dtype) -> np.dtype:
    """按 dtype_rule 解析输出 dtype（统一走 _celltype.resolve_dtype）。"""
    return resolve_dtype(getattr(spec, "dtype_rule", "same"), in_dtype)


def _layout_wrapped(spec: InterfaceDef):
    """布局原语：委托通用适配框架（通道轴与单波段适配）。"""
    from . import _adapter
    return _adapter.build_block_func(spec)


def auto_wrap(
    spec: InterfaceDef,
    *,
    registry: Optional[InterfaceRegistry] = None,
    register: bool = True,
):
    """根据接口语义规格自动生成基于 dask 的并行化新接口（专利核心步骤）。

    新接口签名：new_interface(geo_or_array, 关键字业务参数)
    返回：携带空间元数据的延迟计算结果对象（不立即计算）。
    """
    registry = registry or library
    # 生成用副本：把逐块函数替换为带通道轴/单波段适配的版本，避免污染注册表原对象。
    native_name = getattr(spec.block_func, "__name__", "")
    uniform_kind = native_name if spec.library.startswith("scipy") and native_name in ("uniform_filter", "uniform_filter1d") else None
    spec = replace(spec, block_func=_layout_wrapped(spec))
    from . import _adapter
    _adapter_info = _adapter.resolve_adapter(spec)
    if register and spec.name not in registry._items:
        registry.register(spec)

    def new_interface(*inputs, **params):
        if not inputs:
            raise TypeError(f"接口 {spec.name} 至少需要一个输入")
        if spec.dep != SpaceDep.MOSAIC and len(inputs) != spec.arity:
            raise TypeError(f"接口 {spec.name} 需要 {spec.arity} 个输入，实际 {len(inputs)} 个")
        metas = []
        arrays = []
        for x in inputs:
            if isinstance(x, GeoArray):
                metas.append(x.meta)
                arrays.append(x.data)
            else:
                metas.append(GeoMeta())
                arrays.append(da.asarray(x))
        if getattr(spec, "needs_pixel_size", False) and "pixel_size" not in params:
            tr = getattr(metas[0], "transform", None)
            if tr is not None:
                from rasterio.crs import CRS
                crs = getattr(metas[0], "crs", None)
                if (tr.b != 0 or tr.d != 0 or tr.a == 0 or
                        not np.isclose(abs(tr.a), abs(tr.e), rtol=1e-12, atol=0) or
                        (crs is not None and not CRS.from_user_input(crs).is_projected)):
                    raise ValueError("GDAL DEM自动像元尺寸要求无旋转、方形投影网格；请显式提供pixel_size并确认单位")
                params = dict(params)
                params["pixel_size"] = abs(float(tr.a))
        if spec.dep == SpaceDep.MOSAIC:
            out, out_meta = _template_mosaic(spec, arrays, params, metas)
            return GeoArray(out, out_meta)
        if spec.dep == SpaceDep.SEQUENTIAL:
            # 顺序依赖型：整幅一次调用（显式降级，不并行）；逐位一致自洽
            whole = np.asarray(arrays[0].compute())
            res = spec.block_func(whole, **params)
            out = da.from_array(np.asarray(res), chunks=arrays[0].chunks)
            m = result_meta(metas[0], out)
            try:
                m.parallelism = "sequential"
                m.sequential_reason = "long_range_dependency"
            except Exception:  # noqa: BLE001
                pass
            return GeoArray(out, m)
        if spec.arity > 1:
            if len(inputs) != spec.arity:
                raise TypeError(f"接口 {spec.name} 需要 {spec.arity} 个输入数组，"
                                f"实际传入 {len(inputs)} 个")
            shapes = {a.shape for a in arrays}
            if len(shapes) != 1:
                raise ValueError("多输入接口的各输入影像形状必须一致")
            chunk_sets = {tuple(a.chunks) for a in arrays}
            if len(chunk_sets) != 1:
                raise ValueError("多输入接口的各输入影像分块方案必须一致"
                                 "（不一致时请先统一 rechunk）")
            from rasterio.crs import CRS
            ref = metas[0]
            for m in metas[1:]:
                for attr in ("crs", "transform"):
                    left, right = getattr(ref, attr), getattr(m, attr)
                    if (left is None) != (right is None):
                        raise ValueError(f"多输入空间元数据 {attr} 完整性不一致")
                    if left is None:
                        continue
                    equal = (CRS.from_user_input(left) == CRS.from_user_input(right)
                             if attr == "crs" else tuple(left) == tuple(right))
                    if not equal:
                        raise ValueError(f"多输入空间元数据 {attr} 不一致，请先对齐网格")
            if spec.dep == SpaceDep.ELEMENTWISE:
                out = _template_elementwise_multi(spec, arrays, params)
            elif spec.dep == SpaceDep.NEIGHBORHOOD:
                out = _template_overlap_multi(spec, arrays, params, meta=metas[0])
            else:
                raise NotImplementedError(
                    f"多输入 {spec.dep.value} 模板尚未实现")
            meta = metas[0]
        elif spec.dep == SpaceDep.ELEMENTWISE:
            out = _template_elementwise(spec, arrays[0], params, meta=metas[0])
            meta = metas[0]
        elif uniform_kind:
            from ._numerical import uniform_native_order
            out = uniform_native_order(arrays[0], params, one_d=uniform_kind.endswith("1d"))
            meta = metas[0]
        elif spec.dep == SpaceDep.NEIGHBORHOOD:
            out = _template_overlap(spec, arrays[0], params, meta=metas[0])
            meta = metas[0]
        elif spec.dep == SpaceDep.TARGET_GRID:
            from ._warp import template_target_grid

            out, out_meta = template_target_grid(spec, arrays[0], params, meta=metas[0])
            return GeoArray(out, out_meta)
        elif spec.dep == SpaceDep.GLOBAL_REDUCE:
            return _template_global_reduce(spec, arrays[0], params, meta=metas[0])
        else:
            raise NotImplementedError(
                f"封装模板尚未实现: {spec.dep.value}"
            )
        return GeoArray(out, result_meta(meta, out))

    new_interface.__name__ = spec.name
    new_interface.execution_info = {"strategy": "full_axis_stripes" if uniform_kind else spec.dep.value,
        "numerical_order": "native_axis_order" if uniform_kind else "backend_dependent",
        "memory_limit": "随完整轴长度增长" if uniform_kind else "取决于模板、halo和并发"}
    new_interface._adapter = _adapter_info.describe()
    new_interface.__doc__ = (
        f"[自动封装] {spec.name}（原始库: {spec.library}, "
        f"空间依赖类型: {spec.dep.value}）\n{spec.notes}"
    )
    return new_interface
