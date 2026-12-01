"""JSON 入口的算子准入、地理参数解析与无求值计划说明。"""
from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

from ._autowrap import _depth_info
from ._geo import GeoArray
from ._spec import SpaceDep
from ._wrap import overlap_boundary


_DEM_MODES = {"slope", "hillshade", "aspect", "TRI", "TPI", "roughness"}


def _dem_mode(family, spec, params):
    if family != "gdal-dem" and (spec is None or not spec.name.startswith("gdal_dem_")):
        return None
    registered = (spec.name.removeprefix("gdal_dem_") if spec is not None else "slope")
    return params.get("processing", {"tri": "TRI", "tpi": "TPI"}.get(registered, registered))


def validate_parameters(entry, family, fn, spec, params):
    """在声明加载及实际调用时检查已知参数语义，拒绝没有依据的逐像元声明。"""
    iid = entry["id"]
    name = getattr(fn, "__name__", "")
    dep = spec.dep.value if spec is not None else entry.get("spatial_dependency")
    mode = _dem_mode(family, spec, params)
    if family == "gdal-dem" and name != "DEMProcessing":
        raise ValueError(f"{iid}: GDAL 函数对象入口仅支持 DEMProcessing")
    if family == "gdal-dem" or (spec is not None and spec.name.startswith("gdal_dem_")):
        if not isinstance(mode, str) or mode not in _DEM_MODES:
            raise ValueError(f"{iid}: 未支持的 GDAL DEM 处理方式 {mode!r}")
        if spec is not None and "processing" in params and mode != _dem_mode(family, spec, {}):
            raise ValueError(f"{iid}: processing 与已登记 GDAL 规格冲突")
        if mode in ("slope", "hillshade") and entry.get("needs_pixel_size") is False:
            raise ValueError(f"{iid}: {mode} 不能关闭像元尺寸检查")
        for key in ("pixel_size", "scale"):
            if key in params:
                _positive(params[key], key, iid)

    is_threshold = (family == "cv2" and name == "threshold"
                    or spec is not None and spec.name == "opencv_threshold")
    if is_threshold:
        flag = params.get("type", 0)
        if not isinstance(flag, Integral) or isinstance(flag, bool):
            raise ValueError(f"{iid}: OpenCV 阈值 type 必须是整数")
        if flag & (8 | 16):
            raise ValueError(f"{iid}: OpenCV OTSU/TRIANGLE 的全局阈值依赖整图统计，仅支持固定阈值")
        if flag not in range(5):
            raise ValueError(f"{iid}: 不支持的固定阈值类型 {flag}")
        if dep not in (None, SpaceDep.ELEMENTWISE.value):
            raise ValueError(f"{iid}: 固定阈值应声明为 elementwise")

    if family == "cv2" and name == "medianBlur":
        _depth_info(family, fn, params)
    if (family == "cv2" and name == "GaussianBlur"
            or spec is not None and spec.name == "opencv_gaussian_blur"):
        unsupported = set(params) - {"ksize", "sigma", "sigmaX", "sigmaY", "borderType"}
        if unsupported:
            raise ValueError(f"{iid}: GaussianBlur 封装不支持参数 {sorted(unsupported)}")
        if params.get("sigma") is not None and params.get("sigmaX") is not None:
            raise ValueError(f"{iid}: GaussianBlur 请使用 sigma 或 sigmaX，不能同时指定")
        size = params.get("ksize")
        if size is not None:
            axes = (size, size) if isinstance(size, Integral) else size
            if (not isinstance(axes, (list, tuple, np.ndarray)) or np.ndim(axes) != 1 or len(axes) != 2 or
                    any(not isinstance(k, Integral) or isinstance(k, bool) or k < 1 or k % 2 == 0
                        for k in axes)):
                raise ValueError(f"{iid}: GaussianBlur ksize 必须为固定正奇数或一对固定正奇数")
    if family == "scipy2" and isinstance(params.get("mode"), (list, tuple)):
        if any(m in ("wrap", "grid-wrap") for m in params["mode"]):
            raise ValueError(f"{iid}: 周期边界当前只接受标量 mode，不支持逐轴周期模式")

    if spec is not None or dep != SpaceDep.ELEMENTWISE.value or is_threshold:
        return
    if family == "scipy2":
        if not any(_depth_info(family, fn, params)["depth"]):
            return
        raise ValueError(f"{iid}: {name} 当前参数需要邻域，不能声明为 elementwise")
    if family == "cv2" and name == "addWeighted":
        return
    if family in ("cv2", "gdal-dem", "rasterio-fillnodata"):
        raise ValueError(f"{iid}: {name} 不能声明为 elementwise，请使用已支持的邻域或登记规格")
    if family == "generic2d":
        return
    raise ValueError(f"{iid}: {name} 没有可靠的逐像元规则，请提供已登记 InterfaceDef")


def _positive(value, key, iid):
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{iid}: {key} 必须为有限正数")


def prepare_call(family, spec, inputs, params):
    """解析坡度与晕渲的空间输入；仅访问元数据，不读取像元。"""
    mode = _dem_mode(family, spec, params)
    if mode not in ("slope", "hillshade"):
        return params, {}
    params = dict(params)
    meta = inputs[0].meta if isinstance(inputs[0], GeoArray) else None
    if "pixel_size" in params:
        source = "explicit"
    else:
        tr = getattr(meta, "transform", None)
        crs = getattr(meta, "crs", None)
        if tr is None or crs is None:
            raise ValueError("GDAL DEM 自动像元尺寸要求仿射变换和 CRS；也可显式提供 pixel_size 并确认单位")
        from rasterio.crs import CRS

        crs = CRS.from_user_input(crs)
        if not crs.is_projected or not math.isclose(crs.linear_units_factor[1], 1.0, abs_tol=1e-12):
            raise ValueError("GDAL DEM 自动像元尺寸要求米制投影 CRS；其他单位须显式提供 pixel_size 并确认比例")
        if (not all(math.isfinite(v) for v in (tr.a, tr.b, tr.d, tr.e))
                or tr.b != 0 or tr.d != 0 or tr.a == 0
                or not math.isclose(abs(tr.a), abs(tr.e), rel_tol=1e-12)):
            raise ValueError("GDAL DEM 自动像元尺寸要求无旋转的方形像元")
        params["pixel_size"] = abs(float(tr.a))
        source = "affine_metre"
    resolved = {"processing": mode, "pixel_size_source": source,
                "vertical_scale_source": "explicit" if "scale" in params else "assume_same_units"}
    if mode == "slope":
        nodata = getattr(meta, "nodata", None)
        if nodata is not None:
            if "nodata" in params and (params["nodata"] is None
                    or not np.array_equal(params["nodata"], nodata, equal_nan=True)):
                raise ValueError("GDAL 坡度 nodata 参数与输入元数据不一致")
            params.setdefault("nodata", nodata)
        resolved["nodata_policy"] = "native_gdal_sentinel"
        resolved["output_nodata"] = -9999.0
    return params, resolved


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(x) for x in value]
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def describe_call(entry, spec, w, dependency, inputs, params, resolved, overrides, cfg):
    """说明计划输入及模板，保留运行时重分块和调度的边界。"""
    strategy = w.execution_info["strategy"]
    depth = None
    boundary = None
    if dependency == SpaceDep.NEIGHBORHOOD.value and strategy != "full_axis_stripes":
        depth = (w.depth_info(**params) if hasattr(w, "depth_info") else
                 {"depth": spec.derive_depth(params), "source": "registry", "rule": spec.name})
        if not any(depth["depth"]):
            strategy = "elementwise"
        else:
            dask_boundary, native = overlap_boundary(params)
            boundary = {"dask": dask_boundary, "native_mode": native.get("mode")}
    elif dependency == SpaceDep.ELEMENTWISE.value:
        depth = {"depth": (0, 0), "source": "elementwise", "rule": "none"}
    layouts = []
    for x in inputs:
        a = x.data if isinstance(x, GeoArray) else x
        chunks = getattr(a, "chunks", None)
        layouts.append({"shape": getattr(a, "shape", None), "dtype": str(getattr(a, "dtype", "")),
                        "input_chunks": chunks, "chunk_source": "input" if chunks is not None else "Dask conversion"})
    return _json_value({
        "id": entry["id"], "schema_version": cfg.get("schema_version", "1.0"),
        "source": {k: entry[k] for k in ("callable", "registry") if k in entry},
        "spatial_dependency": dependency, "strategy": strategy,
        "effective_params": params,
        "parameter_sources": {k: ("override" if k in overrides else "declaration"
                                   if k in entry.get("default_params", {}) else "input_metadata")
                              for k in params},
        "depth": depth, "boundary": boundary, "resolved": resolved, "inputs": layouts,
        "recorded_only": {"io": entry.get("io", {}), "framework": cfg.get("framework", {})},
        "scheduler_source": "compute/write invocation",
    })
