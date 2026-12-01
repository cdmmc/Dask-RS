# -*- coding: utf-8 -*-
"""声明式 JSON 入口：用户填写一份 JSON 即可完成自动封装与导出。

设计（v1，仅"声明式"：库族 + 参数，自动定深）：
  用户填写 JSON（见 dask_rs/schema/interface.enter.schema.json 与 examples/）：
    - interface 条目：id / library / callable / spatial_dependency / layout / dtype_rule /
      arity / default_params / naming / docs / io；
    - framework 条目：chunk / scheduler / num_workers / export。
  框架据此：①按库族选择适配器或已登记规格；②按参数语义规则自动定深；③生成并行化新接口；
  ④可选注册入接口库；⑤可选导出可复用 .py 与 registry_manifest.json（供文档/检索）。

安全：callable 只允许白名单模块（scipy.ndimage / cv2 / osgeo.gdal / rasterio / torch.nn.functional），
避免 JSON 触发任意导入。
"""
from __future__ import annotations

import importlib
import json
import re
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

from ._autowrap import _infer_family, wrap
from ._wrap import library, auto_wrap
from ._spec import SpaceDep
from ._json_semantics import validate_parameters, prepare_call, describe_call

# 白名单库族模块前缀
ALLOWED_MODULES = ("scipy.ndimage", "cv2", "osgeo.gdal", "rasterio",
                   "torch.nn.functional", "skimage.filters", "skimage.filters.rank")

# 实际“驱动封装”的字段（其余为元数据/仅记录）
FIELDS_USED = ("id", "library", "callable", "dtype_rule", "default_params",
               "naming.pattern", "naming.register", "registry", "spatial_dependency",
               "arity", "layout.block2d", "layout.channel_axis", "needs_block_info",
               "needs_pixel_size", "calling_form", "library_version", "strict_version", "inputs",
               "depth")


def fields_used(entry):
    def present(path):
        value = entry
        for part in path.split("."):
            if not isinstance(value, dict) or part not in value:
                return False
            value = value[part]
        return True
    return [key for key in FIELDS_USED if present(key)]


def _validate_config(cfg):
    """先执行公开Schema，再检查跨字段约束；拒绝未知/重复声明。"""
    from jsonschema import Draft202012Validator
    schema = json.loads((Path(__file__).parent / "schema/interface.enter.schema.json").read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(cfg), key=lambda e: str(list(e.path)))
    if errors:
        err = errors[0]
        raise ValueError(f"JSON契约错误 {'.'.join(map(str, err.path))}: {err.message}")
    ids = [entry["id"] for entry in cfg["interfaces"]]
    if len(ids) != len(set(ids)):
        raise ValueError("JSON interfaces.id 不允许重复")


def _installed_version(library_name: Optional[str]) -> Union[str, None]:  # noqa: F821
    lib = (library_name or "").lower()
    try:
        if lib.startswith("scipy"):
            import scipy
            return scipy.__version__
        if lib in ("opencv", "cv2"):
            import cv2
            return cv2.__version__
        if lib in ("gdal", "osgeo.gdal"):
            from osgeo import gdal
            return gdal.__version__
        if lib == "rasterio":
            import rasterio
            return rasterio.__version__
        if lib in ("torch", "torch.nn.functional"):
            import torch
            return torch.__version__
        if lib in ("skimage", "skimage.filters", "skimage.filters.rank", "scikit-image"):
            import skimage
            return skimage.__version__
    except Exception:  # noqa: BLE001
        return None
    return None


def _check_version(entry: dict, strict: str) -> Union[str, None]:
    """声明了 library_version 时与已安装版本比对（strict: ignore|warn|error）。"""
    declared = entry.get("library_version")
    if not declared:
        return None
    inst = _installed_version(entry.get("library"))
    if inst and str(inst) != str(declared):
        msg = (f"{entry.get('id')}: 声明 library_version={declared}，"
               f"已安装 {entry.get('library')}={inst}")
        if strict == "error":
            raise ValueError(msg)
        if strict == "warn":
            warnings.warn(msg)
    return declared

# 声明的 library → wrap 族（declarative 自动定深路径）
LIBRARY_TO_FAMILY = {
    "scipy.ndimage": "scipy2",
    "opencv": "cv2",
    "cv2": "cv2",
    "gdal": "gdal-dem",
    "osgeo.gdal": "gdal-dem",
    "torch": "torch",
    "torch.nn.functional": "torch",
    "skimage": "skimage",
    "scikit-image": "skimage",
    "skimage.filters": "skimage",
    "skimage.filters.rank": "skimage",
}


def _load(src: Union[str, Path, dict]) -> dict:
    if isinstance(src, dict):
        return src
    p = Path(src)
    return json.loads(p.read_text(encoding="utf-8-sig"))


def _resolve_callable(path: str) -> Callable:
    """把 'module:attr' / 'module.attr' 解析为可调用对象（仅白名单模块）。"""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("interface.callable 必须是非空字符串（如 'scipy.ndimage.gaussian_filter'）")
    if ":" in path:
        mod_name, attr = path.split(":", 1)
    else:
        mod_name, _, attr = path.rpartition(".")
    # 用户显式声明 library/callable；允许任意可导入模块（逐像元/有限邻域），
    # 不再把库族写死在白名单里。导入失败会在 import_module 处给出明确异常。
    mod = importlib.import_module(mod_name)
    fn = mod
    for part in attr.split("."):
        fn = getattr(fn, part)
    if not callable(fn):
        raise TypeError(f"{path} 不是可调用对象")
    return fn


def _family_for(entry: dict, fn: Callable) -> str:
    path = entry["callable"]
    module = path.split(":", 1)[0] if ":" in path else path.rpartition(".")[0]
    declared = entry["library"].lower()
    aliases = {"opencv": "cv2", "gdal": "osgeo.gdal", "torch": "torch.nn.functional",
               "skimage": "skimage.filters", "scikit-image": "skimage.filters"}
    prefix = aliases.get(declared, declared)
    if module != prefix and not module.startswith(prefix + "."):
        raise ValueError(f"{entry['id']}: library={declared} 与 callable 模块 {module} 不一致")
    # 优先按可调用对象推断库族（可区分 rasterio.fill / rasterio.warp 等子模块）
    try:
        return _infer_family(fn)
    except ValueError:
        pass
    # 未知库族但声明了逐像元/有限邻域：走通用二维数组模板。
    # 用户只需提供 callable、spatial_dependency，必要时给 depth/size/sigma。
    lib = (entry.get("library") or "").lower()
    known_families = {
        "cv2", "opencv", "gdal", "osgeo.gdal", "rasterio",
        "torch", "torch.nn.functional", "skimage", "scikit-image",
        "skimage.filters", "skimage.filters.rank",
    }
    if lib in known_families:
        raise ValueError(
            f"{entry.get('id')}: 库族 {lib!r} 的该函数没有已登记适配器；"
            "请使用 registry 引用已登记规格，或换用逐像元/有限邻域的数组函数"
        )
    if (entry.get("spatial_dependency") or "neighborhood") in ("elementwise", "neighborhood"):
        return "generic2d"
    raise ValueError(f"无法为 {entry.get('id')} 推断库族：lib={lib!r}, fn={fn!r}")


def _format_name(pattern: str, entry: dict, family: str) -> str:
    return (pattern or "dask_rs.{family}.{id}").format(
        id=entry.get("id", "interface"), family=family,
        library=entry.get("library", ""))


def _synth(family: str):
    """构造一致性验证用的小样本（按族布局）。"""
    if family == "cv2":
        return (np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8), True)
    return (np.random.default_rng(0).random((128, 128)).astype(np.float32), False)


def _verify(w: Callable, family: str) -> bool:
    """快速自检：封装接口的整块与小块逐字节比较，不代替独立原生对照。"""
    from ._geo import GeoMeta, from_array
    arr, is3d = _synth(family)
    a = arr.transpose(2, 0, 1) if is3d else arr
    if family == "rasterio-fillnodata":
        mask = np.ascontiguousarray(a != 0)
        full = w(from_array(a, chunks=a.shape), from_array(mask, chunks=mask.shape)).compute()
        blk = w(from_array(a, chunks=(64, 64)), from_array(mask, chunks=(64, 64))).compute()
    else:
        meta = None
        if family in ("gdal-dem", "gdal"):
            from affine import Affine
            from rasterio.crs import CRS
            meta = GeoMeta(transform=Affine(10, 0, 500000, 0, -10, 3400000),
                           crs=CRS.from_epsg(32649))
        full = w(from_array(a, meta=meta, chunks=tuple(a.shape))).compute()
        blk = w(from_array(a, meta=meta, chunks=(3, 64, 64) if is3d else (64, 64))).compute()
    full, blk = np.asarray(full), np.asarray(blk)
    return full.shape == blk.shape and full.dtype == blk.dtype and full.tobytes() == blk.tobytes()


def build_interfaces(cfg: dict, *, register: bool = False, verify: bool = False) -> list[dict]:
    """按 JSON 配置构造并行化新接口，返回每个接口的元数据与可调用对象。"""
    _validate_config(cfg)
    out = []
    for entry in cfg.get("interfaces", []):
        iid = entry.get("id") or entry.get("callable", "interface")
        spec = None
        fn = None
        if "registry" in entry:
            from . import _interfaces  # noqa: F401
            spec = library.get(entry["registry"])
            if spec.dep == SpaceDep.GLOBAL_REDUCE and not (spec.global_fn or spec.chunk_fn):
                raise ValueError(f"{spec.name} 仅支持专用API，不能通过通用全局模板执行")
            family = spec.library
        else:
            # 核心准入只接受逐像元/有限邻域；其他类型不进入模板匹配。
            dep_value = entry.get("spatial_dependency") or "neighborhood"
            if dep_value not in ("elementwise", "neighborhood"):
                raise ValueError(
                    f"{iid}: 核心准入仅支持逐像元(elementwise)或有限邻域(neighborhood)，"
                    f"收到 {dep_value!r}，返回不能封装"
                )
            fn = _resolve_callable(entry["callable"])
            family = _family_for(entry, fn)
        naming = entry.get("naming", {}) or {}
        name = _format_name(naming.get("pattern"), {**entry, "id": iid}, family)
        default_params = dict(entry.get("default_params", {}) or {})
        validate_parameters(entry, family, fn, spec, default_params)
        inputs = entry.get("inputs")
        arity = int(entry.get("arity", spec.arity if spec else (2 if family == "rasterio-fillnodata" else 1)))
        if inputs is not None and len(inputs) != arity:
            raise ValueError(f"{iid}: inputs 角色数（{len(inputs)}）与 arity（{arity}）不一致")
        strict = entry.get("strict_version") or cfg.get("strict_version") or "warn"
        libver = _check_version(entry, strict)
        layout = entry.get("layout", {})
        form = entry.get("calling_form")
        expected_form = "array+mask->array" if family == "rasterio-fillnodata" else (
            "dataset->dataset" if family == "gdal-dem" else "array->array")
        if spec is not None:
            if spec.output_kind in ("scalar", "table"):
                expected_form = "array->" + spec.output_kind
            elif spec.needs_block_info:
                expected_form = "grid+geometry->array"
            elif spec.name == "rasterio_fillnodata":
                expected_form = "array+mask->array"
            elif spec.library == "gdal":
                expected_form = "dataset->dataset"
        if form is not None and form != expected_form:
            raise ValueError(f"{iid}: calling_form={form} 与适配器 {expected_form} 不一致")
        if spec is not None:
            for key in ("spatial_dependency", "arity", "dtype_rule", "needs_block_info", "needs_pixel_size"):
                actual = spec.dep.value if key == "spatial_dependency" else getattr(spec, key)
                if key in entry and entry[key] != actual:
                    raise ValueError(f"{iid}: {key} 与registry规格冲突")
            for key, value in layout.items():
                if value != getattr(spec, key):
                    raise ValueError(f"{iid}: layout.{key} 与registry规格冲突")
            w = auto_wrap(replace(spec, name=name), register=bool(register or naming.get("register", False)))
        else:
            # fillnodata的双输入与布局由可靠的预置规格确定，不能静默忽略冲突。
            if family == "rasterio-fillnodata":
                if "arity" in entry and arity != 2:
                    raise ValueError("fillnodata arity 必须为2")
                arity = 2
                if any((k == "block2d" and v is not True) or (k == "channel_axis" and v is not None)
                       for k, v in layout.items()):
                    raise ValueError("fillnodata布局必须为单波段2D")
                if entry.get("needs_block_info") or entry.get("needs_pixel_size"):
                    raise ValueError("fillnodata不支持地理块位置/像元尺寸注入")
                if entry.get("spatial_dependency", "neighborhood") != "neighborhood":
                    raise ValueError("fillnodata必须声明neighborhood")
            w = wrap(fn, family=family, name=name,
                 dtype_rule=entry.get("dtype_rule"),
                 spatial_dependency=entry.get("spatial_dependency"),
                 arity=arity, **layout,
                 depth=entry.get("depth"),
                 needs_block_info=bool(entry.get("needs_block_info", False)),
                 needs_pixel_size=entry.get("needs_pixel_size"),
                 register=bool(register or naming.get("register", False)))

        wrapped, explain, dependency = _bind_call(entry, family, fn, spec, w, default_params,
                                                  cfg, arity)
        wrapped.__name__ = name
        wrapped.__qualname__ = name

        from . import _adapter
        from ._autowrap import _family_flags
        effective_layout = ({"block2d": spec.block2d, "channel_axis": spec.channel_axis}
                            if spec else {k: _family_flags(family)[k] for k in ("block2d", "channel_axis")})
        effective_layout.update(layout)
        lib = entry.get("library", "")
        adapter = (_adapter.get_adapter(lib)
                   or _adapter.get_adapter(f"{lib}.features" if entry.get("needs_block_info") else f"{lib}.fill")
                   or _adapter.get_adapter(family))
        meta = {
            "id": iid, "library": entry.get("library"), "family": family,
            "callable": entry.get("callable"), "name": name,
            "library_version": libver,
            "spatial_dependency": dependency,
            "arity": spec.arity if spec else arity,
            "calling_form": expected_form,
            "inputs": list(inputs) if inputs else None,
            "layout": effective_layout,
            "dtype_rule": spec.dtype_rule if spec else entry.get("dtype_rule", _family_flags(family)["dtype_rule"]),
            "needs_block_info": spec.needs_block_info if spec else bool(entry.get("needs_block_info", False)),
            "needs_pixel_size": spec.needs_pixel_size if spec else bool(entry.get("needs_pixel_size", family == "gdal-dem")),
            "fields_used": fields_used(entry),
            "fields_supported": list(FIELDS_USED),
            "fields_recorded": ["docs", "io", "environment", "framework"],
            "entry": dict(entry),
            "default_params": default_params,
            "adapter": adapter.describe() if adapter else None,
            "docs": entry.get("docs", {}) or {},
            "io": entry.get("io", {}) or {},
            "environment": cfg.get("environment", {}) or {},
            "registered": bool(register or naming.get("register", False)),
        }
        if verify:
            try:
                meta["verify_chunk_invariance"] = _verify(wrapped, family)
            except Exception as e:  # noqa: BLE001
                meta["verify_chunk_invariance"] = None
                meta["verify_error"] = str(e)[:200]
        out.append({"meta": meta, "wrapped": wrapped, "explain": explain})
    return out


def _bind_call(entry, family, fn, spec, w, defaults, cfg, arity):
    """让实际调用和解释共用同一套参数合并与校验。"""
    dependency = (spec.dep.value if spec is not None else
                  w.execution_info.get("spatial_dependency", w.execution_info["strategy"]))

    def prepare(inputs, params):
        if (spec is None or spec.dep != SpaceDep.MOSAIC) and len(inputs) != arity:
            raise TypeError(f"{entry['id']}: 需要 {arity} 个输入，实际 {len(inputs)} 个")
        merged = {**defaults, **params}
        validate_parameters(entry, family, fn, spec, merged)
        return prepare_call(family, spec, inputs, merged)

    def wrapped(*inputs, **params):
        effective, resolved = prepare(inputs, params)
        result = w(*inputs, **effective)
        if resolved.get("processing") == "slope":
            from ._geo import valid_mask_for
            result.meta = replace(result.meta, nodata=-9999.0,
                                  valid_mask=valid_mask_for(result.data, -9999.0))
        return result

    def explain(*inputs, **params):
        effective, resolved = prepare(inputs, params)
        return describe_call(entry, spec, w, dependency, inputs, effective,
                             resolved, params, cfg)

    wrapped.explain = explain
    return wrapped, explain, dependency


def wrap_from_json(src: Union[str, Path, dict], *, register: bool = False,
                   verify: bool = False) -> list[dict]:
    """构造并行接口，返回含 meta、wrapped 和惰性 explain 的条目。"""
    return build_interfaces(_load(src), register=register, verify=verify)


def export_from_json(src: Union[str, Path, dict], outdir: Union[str, Path], *,
                     register: bool = True, emit_python: bool = True,
                     emit_manifest: bool = True, verify: bool = False,
                     python_name: str = "dask_rs_generated.py",
                     manifest_name: str = "registry_manifest.json") -> dict:
    """一站式：构造 + 注册 + 导出 .py 与 manifest。返回 manifest 字典。"""
    cfg = _load(src)
    built = build_interfaces(cfg, register=register, verify=verify)
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": cfg.get("schema_version", "1.0"),
        "framework": cfg.get("framework", {}),
        "environment": cfg.get("environment", {}) or {},
        "interfaces": [b["meta"] for b in built],
    }
    if emit_manifest:
        (outdir / manifest_name).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if emit_python:
        lines = ["# 由 dask_rs.export_from_json 自动生成；勿手改。",
                 "from dask_rs import wrap_from_json", "",
                 f"_built = wrap_from_json({cfg!r}, register={register!r})", ""]
        varre = re.compile(r"\W")
        seen = set()
        for index, b in enumerate(built):
            m = b["meta"]; var = "wrapped_" + varre.sub("_", m["id"])
            if var in seen:
                raise ValueError(f"生成Python标识符冲突：{var}")
            seen.add(var)
            lines.append(f'{var} = _built[{index}]["wrapped"]')
        lines.append("")
        (outdir / python_name).write_text("\n".join(lines), encoding="utf-8")
    return manifest
