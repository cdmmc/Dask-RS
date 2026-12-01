# -*- coding: utf-8 -*-
"""定制化接口库：把入口 JSON 生成“可 import 的接口包”（累加）。

设计要点：
  · 每次一份 JSON 声明一个接口；多次封装**累加**到同一目录（同名 id 覆盖更新，不排序）。
  · wrapped 是运行时闭包，不能序列化；本模块把它落成**可重建的产物**（生成代码 + 清单）。
  · 单一事实源 = manifest.json；生成的 .py 只做“重建 wrap(...)”的薄层，勿手改。
  · 调用方式：`from dask_rs_interfaces import <id>`（只保留 import 方式）。
  · 规范名 `dask_rs.<family>.<id>` 保留为字符串标识；文件/变量用**安全名**（gdal-dem → gdal_dem）。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Union

from ._fromjson import _load, build_interfaces

DEFAULT_LIBRARY_NAME = "dask_rs_interfaces"
GLOBAL_LIBRARY_DIR = Path.home() / ".dask_rs" / "interfaces"

# 保留名（dask_rs 公开 API + 生成模块内部名）；冲突时加前缀 iface_
RESERVED = {
    "wrap", "auto_wrap", "wrap_from_json", "export_from_json", "read_raster", "from_array",
    "write_cog", "verify_cog", "store_streaming", "compute", "drop_cache",
    "build_interface_library", "list_interface_library", "default_library_dir", "global_library_dir",
    "GeoArray", "GeoMeta", "InterfaceDef", "InterfaceRegistry", "SpaceDep", "library",
    "wrap_rasterio_fillnodata", "importlib", "_resolve", "__init__", "__all__",
}

_PKG_INIT = '''# 由 dask-rs 自动生成的接口包；勿手改。
from .dask_rs_generated import *          # noqa: F401,F403
from .dask_rs_generated import __all__    # noqa: F401
'''


def _safe(x) -> str:
    return re.sub(r"\W", "_", str(x))


def _iface_id(meta: dict) -> str:
    """生成用的安全标识；命中保留名时加前缀 iface_。"""
    sid = _safe(meta.get("id", "interface"))
    if sid in RESERVED or sid.startswith("_"):
        return "iface_" + sid
    return sid


def _lib_name(meta: dict) -> str:
    return f"{_safe(meta.get('family', '')).lower()}.{_safe(meta.get('id', 'interface'))}"


def _manifest_path(path_or_dir: Union[str, Path, None]) -> Path:
    """把“目录 / manifest 文件 / None(默认搜索)”解析为 manifest.json 路径。"""
    if path_or_dir is None:
        for cand in (GLOBAL_LIBRARY_DIR / "manifest.json",
                     Path.cwd() / DEFAULT_LIBRARY_NAME / "manifest.json"):
            if cand.exists():
                return cand
        raise FileNotFoundError(
            f"未找到接口库 manifest（默认搜索 {GLOBAL_LIBRARY_DIR} 与 ./{DEFAULT_LIBRARY_NAME}）")
    p = Path(path_or_dir)
    if p.is_dir():
        p = p / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"未找到 manifest：{p}")
    return p


def _iface_code(meta: dict, register: bool) -> str:
    if "entry" in meta:
        iid = _iface_id(meta)
        cfg = {"interfaces": [meta["entry"]]}
        return (
            "# 由dask-rs生成；经同一JSON契约重建，保持声明语义。\n"
            "from dask_rs import wrap_from_json\n\n"
            f"_base = wrap_from_json({cfg!r}, register={register!r})[0]['wrapped']\n\n"
            f"def {iid}(*inputs, **params):\n    return _base(*inputs, **params)\n\n"
            f"wrapped_{iid} = {iid}\n__all__ = [{iid!r}, {'wrapped_' + iid!r}]\n"
        )
    iid = _iface_id(meta)
    var = f"wrapped_{iid}"
    callable_path = meta.get("callable", "")
    fam = meta.get("family", "")
    name = meta.get("name", "")
    dtype_rule = meta.get("dtype_rule", "same")
    dp = meta.get("default_params") or {}
    sd = meta.get("spatial_dependency")
    sd_kw = f", spatial_dependency={sd!r}" if sd == "elementwise" else ""
    ar = int(meta.get("arity", 1) or 1)
    ar_kw = f", arity={ar}" if ar > 1 else ""
    return (
        "# 由 dask-rs 自动生成；勿手改。\n"
        "from dask_rs import wrap\n"
        "import importlib\n\n"
        "def _resolve(path):\n"
        "    mod, _, attr = path.rpartition('.')\n"
        "    return getattr(importlib.import_module(mod), attr)\n\n"
        f"_base = wrap(_resolve({callable_path!r}), family={fam!r}, name={name!r}, "
        f"dtype_rule={dtype_rule!r}{sd_kw}{ar_kw}, register={bool(register)})\n\n"
        f"def {iid}(*inputs, **params):\n"
        f"    return _base(*inputs, **{{**{dp!r}, **params}})\n\n"
        f"{var} = {iid}\n\n"
        f"__all__ = [{iid!r}, {var!r}]\n"
    )


def _merge_metas(old_metas: list, new_metas: list) -> list:
    """按 id 合并：保持旧顺序；同名替换原位置；新接口追加到末尾（不排序）。"""
    merged = list(old_metas)
    index = {m.get("id"): i for i, m in enumerate(merged)}
    for m in new_metas:
        i = index.get(m.get("id"))
        if i is None:
            index[m.get("id")] = len(merged)
            merged.append(m)
        else:
            merged[i] = m          # 同名覆盖更新（保持位置）
    return merged


def _merge_entries(old_entries: list, new_entries: list) -> list:
    merged = list(old_entries)
    index = {e.get("id"): i for i, e in enumerate(merged)}
    for e in new_entries:
        i = index.get(e.get("id"))
        if i is None:
            index[e.get("id")] = len(merged)
            merged.append(e)
        else:
            merged[i] = e
    return merged


def _read_manifest(outdir: Path):
    mp = outdir / "manifest.json"
    if mp.exists():
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
    return None


def _write_package(outdir: Path, metas: list, cfg: dict, old_manifest) -> dict:
    ifaces_dir = outdir / "interfaces"
    ifaces_dir.mkdir(parents=True, exist_ok=True)

    iface_lines = ["# 由 dask-rs 自动生成的接口包；勿手改。"]
    infos = []
    for m in metas:
        iid = _iface_id(m)
        fname = f"{iid}.py"
        (ifaces_dir / fname).write_text(_iface_code(m, register=True), encoding="utf-8")
        iface_lines.append(f"from .{iid} import {iid}, wrapped_{iid}  # noqa: F401")
        infos.append({"id": m.get("id"), "name": m.get("name"),
                      "safe_name": _lib_name(m), "symbol": iid, "file": f"interfaces/{fname}"})
    iface_lines.append("")
    (ifaces_dir / "__init__.py").write_text("\n".join(iface_lines), encoding="utf-8")

    all_names = []
    for m in metas:
        iid = _iface_id(m)
        all_names += [iid, f"wrapped_{iid}"]
    (outdir / "dask_rs_generated.py").write_text(
        "# 由 dask-rs 自动生成；勿手改。\nfrom .interfaces import *  # noqa: F401,F403\n\n"
        f"__all__ = {all_names!r}\n", encoding="utf-8")
    (outdir / "__init__.py").write_text(_PKG_INIT, encoding="utf-8")

    # config：合并原始 entries（供再次累加/追溯）
    old_cfg = (old_manifest or {}).get("config", {}) if old_manifest else {}
    old_entries = old_cfg.get("interfaces", []) if isinstance(old_cfg, dict) else []
    new_entries = cfg.get("interfaces", [])
    entries = _merge_entries(old_entries, new_entries)

    manifest = {
        "library": outdir.name,
        "schema_version": cfg.get("schema_version", (old_manifest or {}).get("schema_version", "1.0")),
        "environment": cfg.get("environment", (old_manifest or {}).get("environment", {})) or {},
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "interfaces": metas,
        "names": [m.get("name") for m in metas],
        "safe_names": [_lib_name(m) for m in metas],
        "config": {"schema_version": cfg.get("schema_version", "1.0"),
                   "environment": cfg.get("environment", {}),
                   "interfaces": entries},
    }
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # README
    usage = "\n".join(
        [f"from {outdir.name} import {_iface_id(m)}" for m in metas])
    (outdir / "README.md").write_text(
        f"# {outdir.name}（dask-rs 接口库）\n\n本目录由 dask-rs 自动生成；勿手改。\n\n"
        f"接口：{', '.join(str(m.get('name')) for m in metas)}\n\n用法：\n```python\n{usage}\n```\n",
        encoding="utf-8")
    return manifest


def build_interface_library(src: Union[str, Path, dict], outdir: Union[str, Path, None] = None, *,
                            register: bool = False, mode: str = "merge") -> dict:
    """把入口 JSON 生成为“可 import 的接口包”。

    mode="merge"（默认）：与已有 manifest 累加（同名 id 覆盖更新，保持顺序）；
    mode="replace"：仅按本次 JSON 重建（旧接口不再导出）。
    返回 {package, outdir, interfaces, manifest, mode}。
    """
    if mode not in ("merge", "replace"):
        raise ValueError("mode 仅支持 'merge' | 'replace'")
    cfg = _load(src)
    outdir = Path(outdir) if outdir else (Path.cwd() / DEFAULT_LIBRARY_NAME)
    outdir.mkdir(parents=True, exist_ok=True)

    new_metas = [b["meta"] for b in build_interfaces(cfg, register=register)]
    old_manifest = _read_manifest(outdir) if mode == "merge" else None
    old_metas = (old_manifest or {}).get("interfaces", []) if old_manifest else []
    metas = _merge_metas(old_metas, new_metas)

    manifest = _write_package(outdir, metas, cfg, old_manifest)
    return {"package": outdir.name, "outdir": str(outdir),
            "interfaces": [{"id": m.get("id"), "name": m.get("name"),
                            "safe_name": _lib_name(m), "symbol": _iface_id(m)} for m in metas],
            "manifest": str(outdir / "manifest.json"), "mode": mode}


def list_interface_library(path_or_dir: Union[str, Path, None] = None) -> list[dict]:
    """列出接口库中的接口元数据。"""
    mp = _manifest_path(path_or_dir)
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    out = []
    for m in manifest.get("interfaces", []):
        out.append({"id": m.get("id"), "name": m.get("name"), "family": m.get("family"),
                    "library": m.get("library"), "library_version": m.get("library_version"),
                    "safe_name": _lib_name(m), "symbol": _iface_id(m)})
    return out


def default_library_dir() -> str:
    """默认的“项目内”接口库目录（当前工作目录下）。"""
    return str(Path.cwd() / DEFAULT_LIBRARY_NAME)


def global_library_dir() -> str:
    """全局接口库目录 ~/.dask_rs/interfaces/。"""
    return str(GLOBAL_LIBRARY_DIR)
