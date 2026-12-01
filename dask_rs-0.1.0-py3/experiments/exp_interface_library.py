"""新增门禁：定制化接口库（累加 + 只保留 import 方式）。

流程：多次 build_interface_library(同一 outdir, 每次一个接口) → 累加
      → `from <pkg> import <id>` 调用（不再有 load_interface_library）。
另验证：同名 id 覆盖更新、保留名冲突加前缀 iface_。

运行: /home/tjj/dask-raster/venv/bin/python experiments/exp_interface_library.py
产出: results/exp_interface_library.json
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dask_rs  # noqa: E402
from dask_rs import GeoMeta, from_array  # noqa: E402

OUTDIR = Path(f"/tmp/opencode/dask_rs_interfaces_exp_{os.getpid()}")
JSON_OUT = ROOT / "experiments" / "results" / "exp_interface_library.json"

A = {"interfaces": [{"id": "gaussian_filter", "library": "scipy.ndimage",
                     "callable": "scipy.ndimage.gaussian_filter",
                     "default_params": {"sigma": 2.0},
                     "naming": {"pattern": "dask_rs.{family}.{id}", "register": True}}]}
B = {"interfaces": [{"id": "dem_slope", "library": "gdal",
                     "callable": "osgeo.gdal.DEMProcessing", "dtype_rule": "float32",
                     "default_params": {"processing": "slope"},
                     "naming": {"pattern": "dask_rs.{family}.{id}", "register": True}}]}
R = {"interfaces": [{"id": "wrap", "library": "scipy.ndimage",
                     "callable": "scipy.ndimage.median_filter"}]}   # 保留名冲突


def make_dem(h=256, w=256):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (400 + 120 * np.sin(xx / 40.0) + 60 * np.cos(yy / 55.0)).astype(np.float32)


def main():
    shutil.rmtree(OUTDIR, ignore_errors=True)

    # 累加封装（每次一个接口，同一目录）
    n1 = len(dask_rs.build_interface_library(A, str(OUTDIR))["interfaces"])
    n2 = len(dask_rs.build_interface_library(B, str(OUTDIR))["interfaces"])
    n3 = len(dask_rs.build_interface_library(R, str(OUTDIR))["interfaces"])
    n_again = len(dask_rs.build_interface_library(A, str(OUTDIR))["interfaces"])  # 同名覆盖
    listed = dask_rs.list_interface_library(str(OUTDIR))
    ids = [x["id"] for x in listed]
    merge_ok = (n1, n2, n3, n_again) == (1, 2, 3, 3) and set(ids) == {"gaussian_filter", "dem_slope", "wrap"}
    prefix_ok = any(x["symbol"] == "iface_wrap" for x in listed)
    no_load = not hasattr(dask_rs, "load_interface_library")

    # import 即用（只保留 import 方式）
    sys.path.insert(0, str(OUTDIR.parent))
    pkg = importlib.import_module(OUTDIR.name)
    import_ok = all(hasattr(pkg, s) for s in ["gaussian_filter", "dem_slope", "iface_wrap"])

    dem = make_dem()
    geo = from_array(dem, meta=GeoMeta(transform=from_origin(0, 2560, 10, 10),
                                       crs="EPSG:32649"), chunks=(128, 128))
    arr = pkg.dem_slope(geo, processing="slope").compute()
    call_ok = arr.shape == dem.shape and arr.dtype == np.float32

    ok = bool(merge_ok and prefix_ok and no_load and import_ok and call_ok)
    payload = {"pass": ok, "merge_ok": merge_ok, "prefix_ok": prefix_ok,
               "no_load_api": no_load, "import_ok": import_ok, "call_ok": call_ok,
               "ids": ids, "symbols": [x["symbol"] for x in listed]}
    JSON_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{'PASS' if ok else 'FAIL'}] 接口库  merge={merge_ok} prefix={prefix_ok} "
          f"no_load={no_load} import={import_ok} call={call_ok}")
    print("结果已写入", JSON_OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore")
    raise SystemExit(main())
