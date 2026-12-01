"""冒烟测试：小数组上验证"整图处理 == 自动封装后分块处理"（逐像元一致）。

运行: /home/tjj/dask-raster/venv/bin/python experiments/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import dask
import numpy as np
import scipy.ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dask_rs import SpaceDep, auto_wrap, from_array, library  # noqa: E402
import dask_rs._interfaces  # noqa: E402,F401  触发示例接口注册


def report(name, ref, out, tol=0.0):
    ref = np.asarray(ref)
    out = np.asarray(out)
    same = np.array_equal(ref, out)
    md = float(np.max(np.abs(ref.astype(np.float64) - out.astype(np.float64)))) if ref.size else 0.0
    frac = float(np.mean(ref == out)) if ref.size else 1.0
    status = "PASS" if same or md <= tol else "FAIL"
    print(f"[{status}] {name}: max_abs={md:.3e} equal_frac={frac:.6f}")
    return same or md <= tol


def main():
    ok = True

    # ---- 1) scipy 高斯滤波（float64 2D，邻域模板）----
    rng = np.random.default_rng(0)
    dem = (1000 + 500 * np.sin(np.linspace(0, 20, 256))[:, None]
           + 300 * np.cos(np.linspace(0, 15, 256))[None, :]
           + rng.normal(0, 5, (256, 256))).astype(np.float64)
    params = dict(sigma=2.0, truncate=4.0, mode="reflect")
    ref = scipy.ndimage.gaussian_filter(dem, **params)
    for chunks in (64, 128):
        geo = from_array(dem, chunks=(chunks, chunks))
        iface = auto_wrap(library.get("scipy_gaussian_filter"), register=False)
        out = iface(geo, **params).compute()
        ok &= report(f"scipy_gaussian chunks={chunks}", ref, out)

    # ---- 2) OpenCV 高斯模糊（uint8 HWC 3通道，邻域模板 + 通道轴适配）----
    rgb = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    params = dict(ksize=15, sigma=2.0)
    ref = cv2.GaussianBlur(rgb, (15, 15), 2.0)
    for chunks in (64, 128):
        geo = from_array(rgb.transpose(2, 0, 1), chunks=(3, chunks, chunks))
        iface = auto_wrap(library.get("opencv_gaussian_blur"), register=False)
        out = iface(geo, **params).compute().transpose(1, 2, 0)
        ok &= report(f"opencv_gaussian chunks={chunks}", ref, out)

    # ---- 3) OpenCV 中值模糊 ----
    params = dict(ksize=5)
    ref = cv2.medianBlur(rgb, 5)
    for chunks in (64, 128):
        geo = from_array(rgb.transpose(2, 0, 1), chunks=(3, chunks, chunks))
        iface = auto_wrap(library.get("opencv_median_blur"), register=False)
        out = iface(geo, **params).compute().transpose(1, 2, 0)
        ok &= report(f"opencv_median chunks={chunks}", ref, out)

    # ---- 4) OpenCV 固定阈值（逐像元模板）----
    gray = rng.integers(0, 256, (256, 256), dtype=np.uint8)
    params = dict(thresh=100, maxval=255, type=cv2.THRESH_BINARY)
    _, ref = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
    for chunks in (64, 128):
        geo = from_array(gray, chunks=(chunks, chunks))
        iface = auto_wrap(library.get("opencv_threshold"), register=False)
        out = iface(geo, **params).compute()
        ok &= report(f"opencv_threshold chunks={chunks}", ref, out)

    # ---- 5) GDAL 坡度（float32 2D，邻域模板，内存数据集窗口化）----
    from osgeo import gdal

    dem32 = dem.astype(np.float32)
    from dask_rs._interfaces import _gdal_dem_block

    ref = _gdal_dem_block(dem32, processing="slope")
    for chunks in (64, 128):
        geo = from_array(dem32, chunks=(chunks, chunks))
        iface = auto_wrap(library.get("gdal_dem_slope"), register=False)
        out = iface(geo, processing="slope").compute()
        ok &= report(f"gdal_slope chunks={chunks}", ref, out, tol=1e-6)

    print("SMOKE", "ALL PASS" if ok else "HAS FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    with dask.config.set(scheduler="threads"):
        raise SystemExit(main())
