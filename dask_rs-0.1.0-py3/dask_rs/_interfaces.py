"""示例接口库：登记若干第三方遥感影像处理接口及其处理语义规格。

每个条目对应一个"待封装的原始接口"。auto_wrap(spec) 将按语义规格
自动生成基于 dask 的并行化新接口，并注册进并行化接口库(library)。
"""

from __future__ import annotations

import functools
import uuid

import dask.array as da
import numpy as np
import scipy.ndimage

try:
    import cv2
except ImportError:  # 可选：只有 cv2 族接口需要
    cv2 = None
try:
    import rasterio.fill
    import rasterio.features
except ImportError:  # 可选：只有 rasterio 族接口需要
    rasterio = None
try:
    from osgeo import gdal
except ImportError:  # 可选：只有 gdal 族接口需要
    gdal = None

from ._spec import InterfaceDef, SpaceDep, derive_depth_ksize, derive_depth_sigma_truncate
from ._wrap import library

if gdal is not None:
    gdal.UseExceptions()


# ---------------- OpenCV 逐块适配器（含通道轴与数据类型适配） ----------------

def _cv2_gaussian_block(block, ksize=5, sigma=None, borderType=None, *,
                        sigmaX=None, sigmaY=0.0, **ignored):
    """cv2.GaussianBlur 逐块适配：HWC 布局，边界模式由调用参数指定。"""
    if borderType is None:
        borderType = cv2.BORDER_DEFAULT
    if np.isscalar(ksize):
        ksize = (int(ksize), int(ksize))
    if sigma is not None and sigmaX is not None:
        raise ValueError("GaussianBlur 请使用 sigma 或 sigmaX，不能同时指定")
    horizontal = sigmaX if sigmaX is not None else (1.0 if sigma is None else sigma)
    return cv2.GaussianBlur(block, ksize, float(horizontal), sigmaY=float(sigmaY),
                            borderType=borderType)


def _cv2_median_block(block, ksize=3, **ignored):
    return cv2.medianBlur(block, int(ksize))


def _cv2_ksize_depth(params):
    """OpenCV的(width,height)转换为空间(row,col)半径。"""
    return derive_depth_ksize(params)[::-1]


def _cv2_threshold_block(block, thresh, maxval=255, type=None, **ignored):
    """cv2.threshold 逐块适配：对 (H,W) 或 (H,W,C) 逐通道执行。"""
    if type is None:
        type = cv2.THRESH_BINARY
    if block.ndim == 2:
        _, out = cv2.threshold(block, float(thresh), float(maxval), int(type))
        return out
    if block.ndim == 3:
        chans = cv2.split(block)
        outs = [cv2.threshold(c, float(thresh), float(maxval), int(type))[1] for c in chans]
        return cv2.merge(outs)
    raise ValueError("threshold 适配器仅支持 2D/3D 数组")


# ---------------- GDAL DEM 逐块适配器（内存数据集窗口化调用） ----------------

_DEM_OPTS = ("scale", "azimuth", "altitude", "z", "alg", "computeEdges",
             "slopeFormat", "trigonometric", "zeroForFlat", "combined", "multiDirectional", "igor")


def _gdal_dem_block(block, processing="slope", nodata=None, pixel_size=None, **opts):
    """把逐块高程数组写入内存数据集后调用 GDAL DEMProcessing 并读回。

    pixel_size: 像元尺寸（米）。**必须提供**才能得到与 GIS 一致的 slope/hillshade 幅值；
      缺省 None 时 MEM 数据集无 geotransform（像元=1），slope/hillshade 幅值会偏大
      （差值类 TRI/TPI/roughness 与方向类 aspect 不受影响）。公共封装按规格从
      无旋转方形网格自动注入像元尺寸；其他网格须显式给出并确认单位。
    """
    if block.dtype != np.float32:
        block = block.astype(np.float32)
    block = np.ascontiguousarray(block)
    h = block.shape[0]
    w = block.shape[1]
    drv = gdal.GetDriverByName("MEM")
    src = drv.Create("", w, h, 1, gdal.GDT_Float32)
    if pixel_size is not None:
        src.SetGeoTransform((0.0, float(pixel_size), 0.0, 0.0, 0.0, -float(pixel_size)))
    band = src.GetRasterBand(1)
    band.WriteRaster(0, 0, w, h,
                     block.tobytes(), buf_type=gdal.GDT_Float32)
    if nodata is not None:
        band.SetNoDataValue(float(nodata))
    opts = dict(opts)
    if "compute_edges" in opts:
        if "computeEdges" in opts:
            raise TypeError("compute_edges与computeEdges不能同时提供")
        opts["computeEdges"] = opts.pop("compute_edges")
    unknown = set(opts) - set(_DEM_OPTS)
    if unknown:
        raise TypeError(f"GDAL DEM不支持参数: {sorted(unknown)}")
    kwargs = opts
    token = uuid.uuid4().hex[:10]
    dst_path = f"/vsimem/dem_out_{token}.tif"
    try:
        gdal.DEMProcessing(dst_path, src, str(processing), **kwargs)
        ds = gdal.Open(dst_path)
        buf = ds.GetRasterBand(1).ReadRaster(0, 0, w, h, buf_type=gdal.GDT_Float32)
        out = np.frombuffer(buf, dtype=np.float32).reshape(h, w)
    finally:
        gdal.Unlink(dst_path)
    return out.astype(np.uint8) if str(processing) == "hillshade" else out


def _depth_fixed_1(params):
    return (1, 1)


def fixed_depth(d: int):
    def _depth(params):
        return (d, d)
    return _depth


# ---------------- OpenCV 补充逐块适配器 ----------------

def _cv2_blur_block(block, ksize=5, borderType=None, **ignored):
    if borderType is None:
        borderType = cv2.BORDER_DEFAULT
    k = (int(ksize), int(ksize)) if np.isscalar(ksize) else tuple(map(int, ksize))
    return cv2.blur(block, k, borderType=borderType)


def _cv2_boxfilter_block(block, ksize=5, normalize=True, borderType=None, **ignored):
    if borderType is None:
        borderType = cv2.BORDER_DEFAULT
    k = (int(ksize), int(ksize)) if np.isscalar(ksize) else tuple(map(int, ksize))
    return cv2.boxFilter(block, -1, k, normalize=bool(normalize),
                         borderType=borderType)


def _cv2_sobel_block(block, ksize=3, dx=1, dy=0, scale=1.0, delta=0.0,
                     borderType=None, **ignored):
    if borderType is None:
        borderType = cv2.BORDER_DEFAULT
    return cv2.Sobel(block, cv2.CV_32F, int(dx), int(dy),
                     ksize=int(ksize), scale=float(scale), delta=float(delta),
                     borderType=borderType)


def _cv2_laplacian_block(block, ksize=3, scale=1.0, delta=0.0,
                         borderType=None, **ignored):
    if borderType is None:
        borderType = cv2.BORDER_DEFAULT
    return cv2.Laplacian(block, cv2.CV_32F, ksize=int(ksize),
                         scale=float(scale), delta=float(delta),
                         borderType=borderType)


def _morph_kernel(ksize, shape=None):
    if shape is None:
        shape = cv2.MORPH_RECT
    k = int(ksize)
    return cv2.getStructuringElement(shape, (k, k))


def _cv2_erode_block(block, ksize=3, iterations=1, **ignored):
    return cv2.erode(block, _morph_kernel(ksize), iterations=int(iterations))


def _cv2_dilate_block(block, ksize=3, iterations=1, **ignored):
    return cv2.dilate(block, _morph_kernel(ksize), iterations=int(iterations))


def _cv2_morphology_block(block, op, ksize=3, iterations=1, **ignored):
    return cv2.morphologyEx(block, int(op), _morph_kernel(ksize),
                            iterations=int(iterations))


def _cv2_morph_open(block, **kw):
    return _cv2_morphology_block(block, cv2.MORPH_OPEN, **kw)


def _cv2_morph_close(block, **kw):
    return _cv2_morphology_block(block, cv2.MORPH_CLOSE, **kw)


def _cv2_morph_gradient(block, **kw):
    return _cv2_morphology_block(block, cv2.MORPH_GRADIENT, **kw)


def _morph_depth_factory(passes: int):
    """形态学重叠宽度 = 结构元半径 x 内部传递次数 x 迭代次数。

    发现：开/闭/梯度等复合形态学在块内包含多次腐蚀/膨胀传递，中间结果
    会在块边缘向外再传播一个半径，因此深度必须按"半径 x 传递次数"推导，
    否则复合运算在块接缝处与整图结果不一致（实验已复现并修正）。
    """
    def _depth(params):
        k = int(params.get("ksize", 3))
        it = int(params.get("iterations", 1))
        r = k // 2
        return (r * passes * it, r * passes * it)
    return _depth


def no_depth(params):
    return (0, 0)


def _bilateral_depth(params):
    return (int(params["d"]) // 2,) * 2


def _adaptive_depth(params):
    return (int(params["blockSize"]) // 2,) * 2


def _weights_depth(params):
    shape = np.asarray(params["weights"]).shape
    return tuple(s // 2 for s in shape)


def _cv2_scharr_block(block, dx=1, dy=0, scale=1.0, delta=0.0,
                      borderType=None, **ignored):
    if borderType is None:
        borderType = cv2.BORDER_DEFAULT
    return cv2.Scharr(block, cv2.CV_32F, int(dx), int(dy),
                      scale=float(scale), delta=float(delta), borderType=borderType)


def _cv2_bilateral_block(block, d=9, sigmaColor=50.0, sigmaSpace=50.0,
                         borderType=None, **ignored):
    if borderType is None:
        borderType = cv2.BORDER_DEFAULT
    return cv2.bilateralFilter(block, int(d), float(sigmaColor),
                               float(sigmaSpace), borderType=borderType)


def _cv2_adaptive_threshold_block(block, blockSize=15, C=2.0,
                                  maxValue=255,
                                  adaptiveMethod=None,
                                  thresholdType=None, **ignored):
    if adaptiveMethod is None:
        adaptiveMethod = cv2.ADAPTIVE_THRESH_MEAN_C
    if thresholdType is None:
        thresholdType = cv2.THRESH_BINARY
    def _one(ch):
        return cv2.adaptiveThreshold(ch, float(maxValue), int(adaptiveMethod),
                                     int(thresholdType), int(blockSize),
                                     float(C))
    if block.ndim == 2:
        return _one(block)
    return cv2.merge([_one(c) for c in cv2.split(block)])


def _cv2_tophat_block(block, **kw):
    return _cv2_morphology_block(block, cv2.MORPH_TOPHAT, **kw)


def _cv2_blackhat_block(block, **kw):
    return _cv2_morphology_block(block, cv2.MORPH_BLACKHAT, **kw)


# ---------------- OpenCV 多输入逐像元适配器 ----------------

def _cv2_add_block(a, b, **ignored):
    return cv2.add(a, b)


def _cv2_subtract_block(a, b, **ignored):
    return cv2.subtract(a, b)


def _cv2_absdiff_block(a, b, **ignored):
    return cv2.absdiff(a, b)


def _cv2_add_weighted_block(a, b, alpha=0.5, beta=0.5, gamma=0.0, **ignored):
    return cv2.addWeighted(a, float(alpha), b, float(beta), float(gamma))


# ---------------- PyTorch（张量/AI 库族）逐块适配器 ----------------
# 注意：不要关闭 oneDNN(mkldnn)。关闭后 F.conv2d 退化为 im2col(unfold)，
# 中间张量 k²·H·W·4 字节，7424²×k9 达 ~18GB，会耗尽内存。
# 主线程/工作线程的 1 ulp 差异应通过进程启动前固定 BLAS/OMP 线程数
# （OMP_NUM_THREADS=1 等 + torch.set_num_threads(1)）消除，而非关闭 oneDNN。


def _torch_kernel(ksize=9, kind="mean"):
    """构造固定卷积核（numpy float32）。kind: mean/gaussian/laplacian。"""
    k = int(ksize)
    if kind in ("mean", "box", "uniform"):
        w = np.ones((k, k), np.float32) / float(k * k)
    elif kind == "gaussian":
        r = k // 2
        ax = np.arange(k, dtype=np.float32) - r
        g = np.exp(-(ax[None, :] ** 2 + ax[:, None] ** 2) / (2.0 * (max(k / 3.0, 1.0) ** 2)))
        w = (g / g.sum()).astype(np.float32)
    elif kind in ("laplacian", "edge"):
        w = np.ones((k, k), np.float32)
        w[k // 2, k // 2] = -(k * k - 1)
    else:
        raise ValueError(f"未知 torch 卷积核 kind: {kind}（可选 mean/gaussian/laplacian）")
    return w


def _torch_conv2d_block(block, ksize=9, kind="mean", **ignored):
    """torch.nn.functional.conv2d 逐块适配：numpy↔tensor，NCHW，padding='same'。

    - 2D 块：加 N=C=1 后卷积再降维；3D (C,H,W)：按通道 depthwise 卷积。
    - dtype 与输入一致（float32/float64）；内核为固定核（无需外部权重）。
    - 依赖 torch 在 C++ 侧释放 GIL，配合 dask 线程实现分块并行。
    """
    import torch
    import torch.nn.functional as F

    dt = np.float64 if block.dtype == np.float64 else np.float32
    w = torch.from_numpy(_torch_kernel(ksize, kind).astype(dt))
    t = torch.from_numpy(np.ascontiguousarray(block, dtype=dt))
    if t.ndim == 2:
        out = F.conv2d(t[None, None], w[None, None], padding="same")[0, 0]
    elif t.ndim == 3:
        c = int(t.shape[0])
        w3 = w[None, None].repeat(c, 1, 1, 1)      # (C,1,k,k) depthwise
        out = F.conv2d(t[None], w3, padding="same", groups=c)[0]
    else:
        raise ValueError("torch_conv2d 适配器仅支持 2D/3D 数组")
    return out.numpy()


def _torch_conv_depth(params):
    return (int(params.get("ksize", 9)) // 2,) * 2


def _torch_pool_block(block, kernel=31, kind="avg", **ignored):
    """torch.nn.functional.avg_pool2d/max_pool2d 逐块适配（stride=1, padding=kernel//2，保持形状）。"""
    import torch
    import torch.nn.functional as F
    dt = np.float64 if block.dtype == np.float64 else np.float32
    t = torch.from_numpy(np.ascontiguousarray(block, dtype=dt))
    k = int(kernel); pad = k // 2
    fn = F.avg_pool2d if kind == "avg" else F.max_pool2d
    if t.ndim == 2:
        return fn(t[None, None], k, 1, pad)[0, 0].numpy()
    if t.ndim == 3:
        return fn(t[None], k, 1, pad)[0].numpy()
    raise ValueError("torch pool 适配器仅支持 2D/3D 数组")


def _torch_pool_depth(params):
    return (int(params.get("kernel", 31)) // 2,) * 2


def _skimage_median_block(block, size=9, **ignored):
    from skimage.filters import median
    fp = np.ones((int(size), int(size)), bool)
    return median(block, footprint=fp)


def _skimage_rank_percentile_block(block, size=9, p0=50, **ignored):
    from skimage.filters.rank import percentile
    fp = np.ones((int(size), int(size)), np.uint8)
    return percentile(block, footprint=fp, p0=int(p0))


def _sk_depth(params):
    return (int(params.get("size", 9)) // 2,) * 2


# ---------------- 阶段A：高计算密度新增接口（2026-10） ----------------
def _skimage_hessian_block(block, sigmas=(1, 3, 5, 7, 9), **ignored):
    from skimage.filters import hessian
    return hessian(block, sigmas=list(sigmas))


def _skimage_sato_block(block, sigmas=(1, 3, 5, 7, 9), **ignored):
    from skimage.filters import sato
    return sato(block, sigmas=list(sigmas))


def _skimage_nlmeans_block(block, patch_size=7, patch_distance=11, h=0.2, sigma=25.0,
                           fast_mode=True, **ignored):
    """非局部均值去噪。**必须显式 sigma**（sigma=0 会触发全局噪声估计→不可分块）。"""
    from skimage.restoration import denoise_nl_means
    return denoise_nl_means(
        block, patch_size=int(patch_size), patch_distance=int(patch_distance),
        h=float(h), sigma=float(sigma), fast_mode=bool(fast_mode), preserve_range=True)


def _cv2_filter2d_block(block, ksize=31, kind="mean", **ignored):
    k = int(ksize)
    if kind in ("mean", "box"):
        kern = np.ones((k, k), np.float32) / float(k * k)
    elif kind == "gaussian":
        r = k // 2
        ax = np.arange(k, dtype=np.float32) - r
        g = np.exp(-(ax[None, :] ** 2 + ax[:, None] ** 2) / (2.0 * (max(k / 3.0, 1.0) ** 2)))
        kern = (g / g.sum()).astype(np.float32)
    else:
        raise ValueError(f"未知 filter2D 核: {kind}")
    return cv2.filter2D(block, -1, kern)


def _torch_conv_transpose2d_block(block, ksize=9, kind="mean", **ignored):
    import torch
    import torch.nn.functional as F
    dt = np.float64 if block.dtype == np.float64 else np.float32
    w = torch.from_numpy(_torch_kernel(ksize, kind).astype(dt))
    k = int(ksize)
    t = torch.from_numpy(np.ascontiguousarray(block, dtype=dt))
    if t.ndim == 2:
        return F.conv_transpose2d(t[None, None], w[None, None], padding=k // 2)[0, 0].numpy()
    if t.ndim == 3:
        c = int(t.shape[0])
        w3 = w[None, None].repeat(c, 1, 1, 1)
        return F.conv_transpose2d(t[None], w3, padding=k // 2, groups=c)[0].numpy()
    raise ValueError("conv_transpose2d 适配器仅支持 2D/3D 数组")


def _sk_vessel_depth(params):
    """多尺度 Hessian/Sato 重叠宽度：实测 maxσ=9 时 hessian≈60、sato≈80；取 maxσ*9+4 上界。"""
    import math
    sig = params.get("sigmas", (1, 3, 5, 7, 9))
    mx = max(sig) if hasattr(sig, "__len__") else float(sig)
    d = int(math.ceil(float(mx) * 9)) + 4
    return (d, d)


def _sk_nlmeans_depth(params):
    # patch_distance 为“搜索半径”（非直径）；再加 patch 半径与余量
    return (int(params.get("patch_distance", 11))
            + int(params.get("patch_size", 7)) // 2 + 2,) * 2


def _cv2_filter2d_depth(params):
    return (int(params.get("ksize", 31)) // 2,) * 2


def _torch_convt_depth(params):
    return (int(params.get("ksize", 9)) // 2,) * 2


def register_stage_a_interfaces() -> None:
    """阶段A 新增高计算密度接口：skimage hessian/sato/nl_means、opencv filter2D、torch conv_transpose2d。"""
    library.register(InterfaceDef(
        name="skimage_hessian", library="skimage", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_sk_vessel_depth, block_func=_skimage_hessian_block,
        block2d=True, dtype_rule="float32",
        notes="多尺度 Hessian（局部；重叠宽度=maxσ*9+4）"))
    library.register(InterfaceDef(
        name="skimage_sato", library="skimage", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_sk_vessel_depth, block_func=_skimage_sato_block,
        block2d=True, dtype_rule="float32",
        notes="Sato 血管增强（局部；重叠宽度=maxσ*9+4）"))
    library.register(InterfaceDef(
        name="skimage_denoise_nl_means", library="skimage", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_sk_nlmeans_depth, block_func=_skimage_nlmeans_block,
        block2d=True, dtype_rule="same",
        notes="非局部均值去噪（须显式 sigma；重叠宽度=patch_distance//2+patch_size//2+2）"))
    library.register(InterfaceDef(
        name="opencv_filter2d", library="opencv", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_cv2_filter2d_depth, block_func=_cv2_filter2d_block,
        channel_axis=2, dtype_rule="same",
        notes="OpenCV 任意核相关 filter2D（HWC；重叠宽度=核半径）"))
    library.register(InterfaceDef(
        name="torch_conv_transpose2d", library="torch", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_torch_convt_depth, block_func=_torch_conv_transpose2d_block,
        block2d=True, dtype_rule="same",
        notes="PyTorch 转置卷积（stride=1, padding=k//2；重叠宽度=核半径）"))


register_stage_a_interfaces()



# ---------------- 接口语义规格登记（统一分派注册表） ----------------

def register_example_interfaces() -> None:
    library.register(
        InterfaceDef(
            name="scipy_gaussian_filter",
            library="scipy.ndimage",
            dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=derive_depth_sigma_truncate,
            block_func=scipy.ndimage.gaussian_filter,
            block2d=True,
            notes="高斯滤波（sigma/truncate 自动推导重叠宽度）",
        )
    )
    library.register(
        InterfaceDef(
            name="opencv_gaussian_blur",
            library="opencv",
            dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=_cv2_ksize_depth,
            block_func=_cv2_gaussian_block,
            channel_axis=2,
            notes="OpenCV 高斯模糊（ksize 自动推导重叠宽度）",
        )
    )
    library.register(
        InterfaceDef(
            name="opencv_median_blur",
            library="opencv",
            dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=derive_depth_ksize,
            block_func=_cv2_median_block,
            channel_axis=2,
            notes="OpenCV 中值模糊（ksize 自动推导重叠宽度）",
        )
    )
    library.register(
        InterfaceDef(
            name="opencv_threshold",
            library="opencv",
            dep=SpaceDep.ELEMENTWISE,
            derive_depth=lambda params: (0, 0),
            block_func=_cv2_threshold_block,
            channel_axis=2,
            notes="OpenCV 固定阈值（逐像元块映射）",
        )
    )
    library.register(
        InterfaceDef(
            name="gdal_dem_slope",
            library="gdal",
            dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=_depth_fixed_1,
            block_func=_gdal_dem_block,
            dtype_rule="float32",
            block2d=True,
            needs_pixel_size=True,
            notes="GDAL DEMProcessing 坡度（3x3 邻域，重叠宽度 1）",
        )
    )


register_example_interfaces()


def register_extended_interfaces() -> None:
    """补充登记（探索封装规律用）：scipy/opencv/GDAL 常用影像处理接口。"""
    # ---- scipy.ndimage 滤波器族（2D 单波段，block2d） ----
    library.register(InterfaceDef(
        name="scipy_laplace", library="scipy.ndimage", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=fixed_depth(1), block_func=scipy.ndimage.laplace, block2d=True,
        notes="拉普拉斯 3x3，重叠宽度 1"))
    library.register(InterfaceDef(
        name="scipy_sobel", library="scipy.ndimage", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=fixed_depth(1), block_func=scipy.ndimage.sobel, block2d=True,
        notes="Sobel 3x3，重叠宽度 1"))
    for nm, fn in [
        ("scipy_uniform_filter", scipy.ndimage.uniform_filter),
        ("scipy_median_filter", scipy.ndimage.median_filter),
        ("scipy_minimum_filter", scipy.ndimage.minimum_filter),
        ("scipy_maximum_filter", scipy.ndimage.maximum_filter),
    ]:
        library.register(InterfaceDef(
            name=nm, library="scipy.ndimage", dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=derive_depth_ksize, block_func=fn, block2d=True,
            notes="size 类邻域算子，重叠宽度=核半宽"))
    library.register(InterfaceDef(
        name="scipy_gaussian_laplace", library="scipy.ndimage",
        dep=SpaceDep.NEIGHBORHOOD, derive_depth=derive_depth_sigma_truncate,
        block_func=scipy.ndimage.gaussian_laplace, block2d=True,
        notes="高斯-拉普拉斯，重叠宽度=ceil(sigma*truncate)"))

    # ---- OpenCV 平滑/梯度（HWC 通道轴适配） ----
    for nm, fn in [
        ("opencv_blur", _cv2_blur_block),
        ("opencv_boxfilter", _cv2_boxfilter_block),
    ]:
        library.register(InterfaceDef(
            name=nm, library="opencv", dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=_cv2_ksize_depth, block_func=fn, channel_axis=2,
            notes="ksize 平滑类算子，重叠宽度=核半径"))
    library.register(InterfaceDef(
        name="opencv_sobel", library="opencv", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=derive_depth_ksize, block_func=_cv2_sobel_block,
        channel_axis=2, dtype_rule="float32",
        notes="Sobel 梯度（输出 float32，重叠宽度=核半径）"))
    library.register(InterfaceDef(
        name="opencv_laplacian", library="opencv", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=derive_depth_ksize, block_func=_cv2_laplacian_block,
        channel_axis=2, dtype_rule="float32",
        notes="Laplacian（输出 float32，重叠宽度=核半径）"))

    # ---- OpenCV 形态学族（passes=内部腐蚀/膨胀传递次数） ----
    for nm, fn, passes in [
        ("opencv_erode", _cv2_erode_block, 1),
        ("opencv_dilate", _cv2_dilate_block, 1),
        ("opencv_morph_open", _cv2_morph_open, 2),
        ("opencv_morph_close", _cv2_morph_close, 2),
        ("opencv_morph_gradient", _cv2_morph_gradient, 2),
    ]:
        library.register(InterfaceDef(
            name=nm, library="opencv", dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=_morph_depth_factory(passes), block_func=fn, channel_axis=2,
            notes="重叠宽度=结构元半径×内部传递次数×迭代次数"))

    # ---- GDAL DEM 地形分析族（3x3，内存数据集窗口化） ----
    for nm, processing in [
        ("gdal_dem_hillshade", "hillshade"),
        ("gdal_dem_aspect", "aspect"),
        ("gdal_dem_tri", "TRI"),
        ("gdal_dem_tpi", "TPI"),
        ("gdal_dem_roughness", "roughness"),
    ]:
        library.register(InterfaceDef(
            name=nm, library="gdal", dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=fixed_depth(1),
            block_func=functools.partial(_gdal_dem_block, processing=processing),
            dtype_rule="uint8" if processing == "hillshade" else "float32", block2d=True, needs_pixel_size=True,
            notes=f"GDAL DEMProcessing {processing}（3x3 邻域，重叠宽度 1）"))


register_extended_interfaces()


def register_third_batch_interfaces() -> None:
    """第二批补充登记：排序/卷积族、cv2 高级邻域算子、多输入逐像元算子。"""
    # scipy 排序与卷积族
    for nm, fn in [
        ("scipy_percentile_filter", scipy.ndimage.percentile_filter),
        ("scipy_rank_filter", scipy.ndimage.rank_filter),
    ]:
        library.register(InterfaceDef(
            name=nm, library="scipy.ndimage", dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=derive_depth_ksize, block_func=fn, block2d=True,
            notes="排序类滤波器（percentile/rank 参数透传，重叠宽度=核半宽）"))
    for nm, fn in [
        ("scipy_convolve", scipy.ndimage.convolve),
        ("scipy_correlate", scipy.ndimage.correlate),
    ]:
        library.register(InterfaceDef(
            name=nm, library="scipy.ndimage", dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=_weights_depth, block_func=fn, block2d=True,
            notes="卷积/相关（weights 数组入参，重叠宽度=weights 半宽）"))
    library.register(InterfaceDef(
        name="scipy_gaussian_gradient_magnitude", library="scipy.ndimage",
        dep=SpaceDep.NEIGHBORHOOD, derive_depth=derive_depth_sigma_truncate,
        block_func=scipy.ndimage.gaussian_gradient_magnitude, block2d=True,
        notes="高斯梯度幅值，重叠宽度=ceil(sigma*truncate)"))
    library.register(InterfaceDef(
        name="scipy_prewitt", library="scipy.ndimage", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=fixed_depth(1), block_func=scipy.ndimage.prewitt, block2d=True,
        notes="Prewitt 3x3，重叠宽度 1"))

    # cv2 高级邻域算子
    library.register(InterfaceDef(
        name="opencv_scharr", library="opencv", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=fixed_depth(1), block_func=_cv2_scharr_block,
        channel_axis=2, dtype_rule="float32", notes="Scharr 3x3（输出 float32）"))
    library.register(InterfaceDef(
        name="opencv_bilateral", library="opencv", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_bilateral_depth, block_func=_cv2_bilateral_block,
        channel_axis=2, notes="双边滤波（重叠宽度=d//2）"))
    library.register(InterfaceDef(
        name="opencv_adaptive_threshold", library="opencv",
        dep=SpaceDep.NEIGHBORHOOD, derive_depth=_adaptive_depth,
        block_func=_cv2_adaptive_threshold_block, channel_axis=2,
        notes="自适应阈值（重叠宽度=blockSize//2，单通道语义按通道施加）"))
    for nm, fn in [
        ("opencv_morph_tophat", _cv2_tophat_block),
        ("opencv_morph_blackhat", _cv2_blackhat_block),
    ]:
        library.register(InterfaceDef(
            name=nm, library="opencv", dep=SpaceDep.NEIGHBORHOOD,
            derive_depth=_morph_depth_factory(2), block_func=fn, channel_axis=2,
            notes="顶帽/黑帽（含开/闭两次传递，重叠宽度=半径×2×迭代）"))

    # cv2 多输入逐像元算子（多输入模板）
    for nm, fn in [
        ("opencv_add", _cv2_add_block),
        ("opencv_subtract", _cv2_subtract_block),
        ("opencv_absdiff", _cv2_absdiff_block),
    ]:
        library.register(InterfaceDef(
            name=nm, library="opencv", dep=SpaceDep.ELEMENTWISE, arity=2,
            derive_depth=no_depth, block_func=fn, channel_axis=2,
            notes="双输入逐像元饱和运算（要求同形状同分块）"))
    library.register(InterfaceDef(
        name="opencv_add_weighted", library="opencv", dep=SpaceDep.ELEMENTWISE,
        arity=2, derive_depth=no_depth, block_func=_cv2_add_weighted_block,
        channel_axis=2, notes="双输入加权融合（alpha/beta/gamma）"))


# ---------------- rasterio 栅格读写库族（遥感原生接口，本案聚焦库族） ----------------

def _rasterio_fill_depth(params):
    """fillnodata 重叠宽度 = ceil(最大搜索距离) + 余量。

    探测依据（512² 场景，分块 64/128/200/256、搜索距离 5~50、平滑 0~3 次）：
    最小一致深度落在 [search-2, search+1] 区间（与空洞-分块相对几何有关），
    平滑迭代不扩展依赖范围；取 +4 余量安全覆盖。
    """
    import math
    d = int(math.ceil(float(params.get("max_search_distance", 100.0)))) + 4
    return (d, d)


def _rasterio_fillnodata_block(image, mask, **params):
    """rasterio.fill.fillnodata 逐块适配：mask 非零 = 有效像元，空洞被插值填充。

    后端会**原位修改**输入影像数组并返回同一对象（实测确认）；逐块调用前
    显式复制输入，保证块操作为纯函数，不污染调用方缓冲区（否则整图参考
    计算后再做分块计算时，从影像派生的掩膜会丢失空洞，导致过度填充）。
    """
    return np.asarray(rasterio.fill.fillnodata(np.array(image, copy=True), mask, **params))


def register_rasterio_interfaces() -> None:
    """登记 rasterio 栅格读写库族（遥感原生）：空洞填充。"""
    library.register(InterfaceDef(
        name="rasterio_fillnodata", library="rasterio",
        dep=SpaceDep.NEIGHBORHOOD, arity=2,
        derive_depth=_rasterio_fill_depth,
        block_func=_rasterio_fillnodata_block, block2d=True,
        notes="rasterio.fill.fillnodata 空洞填充（双输入：影像+掩膜，mask 非零=有效），"
              "重叠宽度=ceil(最大搜索距离)+余量"))


register_rasterio_interfaces()


register_third_batch_interfaces()


def register_torch_interfaces() -> None:
    """登记 PyTorch 张量库族（AI 接口）：固定核卷积 + 池化（邻域型，深度=核半径）。"""
    library.register(InterfaceDef(
        name="torch_conv2d", library="torch", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_torch_conv_depth, block_func=_torch_conv2d_block,
        block2d=True, dtype_rule="same",
        notes="PyTorch torch.nn.functional.conv2d 固定核（mean/gaussian/laplacian），"
              "重叠宽度=核半径；CPU 侧释放 GIL 可分块并行"))
    library.register(InterfaceDef(
        name="torch_avg_pool2d", library="torch", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_torch_pool_depth,
        block_func=lambda block, **kw: _torch_pool_block(block, kind="avg", **kw),
        block2d=True, dtype_rule="same",
        notes="PyTorch avg_pool2d（stride=1, padding=kernel//2；重叠宽度=核半径）"))
    library.register(InterfaceDef(
        name="torch_max_pool2d", library="torch", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_torch_pool_depth,
        block_func=lambda block, **kw: _torch_pool_block(block, kind="max", **kw),
        block2d=True, dtype_rule="same",
        notes="PyTorch max_pool2d（stride=1, padding=kernel//2；重叠宽度=核半径）"))


register_torch_interfaces()


def register_skimage_interfaces() -> None:
    """登记 scikit-image 库族（数组级，Cython 释放 GIL）：中值 / 秩百分位（邻域型）。"""
    library.register(InterfaceDef(
        name="skimage_median", library="skimage", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_sk_depth, block_func=_skimage_median_block,
        block2d=True, dtype_rule="same",
        notes="scikit-image filters.median（footprint=size×size；重叠宽度=核半径）"))
    library.register(InterfaceDef(
        name="skimage_rank_percentile", library="skimage", dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=_sk_depth, block_func=_skimage_rank_percentile_block,
        block2d=True, dtype_rule="same",
        notes="scikit-image filters.rank.percentile（uint8 输入；重叠宽度=核半径）"))


register_skimage_interfaces()


# ---------------- 通用适配框架（试点）：库族级适配器注册 ----------------
def register_adapter_framework() -> None:
    """登记各库族的"调用形态适配器"（试点：scipy/OpenCV/GDAL/rasterio）。

    适配器把库原生调用形态统一为"逐块数组→数组"；正交原语（布局/dtype/多输入/
    空间信息/纯函数）由框架的布局层与模板统一施加，接口只做最小声明。
    """
    from . import _adapter

    _adapter.register_adapter(_adapter.BackendAdapter(
        library="scipy.ndimage", calling_form=_adapter.ARRAY2ARRAY,
        backend=scipy.ndimage.gaussian_filter, arity=1,
        primitives={"block2d": True, "channel_axis": None, "dtype_rule": "same"},
        description="科学计算库：数组级滤波/卷积/排序/梯度（纯 2D）"))

    _adapter.register_adapter(_adapter.BackendAdapter(
        library="opencv", calling_form=_adapter.ARRAY2ARRAY,
        backend=_cv2_median_block, arity=1,
        primitives={"block2d": False, "channel_axis": 2, "dtype_rule": "same"},
        description="计算机视觉库：滤波/形态学/阈值（HWC 布局）"))

    _adapter.register_adapter(_adapter.BackendAdapter(
        library="gdal", calling_form=_adapter.DATASET2DATASET,
        backend=_gdal_dem_block, arity=1,
        primitives={"block2d": True, "dtype_rule": "float32", "needs_pixel_size": True},
        description="地理空间数据抽象库：DEM 地形分析（内存数据集窗口化）"))

    _adapter.register_adapter(_adapter.BackendAdapter(
        library="rasterio.fill", calling_form=_adapter.ARRAY_MASK,
        backend=_rasterio_fillnodata_block, arity=2,
        primitives={"block2d": True, "dtype_rule": "same", "purity_copy": True},
        description="栅格读写库：空洞填充（影像+掩膜，同深度对齐，原位修改保护）"))

register_adapter_framework()


# ---------------- 遥感强相关新增接口（重采样 / 地形 / 纹理 / 光谱 / 辐射）----------------

# ---- 重采样 / 重投影（输出网格型，L3）----

def _rasterio_reproject_block(*args, **kwargs):
    from ._warp import reproject_block

    return reproject_block(*args, **kwargs)


def _reproject_target_grid(meta, in_shape, params):
    from ._geo import TargetGrid

    tg = params.get("target_grid")
    if tg is not None:
        return tg
    factor = int(params.get("scale", 1))
    return TargetGrid.from_meta(meta, in_shape=in_shape, factor=factor,
                                resampling=params.get("resampling", "nearest"))


def _reproject_meta_rule(meta, grid):
    from ._geo import Extent, GeoMeta

    ext = Extent.from_transform(grid.transform, grid.height, grid.width)
    return GeoMeta(
        transform=grid.transform, crs=grid.crs,
        nodata=grid.nodata if grid.nodata is not None else getattr(meta, "nodata", None),
        bands=getattr(meta, "bands", ()) or (), extent=ext,
        celltype=getattr(meta, "celltype", None))


# ---- 地形曲率（邻域型，xarray-spatial）----

def _xrspatial_curvature_block(block, **ignored):
    b = np.asarray(block, dtype=np.float32)
    if b.ndim == 3:
        b = b[0]
    try:
        import xarray as xr
        from xrspatial import curvature as _curv
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "terrain_curvature 需要 xarray-spatial（含 numba）："
            "pip install xarray-spatial") from exc
    out = _curv(xr.DataArray(b, dims=("y", "x")))
    return np.asarray(out.data, dtype=np.float32)


# ---- GLCM 纹理（窗口邻域型，scikit-image）----

_GLCM_MODEMAP = {"reflect": "reflect", "nearest": "edge", "mirror": "symmetric",
                 "wrap": "wrap", "constant": "constant"}


def _glcm_block(block, window=7, levels=16, distance=1, angle_deg=0.0,
                prop="contrast", vmin=0.0, vmax=255.0, mode="reflect", **ignored):
    """逐像元窗口 GLCM 纹理：对每个像元在 (window×window) 窗口内计算灰度共生
    矩阵并取 graycoprops 特征（默认 contrast）。量化用固定 vmin/vmax，保证与
    整图一致；边界按 mode 外扩。重叠宽度 = window//2。"""
    from skimage.feature import graycomatrix, graycoprops

    b = np.asarray(block, dtype=np.float64)
    if b.ndim == 3:
        b = b[0]
    span = float(vmax - vmin) or 1.0
    q = np.clip(np.rint((b - vmin) / span * (levels - 1)), 0, levels - 1).astype(np.uint8)
    pad = int(window) // 2
    bp = np.pad(q, pad, mode=_GLCM_MODEMAP.get(mode, "reflect"))
    h, w = q.shape
    ang = [float(angle_deg) * np.pi / 180.0]
    dists = [int(distance)]
    out = np.empty((h, w), dtype=np.float32)
    for r in range(h):
        for c in range(w):
            win = np.ascontiguousarray(bp[r:r + window, c:c + window])
            g = graycomatrix(win, distances=dists, angles=ang, levels=int(levels),
                             symmetric=True, normed=True)
            out[r, c] = float(graycoprops(g, prop).mean())
    return out


# ---- 光谱指数（逐像元型，numpy 模板，多波段输入）----

def _spectral_index_block(block, kind="ndvi", band_a=0, band_b=1, eps=1e-6, **ignored):
    """归一化差值光谱指数 (a-b)/(a+b)：band_a/band_b 指定参与波段，
    kind 仅作语义标签（ndvi/ndwi/ndmi/nbr/ndbi…）。"""
    b = np.asarray(block, dtype=np.float64)
    if b.ndim == 2:
        a = c = b
        out = (a - c) / (a + c + eps)
        return out.astype(np.float32)
    a = b[int(band_a)]
    c = b[int(band_b)]
    out = ((a - c) / (a + c + eps)).astype(np.float32)
    return out[None, ...]


# ---- 辐射归一：2-98% 分位数线性拉伸（全局归约型，L4）----

def _percentile_global_fn(arr, params):
    """两阶段全局分位数：先精确 min/max，再对各分块直方图归并并线性插值。

    相比 da.percentile 的 tdigest/dask 近似（实测与 numpy 误差可达数十），
    直方图归并与 numpy 一致到 ~0.3（bin 宽度量级），且为分块并行归约。
    """
    p = list(params.get("percentiles", (2.0, 98.0)))
    nbins = int(params.get("hist_bins", 4096))
    flat = da.asarray(arr).reshape(-1)
    vmin = float(flat.min().compute())
    vmax = float(flat.max().compute())
    if not (vmax > vmin):
        vmax = vmin + 1.0
    hist, edges = da.histogram(flat, bins=nbins, range=(vmin, vmax))
    h = np.asarray(hist.compute(), dtype=np.float64)
    e = np.asarray(edges, dtype=np.float64)
    c = np.cumsum(h)
    total = float(c[-1]) if c[-1] > 0 else 1.0
    vals = []
    for q in p:
        target = float(q) / 100.0 * (total - 1.0)
        i = int(np.searchsorted(c, target, side="right"))
        i = min(max(i, 0), len(e) - 2)
        prev = c[i - 1] if i > 0 else 0.0
        frac = (target - prev) / max(h[i], 1.0)
        vals.append(float(e[i] + frac * (e[i + 1] - e[i])))
    return {"lo": vals[0], "hi": vals[1] if len(vals) > 1 else vals[0]}


def _percentile_post_fn(arr, params):
    lo = params["lo"]
    hi = params["hi"]
    max_value = float(params.get("max_value", 255.0))
    out = (arr.astype(np.float32) - lo) / (hi - lo) * max_value
    return da.clip(out, 0.0, max_value)


def register_rs_interfaces() -> None:
    """遥感强相关新增接口：重采样/重投影、地形曲率、GLCM 纹理、光谱指数、分位数拉伸。"""
    library.register(InterfaceDef(
        name="rasterio_warp_reproject", library="rasterio",
        dep=SpaceDep.TARGET_GRID, block_func=_rasterio_reproject_block,
        target_grid=_reproject_target_grid, meta_rule=_reproject_meta_rule,
        changes_grid=True, dtype_rule="float32", exactness="tolerance",
        notes="rasterio.warp.reproject 目标网格重采样/重投影"
              "（scale 整数倍缩放或给定 TargetGrid；逐输出块反算源窗口）"))
    library.register(InterfaceDef(
        name="terrain_curvature", library="xarray-spatial",
        dep=SpaceDep.NEIGHBORHOOD, derive_depth=fixed_depth(1),
        block_func=_xrspatial_curvature_block, block2d=True, dtype_rule="float32",
        notes="xarray-spatial 地形曲率（3×3 邻域，重叠宽度 1）"))
    library.register(InterfaceDef(
        name="skimage_graycomatrix", library="skimage",
        dep=SpaceDep.NEIGHBORHOOD,
        derive_depth=lambda p: (int(p.get("window", 7)) // 2,) * 2,
        block_func=_glcm_block, block2d=True, dtype_rule="float32",
        notes="GLCM 纹理（窗口灰度共生矩阵 + graycoprops，重叠宽度=window//2）"))
    library.register(InterfaceDef(
        name="spectral_index", library="numpy",
        dep=SpaceDep.ELEMENTWISE, derive_depth=no_depth,
        block_func=_spectral_index_block, block2d=False, channel_axis=None,
        out_channels=1, dtype_rule="float32",
        notes="归一化差值光谱指数（NDVI/NDWI/NDMI/NBR…，逐像元）"))
    library.register(InterfaceDef(
        name="percentile_stretch", library="numpy",
        dep=SpaceDep.GLOBAL_REDUCE, global_fn=_percentile_global_fn,
        post_fn=_percentile_post_fn, output_kind="raster",
        dtype_rule="float32", exactness="tolerance",
        notes="2-98% 分位数线性拉伸（全局分位数 + 逐像元映射）"))


register_rs_interfaces()


# ---------------- 几何处理接口（rasterize / geometry_mask）----------------

def _norm_geoms(geometry):
    """把 shapely 几何 / GeoJSON dict / 列表 规整为 shapely 几何列表。"""
    from shapely.geometry import shape as _shape
    from shapely.geometry.base import BaseGeometry
    if geometry is None:
        return []
    if isinstance(geometry, dict):
        return [_shape(geometry)]
    if isinstance(geometry, BaseGeometry):
        return [geometry]
    return [_shape(g) if isinstance(g, dict) else g for g in geometry]


def _block_transform(transform, block_info):
    """由 dask block_info 的窗口起点与全局 transform 反算块局部 transform。"""
    from affine import Affine
    loc = block_info[0]["array-location"]
    r0 = int(loc[-2][0]); c0 = int(loc[-1][0])
    return transform * Affine.translation(c0, r0)


def _rasterize_block(block, geometry=None, value=1, block_info=None, transform=None, **ignored):
    """矢量栅格化逐块适配（地理感知）：以参考影像网格为目标，逐块局部 transform。"""
    import rasterio.features
    if transform is None or block_info is None:
        raise ValueError("矢量栅格化需地理感知输入（GeoMeta.transform + block_info）")
    if block.ndim == 3:
        block = block[0]
    h, w = block.shape[-2], block.shape[-1]
    bt = _block_transform(transform, block_info)
    geoms = _norm_geoms(geometry)
    return rasterio.features.rasterize([(g, int(value)) for g in geoms],
                                       out_shape=(h, w), transform=bt, fill=0, dtype=np.uint8)


def _geometry_mask_block(block, geometry=None, invert=True, block_info=None,
                         transform=None, **ignored):
    """几何掩膜逐块适配（地理感知）。"""
    import rasterio.features
    if transform is None or block_info is None:
        raise ValueError("几何掩膜需地理感知输入（GeoMeta.transform + block_info）")
    if block.ndim == 3:
        block = block[0]
    h, w = block.shape[-2], block.shape[-1]
    bt = _block_transform(transform, block_info)
    geoms = _norm_geoms(geometry)
    return rasterio.features.geometry_mask(geoms, out_shape=(h, w), transform=bt,
                                           invert=bool(invert)).astype(np.uint8)


def register_geometry_interfaces() -> None:
    """几何处理接口：矢量栅格化 / 几何掩膜（地理感知逐像元）。"""
    library.register(InterfaceDef(
        name="rasterio_features_rasterize", library="rasterio",
        dep=SpaceDep.ELEMENTWISE, derive_depth=no_depth, block_func=_rasterize_block,
        block2d=True, needs_block_info=True, needs_vector=True, dtype_rule="uint8",
        notes="矢量栅格化（以参考影像网格为目标；逐块局部 transform + 几何包围盒过滤）"))
    library.register(InterfaceDef(
        name="rasterio_features_geometry_mask", library="rasterio",
        dep=SpaceDep.ELEMENTWISE, derive_depth=no_depth, block_func=_geometry_mask_block,
        block2d=True, needs_block_info=True, needs_vector=True, dtype_rule="uint8",
        notes="几何掩膜（以参考影像网格为目标；逐块局部 transform）"))


register_geometry_interfaces()


# ---------------- 几何处理接口：按矢量裁剪（对齐源像元网格、不重采样）----------------

def _mask_target_grid(meta, in_shape, params):
    import math
    from affine import Affine
    from ._geo import TargetGrid
    geoms = _norm_geoms(params.get("geometry"))
    if not geoms:
        raise ValueError("rasterio_mask_mask 需要 geometry（shapely/GeoJSON）")
    xs0 = min(g.bounds[0] for g in geoms); ys0 = min(g.bounds[1] for g in geoms)
    xs1 = max(g.bounds[2] for g in geoms); ys1 = max(g.bounds[3] for g in geoms)
    tr = meta.transform
    c0 = math.floor((xs0 - tr.c) / tr.a); c1 = math.ceil((xs1 - tr.c) / tr.a)
    r0 = math.floor((ys1 - tr.f) / tr.e); r1 = math.ceil((ys0 - tr.f) / tr.e)
    new_tr = tr * Affine.translation(int(c0), int(r0))
    nod = meta.nodata if meta.nodata is not None else 0.0
    return TargetGrid(crs=meta.crs, transform=new_tr, width=int(c1 - c0),
                      height=int(r1 - r0), resampling="nearest", nodata=nod)


def _mask_crop_block(src, src_transform, src_crs, dst_shape, dst_transform, dst_crs,
                     resampling, src_nodata, dst_nodata, geometry=None, **ignored):
    """裁剪：对齐网格用 nearest 复制源值，再把几何域外置为 nodata。"""
    import rasterio.features
    from ._warp import reproject_block
    out = reproject_block(src, src_transform, src_crs, dst_shape, dst_transform, dst_crs,
                          "nearest", src_nodata, dst_nodata)
    if geometry is not None:
        geoms = _norm_geoms(geometry)
        inside = rasterio.features.geometry_mask(geoms, out_shape=tuple(dst_shape),
                                                 transform=dst_transform, invert=True)
        fill = dst_nodata if dst_nodata is not None else 0.0
        out = np.where(inside, out, fill).astype(np.float32)
    return out


def register_mask_interfaces() -> None:
    library.register(InterfaceDef(
        name="rasterio_mask_mask", library="rasterio", dep=SpaceDep.TARGET_GRID,
        block_func=_mask_crop_block, grid_block_func=_mask_crop_block,
        target_grid=_mask_target_grid, meta_rule=_reproject_meta_rule, changes_grid=True,
        dtype_rule="float32", needs_vector=True, exactness="bitwise",
        notes="按矢量/几何裁剪（对齐源像元网格、不重采样；输出几何包围盒子网格，域外置 nodata）"))


register_mask_interfaces()


def register_merge_interfaces() -> None:
    """多数据集镶嵌（MOSAIC）：并集网格拼接（同分辨率整数对齐）。"""
    library.register(InterfaceDef(
        name="rasterio_merge_merge", library="rasterio", dep=SpaceDep.MOSAIC,
        derive_depth=no_depth, arity=0, dtype_rule="same", exactness="tolerance",
        notes="多数据集镶嵌（以参考网格对齐拼接；同分辨率整数对齐=逐位，跨网格按 resampling 重采样=容差）"))


register_merge_interfaces()


# ---------------- 全局归约遥感接口：KMeans 分类 / 分区统计 ----------------

def _kmeans_global_fn(arr, params):
    """全局前提量：在抽样像元上拟合 KMeans 质心（两阶段之阶段一）。"""
    import numpy as np
    from sklearn.cluster import KMeans
    k = int(params.get("k", 8)); rs = int(params.get("random_state", 0))
    a = arr if arr.ndim == 2 else arr[0]
    n = a.size
    step = max(1, int((n / 200000) ** 0.5))
    X = np.asarray(a[::step, ::step].reshape(-1, 1).compute())
    km = KMeans(n_clusters=k, n_init=10, random_state=rs).fit(X)
    return {"centroids": km.cluster_centers_.astype(np.float64)}


def _kmeans_post_fn(arr, params):
    """归约后逐像元映射：把每个像元赋给最近质心（阶段二，逐块可并行）。"""
    C = np.asarray(params["centroids"]).reshape(-1)

    def _assign(block):
        m = np.asarray(block)
        if m.ndim == 3:
            m = m[0]
        d = (m.reshape(-1, 1) - C[None, :]) ** 2
        return d.argmin(1).astype(np.int16).reshape(m.shape)

    return da.map_blocks(_assign, arr, dtype=np.int16, meta=np.empty((), np.int16))


def register_rs_ops_interfaces() -> None:
    """L4 全局归约遥感接口：KMeans 分类（抽样拟合 + 逐块赋值）、分区统计（表）。"""
    library.register(InterfaceDef(
        name="kmeans_classify", library="scikit-learn", dep=SpaceDep.GLOBAL_REDUCE,
        global_fn=_kmeans_global_fn, post_fn=_kmeans_post_fn, output_kind="raster",
        dtype_rule="int16", block2d=True, exactness="bitwise",
        notes="KMeans 非监督分类（抽样拟合质心 + 逐块最近质心赋值；跨块逐位一致）"))
    library.register(InterfaceDef(
        name="zonal_statistics", library="rasterstats", dep=SpaceDep.GLOBAL_REDUCE,
        output_kind="table", exactness="tolerance", needs_vector=True,
        notes="分区统计（矢量分区 → 分区统计表；两阶段分组归约，供 dask_rs.zonal_statistics 调用）"))


register_rs_ops_interfaces()


def register_exact_global_interfaces():
    """无需物化整图的精确归约代表，供三类模板与JSON入口验证。"""
    from ._global import integer_sum_global
    library.register(InterfaceDef(
        name="integer_sum", library="numpy", dep=SpaceDep.GLOBAL_REDUCE,
        global_fn=integer_sum_global, output_kind="scalar", dtype_rule="int64",
        notes="整型int64安全范围内精确求和；惰性两阶段归约；所有元素参与"))


register_exact_global_interfaces()


def register_label_interfaces() -> None:
    """L4 连通域 / 区域属性（判据 partition_equiv，分区等价）。"""
    library.register(InterfaceDef(
        name="label_connected", library="scipy.ndimage", dep=SpaceDep.GLOBAL_REDUCE,
        output_kind="raster", exactness="partition_equiv",
        notes="两阶段连通域标记（分块局部标记 + 接面并查集合并；分区等价）"))
    library.register(InterfaceDef(
        name="regionprops", library="skimage", dep=SpaceDep.GLOBAL_REDUCE,
        output_kind="table", exactness="partition_equiv",
        notes="区域属性表（面积/质心/bbox；分区等价）"))


register_label_interfaces()


# ---------------- 顺序依赖型（SEQUENTIAL）：水文（pysheds）整幅降级 ----------------

def _pysheds_serial(block, processing="flow_accumulation", **kw):
    """pysheds 顺序型处理（D8 流向/汇流/流域/填洼）：整幅一次调用。

    numpy 2.x 兼容：pysheds 0.5 仍用 np.in1d（numpy 2 已移除）→ 注入别名。
    """
    import os
    import tempfile
    if not hasattr(np, "in1d"):
        np.in1d = np.isin
    import rasterio
    from rasterio.transform import from_origin
    from pysheds.grid import Grid

    a = np.ascontiguousarray(block, dtype=np.float32)
    h, w = a.shape
    tmp = tempfile.mktemp(suffix=".tif")
    with rasterio.open(tmp, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
                       crs="EPSG:32649", transform=from_origin(0.0, float(h), 1.0, 1.0),
                       nodata=-9999.0) as d:
        d.write(a, 1)
    try:
        g = Grid.from_raster(tmp)
        dem = g.read_raster(tmp)
        pit = g.fill_pits(dem)
        fl = g.fill_depressions(pit)
        if processing in ("flow_direction", "flowdir"):
            r = g.flowdir(fl)
        elif processing == "fill_depressions":
            r = fl
        else:
            fdir = g.flowdir(fl)
            acc = g.accumulation(fdir)
            r = acc if processing == "flow_accumulation" else g.catchment(int(h // 2), int(w // 2), fdir)
        return np.asarray(r, dtype=np.float32)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def register_pysheds_interfaces() -> None:
    """顺序依赖型水文接口（pysheds）：整幅一次调用（显式降级，不并行）。"""
    for name, proc in [("pysheds_flow_direction", "flow_direction"),
                       ("pysheds_fill_depressions", "fill_depressions"),
                       ("pysheds_flow_accumulation", "flow_accumulation"),
                       ("pysheds_catchment", "catchment")]:
        library.register(InterfaceDef(
            name=name, library="pysheds", dep=SpaceDep.SEQUENTIAL,
            derive_depth=no_depth,
            block_func=functools.partial(_pysheds_serial, processing=proc),
            block2d=True, dtype_rule="float32", exactness="bitwise",
            notes=f"pysheds {proc}（顺序型/长程依赖：整幅一次调用，显式降级不可分块）"))


register_pysheds_interfaces()
