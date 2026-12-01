# Dask-RS 0.1.0 冻结版本

本版以 JSON 与三步原生示例为主入口。核心只直接依赖 NumPy 与 Dask，目标库和 Rasterio 按需安装。旧工程 API 在访问时加载。

## 主要 API

| API | 输入 | 输出或作用 |
|---|---|---|
| wrap_from_example(config, example) | JSON 字典或路径、源码字符串或 Path | 单接口及 explain |
| wrap_examples(batch) | 批量清单路径 | 保留原生相对路径的命名空间 |
| build_example_library(batch, output, package=...) | 清单、新目录、包名 | 源包、manifest、依赖清单和 wheel |
| from_array(array, meta=None, chunks=...) | 数组、元数据、分块尺寸 | GeoArray |
| read_raster(path, chunks=..., indexes=...) | 影像路径 | 惰性 GeoArray，需 Rasterio |
| store_streaming(array, path, meta=...) | 数组、输出路径、元数据 | 按窗计算和写出，需 Rasterio |

生成接口签名为 op(x, radius=None)。radius=None 沿用默认值，提供数对则替换 support 定位的半径，其他参数在本版由示例固定。explain 给出有效半径、行列深度、输出类型及样本检查信息。

python -m dask_rs.example_library prepare 按精确版本准备环境，build 校验材料并生成接口库。安装后 dask-rs 命令接受相同参数。

核心版本 0.1.0；生成接口库自身版本当前为 0.1.0，并声明其构建所用核心版本。分发名 dask-rs，导入名 dask_rs；标准文件名 dask_rs-0.1.0-py3-none-any.whl。

## 数据及验证边界

仅处理单输入、同网格、按像素定义的逐像元或有限邻域。三步示例恢复块函数，空间声明和有效参数确定深度。GeoMeta 保持外层地理参考，尚未通用注入原生对象；显式 nodata 与掩膜输入拒绝。有限样本是经验检查，算法局部性与边界条件仍需按定义确认。

旧登记接口、仅 JSON 入口、目标网格与全局计算保留为兼容代码，不等同于示例入口的通用能力。

安装、两种分块对照、参数覆盖、批量导出和跨进程应用见根 README。验证报告在 verification，冻结记录见 FREEZE.json，校验值见 SHA256SUMS。本版没有图形界面，大影像不随包提供。
