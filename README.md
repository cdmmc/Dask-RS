# Dask-RS 0.1.0

Dask-RS 用一份 JSON 声明和一份三步原生调用示例，将符合条件的第三方 Python 接口生成 Dask 分块接口。用户可以在固定的 Dask-RS 核心上增加接口、批量导出新接口库，再在其他 Python 程序中调用。

冻结目录名为 **dask_rs-0.1.0-py3**，Python 包版本为 **0.1.0**。标准核心包为 **dist/dask_rs-0.1.0-py3-none-any.whl**。py3-none-any 表示核心 wheel 自身不含平台专用二进制，NumPy、SciPy 等仍需安装与目标系统匹配的依赖。

默认测试使用模拟数组完成封装、两种分块对照、参数覆盖、接口库导出及新进程调用；影像文件读写为可选步骤。本版本不包含可视化界面。

## 1 安装核心包

推荐 64 位 CPython 3.12、Windows PowerShell，或 Linux/WSL。Windows 可从 [Python 官方网站](https://www.python.org/downloads/) 安装 Python 3.12，确认 py -3.12 --version 可运行。包元数据要求 Python >=3.11；实际验证环境见 verification/README.md，其他 Python 小版本尚未验证。

下载仓库 ZIP 后先解压，在包含本 README 和 pyproject.toml 的目录打开终端。GitHub 上应上传这个目录的内容，让 README 位于仓库根目录，并保留 dist 中的核心 wheel。

Windows PowerShell：

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -c constraints-runtime.txt .\dist\dask_rs-0.1.0-py3-none-any.whl
.\.venv\Scripts\python.exe -I scripts/check_core.py
~~~

Linux/WSL：

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -c constraints-runtime.txt dist/dask_rs-0.1.0-py3-none-any.whl
.venv/bin/python -I scripts/check_core.py
~~~

无需激活虚拟环境。后续始终使用该环境的解释器。首次安装需要连接 Python 包索引。-I 用于避免仓库源码或 PYTHONPATH 遮蔽已安装 wheel。

预期输出 status 为 PASS。在新建环境中，scipy、cv2、osgeo、rasterio 的存在标志应全部为 false。该检查还会生成一个 NumPy 逐像元阈值接口，并与原生结果逐字节比较。

核心只直接依赖 NumPy 2.4.3 和 Dask[array] 2024.12.1；Dask 会安装自身依赖。SciPy、OpenCV、GDAL、Rasterio 均非核心必装项。

## 2 从零提供一个 SciPy 接口

首先阅读 examples/gaussian.json 和 examples/gaussian.py。这些文件是用户输入，不需要修改 dask_rs 目录。新增自己的接口时，建议复制到 my_interfaces 等新目录后再修改，保留 examples 作为冻结验证基线。

### 2.1 JSON 声明

~~~json
{
  "id": "gaussian",
  "imports": {
    "ndi": "scipy.ndimage",
    "np": "numpy"
  },
  "dependencies": {
    "scipy": "1.17.1",
    "numpy": "2.4.3"
  },
  "spatial_dependency": "neighborhood",
  "support": {
    "radius_arg": "radius",
    "order": "yx"
  }
}
~~~

- id 是内部标识；公开路径从原生示例的目标调用提取。
- imports 将示例别名绑定到可导入模块。
- dependencies 填写 pip 发行包与精确版本，不能填写版本范围。
- spatial_dependency 的 elementwise 表示逐像元，neighborhood 表示有限邻域。
- support 定位半径参数并解释轴序。本例 radius 是关键字参数，按行、列排列，即 yx。

本例显式给出 radius。本版不会从任意 sigma、size 或物理距离自动推导半径。

### 2.2 三步原生调用示例

~~~python
image = np.asarray(array)
filtered = ndi.gaussian_filter(image, 1.2, radius=[2, 3], mode="reflect")
result = np.asarray(filtered)
~~~

array 为框架保留的二维块输入。三行分别准备原生输入、执行目标运算、取回数组；模块导入由 JSON 指定。其余参数须为字面量，三条赋值按前一步结果连接。对对象型库，第一行和第三行可以分别构造原生图像对象、将结果读回数组。

sigma 固定为 1.2，半径为行 2、列 3。同一半径同时用于原生调用和 Dask 重叠深度。

### 2.3 清单与依赖准备

examples/batch.json：

~~~json
[
  {"config": "gaussian.json", "example": "gaussian.py"}
]
~~~

路径相对于清单文件。Windows 执行：

~~~powershell
.\.venv\Scripts\python.exe -I -m dask_rs.example_library prepare examples/batch.json
~~~

Linux/WSL 将解释器替换为 .venv/bin/python。prepare 调用当前解释器的 pip 安装精确版本并核对导入模块。生成和导入接口时只校验环境，不自动安装依赖；版本不一致会拒绝封装。

## 3 自动验证完整流程

Windows：

~~~powershell
.\.venv\Scripts\python.exe -I scripts/verify_workflow.py --out runs/first
~~~

Linux/WSL：

~~~bash
.venv/bin/python -I scripts/verify_workflow.py --out runs/first
~~~

预期打印：

~~~text
PASS: 6 comparisons, 5 rejected invalid cases, wheel install, 2 interfaces in a fresh process
~~~

脚本使用 examples/batch_two.json，包含 SciPy 高斯滤波和 NumPy 阈值接口：

1. 在 513×617 模拟数组上采用 128×128 和 97×113 两种分块。
2. 高斯默认半径 [2,3] 与覆盖半径 [4,1] 共四组对照，比较形状、dtype 和完整字节。
3. 阈值接口在两种布局下共两组对照。
4. 批量导出 my_rs_ops，pip 安装到隔离目录，在新进程重新调用两个接口。
5. 拒绝缺失版本、错误版本、物理坐标声明、显式 nodata、覆盖已有导出目录五类输入。

结果在 runs/first/report.json。出错会写入 FAIL 和异常。重复运行请换目录，例如 --out runs/second；已有输出目录不会被覆盖。

关键调用：

~~~python
import dask_rs as rs
ds = rs.wrap_examples("examples/batch.json")
x = rs.from_array(array, chunks=(128, 128))
plan = ds.ndi.gaussian_filter.explain(x)
y = ds.ndi.gaussian_filter(x)
result = y.compute()
~~~

最后一行才执行用户数组的实际块任务；首次 explain 或调用接口时，先运行小型合成样本检查。单接口也可使用：

~~~python
from pathlib import Path
op = rs.wrap_from_example("examples/gaussian.json", Path("examples/gaussian.py"))
y = op(x, radius=[4, 1])
~~~

局部性、支持域及边界等价仍是算法需要满足的条件。有限样本通过不构成任意输入下的正确性证明。

## 4 手动生成并安装新接口库

完成第 2.3 步后，在仓库根目录执行。这里仅导出高斯接口，和自动验证的双接口批次分别保存。

Windows：

~~~powershell
.\.venv\Scripts\python.exe -I -m dask_rs.example_library build examples/batch.json --output generated --package my_rs_ops
.\.venv\Scripts\python.exe -m pip install --no-deps .\generated\my_rs_ops-0.1.0-py3-none-any.whl
.\.venv\Scripts\python.exe -I scripts/use_generated.py
~~~

Linux/WSL：

~~~bash
.venv/bin/python -I -m dask_rs.example_library build examples/batch.json --output generated --package my_rs_ops
.venv/bin/python -m pip install --no-deps generated/my_rs_ops-0.1.0-py3-none-any.whl
.venv/bin/python -I scripts/use_generated.py
~~~

预期 depth_yx 为 (2,3)，结果尺寸为 (513,617)。--no-deps 的前提是核心与原生依赖已按前述步骤安装。生成物：

~~~text
generated/
├─ my_rs_ops/
├─ manifest.json
├─ requirements.txt
└─ my_rs_ops-0.1.0-py3-none-any.whl
~~~

之后在任意已准备好的 Python 工作目录中：

~~~python
import dask_rs as rs
import my_rs_ops as ds

x = rs.from_array(array, chunks=(256, 256))
y = ds.ndi.gaussian_filter(x)
~~~

ds 是用户选择的导入别名，ndi 来自原生示例。SimpleITK 示例使用 sitk.Median 时，对应 ds.sitk.Median。

批量封装只需在清单中增加多组 JSON/示例，所有版本和名称冲突检查通过后统一导出。拷贝生成库到另一台电脑时，也需先安装本冻结核心包，再安装 generated/requirements.txt 中的依赖。生成库在导入时从保存材料恢复接口，首次遇到新的 dtype 或半径时再做样本检查。

## 5 可选的 GeoTIFF 读写验证

先完成 SciPy 依赖准备，再安装 Rasterio；不需要另外安装 Python 的 GDAL/osgeo 包。

Windows：

~~~powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-io.txt
.\.venv\Scripts\python.exe -I scripts/apply_raster.py --out runs/raster
~~~

Linux/WSL：

~~~bash
.venv/bin/python -m pip install --only-binary=:all: -r requirements-io.txt
.venv/bin/python -I scripts/apply_raster.py --out runs/raster
~~~

不指定 input 时，生成一幅 10 m、EPSG:32649、无 nodata 的模拟 GeoTIFF，按窗读取、计算并写出，与原生结果逐字节比较，同时核对 CRS、仿射变换和尺寸。

对自己的影像：

~~~powershell
.\.venv\Scripts\python.exe -I scripts/apply_raster.py --input "D:\data\input.tif" --band 1 --chunk 256 --workers 1 --out runs/my_raster
~~~

真实影像模式检查输出网格，不整幅读入原图进行数值对照。当前入口拒绝显式 nodata，且不自动注入原生对象的物理间距、原点和方向。应先选用满足条件的有效区域。大影像采用 store_streaming；整幅 compute 会物化全部输出。实际内存峰值受临时数组、邻区、并发和任务图影响，不承诺任意规模均不发生内存不足。

## 6 支持范围与依赖说明

- 主入口为 wrap_from_example、wrap_examples、build_example_library。
- 单输入、同网格、二维像素运算；多波段仅支持显式声明 independent 的逐波段处理。
- 三条赋值；模块函数第一个位置参数接收前一步结果，或调用前一步对象的公开方法；其余参数为字面量。
- 邻域由一个非负整数半径数对定位，每轴不超过 64；可在调用时覆盖 radius，其余参数沿用示例。
- 内部邻区使用相邻真实像元，整图外缘交给原生边界；通用入口不支持周期回绕。
- 输出为等形二维 ndarray；显式 nodata 或 valid_mask 输入拒绝。
- 安装某个库不代表该库全部接口都满足以上条件。

原先 GDAL、OpenCV、SciPy 均为必装项，是早期多库演示共用环境的配置。本版将它们改为按需依赖，并保留旧工程 API 的按需加载。SciPy 由本例 prepare 安装；OpenCV/GDAL 在目标接口需要时安装，Rasterio 在影像文件读写时安装。

旧 wrap_from_json、登记接口、目标网格与全局算子等源码保留为兼容路径，其依赖和能力范围与统一示例入口分别说明。可选依赖组见 pyproject.toml。Rasterio wheel 携带相应的底层 GDAL 库，不等于 Python osgeo 绑定；调用 osgeo 接口仍需准备兼容的 GDAL。

## 7 冻结文件与复现记录

~~~text
README.md
pyproject.toml
dask_rs/                  完整运行时源码和 JSON schema
examples/                 用户声明、原生示例、清单
scripts/                  操作与验证脚本
dist/                     核心 wheel 与源码分发包
constraints-runtime.txt   验证采用的依赖版本约束
requirements-*.txt
verification/             本次验证报告
docs_site/zh/             版本范围与 API 说明
FREEZE.json               冻结版本、日期及验证记录
SHA256SUMS                冻结文件的 SHA-256
~~~

检查冻结文件：

~~~powershell
.\.venv\Scripts\python.exe -I scripts/check_freeze.py
~~~

结果写入 runs，新接口库放在 generated 或其他新目录。后续改进应产生新版本或新冻结记录，保留本次包与校验值。

仓库包含运行时、示例、文档和验证材料，不包含大幅实验影像、个人虚拟环境或历史论文文件。其他电脑需要联网安装依赖；未捆绑跨平台离线依赖仓库。

源项目尚未指定开源许可证，本冻结包未新增授权条款。发布者确定后可补充许可证，第三方依赖适用各自许可证。
