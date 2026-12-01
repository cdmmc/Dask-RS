# 0.1.0 冻结前验证记录

验证日期：2026-11-29。测试使用已构建的核心 wheel；示例脚本以 Python -I 运行，避免从仓库源码或既有 PYTHONPATH 导入。

| 环境 | 验证 | 结果 |
|---|---|---|
| Windows 11 64 位，CPython 3.12.14，新建虚拟环境 | 核心安装与 NumPy 阈值封装；四种可选后端全部未安装 | PASS |
| 同一 Windows 环境，prepare 安装 SciPy 1.17.1 | 六组逐字节对照、五项拒绝、双接口 wheel 导出安装、新进程调用 | PASS |
| 同一 Windows 环境 | 手动单接口 CLI 导出、安装、在新进程调用 | PASS |
| 同一 Windows 环境，按需安装 Rasterio 1.5.2 | 模拟 GeoTIFF 按窗读写，完整像元、CRS、仿射变换一致 | PASS |
| Linux/WSL，CPython 3.12.3，新建虚拟环境 | 核心安装与阈值封装；四种可选后端全部未安装 | PASS |
| 同一 Linux 新环境，prepare 安装 SciPy 1.17.1 | 六组逐字节对照、五项拒绝、双接口导出安装、新进程调用 | PASS |
| Windows 与 Linux 新环境 | pip check | PASS |
| 原有 Linux 研究环境 | SciPy/OpenCV/GDAL 冒烟十例 | 10/10 PASS |
| 原有 Linux 研究环境 | 旧 JSON 字段门禁、旧接口库门禁 | PASS |

核心版本：dask-rs 0.1.0，NumPy 2.4.3，Dask 2024.12.1。依赖约束见根 constraints-runtime.txt。

## 报告文件

- windows_core.json、linux_core.json：核心安装和四项可选后端缺失的记录。
- windows_workflow.json、linux_workflow.json：两类封装、参数覆盖、拒绝条件、安装与新进程结果。
- windows_raster.json：模拟影像读写及地理参考验证。
- windows_gates.json、linux_fresh.json：各步骤退出状态。
- legacy_gates.json 和三份 log：旧工程回归。
- wheel_payload_check.json：最终 wheel 与已验证安装的 Python 文件及 schema 一致性。

模拟输入为 513×617，使用 128×128 与 97×113 两种计算分块；高斯半径为 [2,3] 和 [4,1]。结果说明流程及这些算例通过验证，没有据此宣称任意库、任意参数或超大影像的正确性和内存上界。

其他电脑尚未实测；用户可依 README 重跑并回传 runs 目录中的 report.json。首次安装依赖需要网络，不是离线环境发行包。
