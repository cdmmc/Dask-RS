"""Dask-RS 0.1.0：由声明与原生示例生成同网格分块接口。"""
from importlib import import_module

from ._geo import GeoArray, GeoMeta, from_array, read_raster
from ._spec import InterfaceDef, InterfaceRegistry, SpaceDep
from ._wrap import auto_wrap, library
from ._io import compute, drop_cache, store_streaming
from ._budget import plan_resources
from ._native_example import wrap_from_example

__version__ = "0.1.0"

def verify_cog(*args, **kwargs):
    """COG 校验；GDAL 在调用时才导入，避免核心依赖 osgeo。"""
    from ._cog import verify_cog as _verify_cog

    return _verify_cog(*args, **kwargs)


def write_cog(*args, **kwargs):
    """COG 写出；GDAL 在调用时才导入。"""
    from ._cog import write_cog as _write_cog

    return _write_cog(*args, **kwargs)


def write_gtiff(*args, **kwargs):
    """GTiff 写出；GDAL 在调用时才导入。"""
    from ._cog import write_gtiff as _write_gtiff

    return _write_gtiff(*args, **kwargs)

_LAZY_API = {'wrap': '._autowrap', 'wrap_rasterio_fillnodata': '._autowrap', 'wrap_from_json': '._fromjson', 'export_from_json': '._fromjson', 'build_interface_library': '._library_pkg', 'default_library_dir': '._library_pkg', 'global_library_dir': '._library_pkg', 'list_interface_library': '._library_pkg', 'zonal_statistics': '._rs_ops', 'label_connected': '._rs_ops', 'regionprops': '._rs_ops', 'wrap_examples': '.example_library', 'build_example_library': '.example_library'}

def __getattr__(name):
    """旧工程 API 与批量入口按需加载，避免导入无关后端。"""
    if name not in _LAZY_API:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY_API[name], __name__), name)
    globals()[name] = value
    return value

def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = ['GeoArray', 'GeoMeta', 'read_raster', 'from_array', 'InterfaceDef', 'InterfaceRegistry', 'SpaceDep', 'auto_wrap', 'library', 'wrap', 'wrap_rasterio_fillnodata', 'wrap_from_json', 'wrap_from_example', 'export_from_json', 'compute', 'drop_cache', 'store_streaming', 'write_cog', 'write_gtiff', 'verify_cog', 'build_interface_library', 'list_interface_library', 'default_library_dir', 'global_library_dir', 'plan_resources', 'zonal_statistics', 'label_connected', 'regionprops', 'wrap_examples', 'build_example_library', '__version__']
