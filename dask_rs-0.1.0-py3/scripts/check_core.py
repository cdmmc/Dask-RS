"""仅验证核心安装，禁止第三方后端依赖掩盖漏项。"""
import importlib.util,json,sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import dask_rs as rs
optional={n:importlib.util.find_spec(n) is not None for n in ("scipy","cv2","osgeo","rasterio")}
cfg={"id":"threshold","imports":{"np":"numpy"},"dependencies":{"numpy":version("numpy")},"spatial_dependency":"elementwise"}
source="image = np.asarray(array)\nfiltered = np.greater(image, 128)\nresult = np.asarray(filtered)"
a=np.random.default_rng(4).integers(0,256,(91,127),dtype=np.uint8)
op=rs.wrap_from_example(cfg,source)
got=op(rs.from_array(a,chunks=(23,29))).compute()
assert got.dtype==np.dtype(bool) and got.tobytes()==(a>128).tobytes()
report={"status":"PASS","core":rs.__version__,"core_path":rs.__file__,"python":sys.version,"optional_backends_present":optional}
print(json.dumps(report,ensure_ascii=False,indent=2))
