"""使用已经安装的 my_rs_ops；每次运行会重新生成一份模拟输入。"""
import numpy as np
import dask_rs as rs
import my_rs_ops as ds
a=np.random.default_rng(3).integers(0,201,(513,617),dtype=np.uint8)
x=rs.from_array(a,chunks=(128,128))
plan=ds.ndi.gaussian_filter.explain(x)
y=ds.ndi.gaussian_filter(x)
print("depth_yx:",plan["depth_yx"])
print("output:",y.compute(scheduler="threads",num_workers=2).shape)
