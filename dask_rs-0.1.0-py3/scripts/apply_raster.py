"""按窗读取/写出单波段影像；无 --input 时生成可复现的模拟 GeoTIFF。"""
from __future__ import annotations
import argparse,json,sys,platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import dask
import rasterio
from rasterio.transform import from_origin
import scipy.ndimage as ndi
import dask_rs as rs
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"runs"/"raster")
    p.add_argument("--band",type=int,default=1)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--workers",type=int,default=1)
    o=p.parse_args();dest=o.out.resolve()
    if dest.exists():raise FileExistsError("结果目录已存在，请换一个 --out："+str(dest))
    if o.chunk<=0 or o.workers<=0:raise ValueError("chunk 和 workers 须为正整数")
    dest.mkdir(parents=True)
    simulated=o.input is None
    source=o.input.resolve() if o.input else dest/"input.tif"
    if simulated:
        a=np.random.default_rng(1129).integers(0,201,(513,617),dtype=np.uint8)
        with rasterio.open(source,"w",driver="GTiff",height=513,width=617,count=1,dtype="uint8",crs="EPSG:32649",transform=from_origin(500000,3500000,10,10)) as dst:dst.write(a,1)
    with rasterio.open(source) as src:
        if not 1<=o.band<=src.count:raise ValueError("band 超出输入波段范围")
        if src.nodata is not None:raise ValueError("当前入口拒绝显式 nodata；请先明确有效区域的处理语义")
    ds=rs.wrap_examples(ROOT/"examples/batch.json")
    x=rs.read_raster(str(source),indexes=[o.band],chunks=(o.chunk,o.chunk))
    y=ds.ndi.gaussian_filter(x)
    output=dest/"gaussian.tif"
    with dask.config.set(scheduler="threads",num_workers=o.workers):
        rs.store_streaming(y.data,output,meta=y.meta)
    with rasterio.open(output) as result:
        assert result.crs==x.meta.crs and result.transform==x.meta.transform
        assert (result.height,result.width)==tuple(x.shape[-2:])
        exact=None
        if simulated:
            ref=ndi.gaussian_filter(a,1.2,radius=[2,3],mode="reflect")
            got=result.read(1);exact=got.dtype==ref.dtype and got.tobytes()==ref.tobytes()
            assert exact
    report={"status":"PASS","simulated":simulated,"input":str(source),"output":str(output),
            "shape":list(x.shape),"chunk":o.chunk,"workers":o.workers,
            "metadata_equal":True,"full_exact_comparison":exact,
            "python":sys.version,"platform":platform.platform(),"rasterio":version("rasterio")}
    (dest/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
