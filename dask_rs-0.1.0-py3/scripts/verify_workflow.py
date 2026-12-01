"""在已安装核心 wheel 的环境验证两类封装、参数覆盖、导出和新进程调用。"""
from __future__ import annotations
import argparse,importlib.util,json,os,platform,subprocess,sys,hashlib
from pathlib import Path
from importlib.metadata import version
import numpy as np
import scipy.ndimage as ndi
import dask_rs as rs

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"runs"/"first")
    opts=p.parse_args()
    dest=opts.out.resolve()
    if dest.exists():raise FileExistsError("结果目录已存在，请换一个 --out 路径："+str(dest))
    dest.mkdir(parents=True)
    report={"status":"RUNNING","core_path":rs.__file__,"core_version":rs.__version__,
            "python":sys.version,"platform":platform.platform(),
            "versions":{k:version(k) for k in ("dask-rs","numpy","dask","scipy")},
            "optional_backends":{k:importlib.util.find_spec(k) is not None for k in ("cv2","osgeo","rasterio")},
            "checks":[]}
    def save(): (dest/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    save()
    try:
        ds=rs.wrap_examples(ROOT/"examples/batch_two.json")
        a=np.random.default_rng(1129).integers(0,201,(513,617),dtype=np.uint8)
        for chunks in ((128,128),(97,113)):
            x=rs.from_array(a,chunks=chunks)
            for radius in (None,[4,1]):
                effective=[2,3] if radius is None else radius
                kw={} if radius is None else {"radius":radius}
                plan=ds.ndi.gaussian_filter.explain(x,**kw)
                y=ds.ndi.gaussian_filter(x,**kw)
                assert tuple(plan["depth_yx"])==tuple(effective)
                got=y.compute(scheduler="threads",num_workers=2)
                ref=ndi.gaussian_filter(a,1.2,radius=effective,mode="reflect")
                assert got.shape==ref.shape and got.dtype==ref.dtype and got.tobytes()==ref.tobytes()
                report["checks"].append({"interface":"ds.ndi.gaussian_filter","chunks":chunks,"radius":effective,"exact":True})
            got=ds.np.greater(x).compute()
            assert got.dtype==np.dtype(bool) and got.tobytes()==(a>128).tobytes()
            report["checks"].append({"interface":"ds.np.greater","chunks":chunks,"exact":True})
        export=rs.build_example_library(ROOT/"examples/batch_two.json",dest/"generated",package="my_rs_ops")
        wheel=next(export.glob("*.whl"))
        target=dest/"installed"
        install=subprocess.run([sys.executable,"-m","pip","install","--no-deps","--no-compile","--target",str(target),str(wheel)],capture_output=True,text=True)
        (dest/"pip-install.log").write_text(install.stdout+install.stderr,encoding="utf-8")
        install.check_returncode()
        child_code=(
            "import sys;sys.path.insert(0,"+repr(str(target))+");"
            "import my_rs_ops as ds,dask_rs as rs,numpy as np,scipy.ndimage as ndi;"
            "a=np.arange(143,dtype='uint8').reshape(11,13);x=rs.from_array(a,chunks=(5,6));"
            "got=ds.ndi.gaussian_filter(x).compute();ref=ndi.gaussian_filter(a,1.2,radius=[2,3],mode='reflect');"
            "assert got.dtype==ref.dtype and got.tobytes()==ref.tobytes();"
            "assert ds.np.greater(x).compute().tobytes()==(a>128).tobytes();print('PASS fresh process')"
        )
        child=subprocess.run([sys.executable,"-I","-c",child_code],cwd=dest,capture_output=True,text=True)
        (dest/"child.log").write_text(child.stdout+child.stderr,encoding="utf-8");child.check_returncode()
        report["fresh_process"]=child.stdout.strip()
        cfg=json.loads((ROOT/"examples/gaussian.json").read_text(encoding="utf-8"))
        src=(ROOT/"examples/gaussian.py").read_text(encoding="utf-8")
        negatives=[]
        bad=dict(cfg);bad.pop("dependencies")
        for label,c in (("missing_versions",bad),("physical_coordinates",dict(cfg,coordinates="physical"))):
            try:rs.wrap_from_example(c,src)
            except ValueError as exc:negatives.append({"case":label,"rejected":True,"message":str(exc)})
            else:raise AssertionError(label)
        bad=json.loads(json.dumps(cfg));bad["dependencies"]["scipy"]="0.0.0"
        try:rs.wrap_from_example(bad,src)
        except ValueError as exc:negatives.append({"case":"wrong_version","rejected":True,"message":str(exc)})
        else:raise AssertionError("wrong_version")
        try:ds.ndi.gaussian_filter(rs.from_array(a,meta=rs.GeoMeta(nodata=0),chunks=(128,128)))
        except ValueError as exc:negatives.append({"case":"explicit_nodata","rejected":True,"message":str(exc)})
        else:raise AssertionError("explicit_nodata")
        try:rs.build_example_library(ROOT/"examples/batch_two.json",export,package="my_rs_ops")
        except FileExistsError:negatives.append({"case":"existing_export","rejected":True})
        else:raise AssertionError("existing_export")
        report.update(status="PASS",negative_checks=negatives,generated_wheel=str(wheel),generated_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest())
        save()
        print("PASS: 6 comparisons, 5 rejected invalid cases, wheel install, 2 interfaces in a fresh process")
        print("Report:",dest/"report.json")
    except Exception as exc:
        report.update(status="FAIL",error=repr(exc));save();raise
if __name__=="__main__":main()
