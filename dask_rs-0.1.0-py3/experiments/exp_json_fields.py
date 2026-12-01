"""新增门禁：接口级 JSON 增强（fields_used / library_version / inputs 校验）。

运行: /home/tjj/dask-raster/venv/bin/python experiments/exp_json_fields.py
产出: results/exp_json_fields.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dask_rs  # noqa: E402
from dask_rs._fromjson import FIELDS_USED, fields_used  # noqa: E402

EXAMPLE = ROOT / "examples" / "interface.enter.json"
JSON_OUT = ROOT / "experiments" / "results" / "exp_json_fields.json"


def main():
    built = dask_rs.wrap_from_json(str(EXAMPLE), register=False)
    fields_ok = all(b["meta"]["fields_used"] == fields_used(b["meta"]["entry"])
                    and tuple(b["meta"]["fields_supported"]) == tuple(FIELDS_USED) for b in built)
    env_ok = all("environment" in b["meta"] for b in built)

    # 版本告警
    cfg = {"strict_version": "warn", "interfaces": [
        {"id": "g", "library": "scipy.ndimage",
         "callable": "scipy.ndimage.gaussian_filter", "library_version": "0.0.0"}]}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        dask_rs.wrap_from_json(cfg, register=False)
        ver_warn = any("library_version" in str(x.message) for x in rec)

    # inputs 角色与 arity 不一致应报错
    inputs_err = False
    try:
        dask_rs.wrap_from_json({"interfaces": [
            {"id": "x", "library": "rasterio", "callable": "rasterio.fill.fillnodata",
             "arity": 2, "inputs": ["image"]}]}, register=False)
    except ValueError:
        inputs_err = True

    ok = fields_ok and env_ok and ver_warn and inputs_err
    payload = {"pass": ok, "fields_used_ok": fields_ok, "environment_recorded": env_ok,
               "version_warn": ver_warn, "inputs_mismatch_raises": inputs_err,
               "fields_used": list(FIELDS_USED)}
    JSON_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{'PASS' if ok else 'FAIL'}] JSON 字段  fields_used={fields_ok} env={env_ok} "
          f"ver_warn={ver_warn} inputs_err={inputs_err}")
    print("结果已写入", JSON_OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
