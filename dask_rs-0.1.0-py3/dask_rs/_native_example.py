"""从受限的三行原生示例构造同网格、像素坐标下的块调用。"""
from __future__ import annotations

import ast
import importlib
import json
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import dask.array as da
import numpy as np

from ._geo import GeoArray, GeoMeta, result_meta
from ._spec import InterfaceDef, SpaceDep
from ._wrap import auto_wrap


class ExampleError(ValueError):
    """携带失败阶段，供准入记录使用。"""

    def __init__(self, stage, message):
        self.stage = stage
        super().__init__(f"{stage}: {message}")


@dataclass
class _Call:
    name: str
    function: object  # None 表示在前一步原生结果上调用公开方法
    args: list
    kwargs: dict

    def invoke(self, value, radius_slot=None, radius=None):
        args, kwargs = deepcopy((self.args, self.kwargs))
        if isinstance(radius_slot, int):
            args[radius_slot] = list(radius)
        elif isinstance(radius_slot, str):
            kwargs[radius_slot] = list(radius)
        if self.function is None:
            return getattr(value, self.name)(*args, **kwargs)
        return self.function(value, *args, **kwargs)


def _parse_call(node, previous, modules):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        raise ExampleError("example", "每一步必须为模块函数或前一结果的公开方法调用")
    parts = []
    attr = node.func
    while isinstance(attr, ast.Attribute):
        parts.insert(0, attr.attr)
        attr = attr.value
    if not isinstance(attr, ast.Name) or any(p.startswith("_") for p in parts):
        raise ExampleError("example", "不支持该调用路径")
    root = attr.id
    args = list(node.args)
    if root == previous and len(parts) == 1:
        fn, name = None, parts[0]
    elif root in modules:
        if not args or not isinstance(args[0], ast.Name) or args.pop(0).id != previous:
            raise ExampleError("example", "模块调用的第一个参数须是前一步的结果")
        fn, name = modules[root], modules[root].__name__ + "." + ".".join(parts)
        for part in parts:
            fn = getattr(fn, part, None)
        if not callable(fn):
            raise ExampleError("resolve", f"无法解析可调用对象 {name}")
    else:
        raise ExampleError("example", f"没有从前一步 {previous} 取得输入")
    keys = [k.arg for k in node.keywords]
    if None in keys or len(set(keys)) != len(keys):
        raise ExampleError("example", "不接受展开或重复的关键字参数")
    try:
        return _Call(name, fn, [ast.literal_eval(a) for a in args],
                     {k.arg: ast.literal_eval(k.value) for k in node.keywords})
    except (ValueError, TypeError) as exc:
        raise ExampleError("example", "除前一步结果外，参数必须是字面量") from exc


def _radius_pair(values):
    if not isinstance(values, (list, tuple)) or len(values) != 2 or any(
        type(v) is not int or v < 0 for v in values
    ):
        raise ExampleError("support", "需要两个非负整数像素半径")
    return tuple(values)


def _support(config, call):
    rule = config.get("support")
    dep = config.get("spatial_dependency")
    if dep == "elementwise" and rule is None:
        return None, None, None
    if dep != "neighborhood" or not isinstance(rule, dict):
        raise ExampleError("support", "P 不带邻域规则，N 必须给出半径参数及轴序")
    slot, order = rule.get("radius_arg"), rule.get("order")
    if set(rule) != {"radius_arg", "order"} or order not in ("xy", "yx"):
        raise ExampleError("support", "order 应为 xy 或 yx")
    # 对用户按源码从 0 数位置，模块函数的第 0 位是原生输入对象。
    if type(slot) is int:
        slot -= int(call.function is not None)
        if not 0 <= slot < len(call.args):
            raise ExampleError("support", "所指位置没有半径字面量")
        default = call.args[slot]
    elif isinstance(slot, str) and slot in call.kwargs:
        default = call.kwargs[slot]
    else:
        raise ExampleError("support", "找不到所指半径参数")
    return slot, order, _radius_pair(default)


def wrap_from_example(config, example, *, require_versions=True):
    """用 JSON 对象/路径与受信任的原生示例源码构造实验性接口。"""
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) - {
        "id", "imports", "spatial_dependency", "support", "bands", "coordinates", "dependencies"
    }:
        raise ExampleError("contract", "示例契约含未知字段或并非对象")
    if not isinstance(config.get("id"), str) or not config["id"].isidentifier():
        raise ExampleError("contract", "缺少有效 id")
    bands = config.get("bands", "single")
    if bands not in ("single", "independent") or config.get("coordinates", "pixel") != "pixel":
        raise ExampleError("contract", "仅支持同网格像素运算和单波段/逐波段模式")
    imports = config.get("imports")
    if not isinstance(imports, dict) or not imports or any(
        not isinstance(k, str) or not k.isidentifier() or k == "array" or not isinstance(v, str)
        for k, v in imports.items()
    ):
        raise ExampleError("contract", "imports 需要从示例别名映射至已安装模块")
    from ._example_dependencies import requirements
    requirements(config, required=require_versions)
    modules = {alias: importlib.import_module(module) for alias, module in imports.items()}
    source = example.read_text(encoding="utf-8") if isinstance(example, Path) else example
    try:
        body = ast.parse(source).body
    except SyntaxError as exc:
        raise ExampleError("example", "示例不是合法的 Python 语句") from exc
    if len(body) != 3:
        raise ExampleError("example", "需要构造、调用、取回三条赋值语句")
    calls, used = [], set(modules) | {"array"}
    previous = "array"
    for stmt in body:
        if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
                or not isinstance(stmt.targets[0], ast.Name) or stmt.targets[0].id in used):
            raise ExampleError("example", "每一步必须赋给唯一的新变量")
        calls.append(_parse_call(stmt.value, previous, modules))
        previous = stmt.targets[0].id
        used.add(previous)
    slot, order, default_radius = _support(config, calls[1])
    name = config["id"]

    def replay(block, radius):
        # 私有输入隔离潜在的原位调用；输出脱离原生对象生命周期。
        native = calls[0].invoke(np.array(block, copy=True, order="C"))
        filtered = calls[1].invoke(native, slot, radius)
        out = calls[2].invoke(filtered)
        if not isinstance(out, np.ndarray) or out.shape != block.shape:
            raise ExampleError("output", "原生示例必须取回同形状二维 ndarray")
        return out.copy()

    @lru_cache(maxsize=64)
    def qualify(dtype, radius):
        depth = (0, 0) if radius is None else (radius[::-1] if order == "xy" else radius)
        dr, dc = depth
        # 校验仅使用合成小图；过大的验证窗口返回未验证，避免分配无界样本。
        if max(depth) > 64:
            raise ExampleError("probe", "当前样本验证上限为每轴半径 64")
        h, w = 39 + 4 * dr, 53 + 4 * dc
        y, x = np.indices((h, w))
        rng = np.random.default_rng(816)
        scenes = [rng.integers(0, 201, (h, w)),
                  2 * (x % 53) + y % 27 + rng.integers(0, 9, (h, w))]
        out_dtype = None
        for values in scenes:
            sample = values.astype(dtype)
            whole = replay(sample, radius)
            if out_dtype is not None and out_dtype != whole.dtype:
                raise ExampleError("output", "输出 dtype 随测试数据改变")
            out_dtype = whole.dtype
            for y0, y1 in ((0, h // 2), (h // 2, h)):
                for x0, x1 in ((0, w // 2), (w // 2, w)):
                    top, left = max(0, y0 - dr), max(0, x0 - dc)
                    expanded = sample[top:min(h, y1 + dr), left:min(w, x1 + dc)]
                    got = replay(expanded, radius)[y0-top:y1-top, x0-left:x1-left]
                    ref = whole[y0:y1, x0:x1]
                    if got.dtype != ref.dtype or got.tobytes() != ref.tobytes():
                        raise ExampleError("equivalence", "分块与整图的合成样本逐位比较失败")
        return depth, out_dtype

    def plan_for(x, radius):
        arr = x.data if isinstance(x, GeoArray) else x
        if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[0] != 1 and bands != "independent"):
            raise ExampleError("bands", "多波段须显式声明 independent，输入顺序为 CHW")
        if isinstance(x, GeoArray) and (x.meta.nodata is not None or x.meta.valid_mask is not None):
            raise ExampleError("mask", "示例未定义无效像元如何参与原生计算")
        if slot is None and radius is not None:
            raise ExampleError("support", "逐像元调用不接受 radius")
        effective = default_radius if radius is None else _radius_pair(radius)
        depth, dtype = qualify(np.dtype(arr.dtype).str, effective)
        return effective, depth, dtype

    def explain(x, *, radius=None):
        effective, depth, dtype = plan_for(x, radius)
        return {"id": name, "calls": [call.name for call in calls], "radius": effective,
                "order": order, "depth_yx": depth, "output_dtype": dtype.name,
                "qualification": "two_synthetic_scenes", "boundary": "native_outer_edge"}

    def wrapped(x, *, radius=None):
        effective, depth, dtype = plan_for(x, radius)
        def block_call(block):
            out = replay(block, effective)
            if out.dtype != dtype:
                raise ExampleError("output", "实际块输出的 dtype 与验证样本不一致")
            return out
        spec = InterfaceDef(name=name, library="native_example",
                            dep=SpaceDep.NEIGHBORHOOD if any(depth) else SpaceDep.ELEMENTWISE,
                            block_func=block_call, derive_depth=lambda params: depth, dtype_rule=dtype.name)
        apply = auto_wrap(spec, register=False)
        arr = x.data if isinstance(x, GeoArray) else x
        meta = x.meta if isinstance(x, GeoArray) else GeoMeta()
        out = apply(arr).data if arr.ndim == 2 else da.stack([apply(b).data for b in arr])
        return GeoArray(out, result_meta(meta, out))

    wrapped.__name__ = name
    wrapped.explain = explain
    return wrapped
