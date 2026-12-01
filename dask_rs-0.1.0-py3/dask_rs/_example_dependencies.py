"""示例声明的精确依赖约束，解析时不安装软件。"""
import re
from functools import lru_cache
from importlib.metadata import version, packages_distributions, PackageNotFoundError

@lru_cache(maxsize=1)
def distribution_map():
    return packages_distributions()

def requirements(config, *, check=True, required=True):
    deps = config.get('dependencies')
    if deps is None and (not required):
        return {}
    if not isinstance(deps, dict) or not deps:
        raise ValueError('dependencies 必须填写发行包名及精确版本')
    result = {}
    for name, value in deps.items():
        if not isinstance(name, str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', name) or (not isinstance(value, str)) or (not re.fullmatch('[0-9][A-Za-z0-9.!+_-]*', value)):
            raise ValueError('依赖应为发行包名与精确版本号，不能使用范围或 URL')
        key = re.sub('[-_.]+', '-', name).lower()
        if key in result and result[key] != value:
            raise ValueError('同一发行包版本冲突')
        result[key] = value
        if check:
            try:
                installed = version(name)
            except PackageNotFoundError as exc:
                raise ValueError(f'缺少依赖 {name}=={value}') from exc
            if installed != value:
                raise ValueError(f'版本不符 {name}：要求 {value}，实际 {installed}')
    if check:
        distmap = distribution_map()
        for module in config.get('imports', {}).values():
            top = module.split('.')[0]
            candidates = {re.sub('[-_.]+', '-', n).lower() for n in distmap.get(top, [])}
            if not candidates.intersection(result):
                raise ValueError(f'imports 的模块 {module} 没有声明对应发行包版本')
    return result
