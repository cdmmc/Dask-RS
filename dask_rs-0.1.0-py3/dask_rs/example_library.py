"""由 JSON 与原生示例批量生成命名空间和可安装接口库。"""
from __future__ import annotations
import ast
import base64
import csv
import hashlib
import io
import json
import keyword
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
from ._example_dependencies import requirements, distribution_map
from . import __version__ as CORE_VERSION

def _load_batch(batch):
    if isinstance(batch, (str, Path)):
        path = Path(batch).resolve()
        records = json.loads(path.read_text(encoding='utf-8-sig'))
        base = path.parent
    else:
        records = batch
        base = Path.cwd()
    if not isinstance(records, list) or not records:
        raise ValueError('批量清单须是非空数组')
    loaded = []
    for row in records:
        if not isinstance(row, dict) or set(row) != {'config', 'example'}:
            raise ValueError('每项须包含 config 与 example 路径')
        cfg = json.loads((base / row['config']).read_text(encoding='utf-8-sig'))
        source = (base / row['example']).read_text(encoding='utf-8-sig')
        loaded.append((cfg, source))
    return loaded

def _name(cfg, source):
    body = ast.parse(source).body
    if len(body) != 3:
        raise ValueError('示例须有三条赋值')
    call = body[1].value
    if not isinstance(call, ast.Call):
        raise ValueError('运算行须是调用')
    path = ast.unparse(call.func)
    if path.split('.')[0] not in cfg['imports']:
        path = ast.unparse(body[0].value.func) + '.' + call.func.attr
    parts = path.split('.')
    if any((not x.isidentifier() or keyword.iskeyword(x) or x.startswith('_') for x in parts)):
        raise ValueError('导出路径必须由公开标识符组成')
    return path

def _prepare(batch, check=True):
    loaded = _load_batch(batch)
    deps = {}
    exports = {}
    aliases = {}
    for cfg, src in loaded:
        if set(cfg) - {'id', 'imports', 'spatial_dependency', 'support', 'bands', 'coordinates', 'dependencies'}:
            raise ValueError('示例声明含未知字段')
        for k, v in requirements(cfg, check=check).items():
            if k in deps and deps[k] != v:
                raise ValueError(f'批量依赖冲突 {k}')
            deps[k] = v
        for alias, module in cfg['imports'].items():
            if alias in aliases and aliases[alias] != module:
                raise ValueError(f'批量模块别名冲突 {alias}')
            aliases[alias] = module
        name = _name(cfg, src)
        if any((name == n or name.startswith(n + '.') or n.startswith(name + '.') for n in exports)):
            raise ValueError(f'导出路径冲突 {name}')
        exports[name] = (cfg, src)
    return (exports, deps)

def wrap_examples(batch):
    """构造具有 sitk.Median 等原生相对路径的接口命名空间。"""
    from ._native_example import wrap_from_example
    exports, _ = _prepare(batch)
    ds = SimpleNamespace()
    for name, (cfg, src) in exports.items():
        op = wrap_from_example(cfg, src)
        op.__name__ = name.split('.')[-1]
        op.__qualname__ = name
        obj = ds
        parts = name.split('.')
        for part in parts[:-1]:
            if not hasattr(obj, part):
                setattr(obj, part, SimpleNamespace())
            obj = getattr(obj, part)
        setattr(obj, parts[-1], op)
    return ds

def build_example_library(batch, output, *, package='dask_rs_generated'):
    """全量校验后原子发布新目录，含源包、清单和 wheel。"""
    if not package.isidentifier() or keyword.iskeyword(package) or package.startswith('_'):
        raise ValueError('接口包名须为公开 Python 标识符')
    exports, deps = _prepare(batch)
    wrap_examples(batch)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('请使用新的接口库输出目录')
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.interfaces-', dir=output.parent))
    try:
        pkg = work / package
        pkg.mkdir()
        manifest = {'package': package, 'format_version': 1, 'dependencies': deps, 'interfaces': []}
        root = {}
        for i, (name, (cfg, src)) in enumerate(exports.items()):
            (pkg / f'config_{i}.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf8')
            (pkg / f'example_{i}.py').write_text(src, encoding='utf8')
            manifest['interfaces'].append(dict(export=name, config=f'config_{i}.json', example=f'example_{i}.py', example_sha256=hashlib.sha256(src.encode()).hexdigest()))
            tree = root
            for part in name.split('.')[:-1]:
                tree = tree.setdefault(part, {})
            tree[name.split('.')[-1]] = i

        def emit(tree, path, level):
            path.mkdir(exist_ok=True)
            lines = ['# 由 Dask-RS 声明与原生示例生成', 'from pathlib import Path', 'from dask_rs import wrap_from_example']
            for name, item in tree.items():
                if isinstance(item, dict):
                    lines.append(f'from . import {name}')
                    emit(item, path / name, level + 1)
                else:
                    dots = '.parent' * level
                    lines.extend([f'_base = Path(__file__).parent{dots}', f"{name} = wrap_from_example(_base / 'config_{item}.json', _base / 'example_{item}.py')"])
            (path / '__init__.py').write_text('\n'.join(lines) + '\n', encoding='utf8')
        emit(root, pkg, 0)
        (work / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
        req = '\n'.join((k + '==' + v for k, v in sorted(deps.items()))) + '\n'
        (work / 'requirements.txt').write_text(req, encoding='utf8')
        dist = package + '-0.1.0.dist-info'
        files = {p.relative_to(work).as_posix(): p.read_bytes() for p in pkg.rglob('*') if p.is_file()}
        files[dist + '/METADATA'] = ('Metadata-Version: 2.1\nName: ' + package + '\nVersion: 0.1.0\nRequires-Dist: dask-rs==' + CORE_VERSION + '\n' + ''.join((f'Requires-Dist: {k}=={v}\n' for k, v in sorted(deps.items()))) + '\n').encode()
        files[dist + '/WHEEL'] = b'Wheel-Version: 1.0\nGenerator: Dask-RS\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
        lines = io.StringIO()
        writer = csv.writer(lines, lineterminator='\n')
        for n, b in files.items():
            writer.writerow([n, 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode(), len(b)])
        writer.writerow([dist + '/RECORD', '', ''])
        files[dist + '/RECORD'] = lines.getvalue().encode()
        with ZipFile(work / (package + '-0.1.0-py3-none-any.whl'), 'w', ZIP_DEFLATED) as z:
            for n, b in files.items():
                z.writestr(n, b)
        os.rename(work, output)
    finally:
        if work.exists():
            shutil.rmtree(work)
    return output

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'build'])
    p.add_argument('batch', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--package', default='dask_rs_generated')
    opts = p.parse_args()
    if opts.action == 'prepare':
        _, deps = _prepare(opts.batch, check=False)
        subprocess.run([sys.executable, '-m', 'pip', 'install', *[k + '==' + v for k, v in sorted(deps.items())]], check=True)
        distribution_map.cache_clear()
        _prepare(opts.batch)
    else:
        if opts.output is None:
            p.error('build 需要 --output')
        print(build_example_library(opts.batch, opts.output, package=opts.package))
if __name__ == '__main__':
    main()
