"""L4 两阶段连通域标记模板（最小实现）。

阶段一：各分块并行独立标记（scipy.ndimage.label）；
阶段二：在相邻分块的 2 像素邻接面上做联合标记，抽取跨块标签对，
        用并查集合并后按全局标签重标号。
返回与整图标记“分区等价、数量一致”的标签数组。
"""

from __future__ import annotations

from typing import Optional, Tuple

import dask.array as da
import numpy as np
import scipy.ndimage as ndi


def _label_block_np(block: np.ndarray, structure) -> np.ndarray:
    lab, _ = ndi.label(block != 0, structure=structure)
    return lab.astype(np.int32)


def _block_slices(chunks, shape):
    slices = []
    starts = []
    for ax, chs in enumerate(chunks):
        edge = 0
        ax_slices = []
        for c in chs:
            ax_slices.append(slice(edge, edge + c))
            edge += c
        slices.append(ax_slices)
    grid = []
    for i in range(len(chunks[0])):
        for j in range(len(chunks[1])):
            grid.append((slices[0][i], slices[1][j]))
    return grid


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        lo, hi = min(ra, rb), max(ra, rb)
        self.p[hi] = lo


def _face_edges(face: np.ndarray, structure, uf: _UnionFind) -> None:
    """对拼接面联合标记，把同一联合分量中的原标签连通。"""
    flab, _ = ndi.label(face != 0, structure=structure)
    for comp in range(1, flab.max() + 1):
        orig = np.unique(face[flab == comp])
        orig = orig[orig > 0]
        for k in range(len(orig) - 1):
            uf.union(orig[k], orig[k + 1])


def label_two_stage(
    x,
    structure: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """两阶段连通域标记。

    x: 2D bool 数组（numpy 或 dask，dask 时第一阶段按块并行）。
    """
    if x.ndim != 2:
        raise NotImplementedError("原型支持 2D；N-D 待扩展")
    if structure is None:
        structure = ndi.generate_binary_structure(2, 1)

    if isinstance(x, np.ndarray):
        chunks = ((x.shape[0],), (x.shape[1],))
        local_np = _label_block_np(x, structure)[None, None, :, :]
        # 简化：numpy 输入直接返回整图标记（一致性由 dask 输入路径验证）
        lab, n = ndi.label(x != 0, structure=structure)
        return lab.astype(np.int32), int(n)

    if not isinstance(x, da.Array):
        x = da.asarray(x)
    # 阶段一：分块并行独立标记
    local = x.map_blocks(_label_block_np, structure=structure,
                         dtype=np.int32, meta=np.empty((), dtype=np.int32))
    local_np = local.compute()
    h, w = x.shape
    slices = _block_slices(x.chunks, (h, w))
    ni, nj = len(x.chunks[0]), len(x.chunks[1])
    counts = np.zeros((ni, nj), dtype=np.int64)
    blocks = [[None] * nj for _ in range(ni)]
    for i in range(ni):
        for j in range(nj):
            b = local_np[slices[i * nj + j]]
            blocks[i][j] = b
            counts[i, j] = int(b.max())
    # 全局唯一标签偏移（行优先）
    offsets = np.zeros((ni, nj), dtype=np.int64)
    total = 0
    for i in range(ni):
        for j in range(nj):
            offsets[i, j] = total
            total += counts[i, j]
    glob_blocks = [[None] * nj for _ in range(ni)]
    for i in range(ni):
        for j in range(nj):
            b = blocks[i][j]
            off = int(offsets[i, j])
            g = np.where(b > 0, b + off, 0).astype(np.int32)
            glob_blocks[i][j] = g

    # 阶段二：邻接面抽取跨块标签对
    uf = _UnionFind(total + 1)
    for i in range(ni):
        for j in range(nj):
            if j + 1 < nj:  # 右邻：左右块各取 2 列拼接
                face = np.concatenate([glob_blocks[i][j][:, -2:],
                                       glob_blocks[i][j + 1][:, :2]], axis=1)
                _face_edges(face, structure, uf)
            if i + 1 < ni:  # 下邻：上下块各取 2 行拼接
                face = np.concatenate([glob_blocks[i][j][-2:, :],
                                       glob_blocks[i + 1][j][:2, :]], axis=0)
                _face_edges(face, structure, uf)

    # 8邻接还可能只通过四块交点相连，两个同排/同列接面都看不到该对角。
    for i in range(ni - 1):
        for j in range(nj - 1):
            corners = []
            if structure[2, 2]:
                corners.append((glob_blocks[i][j][-1, -1], glob_blocks[i + 1][j + 1][0, 0]))
            if structure[2, 0]:
                corners.append((glob_blocks[i][j + 1][-1, 0], glob_blocks[i + 1][j][0, -1]))
            for a, b in corners:
                if a and b:
                    uf.union(int(a), int(b))

    # 全局重标号（按最小旧标签顺序编号）
    mapping = np.zeros(total + 1, dtype=np.int32)
    next_label = 1
    for old in range(1, total + 1):
        root = uf.find(old)
        if mapping[root] == 0:
            mapping[root] = next_label
            next_label += 1
        mapping[old] = mapping[root]

    rows = []
    for i in range(ni):
        cols = []
        for j in range(nj):
            cols.append(mapping[glob_blocks[i][j]])
        rows.append(np.concatenate(cols, axis=1))
    result = np.concatenate(rows, axis=0)
    return result, next_label - 1
