"""Lightweight memory-budget planner for the single-node CPU path.

It is intentionally small: choose a chunk size and thread count that keep the
estimated per-task working set inside the budget, while leaving at least two
tasks per worker for parallelism.  It is not a replacement for the runtime RSS
monitor; it is the static first pass used by experiments and by callers that
want an explainable plan.
"""
from __future__ import annotations

import os
from typing import Iterable

import numpy as np


def _available_mb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:  # noqa: BLE001
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
        except Exception:  # noqa: BLE001
            return 4096.0


def _cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:  # noqa: BLE001
        return max(1, os.cpu_count() or 1)


def plan_resources(
    shape: Iterable[int],
    dtype,
    depth=(0, 0),
    *,
    budget_mb: float | None = None,
    max_workers: int | None = None,
    reserve_mb: float = 384.0,
    safety: float = 0.8,
    gamma: float = 2.0,
) -> dict:
    """Return ``{chunk, workers, peak_est_mb, budget_mb, reason}``.

    The estimate is a planning bound, not a measurement: it covers the expanded
    block, the output block, and ``gamma`` native temporary blocks.  ``reserve``
    covers interpreter/library/GDAL/Dask graph overhead.  Callers should still
    monitor RSS at runtime.
    """
    shape = tuple(int(x) for x in shape)
    if len(shape) < 2:
        raise ValueError("shape must be at least 2-D")
    h, w = shape[-2], shape[-1]
    itemsize = np.dtype(dtype).itemsize
    budget = float(budget_mb if budget_mb is not None else _available_mb())
    eff = max(64.0, budget * safety - reserve_mb)
    max_w = int(max_workers or min(8, _cpu_count()))
    max_w = max(1, min(max_w, _cpu_count()))
    if isinstance(depth, (int, np.integer)):
        dr = dc = int(depth)
    else:
        dr, dc = (int(x) for x in depth)

    candidates = [c for c in (2048, 1024, 512, 256) if c <= min(h, w)]
    if not candidates:
        candidates = [max(1, min(h, w))]

    best = None
    for chunk in candidates:
        n_chunks = ((h + chunk - 1) // chunk) * ((w + chunk - 1) // chunk)
        for workers in range(max_w, 0, -1):
            if n_chunks < workers * 2 and workers > 1:
                continue
            # expanded input + output + gamma native temporaries
            expanded = (chunk + 2 * dr) * (chunk + 2 * dc) * itemsize
            output = chunk * chunk * itemsize
            per_task_mb = (expanded * (1.0 + gamma) + output) / (1024 * 1024)
            total = workers * per_task_mb + reserve_mb
            if total <= eff:
                cand = {
                    "chunk": chunk,
                    "workers": workers,
                    "peak_est_mb": round(total, 1),
                    "budget_mb": round(budget, 1),
                    "n_chunks": n_chunks,
                    "depth": [dr, dc],
                    "reason": "fit: workers*M_task + reserve <= safety*B",
                }
                if best is None or workers > best["workers"] or (
                    workers == best["workers"] and chunk > best["chunk"]
                ):
                    best = cand
                break
    if best is not None:
        return best
    return {
        "chunk": candidates[-1],
        "workers": 1,
        "peak_est_mb": None,
        "budget_mb": round(budget, 1),
        "n_chunks": 1,
        "depth": [dr, dc],
        "reason": "budget below minimum estimated working set; reduce chunk/workers or increase B",
    }
