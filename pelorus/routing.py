"""Shortest safe distance over a grid: used by the reward (true depths) and by the navigators (chart)."""

import heapq

import numpy as np

_STEPS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, 2**0.5), (-1, 1, 2**0.5), (1, -1, 2**0.5), (1, 1, 2**0.5)]


def grow(mask, cells=1):
    """A boolean mask grown by `cells` in all eight directions."""
    out = mask.copy()
    for _ in range(cells):
        p = np.pad(out, 1)
        out = np.zeros_like(out)
        for di in (0, 1, 2):
            for dj in (0, 1, 2):
                out |= p[di:di + mask.shape[0], dj:dj + mask.shape[1]]
    return out


def distance_field(free, goal, cell, cost=None):
    """Dijkstra from `goal` = (row, col) over the `free` cells of a grid with `cell` metre spacing.

    Returns (distance [m], parent), both shaped like `free`. `parent` holds the flat index of the next
    cell towards the goal. Cells that cannot be reached hold inf and -1. `cost` multiplies the
    distance walked in each cell (so the route can prefer open water).
    """
    rows, cols = free.shape
    dist = np.full(rows * cols, np.inf)
    parent = np.full(rows * cols, -1, dtype=np.int64)
    ok = free.ravel().tolist()
    weight = (np.ones(rows * cols) if cost is None else np.asarray(cost, float).ravel()).tolist()
    best = [float("inf")] * (rows * cols)
    start = goal[0] * cols + goal[1]
    if not ok[start]:
        return dist.reshape(free.shape), parent.reshape(free.shape)
    best[start], parent[start] = 0.0, start
    heap = [(0.0, start)]
    while heap:
        d, k = heapq.heappop(heap)
        if d > best[k]:
            continue
        i, j = divmod(k, cols)
        for di, dj, step in _STEPS:
            a, b = i + di, j + dj
            if 0 <= a < rows and 0 <= b < cols:
                m = a * cols + b
                if ok[m]:
                    nd = d + step * cell * 0.5 * (weight[k] + weight[m])
                    if nd < best[m]:
                        best[m] = nd
                        parent[m] = k
                        heapq.heappush(heap, (nd, m))
    dist[:] = best
    return dist.reshape(free.shape), parent.reshape(free.shape)


def fill(dist, parent, cell):
    """Extend a distance field into the cells it could not reach, so every cell has a finite value."""
    dist, parent = dist.copy(), parent.copy()
    if not np.isfinite(dist).any():
        raise ValueError("nothing in the grid can reach the goal")
    rows, cols = dist.shape
    index = np.arange(rows * cols).reshape(rows, cols)
    while not np.isfinite(dist).all():
        d = np.pad(dist, 1, constant_values=np.inf)
        k = np.pad(index, 1, constant_values=-1)
        best, via = np.full_like(dist, np.inf), np.full_like(parent, -1)
        for di, dj, step in _STEPS:
            sl = (slice(1 + di, 1 + di + rows), slice(1 + dj, 1 + dj + cols))
            cand = d[sl] + step * cell
            better = cand < best
            best[better], via[better] = cand[better], k[sl][better]
        new = ~np.isfinite(dist) & np.isfinite(best)
        dist[new], parent[new] = best[new], via[new]
    return dist, parent
