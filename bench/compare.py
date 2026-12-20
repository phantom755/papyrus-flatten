"""Fixed support and an independent libigl SLIM reference for the comparison."""

from time import perf_counter

import numpy as np

from papyrus_flatten import grid

CAP = 175_000
SIDE = 240


def window(points):
    """Cap paired direct-solver jobs by support, with a location selected by coverage only."""
    keep = grid.vertices(points)
    h, w = keep.shape
    if keep.sum() <= CAP:
        return 0, h, 0, w
    m, n = min(h, SIDE), min(w, SIDE)
    b = np.pad(keep.astype("i"), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    counts = b[m:, n:] - b[m:, :-n] - b[:-m, n:] + b[:-m, :-n]
    r, c = np.nonzero(counts == counts.max())
    index = ((2 * r + m - h) ** 2 + (2 * c + n - w) ** 2).argmin()
    i, j = int(r[index]), int(c[index])
    return i, i + m, j, j + n


def tessellate(p, step):
    ok = grid.vertices(p)
    use = grid.triangles(ok)
    v = np.arange(ok.size).reshape(ok.shape)
    a, b, c, d = v[:-1, :-1], v[1:, :-1], v[:-1, 1:], v[1:, 1:]
    faces = np.concatenate(
        [
            np.stack([a[use[0]], b[use[0]], c[use[0]]], 1),
            np.stack([d[use[1]], c[use[1]], b[use[1]]], 1),
        ]
    )
    nodes, inv = np.unique(faces.ravel(), return_inverse=True)
    rc = np.stack(np.unravel_index(nodes, ok.shape), 1)
    return p.reshape(-1, 3)[nodes] / step, inv.reshape(-1, 3), rc


def slim(points, step):
    """Time the first and tenth iterates on one unpinned symmetric Dirichlet trajectory."""
    import igl

    tic = perf_counter()
    verts, faces, rc = tessellate(points, step)
    state = igl.slim_precompute(
        np.asfortranarray(verts, dtype="d"),
        np.asfortranarray(faces, dtype="i"),
        np.asfortranarray(rc, dtype="d"),
        igl.MappingEnergyType.SYMMETRIC_DIRICHLET,
        np.empty(0, "i"),
        np.empty((0, 2), "d", order="F"),
        0.0,
    )
    elapsed = perf_counter() - tic
    last = 0
    for total in (1, 10):
        tic = perf_counter()
        uv = igl.slim_solve(state, total - last)
        elapsed += perf_counter() - tic
        if not np.isfinite(uv).all() or uv.shape != rc.shape:
            raise ArithmeticError("Invalid map returned by libigl")
        full = np.full((*points.shape[:2], 2), np.nan, "d")
        full[tuple(rc.T)] = uv
        yield total, full, elapsed
        last = total
