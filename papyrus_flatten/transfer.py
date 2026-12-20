"""Transfer vertex channels through a saved correspondence without mixing missing entries."""

from __future__ import annotations

import numpy as np


def transfer(values, source_rc, mode="linear", fill=0):
    """Sample an H × W or H × W × C nodal field at an array of source coordinates.

    Coordinates are row then column. A negative pair denotes an unmapped point.
    Nearest mode chooses the source vertex with largest barycentric weight and
    preserves the input dtype. Linear mode returns double precision values.
    """
    x = np.asarray(values)
    rc = np.asarray(source_rc, dtype=np.float64)
    if x.ndim not in (2, 3) or min(x.shape[:2]) < 2 or rc.ndim < 1 or rc.shape[-1] != 2:
        raise ValueError("Expected a 2D nodal field and pairs of coordinates")
    if x.dtype.kind not in "buif" or mode not in ("nearest", "linear"):
        raise ValueError("Expected numeric values and either nearest or linear mode")
    ok = (rc >= 0).all(-1)
    if (
        not np.isfinite(rc).all()
        or ((rc >= 0).any(-1) != ok).any()
        or np.any(rc[ok] > np.array(x.shape[:2]) - 1)
    ):
        raise ValueError("Coordinates outside source grid")
    result = np.full(
        rc.shape[:-1] + x.shape[2:],
        fill,
        dtype=x.dtype if mode == "nearest" else np.float64,
    )
    q = rc[ok]
    y, z = np.minimum(np.floor(q).astype(np.int64), np.array(x.shape[:2]) - 2).T
    u, v = q[:, 0] - y, q[:, 1] - z
    bottom = (u + v > 1).astype(np.int64)
    weights = np.stack(
        (np.abs(1 - u - v), np.where(bottom, 1 - v, u), np.where(bottom, 1 - u, v))
    )
    indices = ((y + bottom, z + bottom), (y + 1, z), (y, z + 1))
    if mode == "nearest":
        winner = np.argmax(weights, axis=0)
        selected = np.empty((len(q),) + x.shape[2:], dtype=x.dtype)
        for k, (yy, xx) in enumerate(indices):
            keep = winner == k
            selected[keep] = x[yy[keep], xx[keep]]
    else:
        selected = np.zeros((len(q),) + x.shape[2:], dtype=np.float64)
        for w, (yy, xx) in zip(weights, indices, strict=True):
            keep = w > 0
            factor = w[keep, None] if x.ndim == 3 else w[keep]
            selected[keep] += factor * x[yy[keep], xx[keep]]
    result[ok] = selected
    return result
