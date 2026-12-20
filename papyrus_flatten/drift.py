"""Pointwise 3D displacement on the overlay of two piecewise-linear surfaces."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import grid
from .raster import BATCH, Remap, _samples
from .transfer import transfer


def _edges(faces):
    """Yield each supported source edge exactly once, including interior edges."""
    h, w = faces.shape[1:]
    horizontal = np.zeros((h + 1, w), bool)
    horizontal[:-1] |= faces[0]
    horizontal[1:] |= faces[1]
    vertical = np.zeros((h, w + 1), bool)
    vertical[:, :-1] |= faces[0]
    vertical[:, 1:] |= faces[1]
    for mask, dy, dx in ((horizontal, 0, 1), (vertical, 1, 0), (faces.any(0), 1, -1)):
        area = np.flatnonzero(mask)
        for start in range(0, len(area), BATCH):
            y, x = divmod(area[start : start + BATCH], mask.shape[1])
            if dx < 0:
                x += 1
            yield (y, x), (y + dy, x + dx)


def _intersections(a, b):
    """Intersect many scalar intervals with all integer grid lines, endpoints included."""
    lo = np.ceil(np.minimum(a, b)).astype(np.int64)
    hi = np.floor(np.maximum(a, b)).astype(np.int64)
    lengths = np.where(a != b, hi - lo + 1, 0)
    if not lengths.any():
        return
    end = lengths.cumsum()
    for start in range(0, int(end[-1]), BATCH * 3):
        indexes = np.arange(start, min(start + BATCH * 3, int(end[-1])))
        i = np.searchsorted(end, indexes, side="right")
        k = hi[i] + 1 + indexes - end[i]
        yield i, k, (k - a[i]) / (b[i] - a[i])


def _record(err, side, y, x, values):
    """Accumulate at an output face. Reject only the indices outside the rectangle."""
    ok = (y >= 0) & (x >= 0) & (y < err.shape[1]) & (x < err.shape[2])
    np.maximum.at(err[side], (y[ok], x[ok]), values[ok])


def _crossings(err, uv, xyz, other, first, second):
    a, b = uv[first], uv[second]
    source = xyz[first]
    step = xyz[second] - source
    delta = b - a
    for axis in (0, 1, 2):
        u, v = (a[:, axis], b[:, axis]) if axis < 2 else (a.sum(1), b.sum(1))
        for i, k, t in _intersections(u, v):
            # On a row, interpolate between horizontal neighbors. On a column
            # or anti-diagonal interpolate by the row coordinate instead.
            dim = 1 if axis == 0 else 0
            z = a[i, dim] + t * delta[i, dim]
            j = np.floor(z).astype(np.int64)
            alpha = (z - j)[:, None]
            if axis == 0:
                r, c, dy, dx = k, j, 0, 1
            elif axis == 1:
                r, c, dy, dx = j, k, 1, 0
            else:
                r, c, dy, dx = j, k - j, 1, -1
            # An intersection at a lattice vertex was already measured at
            # the output nodes. Skip only out-of-bounds edge endpoints.
            ok = (
                (r >= 0)
                & (c >= 0)
                & (r + dy < other.shape[0])
                & (c + dx >= 0)
                & (c < other.shape[1])
                & (c + dx < other.shape[1])
            )
            r, c = r[ok], c[ok]
            p = source[i[ok]] + t[ok, None] * step[i[ok]]
            q = other[r, c] + alpha[ok] * (other[r + dy, c + dx] - other[r, c])
            d = np.linalg.norm(p - q, axis=1)
            if axis == 0:
                _record(err, 0, r, c, d)
                _record(err, 1, r - 1, c, d)
            elif axis == 1:
                _record(err, 0, r, c, d)
                _record(err, 1, r, c - 1, d)
            else:
                _record(err, 0, r, c - 1, d)
                _record(err, 1, r, c - 1, d)


def _nodes(err, faces, uv, xyz, other):
    """Internal vertices of the original triangulation can be drift maxima."""
    active = np.zeros(uv.shape[:2], bool)
    active[:-1, :-1] |= faces[0]
    active[1:, 1:] |= faces[1]
    active[1:, :-1] |= faces.any(0)
    active[:-1, 1:] |= faces.any(0)
    ids = np.flatnonzero(active)
    for start in range(0, len(ids), BATCH):
        i = ids[start : start + BATCH]
        rc = uv.reshape(-1, 2)[i]
        keep = ((rc >= 0) & (rc <= np.array(other.shape[:2]) - 1)).all(1)
        rc = rc[keep]
        y, x = np.minimum(
            np.floor(rc).astype(np.int64), np.array(other.shape[:2]) - 2
        ).T
        flip = rc[:, 0] - y + rc[:, 1] - x > 1
        dst = transfer(other, rc)
        d = np.linalg.norm(xyz.reshape(-1, 3)[i[keep]] - dst, axis=1)
        np.maximum.at(err, (flip.astype(np.int64), y, x), d)


def drift(points, out: Remap):
    """Largest same-UV XYZ deviation per exported face, in native voxels.

    Assumes the supplied result was made from these points by resample().
    Inactive triangles return NaN. The maximum of the norm of an affine
    difference over each convex intersection occurs at a vertex. The three
    vertex types are output nodes, source nodes and crossed edges.
    """
    p = np.asarray(points, dtype=np.float64)
    if p.shape[:2] != out.uv.shape[:2]:
        raise ValueError("Source size differs from remap")
    src = grid.triangles(grid.vertices(p))
    valid = grid.vertices(out.points)
    dest = grid.triangles(valid)
    q = np.asarray(out.points, dtype=np.float64)
    ref = _samples(p, out.source_rc, valid, dtype=np.float64)
    gap = np.linalg.norm(q - ref, axis=-1)
    common = np.maximum(gap[1:, :-1], gap[:-1, 1:])
    err = np.stack([np.maximum(common, gap[:-1, :-1]), np.maximum(common, gap[1:, 1:])])
    del gap, ref, common
    _nodes(err, src, out.uv, p, q)
    for first, second in _edges(src):
        _crossings(err, out.uv, p, q, first, second)
    err[~dest] = np.nan
    if not np.isfinite(err[dest]).all():
        raise ArithmeticError("Nonfinite drift on a supported triangle")
    return err


def _prune(valid, bad):
    """Choose a deterministic three-color cover of triangles over tolerance."""
    keep = valid.copy()
    color = (np.arange(len(keep))[:, None] - np.arange(keep.shape[1])[None, :]) % 3
    for target in range(6, 0, -1):
        for group in range(3):
            loss = grid.triangles(keep) & bad
            if not loss.any():
                return keep
            count = np.zeros(keep.shape, dtype=np.uint8)
            count[:-1, :-1] += loss[0]
            count[1:, 1:] += loss[1]
            count[1:, :-1] += loss[0]
            count[1:, :-1] += loss[1]
            count[:-1, 1:] += loss[0]
            count[:-1, 1:] += loss[1]
            keep[(color == group) & (count >= target)] = False
    if (grid.triangles(keep) & bad).any():
        raise ArithmeticError("Drift filter incomplete")
    return keep


def limit_drift(points, out: Remap, max_drift=3.0):
    """Omit nodes until no remaining triangular face exceeds the requested bound."""
    if not np.isfinite(max_drift) or max_drift <= 0:
        raise ValueError("The drift tolerance must be positive and finite")
    err = drift(points, out)
    valid = grid.vertices(out.points)
    bad = err > max_drift
    keep = _prune(valid, bad) if bad.any() else valid
    remaining = grid.triangles(keep)
    if not remaining.any():
        raise ValueError("No face meets this tolerance. Choose a finer output step.")
    report = {
        "limit_voxels": float(max_drift),
        "peak_before": float(np.nanmax(err)),
        "p95_before": float(np.nanquantile(err, 0.95)),
        "peak_after": float(err[remaining].max()),
        "over_limit": int(bad.sum()),
        "removed_faces": int(np.isfinite(err).sum() - remaining.sum()),
        "removed_nodes": int(valid.sum() - keep.sum()),
    }
    if not bad.any():
        return out, report
    result = replace(out, points=out.points.copy(), source_rc=out.source_rc.copy())
    result.points[~keep] = -1
    result.source_rc[~keep] = -1
    return result, report
