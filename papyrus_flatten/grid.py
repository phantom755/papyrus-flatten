"""Grid topology and differential operators. Coordinates in index space are row, column."""

from __future__ import annotations

import numpy as np


def vertices(points):
    """A TIFXYZ point is valid only when all XYZ values are finite and Z is positive."""
    p = np.asarray(points)
    if p.ndim != 3 or p.shape[-1] != 3 or min(p.shape[:2]) < 2:
        raise ValueError("Expected an H × W × 3 XYZ lattice at least 2 × 2")
    if p.dtype.kind not in "uif":
        raise ValueError("XYZ data must be real numbers")
    return np.isfinite(p).all(-1) & (p[..., 2] > 0)


def triangles(valid):
    """Right triangles at the top left and bottom right corner of each cell."""
    shared = valid[1:, :-1] & valid[:-1, 1:]
    return np.stack((shared & valid[:-1, :-1], shared & valid[1:, 1:]))


def gradients(field):
    """One axial derivative pair per triangle of a scalar nodal field."""
    dy, dx = np.diff(field, axis=0), np.diff(field, axis=1)
    return np.stack((dy[:, :-1], dy[:, 1:])), np.stack((dx[:-1], dx[1:]))


def metric(points, step):
    """Return the entries of the 2 × 2 first fundamental form in output units."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("The output step must be finite and positive")
    points = np.asarray(points)
    if points.dtype.kind != "f":
        points = points.astype(np.float64)
    yy = xx = yx = 0.0
    for axis in range(3):
        y, x = gradients(points[..., axis])
        y /= step
        x /= step
        yy = yy + y * y
        xx = xx + x * x
        yx = yx + y * x
    return yy, yx, xx


def lattice(shape):
    return np.stack(np.indices(shape, dtype=np.float64), axis=2)


def margin(uv):
    """Minimum eigenvalue of the symmetric Jacobian over the entire rectangle."""
    uy, ux = gradients(uv[..., 0])
    vy, vx = gradients(uv[..., 1])
    return float(0.5 * np.min(uy + vx - np.hypot(uy - vx, ux + vy)))


def centered(points, valid):
    """Remove large coordinate offsets before the single-precision iterations."""
    p = np.asarray(points, np.float64)
    offset = p[tuple(np.unravel_index(valid.argmax(), valid.shape))]
    out = np.where(valid[..., None], p - offset, 0.0).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Points exceed working precision")
    return out
