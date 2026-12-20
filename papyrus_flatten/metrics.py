"""Distortion on a fixed set of original triangles, also usable for other UV maps."""

from __future__ import annotations

import numpy as np

from . import grid


def evaluate(points, step, uv=None):
    """Compare lengths in physical space with lengths in the supplied UV plane.

    UV coordinates must use the declared step. Degenerate faces in the source
    or target are retained in the failure counts and assigned infinite error.
    """
    p = np.asarray(points, dtype=np.float64)
    valid = grid.vertices(p)
    use = grid.triangles(valid)
    if not use.any():
        raise ValueError("No source triangles")
    clean = np.where(valid[..., None], p, 0)
    a, c, d = (m[use] for m in grid.metric(clean, step))
    if uv is None:
        uv = grid.lattice(valid.shape)
    uv = np.asarray(uv, dtype=np.float64)
    if uv.shape != p.shape[:2] + (2,):
        raise ValueError("Need a row and column for each source vertex")
    uy, ux = (z[use] for z in grid.gradients(uv[..., 0]))
    vy, vx = (z[use] for z in grid.gradients(uv[..., 1]))
    determinant = uy * vx - ux * vy
    if not np.isfinite(determinant).all():
        raise ValueError("Unmapped point in an evaluated triangle")
    v2, w2, vw = uy**2 + vy**2, ux**2 + vx**2, uy * ux + vy * vx
    # Eigenvalues of the pullback metric relative to the planar metric.
    area = np.sqrt(np.maximum(0.0, a * d - c * c))
    degenerate = (area <= 1.0e-12) | (np.abs(determinant) <= 1.0e-12)
    denom = np.maximum(1.0e-24, determinant**2)
    trace = (a * w2 + d * v2 - 2 * c * vw) / denom
    disc = np.sqrt(np.maximum(0.0, trace**2 - 4 * area**2 / denom))
    hi = np.sqrt(np.maximum(0.0, 0.5 * (trace + disc)))
    lo = area / np.maximum(1.0e-12, np.abs(determinant) * hi)
    err = np.maximum(hi - 1, 1 - lo)
    ratio = np.maximum(hi, 1 / np.maximum(1.0e-12, lo))
    err[degenerate] = np.inf
    ratio[degenerate] = np.inf

    def quantile(data, level):
        # Keep failed triangles in the denominator, serialize infinite results as null.
        if np.isfinite(data).all():
            return float(np.quantile(data, level))
        x = np.sort(data)
        f = (len(data) - 1) * level
        bot, top = int(np.floor(f)), int(np.ceil(f))
        if not np.isfinite(x[top]):
            return None
        return float(x[bot] + (f - bot) * (x[top] - x[bot]))

    return {
        "triangles": len(err),
        "negative_orientation": int((determinant < 0).sum()),
        "degenerate": int(degenerate.sum()),
        "physical_area_voxel2": float(area.sum() * 0.5 * step**2),
        "planar_area_voxel2": float(np.abs(determinant).sum() * 0.5 * step**2),
        "p50": quantile(err, 0.5),
        "p95": quantile(err, 0.95),
        "p99": quantile(err, 0.99),
        "p95_bidirectional": quantile(ratio - 1.0, 0.95),
        "fraction_above_10pct": float((err > 0.1).mean()),
        "fraction_above_30pct": float((err > 0.3).mean()),
    }
