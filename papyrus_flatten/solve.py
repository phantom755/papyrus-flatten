"""Local metric fitting with a rectangular cosine transform and a global injectivity check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import distance_transform_edt

from . import grid

# The floor applies to the symmetric part of the Jacobian, in normalized units.
FLOOR = 0.03
GOAL = 0.18


@dataclass(frozen=True)
class Layout:
    uv: np.ndarray
    step: float
    iterations: int
    before_margin: float
    after_margin: float
    corrections: int
    displacement_fraction: float
    limited_faces: int


class Poisson:
    """Invert the full rectangular graph Laplacian on the zero-mean subspace."""

    def __init__(self, shape, workers):
        def values(n):
            return 4 * np.sin(0.5 * np.pi * np.arange(n, dtype="f") / n) ** 2

        spectrum = values(shape[0])[:, None] + values(shape[1])[None, :]
        spectrum[0, 0] = 1
        self.inverse = 0.5 / spectrum
        self.inverse[0, 0] = 0
        self.workers = workers

    def fit(self, y, x, first=False, last=None):
        # Signed incidence transpose. Each edge has two contributions. At an
        # exterior edge mirror the sole face on initialization. Later, use the
        # previous edge as a proximal term. For a correction it is zero.
        rhs = np.zeros_like(self.inverse)
        rhs[:-1, :-1] -= y[0] + x[0]
        rhs[1:, :-1] += y[0] - x[1]
        rhs[:-1, 1:] += x[0] - y[1]
        rhs[1:, 1:] += x[1] + y[1]
        if first or last is not None:
            for j, k in ((0, 0), (-1, 1)):
                dy = y[k, :, j] if first else np.diff(last[:, j])
                dx = x[k, j] if first else np.diff(last[j])
                rhs[:-1, j] -= dy
                rhs[1:, j] += dy
                rhs[j, :-1] -= dx
                rhs[j, 1:] += dx
        t = dctn(rhs, norm="ortho", workers=self.workers)
        t *= self.inverse
        return idctn(t, norm="ortho", workers=self.workers)


def _stretch(p, use, step):
    """Compute sqrt(G) from trace and determinant, with robust length limits."""
    yy, yx, xx = grid.metric(p, step)
    det = np.sqrt(np.maximum(0.0, yy * xx - yx**2))
    den = np.sqrt(np.maximum(1.0e-12, yy + xx + 2 * det))
    a, b, d = (yy + det) / den, yx / den, (xx + det) / den
    diff = np.hypot(a - d, 2 * b)
    lo = 0.5 * (a + d - diff)
    hi = 0.5 * (a + d + diff)
    typical = float(np.median((lo[use] + hi[use]) * 0.5))
    if not 0.37 <= typical <= 2.7:
        raise ValueError(
            "Grid spacing is inconsistent with XYZ. Check the reciprocal scale or specify --input-step."
        )
    if not np.isfinite(hi[use]).all():
        raise ValueError("Nonfinite length in a supported face")
    app = (lo < 0.18) | (hi > 3.0)
    count = int(np.count_nonzero(app & use))
    # Bound the influence of a local tear or near-coincident samples.
    left = np.clip(lo, 0.18, 3.0)
    right = np.clip(hi, 0.18, 3.0)
    q = (right - left) / np.maximum(diff, 1.0e-7)
    new = (
        0.5 * (left + right + q * (a - d)),
        q * b,
        0.5 * (left + right - q * (a - d)),
    )
    # Extend only the initialization of the planar map. The point data are
    # never filled. A missing triangle will never receive a surface sample.
    for j in range(2):
        missing = ~use[j]
        if missing.all():
            for field, value in zip(new, (1.0, 0.0, 1.0), strict=True):
                field[j].fill(value)
        elif missing.any():
            nearest = distance_transform_edt(
                missing, return_distances=False, return_indices=True
            )
            ix = tuple(nearest[:, missing])
            for field in new:
                field[j, missing] = field[j][ix]
    return *new, count


def _fit_map(solver, a, b, d, valid, steps):
    # Positive polar factor at each triangle, found via a two-number rotation.
    c = np.ones_like(a)
    s = np.zeros_like(a)
    u = v = None
    old = None
    missing = ~valid
    for i in range(steps):
        targets = (c * a - s * b - 1, c * b - s * d, s * a + c * b, s * b + c * d - 1)
        if i and missing.any():
            for gradient, prior in zip(targets, old, strict=True):
                gradient[missing] = prior[missing]
        u = solver.fit(*targets[:2], first=(i == 0), last=u)
        v = solver.fit(*targets[2:], first=(i == 0), last=v)
        if i + 1 == steps:
            break
        uy, ux = grid.gradients(u)
        vy, vx = grid.gradients(v)
        old = uy, ux, vy, vx
        r = (1 + uy) * a + ux * b + vy * b + (1 + vx) * d
        t = vy * a + (vx - uy) * b - ux * d
        norm = np.maximum(np.sqrt(r * r + t * t), 1.0e-7)
        c, s = r / norm, t / norm
    return u, v


def _relative(solver, u, v, a, b, d, valid, steps):
    """Weight the last fits toward compressed parts and short directions."""
    gap = np.hypot(a - d, 2 * b)
    lo = np.maximum(0.001, 0.5 * (a + d - gap))
    hi = np.maximum(0.001, 0.5 * (a + d + gap))
    # Use inverse root area, with a mild anisotropy correction. Spectral
    # weights bounded below two keep the projected residual step conservative.
    k = (hi / lo) ** 0.25
    area_weight = 1 / np.sqrt(hi * lo)
    high = np.clip(area_weight * k, 0.2, 1.75)
    low = np.clip(area_weight / k, 0.2, 1.75)
    t = (low - high) / np.maximum(gap, 1.0e-7)
    p = 0.5 * (high + low + t * (a - d))
    q = t * b
    r = 0.5 * (high + low - t * (a - d))
    p[~valid] = q[~valid] = r[~valid] = 0
    # W and the stretch S have shared eigenvectors, so W*S is symmetric.
    yy, yx, xx = p * a + q * b, p * b + q * d, q * b + r * d
    del gap, hi, lo, k, area_weight, low, high, t
    for _ in range(steps):
        uy, ux = grid.gradients(u)
        vy, vx = grid.gradients(v)
        uy += 1
        vx += 1
        c = uy * yy + (ux + vy) * yx + vx * xx
        s = vy * yy + (vx - uy) * yx - ux * xx
        length = np.maximum(1.0e-7, np.sqrt(c * c + s * s))
        c /= length
        s /= length
        e = c * a - s * b - uy
        f = c * b - s * d - ux
        u += solver.fit(e * p + f * q, e * q + f * r)
        e = s * a + c * b - vy
        f = s * b + c * d - vx
        v += solver.fit(e * p + f * q, e * q + f * r)


def _project(solver, u, v, rounds=12):
    """Lift low eigenvalues locally, then project corrections onto gradients."""
    for i in range(rounds + 1):
        a, b = grid.gradients(u)
        c, d = grid.gradients(v)
        m = (a + d) * 0.5 + 1
        h, t = (a - d) * 0.5, (b + c) * 0.5
        z = np.sqrt(h * h + t * t)
        low = m - z
        smallest = float(low.min())
        if not np.isfinite(smallest):
            raise ArithmeticError("Nonfinite map")
        if i == 0:
            initial = smallest
        if smallest >= FLOOR + 0.005 or i == rounds:
            break
        lower = np.maximum(0.0, GOAL - low)
        upper = np.maximum(0.0, GOAL - m - z)
        mid = 0.5 * (lower + upper)
        q = 0.5 * (upper - lower) / np.maximum(z, 1.0e-7)
        u += 1.65 * solver.fit(mid + q * h, q * t)
        v += 1.65 * solver.fit(q * t, mid - q * h)
    # If a severe region survived the iterations, blend this displacement
    # toward identity. This gives a closed-form bound on every eigenvalue.
    factor = min(1.0, (1.0 - FLOOR - 0.002) / max(1.0e-8, 1.0 - smallest))
    return initial, i, factor


def flatten(points, step, iterations=16, workers=1):
    """Compute source-node UV coordinates in units of the nominal grid step.

    The array is XYZ, its last dimension has length three, and UV entries are
    row then column. An invalid point has Z <= 0 or a nonfinite coordinate.
    """
    valid = grid.vertices(points)
    used = grid.triangles(valid)
    if not used.any():
        raise ValueError("No complete source triangle")
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("Expected a positive iteration count")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("Expected a positive worker count")
    x = grid.centered(points, valid)
    solver = Poisson(valid.shape, workers)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        a, b, d, limited = _stretch(x, used, step)
        final_passes = min(iterations // 2, 6)
        u, v = _fit_map(solver, a, b, d, used, iterations - final_passes)
        if final_passes:
            _relative(solver, u, v, a, b, d, used, final_passes)
        del a, b, d
        initial, count, factor = _project(solver, u, v)
        uv = grid.lattice(valid.shape)
        uv[..., 0] += factor * u
        uv[..., 1] += factor * v
        final = grid.margin(uv)
        if not np.isfinite(final) or final < FLOOR:
            raise ArithmeticError("The output failed the whole-grid monotonicity check")
    return Layout(uv, float(step), iterations, initial, final, count, factor, limited)
