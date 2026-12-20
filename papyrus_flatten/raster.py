"""Inverse correspondence on the exact triangular grid, including masks and holes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import grid
from .solve import Layout

# All membership tests work in target grid units. Continuous coordinates
# are kept in float64 until after classification.
EPS = 2.0e-8
BATCH = 100_000
MAX_BATCH_PIXELS = 500_000


@dataclass(frozen=True)
class Remap:
    points: np.ndarray
    source_rc: np.ndarray
    uv: np.ndarray
    output_step: float
    origin: tuple[int, int]
    removed: int


def _candidates(low, high, limit=MAX_BATCH_PIXELS):
    """Enumerate integer points in many small boxes without a dense face matrix."""
    width = np.maximum(0, high - low + 1)
    area = width[:, 0] * width[:, 1]
    offset = np.cumsum(area, dtype=np.int64)
    if len(offset) == 0 or not offset[-1]:
        return
    first = 0
    start = 0
    while start < offset[-1]:
        stop = int(min(offset[-1], start + limit))
        end = int(np.searchsorted(offset, stop, side="left")) + 1
        sizes = area[first:end].copy()
        sizes[0] -= start - (offset[first - 1] if first else 0)
        sizes[-1] -= offset[end - 1] - stop
        ids = np.repeat(np.arange(first, end, dtype=np.int64), sizes)
        jump = np.arange(start, stop) - (offset[ids] - area[ids])
        y = low[ids, 0] + jump // width[ids, 1]
        x = low[ids, 1] + jump % width[ids, 1]
        yield ids, y, x
        start = stop
        first = int(np.searchsorted(offset, start, side="right"))


def _source_faces(uv, triangles):
    """Yield batches of CCW triangles, each with two signed unit source edges."""
    w = uv.shape[1] - 1
    for side in range(2):
        ids = np.flatnonzero(triangles[side])
        sign = 1 - 2 * side
        for start in range(0, len(ids), BATCH):
            y, x = divmod(ids[start : start + BATCH], w)
            y += side
            x += side
            a, b, c = uv[y, x], uv[y + sign, x], uv[y, x + sign]
            yield y, x, sign, a, b, c


def _coverage(uv, triangles, shape, offset=0.0, reverse=None):
    """Rasterize source triangles at grid nodes or output-face centroids."""
    occupied = np.zeros(shape, bool)
    bound = np.asarray(shape) - 1
    for y, x, sign, a, b, c in _source_faces(uv, triangles):
        lo = np.minimum(a, np.minimum(b, c)) - offset
        hi = np.maximum(a, np.maximum(b, c)) - offset
        first = np.maximum(0, np.ceil(lo - EPS).astype(np.int64))
        last = np.minimum(bound, np.floor(hi + EPS).astype(np.int64))
        e, f = b - a, c - a
        det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        if not (det > 0).all():
            raise ValueError("Invalid planar triangle")
        for i, yy, xx in _candidates(first, last):
            h = yy + offset - a[i, 0]
            w = xx + offset - a[i, 1]
            u = (h * f[i, 1] - w * f[i, 0]) / det[i]
            v = (w * e[i, 0] - h * e[i, 1]) / det[i]
            good = (u >= -EPS) & (v >= -EPS) & (u + v <= 1 + EPS)
            row, col = yy[good], xx[good]
            occupied[row, col] = True
            if reverse is not None:
                j = i[good]
                reverse[row, col, 0] = y[j] + sign * np.clip(u[good], 0.0, 1.0)
                reverse[row, col, 1] = x[j] + sign * np.clip(v[good], 0.0, 1.0)
    return occupied


def _boundaries(uv, faces):
    """Edges incident to exactly one supported source triangle."""
    h, w = uv.shape[:2]
    y = np.zeros((h - 1, w), bool)
    y[:, :-1] ^= faces[0]
    y[:, 1:] ^= faces[1]
    x = np.zeros((h, w - 1), bool)
    x[:-1] ^= faces[0]
    x[1:] ^= faces[1]
    yield uv[:-1][y], uv[1:][y]
    yield uv[:, :-1][x], uv[:, 1:][x]
    diagonal = faces[0] ^ faces[1]
    yield uv[1:, :-1][diagonal], uv[:-1, 1:][diagonal]


def _enters(a, b, y, x, side):
    """Clip a mapped boundary segment to the open interior of one output face."""
    sign = 1 - 2 * side
    u = (a[:, 0] - y - side) * sign
    v = (a[:, 1] - x - side) * sign
    dy, dx = ((b - a) * sign).T
    left, right = np.zeros(len(u)), np.ones(len(u))
    # Interior requires all three barycentric coordinates to be positive.
    for value, rate in ((u, dy), (v, dx), (1 - u - v, -dy - dx)):
        crossing = (EPS - value) / np.where(rate == 0, 1.0, rate)
        left = np.where(rate > 0, np.maximum(left, crossing), left)
        right = np.where(rate < 0, np.minimum(right, crossing), right)
        right[(rate == 0) & (value <= EPS)] = -1
    return left < right


def _trim(uv, faces, keep):
    """Reject any new active triangle cutting across the source boundary."""
    possible = grid.triangles(keep)
    h, w = keep.shape
    reject = np.zeros_like(possible)
    for a, b in _boundaries(uv, faces):
        lo = np.maximum(0, np.floor(np.minimum(a, b)).astype(np.int64))
        hi = np.minimum([h - 2, w - 2], np.floor(np.maximum(a, b)).astype(np.int64))
        for ids, y, x in _candidates(lo, hi):
            for side in (0, 1):
                k = possible[side, y, x]
                if not k.any():
                    continue
                row, col = y[k], x[k]
                d = ids[k]
                cuts = _enters(a[d], b[d], row, col, side)
                reject[side, row[cuts], col[cuts]] = True
    # A whole triangle can also lie outside the source with only its vertices
    # on the boundary. Its centroid settles the remaining membership question.
    for j, off in enumerate((1 / 3, 2 / 3)):
        center = _coverage(uv, faces, (h - 1, w - 1), offset=off)
        reject[j] |= possible[j] & ~center
    cut = np.zeros_like(keep)
    cut[:-1, :-1] |= reject[0]
    cut[1:, 1:] |= reject[1]
    keep[cut] = False
    return int(np.count_nonzero(cut))


def _samples(points, source_rc, keep, dtype=np.float32):
    """Evaluate XYZ on contributing source triangles using their barycentric weights."""
    p = points.reshape(-1, 3)
    w = points.shape[1]
    dst = np.full(keep.shape + (3,), -1, dtype=dtype)
    ids = np.flatnonzero(keep)
    for t in range(0, len(ids), BATCH):
        ii = ids[t : t + BATCH]
        q = source_rc.reshape(-1, 2)[ii]
        y, x = np.minimum(
            np.floor(q).astype(np.int64), np.array(points.shape[:2]) - 2
        ).T
        u, v = q[:, 0] - y, q[:, 1] - x
        flipped = u + v > 1
        base = y * w + x
        weights = (
            np.abs(1 - u - v),
            np.where(flipped, 1 - v, u),
            np.where(flipped, 1 - u, v),
        )
        indexes = (np.where(flipped, base + w + 1, base), base + w, base + 1)
        # On an exact edge the other side can have missing corners. A zero
        # weight must not propagate a nonfinite value.
        out = np.zeros((len(ii), 3), np.float64)
        mass = np.zeros(len(ii), np.float64)
        for index, weight in zip(indexes, weights, strict=True):
            value = p[index]
            good = (value[:, 2] > 0) & np.isfinite(value).all(-1)
            out[good] += value[good] * weight[good, None]
            mass[good] += weight[good]
        if not (np.abs(1 - mass) < 1.0e-6).all():
            raise ArithmeticError("Inverse map crossed unsupported samples")
        dst.reshape(-1, 3)[ii] = out / mass[:, None]
    return dst


def resample(points, layout: Layout, output_step=None, max_nodes=8_000_000):
    """Transfer the triangular source patch to a new, hole-aware TIFXYZ lattice."""
    points = np.asarray(points)
    valid = grid.vertices(points)
    faces = grid.triangles(valid)
    step = layout.step if output_step is None else float(output_step)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Output step must be positive and finite")
    if not np.isfinite(layout.step) or layout.step <= 0:
        raise ValueError("Layout step must be positive and finite")
    if not isinstance(max_nodes, int) or max_nodes < 4:
        raise ValueError("Expected a grid limit of at least 4 nodes")
    uv = layout.uv
    if uv.shape != (*valid.shape, 2) or not np.isfinite(uv).all() or not faces.any():
        raise ValueError("Missing or incompatible geometry")
    if grid.margin(uv) <= 0:
        raise ValueError("The supplied layout is not strictly monotone")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        coords = uv * (layout.step / step)
        where = coords[valid]
        offset = np.floor(np.min(where, axis=0) + EPS)
        stop = np.ceil(np.max(where, axis=0) - EPS)
        n = stop - offset + 1
        if not np.isfinite(n).all() or min(n) < 2 or n[0] * n[1] > max_nodes:
            raise ValueError(
                "Invalid or excessive output size. Verify scale, output step and --max-nodes."
            )
    shape = tuple(map(int, n))
    mapped = coords - offset
    inverse = np.full((*shape, 2), -1.0, dtype=np.float64)
    keep = _coverage(mapped, faces, shape, reverse=inverse)
    removed = _trim(mapped, faces, keep)
    if not grid.triangles(keep).any():
        raise ValueError("No complete output triangle. Request a smaller output step.")
    inverse[~keep] = -1
    out = _samples(points, inverse, keep)
    return Remap(out, inverse, mapped, step, tuple(map(int, offset)), removed)
