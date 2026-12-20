"""Cross-check the edge enumeration against polygon clipping on small triangulations."""

import unittest

import numpy as np
from test_metric import plane

from papyrus_flatten import drift, flatten, grid, limit_drift, resample
from papyrus_flatten.drift import _prune


def faces(p, uv):
    for side, y, x in np.argwhere(grid.triangles(grid.vertices(p))):
        r, c = y + side, x + side
        sign = 1 - 2 * side
        ids = [(r, c), (r + sign, c), (r, c + sign)]
        pts = np.array([p[i] for i in ids], dtype=float)
        tri = np.array([uv[i] for i in ids])
        inv = np.linalg.inv(np.column_stack((tri, np.ones(3))))
        yield (side, y, x), tri, inv, inv @ pts


def clip(points, fn):
    poly = []
    a = points[-1]
    va = a @ fn
    for b in points:
        vb = b @ fn
        if (va >= 0) != (vb >= 0):
            poly.append(a + (b - a) * va / (va - vb))
        if vb >= 0:
            poly.append(b)
        a, va = b, vb
    return np.asarray(poly)


def oracle(p, out):
    """Enumerate all triangle pairs. Clip source by three destination halfplanes."""
    points = out.points
    sizes = points.shape[:2]
    result = np.full((2, sizes[0] - 1, sizes[1] - 1), np.nan)
    src = list(faces(p, out.uv))
    for index, b, binv, fit_b in faces(points, grid.lattice(sizes)):
        peak = 0
        for _, a, _, fit_a in src:
            if np.any(a.max(0) < b.min(0)) or np.any(a.min(0) > b.max(0)):
                continue
            poly = np.column_stack((a, np.ones(3)))
            for fn in binv.T:
                poly = clip(poly, fn)
                if not len(poly):
                    break
            if len(poly):
                peak = max(peak, np.linalg.norm(poly @ (fit_a - fit_b), axis=1).max())
        result[index] = peak
    return result


class DriftTests(unittest.TestCase):
    def test_nonplanar_oracle(self):
        rng = np.random.default_rng(917)
        for pitch in (1.24, 0.63, 1.0):
            p = plane(8, 9)
            p += rng.normal(size=p.shape) * 0.26
            p[2, 4] = -1
            p[5, 2] = -1
            layout = flatten(p, 1)
            out = resample(p, layout, pitch)
            expected = oracle(p, out)
            observed = drift(p, out)
            np.testing.assert_allclose(
                observed, expected, rtol=1e-7, atol=1e-9, equal_nan=True
            )
            reduced, info = limit_drift(p, out, 0.5)
            self.assertLessEqual(info["peak_after"], 0.5)
            self.assertLessEqual(np.nanmax(oracle(p, reduced)), 0.5 + 1e-8)
            self.assertEqual(
                info["removed_faces"],
                np.isfinite(expected).sum()
                - grid.triangles(grid.vertices(reduced.points)).sum(),
            )

    def test_vertex_and_grid_line_cases(self):
        p = plane(7, 7)
        identity = flatten(p, 1)
        p[1, 1, 2] += 8
        p[4, 2, 2] += 2
        for pitch in (1.5, 2, 3, 1 / 2):
            out = resample(p, identity, pitch)
            np.testing.assert_allclose(
                drift(p, out), oracle(p, out), atol=1e-9, equal_nan=True
            )

    def test_internal_peak(self):
        p = plane(10, 10)
        identity = flatten(p, 1)
        p[1, 1, 2] += 6
        out = resample(p, identity, 3)
        self.assertTrue(np.all(out.points[..., 2] == 50))
        self.assertEqual(drift(p, out)[0, 0, 0], 6)
        filtered, stats = limit_drift(p, out, 3)
        self.assertGreater(stats["removed_faces"], 0)
        self.assertGreaterEqual(stats["over_limit"], 1)
        self.assertAlmostEqual(stats["peak_after"], 0, places=11)
        self.assertTrue(
            (filtered.source_rc[~grid.vertices(filtered.points)] == -1).all()
        )

    def test_floor_and_no_mutation(self):
        p = plane(9, 9)
        identity = flatten(p, 1)
        p[1::2, 1::2, 2] += 10
        out = resample(p, identity, 2)
        with self.assertRaises(ValueError):
            limit_drift(p, out, 1)
        self.assertTrue(np.all(out.points[..., 2] == 50))
        with self.assertRaises(ValueError):
            drift(p[:5], out)
        for level in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                limit_drift(p, out, level)

    def test_planar_roundoff(self):
        p = plane()
        p[..., 0] = p[..., 0] * 1.122 + 5900.222
        out = resample(p, flatten(p, 1))
        stats = limit_drift(p, out, 0.001)[1]
        self.assertEqual(stats["removed_nodes"], 0)
        self.assertGreater(stats["peak_after"], 0)
        self.assertLess(stats["peak_after"], 0.00025)

    def test_cover(self):
        rng = np.random.default_rng(42)
        for rate in (0, 0.1, 0.7, 1):
            keep = rng.random((51, 59)) > 0.2
            faces = grid.triangles(keep)
            bad = faces & (rng.random(faces.shape) < rate)
            after = _prune(keep, bad)
            self.assertFalse((after & ~keep).any())
            self.assertFalse((grid.triangles(after) & bad).any())
            self.assertLessEqual(keep.sum() - after.sum(), bad.sum())
