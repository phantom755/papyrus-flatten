import unittest
from dataclasses import replace

import numpy as np
from test_metric import plane

from papyrus_flatten import flatten, grid, resample, transfer
from papyrus_flatten.raster import _candidates, _enters


def independent_coverage(uv, mask, queries):
    # Slow oracle for small cases. Solve 2x2 systems rather than using the rasterizer.
    covered = np.zeros(len(queries), bool)
    for y in range(len(mask) - 1):
        for x in range(mask.shape[1] - 1):
            for a, b, c in (
                ((y, x), (y + 1, x), (y, x + 1)),
                ((y + 1, x + 1), (y, x + 1), (y + 1, x)),
            ):
                if mask[a] and mask[b] and mask[c]:
                    xy = np.linalg.solve(
                        np.stack([uv[b] - uv[a], uv[c] - uv[a]], 1), (queries - uv[a]).T
                    )
                    covered |= (xy.min(0) > -1e-8) & (xy.sum(0) < 1 + 1e-8)
    return covered


class RasterTests(unittest.TestCase):
    def test_box_splitting(self):
        low = np.array([[0, 1], [1, 0], [4, 4], [2, 2], [0, 0]])
        high = np.array([[-1, -1], [5, 3], [3, 4], [2, 5], [-1, 1]])
        expected = [
            (i, y, x)
            for i, ((a, b), (c, d)) in enumerate(zip(low, high, strict=True))
            for y in range(a, c + 1)
            for x in range(b, d + 1)
        ]
        for size in (1, 2, 3, 4, 5, 7, 20, 21, 22, 120):
            actual = [
                t
                for part in _candidates(low, high, size)
                for t in zip(*part, strict=True)
            ]
            self.assertEqual(expected, actual)
        self.assertEqual(list(_candidates(low[:0], high[:0])), [])

    def test_identity_hole(self):
        p = plane()
        p[6:8, 4:6] = np.nan
        layout = flatten(p, 1)
        out = resample(p, layout)
        keep = grid.vertices(p)
        self.assertTrue((out.points[~keep] == -1).all())
        np.testing.assert_equal(out.points[keep], p[keep])
        np.testing.assert_equal(out.source_rc[keep], layout.uv[keep])
        self.assertEqual(out.removed, 0)

    def test_exact_diagonal(self):
        for corner in ((0, 0), (1, 1)):
            p = plane(2, 2)
            p[corner] = np.nan
            out = resample(p, flatten(p, 1), 0.25)
            self.assertEqual(grid.vertices(out.points).sum(), 15)
            self.assertEqual(grid.triangles(grid.vertices(out.points)).sum(), 16)
            self.assertTrue(np.isfinite(out.points).all())

    def test_vertex_values_affine(self):
        p = plane()
        p[..., 0] += p[..., 1] * 0.15
        layout = flatten(p, 1)
        out = resample(p, layout, 0.5)
        ok = grid.vertices(out.points)
        expected = transfer(p, out.source_rc)
        np.testing.assert_allclose(out.points[ok], expected[ok], rtol=1e-6)
        reverse = transfer(out.uv, out.source_rc)
        np.testing.assert_allclose(reverse[ok], np.stack(np.nonzero(ok), 1), atol=1e-10)
        self.assertTrue((out.source_rc[~ok] == -1).all())

    def test_open_triangle(self):
        a = np.array(
            [[0.0, 0.0], [0.0, 1.0], [0.0, 0.5], [0.0, 0.4], [0.0, 0.1], [-0.2, 0.5]]
        )
        b = np.array(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.6], [0.1, 0.0], [0.5, -0.2]]
        )
        np.testing.assert_array_equal(
            _enters(a, b, 0, 0, 0), [False, False, True, False, True, True]
        )
        np.testing.assert_array_equal(
            _enters(a, b, 0, 0, 1), [False, False, True, False, False, False]
        )

    def test_small_hole_inside_coarse_face(self):
        p = plane(24, 24)
        p[2, 2] = -1
        out = resample(p, flatten(p, 1), 9)
        self.assertGreaterEqual(out.removed, 1)
        self.assertFalse(grid.triangles(grid.vertices(out.points))[0, 0, 0])

    def test_missing_stripe(self):
        p = plane(28, 22)
        p[:, 8] = -1
        out = resample(p, flatten(p, 1), 3)
        use = grid.triangles(grid.vertices(out.points))
        self.assertFalse(use[:, :, 2].any())
        self.assertTrue(use[:, :, 0].all())
        self.assertTrue(use[:, :, -2].all())

    def test_randomized_no_extrapolation(self):
        rng = np.random.default_rng(819)
        for factor in (0.71, 1.0, 1.53):
            p = plane(11, 14)
            p += rng.normal(size=p.shape) * 0.12
            p[2:4, 4:6] = -1
            p[7, 2:6] = -1
            p[5:9, 10] = np.nan
            out = resample(p, flatten(p, 1), factor)
            ok = grid.vertices(out.points)
            q = np.stack(np.nonzero(ok), 1)
            self.assertTrue(independent_coverage(out.uv, grid.vertices(p), q).all())
            np.testing.assert_allclose(
                transfer(out.uv, out.source_rc)[ok], q, atol=1e-6
            )
            faces = grid.triangles(ok)
            for side in range(2):
                ids = np.stack(np.nonzero(faces[side]), 1) + side
                test = np.array(
                    [(i / 8, j / 8) for i in range(9) for j in range(9 - i)]
                )
                check = ids[:, None] + (1 - 2 * side) * test
                self.assertTrue(
                    independent_coverage(
                        out.uv, grid.vertices(p), check.reshape(-1, 2)
                    ).all()
                )

    def test_unreasonable_grid(self):
        p = plane()
        layout = flatten(p, 1)
        for step in (-1.0, 0.0, np.nan, 0.0001, 1e9):
            with self.assertRaises(ValueError):
                resample(p, layout, step)
        for bad in (-3, 0, 10, 1e6):
            with self.assertRaises(ValueError):
                resample(p, layout, max_nodes=bad)
        for bad in (
            replace(layout, uv=layout.uv[::-1]),
            replace(layout, step=-1),
            replace(layout, uv=layout.uv[1:]),
            replace(layout, uv=layout.uv * np.nan),
        ):
            with self.assertRaises(ValueError):
                resample(p, bad)


class ChannelTests(unittest.TestCase):
    def test_sides(self):
        a = np.array([[10, 20], [50, 100]], dtype=np.uint16)
        rc = np.array([[0.5, 0.25], [0.75, 0.75], [1, 1], [-1, -1], [1, 0]])
        np.testing.assert_allclose(transfer(a, rc, fill=-1), [32.5, 67.5, 100, -1, 50])
        out = transfer(a, rc, mode="nearest", fill=42)
        np.testing.assert_equal(out, [50, 100, 100, 42, 50])
        self.assertEqual(out.dtype, np.uint16)

    def test_diagonal_nan(self):
        a = np.array([[np.nan, 4.0], [1.0, np.nan]])
        self.assertEqual(transfer(a, [0.5, 0.5]), 2.5)
        self.assertEqual(transfer(a, [0.0, 1.0]), 4.0)
        self.assertTrue(np.isnan(transfer(a, [0.1, 0.1])))

    def test_no_valid_samples(self):
        a = np.ones((3, 2, 4))
        for mode in ("nearest", "linear"):
            out = transfer(a, -np.ones((4, 2)), mode=mode, fill=9)
            self.assertTrue((out == 9).all())
            self.assertEqual(out.shape, (4, 4))

    def test_wrong_shapes(self):
        x = np.arange(6).reshape(2, 3)
        for rc in ([5, 1], [1, 3], [-1, 0], [1, np.nan], [1, 2, 3], 1.0):
            with self.assertRaises(ValueError):
                transfer(x, rc)
        with self.assertRaises(ValueError):
            transfer(x[0], [1, 1])
        with self.assertRaises(ValueError):
            transfer(x, [1, 1], "cubic")
