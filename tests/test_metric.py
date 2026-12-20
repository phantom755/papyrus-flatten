import unittest

import numpy as np

from papyrus_flatten import evaluate, flatten, grid
from papyrus_flatten.solve import FLOOR, Poisson, _project


def plane(h=12, w=17):
    y, x = np.indices((h, w), dtype=float)
    return np.stack((x, y, 50 + np.zeros_like(y)), -1)


class Tests(unittest.TestCase):
    def test_identity(self):
        p = plane().astype("u2")
        layout = flatten(p, 1)
        np.testing.assert_allclose(layout.uv, grid.lattice(p.shape[:2]), atol=1e-7)
        self.assertEqual(evaluate(p, 1, layout.uv)["p99"], 0.0)
        self.assertEqual(grid.metric(p, 1)[1].max(), 0.0)
        self.assertEqual(layout.limited_faces, 0)

    def test_affine_stretch_and_shear(self):
        # The positive square root is constant. One pass is sufficient.
        y, x = np.indices((21, 16), dtype="d")
        p = np.stack((1.42 * x + 0.36 * y, 0.68 * y, 70 - 0.1 * x), -1)
        for n in (1, 4, 16):
            uv = flatten(p, 1, iterations=n).uv
            self.assertLess(evaluate(p, 1, uv)["p99"], 1e-5)
        self.assertGreater(evaluate(p, 1)["p95"], 0.4)

    def test_integrable_winding(self):
        y, x = np.indices((29, 50))
        theta = 0.05 * x + 0.012 * np.sin(x / 4)
        p = np.stack(
            [20 * np.cos(theta), y + 0.25 * np.sin(y), 200 + 20 * np.sin(theta)], 2
        )
        out = flatten(p, 1)
        self.assertLess(evaluate(p, 1, out.uv)["p95"], 0.00002)
        self.assertGreater(evaluate(p, 1)["p95"], 0.1)

    def test_translation_rotation_and_units(self):
        p = plane() * 2
        p[..., 2] += np.sin(p[..., 1] / 4) + np.cos(p[..., 0] / 3)
        base = flatten(p, 2)
        q = 3 * p[..., [1, 2, 0]] + 1_000_000
        np.testing.assert_allclose(flatten(q, 6).uv, base.uv, atol=1e-5)

    def test_poisson_zero_mode_and_edge_weights(self):
        rng = np.random.default_rng(817)
        for shape in ((2, 2), (2, 37), (18, 19), (33, 17)):
            f = rng.normal(size=shape).astype("f")
            solver = Poisson(shape, 1)
            target = grid.gradients(f)
            for first, last in [(True, None), (False, f)]:
                g = solver.fit(*target, first=first, last=last)
                np.testing.assert_allclose(g, f - f.mean(), atol=1e-5)
            self.assertAlmostEqual(float(g.mean()), 0, places=5)

    def test_gradient_coordinates(self):
        y, x = np.indices((3, 4))
        uy, ux = grid.gradients(7 * y - 4 * x)
        self.assertEqual(uy.shape, (2, 2, 3))
        self.assertTrue((uy == 7).all() and (ux == -4).all())

    def test_only_one_triangle(self):
        for corner in [(0, 0), (1, 1)]:
            p = plane(2, 2)
            p[corner] = np.nan
            for n in (1, 3, 16):
                out = flatten(p, 1, n)
                stat = evaluate(p, 1, out.uv)
                self.assertEqual(stat["triangles"], 1)
                self.assertAlmostEqual(stat["physical_area_voxel2"], 0.5)

    def test_disconnected_and_isolated(self):
        p = plane(11, 14)
        p[:, 4:10] = -1
        p[2, 6] = [10, 100, 1]
        p[4, 2, 0] = np.nan
        p[7, 11, 2] = 0
        out = flatten(p, 1)
        self.assertTrue(np.isfinite(out.uv).all())
        self.assertAlmostEqual(out.after_margin, 1)
        self.assertEqual(evaluate(p, 1)["triangles"], 108)

    def test_certified_pairs(self):
        rng = np.random.default_rng(672)
        p = plane()
        p += rng.normal(size=p.shape) * 0.35
        p[4:6, 7:11] = -1
        p[8, 8] += 25
        layout = flatten(p, 1)
        self.assertGreaterEqual(layout.after_margin, FLOOR)
        self.assertGreater(layout.limited_faces, 0)
        src = grid.lattice(p.shape[:2]).reshape(-1, 2)
        dst = layout.uv.reshape(-1, 2)
        d = src[None] - src[:, None]
        e = dst[None] - dst[:, None]
        self.assertTrue(
            ((d * e).sum(-1) + 1e-10 >= layout.after_margin * (d * d).sum(-1)).all()
        )

    def test_blend_bound_on_reversed_map(self):
        u, v = np.indices((8, 11), dtype="f")
        u *= -3
        v *= -2
        initial, iterations, factor = _project(Poisson(u.shape, 1), u, v, rounds=0)
        self.assertEqual(initial, -2)
        self.assertEqual(iterations, 0)
        self.assertTrue(0 < factor < 1)
        uv = grid.lattice(u.shape) + factor * np.stack([u, v], -1)
        self.assertGreaterEqual(grid.margin(uv), FLOOR)

    def test_projection_local_correction(self):
        u, v = np.zeros((2, 23, 25), "f")
        u[9, 10] = -3
        initial, k, factor = _project(Poisson(u.shape, 1), u, v)
        self.assertLess(initial, 0)
        self.assertGreater(k, 0)
        self.assertGreaterEqual(
            grid.margin(grid.lattice(u.shape) + factor * np.stack([u, v], -1)), FLOOR
        )

    def test_metric_via_direct_svd(self):
        rng = np.random.default_rng(39)
        p = plane(11, 10)
        p += rng.normal(size=p.shape) * 0.12
        uv = grid.lattice(p.shape[:2]) + rng.normal(size=p.shape[:2] + (2,)) * 0.1
        stat = evaluate(p, 1, uv)
        err = []
        for y in range(10):
            for x in range(9):
                for i, j, k in [
                    ((y, x), (y + 1, x), (y, x + 1)),
                    ((y + 1, x + 1), (y, x + 1), (y + 1, x)),
                ]:
                    xyz = np.stack([p[j] - p[i], p[k] - p[i]], 1)
                    J = np.stack([uv[j] - uv[i], uv[k] - uv[i]], 1)
                    singular = np.linalg.svd(xyz @ np.linalg.inv(J), compute_uv=False)
                    err.append(abs(singular - 1).max())
        self.assertAlmostEqual(stat["p95"], np.quantile(err, 0.95), places=10)

    def test_failures_preserved(self):
        p = plane(3, 4)
        uv = grid.lattice((3, 4))
        self.assertEqual(evaluate(p, 1, uv[..., ::-1])["negative_orientation"], 12)
        stat = evaluate(p, 1, uv * 0)
        self.assertEqual(stat["degenerate"], 12)
        self.assertIsNone(stat["p95"])
        self.assertEqual(stat["fraction_above_30pct"], 1)
        p[0, 0] = p[1, 0]
        self.assertEqual(evaluate(p, 1)["degenerate"], 1)

    def test_incompatible_map(self):
        p = plane()
        for uv in (p, p[..., 0], p[..., :2] * np.nan):
            with self.assertRaises(ValueError):
                evaluate(p, 1, uv)

    def test_bad_inputs(self):
        p = plane()
        for bad in (p[:1], p[..., 0], p[..., :2], np.zeros_like(p), p.astype(complex)):
            with self.assertRaises(ValueError):
                flatten(bad, 1)
        for g in (0, -1, np.inf, np.nan, 0.05, 50):
            with self.assertRaises(ValueError):
                flatten(p, g)
        for options in ({"workers": 0}, {"iterations": 0}, {"iterations": 2.5}):
            with self.assertRaises(ValueError):
                flatten(p, 1, **options)
