import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_metric import plane

from bench.compare import tessellate, window
from bench.data import check, manifest
from bench.retention import errors
from bench.scan import Scan, scans
from papyrus_flatten import drift, evaluate, flatten, grid, resample


class Protocol(unittest.TestCase):
    def test_mesh_and_scan_lists(self):
        rows = manifest()
        ids = {r["id"] for r in rows}
        self.assertEqual(len(ids), 31)
        self.assertEqual(sum(r["group"] == "additional" for r in rows), 14)
        self.assertEqual(
            sum(a["bytes"] for r in rows for a in r["files"].values()), 53530650
        )
        cases = scans()
        self.assertEqual(len(cases), 4)
        self.assertEqual(sum(len(r["chunks"]) for r in cases), 839)
        self.assertTrue(all(r["id"] in ids for r in cases))

    def test_fixed_windows(self):
        p = plane(71, 231)
        self.assertEqual(window(p), (0, 71, 0, 231))
        p = plane(480, 512)
        self.assertEqual(window(p), (120, 360, 136, 376))
        p[240:, 260:] = -1
        a, b, c, d = window(p)
        self.assertTrue(grid.vertices(p[a:b, c:d]).all())

    def test_tessellation(self):
        p = plane()
        p[3, 5] = -1
        p[:, 8] = -1
        v, f, rc = tessellate(p, 2)
        self.assertEqual(len(f), evaluate(p, 2)["triangles"])
        np.testing.assert_array_equal(v, p[tuple(rc.T)] / 2)
        tris = rc[f]
        self.assertTrue((np.linalg.det(tris[:, 1:] - tris[:, :1]) > 0).all())

    def test_verify_before_use(self):
        digest = hashlib.sha256(b"abc").hexdigest()
        spec = {"bytes": 3, "sha256": digest}
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "bytes"
            path.write_bytes(b"abc")
            check(path, spec)
            for bad in (b"abc123", b"abd"):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    check(path, spec)

    def test_xyz_sample_and_chunk_transition(self):
        scan = Scan.__new__(Scan)
        scan.first = np.array([5, 8, 3])
        scan.lookup = np.array([[[0, 1]]])
        scan.data = np.zeros((2, 128, 128, 128), dtype="u1")
        scan.data[0, 12, 19, 127] = 80
        scan.data[1, 12, 19, 0] = 240
        xyz = np.array([[3 * 128 + 127.25, 8 * 128 + 19, 5 * 128 + 12]])
        self.assertEqual(float(scan.sample(xyz)[0]), 120.0)
        scan.lookup[0, 0, 1] = -1
        with self.assertRaises(ValueError):
            scan.sample(xyz)
        with self.assertRaises(ValueError):
            scan.sample(xyz - 1000)

    def test_centroids_below_overlay(self):
        p = plane()
        p[..., 2] += np.sin(p[..., 0]) + np.cos(p[..., 1])
        out = resample(p, flatten(p, 1), 0.61)
        values = errors(p, out)
        bounds = drift(p, out)
        self.assertTrue((values <= bounds[np.isfinite(bounds)] + 1.0e-9).all())

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is optional")
    def test_section(self):
        from bench.render import cross_section

        p = plane(10, 12)
        p[..., 2] += p[..., 1]
        edges = cross_section(p, 53.25)
        self.assertTrue((np.abs(edges[..., 1] - 3.25) < 1e-7).all())
        self.assertAlmostEqual(
            np.linalg.norm(edges[:, 1] - edges[:, 0], axis=-1).sum(), 11
        )
        self.assertEqual(len(cross_section(p, 66)), 0)

    @unittest.skipUnless(importlib.util.find_spec("igl"), "libigl is optional")
    def test_slim_plane(self):
        from bench.compare import slim

        p = plane(14, 19)
        trajectory = list(slim(p, 1))
        self.assertEqual([row[0] for row in trajectory], [1, 10])
        self.assertLess(evaluate(p, 1, trajectory[-1][1])["p99"], 1.0e-5)
        self.assertGreater(trajectory[-1][2], trajectory[0][2])
