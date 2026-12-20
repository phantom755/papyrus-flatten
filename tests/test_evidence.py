import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
from test_metric import plane

from papyrus_flatten import (
    evidence,
    export,
    flatten,
    grid,
    read,
    resample,
    screen,
    volume_sampler,
)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.p = plane(8, 10) * 10 + [13.0, 25.0, 30.0]
        self.out = resample(self.p, flatten(self.p, 10))
        self.origin = (525, 20, 8)
        self.block = np.full((11, 81, 102), 150, "u1")
        self.block[:, 12:48, 33:38] = 12
        self.block[:, 52:58, 83:88] = 12

    def test_point_sampler(self):
        z, y, x = np.indices((9, 13, 14))
        sample = volume_sampler((z * 10 + y * 2 + x).astype("u1"), (11, 8, 2))
        actual = sample(np.array([[2.0, 8.0, 11.0], [4.5, 9.0, 12.5]]))
        np.testing.assert_allclose(actual, [0, 19.5])
        for bad in ((0, 0, -2), (1, 0, 0), (100, 0, 100)):
            with self.assertRaises(ValueError):
                sample(np.array([bad]))
        with self.assertRaises(ValueError):
            volume_sampler(self.block.astype("f"))

    def test_remove_cluster_only(self):
        f = volume_sampler(self.block, self.origin)
        mask, report = evidence(self.out, f)
        self.assertEqual(report["threshold"], 75)
        self.assertEqual(report["low_nodes"], 5)
        self.assertEqual(report["flagged_nodes"], 4)
        self.assertEqual(report["flagged_groups"], 1)
        np.testing.assert_equal(np.argwhere(mask), [[1, 3], [2, 3], [3, 3], [4, 3]])
        new, report2 = screen(self.out, f)
        self.assertEqual(report, report2)
        self.assertTrue(
            (new.points[mask] == -1).all() and (new.source_rc[mask] == -1).all()
        )
        self.assertTrue((new.points[~mask] == self.p[~mask]).all())
        self.assertTrue(grid.vertices(self.out.points).all())

    def test_missing_context(self):
        with self.assertRaises(ValueError):
            evidence(self.out, volume_sampler(self.block[:4], self.origin))
        for sample in (
            lambda a: np.full(len(a), 256),
            lambda a: np.full((len(a), 2), 17.0),
            lambda a: np.zeros(len(a)),
            lambda a: np.full(len(a), np.nan),
        ):
            with self.assertRaises(ValueError):
                evidence(self.out, sample)
        with self.assertRaises(ValueError):
            evidence(self.out, None, min_cluster=-1)

    def test_ct_export(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            np.save(path / "ct.npy", self.block)
            src = path / "in"
            src.mkdir()
            (src / "meta.json").write_text(
                json.dumps({"scale": [0.1, 0.1], "format": "tifxyz"})
            )
            for i, k in enumerate("xyz"):
                tifffile.imwrite(src / f"{k}.tif", self.p[..., i].astype("f"))
            report = export(
                src, path / "out", ct_npy=path / "ct.npy", ct_origin=self.origin
            )
            self.assertEqual(report["ct_screen"]["flagged_nodes"], 4)
            self.assertEqual(grid.vertices(read(path / "out")[0]).sum(), 76)
            self.assertIn("peak_after", report["drift"])
            with self.assertRaises(ValueError):
                export(src, path / "invalid", ct_origin=self.origin)
