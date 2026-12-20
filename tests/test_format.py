import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from test_metric import plane

from papyrus_flatten import export, grid, read, transfer
from papyrus_flatten.__main__ import main


class FormatTests(unittest.TestCase):
    def setUp(self):
        files = tempfile.TemporaryDirectory()
        self.addCleanup(files.cleanup)
        self.src = Path(files.name) / "source.tifxyz"
        self.dest = Path(files.name) / "new" / "fresh.tifxyz"
        self.src.mkdir()
        self.p = plane(13, 16) * 20
        self.p[..., 0] += 0.2 * self.p[..., 1]
        self.p[4:6, 8:10] = -1
        self.meta = {
            "format": "tifxyz",
            "type": "seg",
            "uuid": "sample",
            "scale": [0.05, 0.05],
        }
        self.write_info()
        for channel, name in zip(self.p.transpose(2, 0, 1), "xyz", strict=True):
            tifffile.imwrite(
                self.src / f"{name}.tif", channel.astype("f"), metadata=None
            )

    def write_info(self):
        (self.src / "meta.json").write_text(json.dumps(self.meta), encoding="utf-8")

    def test_strip_invalid_and_reciprocal(self):
        z = self.p[..., 2].copy()
        z[1, 4] = 0
        z[3, 5] = np.nan
        tifffile.imwrite(self.src / "z.tif", z)
        p, g = read(self.src)
        self.assertEqual(g, 20)
        self.assertTrue((p[1, 4] == -1).all() and (p[3, 5] == -1).all())
        self.assertEqual(grid.vertices(p).sum(), 202)

    def test_nonuniform_scale(self):
        self.meta["scale"] = [0.05, 0.2]
        self.write_info()
        self.assertAlmostEqual(read(self.src)[1], 10)

    def test_override_bad_metadata(self):
        for bad in ([0, 1], [-1, -1], [0.05], ["?", 1]):
            self.meta["scale"] = bad
            self.write_info()
            with self.assertRaises(ValueError):
                read(self.src)
            self.assertEqual(read(self.src, 20)[1], 20)
        self.meta["format"] = "unknown"
        self.write_info()
        with self.assertRaises(ValueError):
            read(self.src, 20)

    def test_mask_high_resolution_and_channel(self):
        for planar in ("contig", "separate"):
            a = np.zeros((26, 48, 3), dtype="u1")
            a[..., 0] = 255
            a[1, 2, 0] = 254
            a[22, 46, 0] = 0
            if planar == "separate":
                a = np.moveaxis(a, 2, 0)
            tifffile.imwrite(
                self.src / "mask.tif", a, photometric="rgb", planarconfig=planar
            )
            p, _ = read(self.src)
            ok = grid.vertices(p)
            self.assertEqual(ok.sum(), 202)
            self.assertFalse(ok[0, 0] or ok[11, 15])

    def test_mask_size(self):
        tifffile.imwrite(self.src / "mask.tif", np.ones((14, 16), dtype="u1") * 255)
        with self.assertRaises(ValueError):
            read(self.src)

    def test_new_mesh_and_channels(self):
        channel = np.arange(13 * 16, dtype="u2").reshape(13, 16)
        tifffile.imwrite(self.src / "generations.tif", channel)
        tifffile.imwrite(self.src / "ink.tif", channel)
        before = {f.name: f.read_bytes() for f in self.src.iterdir()}
        stats = export(self.src, self.dest, output_step=10)
        self.assertEqual(stats, json.loads((self.dest / "flatten.json").read_text()))
        q, g = read(self.dest)
        self.assertEqual(g, 10)
        good = grid.vertices(q)
        np.testing.assert_equal(tifffile.imread(self.dest / "mask.tif"), good * 255)
        self.assertEqual(stats["extra_channels_left_at_source"], ["ink.tif"])
        self.assertFalse((self.dest / "ink.tif").exists())
        with np.load(self.dest / "correspondence.npz", allow_pickle=False) as maps:
            np.testing.assert_array_equal(maps["source_valid"], grid.vertices(self.p))
            rc = maps["output_to_source"]
            self.assertTrue((rc[~good] == -1).all())
            np.testing.assert_array_equal(
                transfer(channel, rc, "nearest"),
                tifffile.imread(self.dest / "generations.tif"),
            )
            np.testing.assert_allclose(transfer(self.p, rc)[good], q[good], atol=2e-5)
            np.testing.assert_allclose(
                transfer(maps["source_uv"], rc)[good],
                np.stack(np.nonzero(good), 1),
                atol=1e-6,
            )
        self.assertEqual(before, {f.name: f.read_bytes() for f in self.src.iterdir()})
        meta = json.loads((self.dest / "meta.json").read_text())
        self.assertEqual(meta["uuid"], "fresh")
        self.assertEqual(meta["scale"], [0.1, 0.1])
        self.assertEqual(
            meta["bbox"], [q[good].min(0).tolist(), q[good].max(0).tolist()]
        )
        with self.assertRaises(FileExistsError):
            export(self.src, self.dest)

    def test_no_map_or_resizing_unmatched_channel(self):
        tifffile.imwrite(self.src / "generations.tif", np.zeros((3, 5), dtype="u2"))
        stats = export(self.src, self.dest, save_mapping=False)
        self.assertIsNone(stats["mapping"])
        self.assertEqual(stats["extra_channels_left_at_source"], ["generations.tif"])
        self.assertFalse((self.dest / "correspondence.npz").exists())

    def test_no_partials(self):
        with self.assertRaises(FileExistsError):
            export(self.src, self.src)
        with self.assertRaises(ValueError):
            export(self.src, self.src / "inside")
        with (
            patch(
                "papyrus_flatten.tifxyz.tifffile.imwrite",
                side_effect=OSError("write failed"),
            ),
            self.assertRaises(OSError),
        ):
            export(self.src, self.dest)
        self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_cli(self):
        args = [
            "papyrus_flatten",
            str(self.src),
            str(self.dest),
            "--no-map",
            "--output-step",
            "15",
            "--workers",
            "2",
        ]
        response = StringIO()
        with patch.object(sys, "argv", args), redirect_stdout(response):
            main()
        self.assertEqual(json.loads(response.getvalue())["output_step"], 15)
        errors = StringIO()
        with (
            patch.object(sys, "argv", args),
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as ctx,
        ):
            main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("fresh.tifxyz", errors.getvalue())
