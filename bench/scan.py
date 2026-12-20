"""Load a pinned subset of the original, uncompressed, level-zero CT voxels."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .data import SOURCE, check, fetch_file


def scans():
    selection = json.loads(
        Path(__file__).with_name("review.json").read_text(encoding="utf-8")
    )
    for row in selection:
        if (
            not re.fullmatch(r"\d{4}-\d{14}", row["id"])
            or not row["key"].startswith("PHerc" + row["id"][:4] + "/volumes/")
            or not row["key"].endswith(".zarr/0/")
        ):
            raise ValueError("Unexpected scan")
        if not all(re.fullmatch(r"\d+/\d+/\d+", label) for label in row["chunks"]):
            raise ValueError("Invalid block address")
    return selection


class Scan:
    """Store only the listed chunks. Raise for missing data instead of extrapolating."""

    def __init__(self, folder, row, download=False):
        root = Path(folder) / row["id"][:4]

        def verify(label):
            pos = tuple(map(int, label.split("/")))
            name = root / f"c{pos[0]:03d}_{pos[1]:03d}_{pos[2]:03d}.raw"
            spec = {"bytes": 128**3, "sha256": row["chunks"][label]}
            if download and not name.exists():
                fetch_file(SOURCE + row["key"] + label, name, spec)
            check(name, spec)
            return pos, name

        with ThreadPoolExecutor(4) as pool:
            chunks = list(pool.map(verify, row["chunks"]))
        coords = np.array([a for a, _ in chunks], np.int64)
        self.first = coords.min(0)
        self.lookup = np.full(tuple(coords.max(0) - self.first + 1), -1, dtype="i")
        self.data = np.empty((len(coords), 128, 128, 128), np.uint8)
        for i, (k, path) in enumerate(chunks):
            self.lookup[tuple(np.array(k) - self.first)] = i
            self.data[i] = np.fromfile(path, np.uint8).reshape((128, 128, 128))

    def voxels(self, xyz):
        zyx = xyz[:, ::-1]
        key = zyx // 128 - self.first
        if np.any(key < 0) or np.any(key >= self.lookup.shape):
            raise ValueError("Outside the pinned scan subset")
        i = self.lookup[tuple(key.T)]
        if np.any(i < 0):
            raise ValueError("Absent scan chunk")
        return self.data[i, *tuple((zyx % 128).T)]

    def sample(self, xyz):
        low = np.floor(xyz).astype("i")
        d = xyz - low
        out = np.zeros(len(xyz), dtype="f")
        for off in product(range(2), repeat=3):
            value = self.voxels(low + off)
            out += value * np.where(off, d, 1 - d).prod(1)
        # Rounding eight weighted terms in float32 can overshoot by a few ulps.
        if (out < -0.001).any() or (out > 255.001).any():
            raise ArithmeticError("Trilinear sample outside intensity bounds")
        return np.clip(out, 0, 255)
