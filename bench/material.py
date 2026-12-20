"""Inspect the effect of the optional CT screen in matched transverse sections."""

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from papyrus_flatten import evaluate, flatten, grid, limit_drift, read, resample
from papyrus_flatten.evidence import screen

from .data import get_mesh, manifest
from .render import contrast, cross_section, intensity, section_image, xy_plane
from .scan import Scan, scans


def transect(scan, p, z):
    # Weight by segment length. Sample bin midpoints no more than one voxel apart.
    edges = cross_section(p, z)
    delta = edges[:, 1] - edges[:, 0]
    length = np.linalg.norm(delta, axis=1)
    counts = np.ceil(length).astype("i")
    i = np.repeat(np.arange(len(edges)), counts)
    if not len(i):
        return np.zeros(3)
    t = (np.arange(len(i)) - (counts.cumsum() - counts)[i] + 0.5) / counts[i]
    xy = edges[i, 0] + delta[i] * t[:, None]
    query = np.rint(np.c_[xy, np.full(len(i), z)]).astype("i")
    peak = np.zeros(len(i))
    for offset in product(range(-2, 3), repeat=3):
        peak = np.maximum(peak, scan.voxels(query + offset))
    weights = length[i] / counts[i]
    return np.array(
        [weights.sum(), weights[peak < 75].sum(), weights[peak >= 120].sum()]
    )


def region(args, row):
    folder = args.views / row["id"]
    meta = json.loads((folder / "review.json").read_text(encoding="utf-8"))
    info = next(e for e in manifest() if e["id"] == row["id"])
    p, s = read(get_mesh(args.root, info))
    a, b, c, d = row["bounds"]
    full = flatten(p, s)
    p = p[a:b, c:d]
    patch = replace(full, uv=full.uv[a:b, c:d])
    fitted, report = limit_drift(p, resample(p, patch, s / 2))
    if report != meta["drift"]:
        raise ValueError("Regenerate the comparison with this installation first")
    scan = Scan(args.cache, row)
    alt, summary = screen(fitted, scan.sample)
    center = row["center_zyx"]
    gray = xy_plane(scan, center)
    section_image(gray, center, alt.points, "#8ad2ff").save(folder / "screen_xy.png")
    anchor = np.unravel_index(
        np.linalg.norm(p - np.array(center)[::-1], axis=2).argmin(), p.shape[:2]
    )
    uv = grid.lattice(alt.points.shape[:2])
    raw, keep = intensity(scan, alt.points, (uv - alt.uv[anchor]) * (s / 2))
    for name, image in contrast(raw, keep, meta["limits"]).items():
        image.save(folder / f"screen_{name}.png")
    vals = evaluate(alt.points, s / 2)
    summary["area_ratio_to_input"] = (
        vals["physical_area_voxel2"] / meta["stats"]["input"]["physical_area_voxel2"]
    )
    summary["area_ratio_to_filtered"] = (
        vals["physical_area_voxel2"] / meta["stats"]["export"]["physical_area_voxel2"]
    )
    summary["p95_stretch"] = vals["p95"]
    summary["sections"] = []
    for offset in (-384, -256, -128, 0, 128, 256, 384):
        z = center[0] + offset
        summary["sections"].append(
            {
                "offset": offset,
                "filtered": transect(scan, fitted.points, z).tolist(),
                "screened": transect(scan, alt.points, z).tolist(),
            }
        )
    summary["id"] = row["id"]
    (folder / "screen.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        row["id"],
        summary["flagged_nodes"],
        round(summary["area_ratio_to_filtered"], 5),
        "before",
        np.round(np.sum([r["filtered"] for r in summary["sections"]], 0), 2),
        "after",
        np.round(np.sum([r["screened"] for r in summary["sections"]], 0), 2),
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("report", type=Path)
    a = parser.parse_args()
    if a.report.exists():
        parser.error("Choose a new file")
    results = [region(a, row) for row in scans()]
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
