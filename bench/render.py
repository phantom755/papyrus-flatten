"""Render local fiber and XY comparisons. Input and images stay with the researcher."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from papyrus_flatten import evaluate, flatten, grid, limit_drift, read, resample
from papyrus_flatten.raster import _coverage, _samples

from .compare import slim
from .data import get_mesh, manifest
from .scan import Scan, scans

WIDTH = 1216
RADIUS = 384
BATCH = 100000


def cross_section(p, z):
    """Intersect every active triangle with a horizontal plane."""
    ok = grid.triangles(grid.vertices(p))
    segments = []
    for j in (0, 1):
        y, x = np.nonzero(ok[j])
        a = np.stack((p[y + j, x + j], p[y + 1, x], p[y, x + 1]), 1).astype("d")
        a = a[(a[:, :, 2].min(1) <= z) & (a[:, :, 2].max(1) > z)]
        for face in a:
            ends = []
            for i in range(3):
                src, dst = face[i - 1], face[i]
                if (src[2] <= z) != (dst[2] <= z):
                    ends.append(
                        src[:2] + (z - src[2]) / (dst[2] - src[2]) * (dst[:2] - src[:2])
                    )
            if len(ends) == 2:
                segments.append(ends)
    return np.array(segments).reshape(-1, 2, 2)


def xy_plane(scan, center):
    z, r, c = center
    y, x = np.indices((2 * RADIUS, 2 * RADIUS))
    xyz = np.stack([x - RADIUS + c, y - RADIUS + r, np.full_like(y, z)], -1)
    values = scan.voxels(xyz.reshape(-1, 3)).reshape(x.shape)
    low, high = np.quantile(values, [0.01, 0.99])
    return np.clip((values - low) * 255 / max(high - low, 1.0), 0, 255).astype("u1")


def section_image(gray, center, p=None, color="#50efbf"):
    z, r, c = center
    out = Image.fromarray(gray).convert("RGB")
    if p is not None:
        draw = ImageDraw.Draw(out)
        for segment in cross_section(p, z):
            xy = segment - np.array([c, r]) + RADIUS
            draw.line(xy.ravel().tolist(), fill=color, width=2)
    return out


def dense(p, uv):
    """Use the same triangle interpolation for every display map, at native resolution."""
    shape = (WIDTH, WIDTH)
    rc = np.full((*shape, 2), -1.0)
    keep = _coverage(
        uv + WIDTH // 2, grid.triangles(grid.vertices(p)), shape, reverse=rc
    )
    xyz = _samples(p, rc, keep)
    return xyz, keep


def tangent(p, axis, keep):
    before = np.roll(p, 1, axis)
    after = np.roll(p, -1, axis)
    yes = np.roll(keep, 1, axis)
    yes[(slice(None),) * axis + (0,)] = False
    before[~yes] = p[~yes]
    yes = np.roll(keep, -1, axis)
    yes[(slice(None),) * axis + (-1,)] = False
    after[~yes] = p[~yes]
    return after - before


def intensity(scan, p, uv):
    xyz, mask = dense(p, uv)
    norm = np.cross(tangent(xyz, 0, mask), tangent(xyz, 1, mask))
    mag = np.linalg.norm(norm, axis=2)
    keep = mask & (mag > 0.01)
    normal = norm[keep] / mag[keep, None]
    positions = xyz[keep]
    result = []
    for depth in (-2, 0, 2):
        flat = positions + normal * depth
        img = np.zeros(keep.shape, "f")
        img[keep] = np.concatenate(
            [scan.sample(flat[i : i + BATCH]) for i in range(0, len(flat), BATCH)]
        )
        result.append(img)
    return np.stack(result), keep


def contrast(raw, keep, ranges):
    """Use a common intensity scale for all four views within one region."""
    field = raw.mean(0)
    weights = keep.astype("f")

    def blur(sigma):
        return gaussian_filter(field, sigma) / np.maximum(
            gaussian_filter(weights, sigma), 1.0e-6
        )

    adjusted = blur(0.65) - blur(12)
    images = {}
    for name, values in (("fibers", adjusted), ("raw", raw[1])):
        if name not in ranges:
            ranges[name] = np.quantile(values[keep], [0.01, 0.99]).tolist()
        low, high = ranges[name]
        view = np.clip((values - low) * 255 / max(high - low, 1.0), 0, 255).astype("u1")
        view[~keep] = 14
        images[name] = Image.fromarray(view)
    return images


def generate(root, cache, out, row, download):
    code = row["id"][:4]
    target = out / row["id"]
    target.mkdir(parents=True, exist_ok=True)
    entry = next(v for v in manifest() if v["id"] == row["id"])
    p, s = read(get_mesh(root, entry, download))
    print("Fitting", row["id"], flush=True)
    layout = flatten(p, s)
    _, ref, _ = list(slim(p, s))[-1]
    y, h, x, w = row["bounds"]
    region = np.s_[y:h, x:w]
    p = p[region]
    original = grid.lattice(p.shape[:2])
    fitted = replace(layout, uv=layout.uv[region])
    reference = ref[region]
    center = row["center_zyx"]
    anchor = np.unravel_index(
        np.linalg.norm(p - np.array(center)[::-1], axis=2).argmin(), p.shape[:2]
    )
    fresh = resample(p, fitted, s / 2)
    filtered, report = limit_drift(p, fresh, 3.0)
    views = [
        ("input", p, s, original, original[anchor]),
        ("slim", p, s, reference, reference[anchor]),
        ("layout", p, s, fitted.uv, fitted.uv[anchor]),
        (
            "export",
            filtered.points,
            s / 2,
            grid.lattice(filtered.points.shape[:2]),
            filtered.uv[anchor],
        ),
    ]
    print("Checking", len(row["chunks"]), "scan chunks for", code, flush=True)
    scan = Scan(cache, row, download)
    gray = xy_plane(scan, center)
    section_image(gray, center).save(target / "section.png")
    ranges = {}
    stats = {}
    for key, q, pitch, uv, origin in views:
        print("Rendering", code, key, flush=True)
        stats[key] = evaluate(q, pitch, uv)
        if stats[key]["negative_orientation"] or stats[key]["degenerate"]:
            raise ValueError(
                "Unexpected inverted or degenerate triangle in review patch"
            )
        raw, keep = intensity(scan, q, (uv - origin) * pitch)
        imgs = contrast(raw, keep, ranges)
        for name, img in imgs.items():
            img.save(target / f"{key}_{name}.png")
        color = "#50efbf" if key == "export" else "#ffbc55"
        section_image(gray, center, q, color).save(target / f"{key}_xy.png")
    meta = {
        "id": row["id"],
        "center": center,
        "bounds": row["bounds"],
        "voxel_um": row["um"],
        "drift": report,
        "limits": ranges,
        "stats": stats,
    }
    (target / "review.json").write_text(
        json.dumps(meta, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Verified mesh directory")
    parser.add_argument("cache", type=Path, help="Private CT block storage")
    parser.add_argument("out", type=Path, help="Private image directory")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing blocks after checking the data terms",
    )
    parser.add_argument("--scrolls", nargs="+", choices=[s["id"][:4] for s in scans()])
    args = parser.parse_args()
    for row in scans():
        if args.scrolls and row["id"][:4] not in args.scrolls:
            continue
        generate(args.root, args.cache, args.out, row, args.download)


if __name__ == "__main__":
    main()
