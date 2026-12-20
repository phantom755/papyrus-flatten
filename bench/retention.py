"""Assess the extra 3D chord error introduced by writing another uniform lattice."""

import argparse
import json
from pathlib import Path

import numpy as np

from papyrus_flatten import flatten, grid, read, resample, transfer
from papyrus_flatten.raster import _coverage

from .compare import window
from .data import get_mesh, manifest


def errors(p, out):
    """At every exported face centroid, compare XYZ to the source at that exact UV."""
    use = grid.triangles(grid.vertices(p))
    faces = grid.triangles(grid.vertices(out.points))
    data = []
    for j in (0, 1):
        rc = np.full((*faces.shape[1:], 2), -1.0, dtype="d")
        hit = _coverage(out.uv, use, faces.shape[1:], offset=(1 + j) / 3, reverse=rc)
        if np.any(faces[j] & ~hit):
            raise AssertionError("A supported centroid left the original mesh")
        y, x = np.nonzero(faces[j])
        for start in range(0, len(y), 100000):
            r = y[start : start + 100000]
            c = x[start : start + 100000]
            a = transfer(p, rc[r, c])
            b = (
                out.points[r + 1, c].astype("d")
                + out.points[r, c + 1]
                + out.points[r + j, c + j]
            ) / 3
            data.append(np.linalg.norm(a - b, axis=1))
    return np.concatenate(data)


def summarize(p, layout, pitch):
    out = resample(p, layout, pitch)
    err = errors(p, out)
    if not np.isfinite(err).all():
        raise ArithmeticError("Nonfinite chord length")
    return {
        "step": pitch,
        "triangles": len(err),
        "p50": float(np.median(err)),
        "p95": float(np.quantile(err, 0.95)),
        "p99": float(np.quantile(err, 0.99)),
        "max": float(err.max()),
        "over_one": int((err > 1).sum()),
        "over_three": int((err > 3).sum()),
        "area_ratio": area(out.points) / area(p),
    }


def area(p):
    valid = grid.triangles(grid.vertices(p))
    a, b, c = (m[valid] for m in grid.metric(p.astype("d"), 1.0))
    return float(np.sqrt(np.maximum(0.0, a * c - b * b)).sum()) * 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.result.exists():
        parser.error("Choose a new result path")
    results = []
    for row in manifest():
        p, s = read(get_mesh(args.root, row))
        y, h, x, w = window(p)
        p = np.ascontiguousarray(p[y:h, x:w])
        layout = flatten(p, s)
        case = {"id": row["id"], "bounds": [y, h, x, w]}
        for name, pitch in (("native", s), ("fine", s / 2)):
            case[name] = summarize(p, layout, pitch)
        print(
            row["id"],
            [
                (
                    a,
                    round(case[a]["p95"], 5),
                    round(case[a]["max"], 4),
                    case[a]["over_three"],
                )
                for a in ("native", "fine")
            ],
            flush=True,
        )
        results.append(case)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
