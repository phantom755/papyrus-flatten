"""Check the 3D displacement filter and its coverage cost on every paired case."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from papyrus_flatten import evaluate, flatten, grid, limit_drift, read, resample

from .compare import window
from .data import get_mesh, manifest
from .measure import roundtrip
from .retention import area, errors


def examine(p, layout, pitch, tolerance):
    start = perf_counter()
    out = resample(p, layout, pitch)
    middle = perf_counter()
    kept, stats = limit_drift(p, out, tolerance)
    end = perf_counter()
    samples = errors(p, kept)
    if float(samples.max()) > stats["peak_after"] + 1e-6:
        raise ArithmeticError("Centroid error exceeded the envelope")
    score = evaluate(kept.points, pitch)
    return {
        "step": pitch,
        "raster_seconds": middle - start,
        "filter_seconds": end - middle,
        "unfiltered_area_ratio": area(out.points) / area(p),
        "retained_area_ratio": score["physical_area_voxel2"] / area(p),
        "retained_nodes": int(grid.vertices(kept.points).sum()),
        "triangles": score["triangles"],
        "degenerate": score["degenerate"],
        "roundtrip_max_steps": roundtrip(kept),
        "p95_stretch": score["p95"],
        "centroid_p95": float(np.quantile(samples, 0.95)),
        "centroid_peak": float(samples.max()),
        **stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--max-drift", type=float, default=3.0)
    args = parser.parse_args()
    if args.result.exists():
        parser.error("Choose a new result path")
    results = []
    for row in manifest():
        p, step = read(get_mesh(args.root, row))
        y, h, x, w = window(p)
        p = np.ascontiguousarray(p[y:h, x:w])
        layout = flatten(p, step)
        case = {"id": row["id"], "bounds": [y, h, x, w]}
        for name, pitch in (("native", step), ("fine", step / 2)):
            case[name] = examine(p, layout, pitch, args.max_drift)
            r = case[name]
            print(
                row["id"],
                name,
                round(r["peak_before"], 4),
                round(r["peak_after"], 4),
                round(r["retained_area_ratio"], 5),
                round(r["filter_seconds"], 3),
                flush=True,
            )
        results.append(case)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
