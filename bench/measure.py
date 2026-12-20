"""Measure all layouts on matched triangles. Keep only aggregate results."""

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

# Numerical libraries read thread counts when imported. Keep this block first.
# ruff: noqa: E402
for variable in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np

from papyrus_flatten import evaluate, flatten, grid, read, resample, transfer

from .compare import slim, window
from .data import MANIFEST, get_mesh, manifest


def roundtrip(out):
    """Test every supported output point against the forward map."""
    keep = grid.vertices(out.points)
    err = 0.0
    for start in range(0, keep.shape[0], 32):
        y, x = np.nonzero(keep[start : start + 32])
        if not len(y):
            continue
        y += start
        actual = transfer(out.uv, out.source_rc[y, x])
        err = max(
            err, float(np.linalg.norm(actual - np.stack([y, x], 1), axis=-1).max())
        )
    if err > 1e-4:
        raise ArithmeticError("Round-trip failed")
    return err


def proposed(p, s, result, first):
    tic = perf_counter()
    layout = flatten(p, s)
    result["seconds"]["flatten"].append(perf_counter() - tic)
    tic = perf_counter()
    out = resample(p, layout)
    result["seconds"]["resample"].append(perf_counter() - tic)
    if first:
        result["flatten"] = evaluate(p, s, layout.uv)
        result["layout"] = {
            "initial_margin": layout.before_margin,
            "final_margin": layout.after_margin,
            "corrections": layout.corrections,
            "fraction": layout.displacement_fraction,
            "limited": layout.limited_faces,
        }
        result["export"] = evaluate(out.points, s)
        result["raster"] = {
            "area_ratio": result["export"]["physical_area_voxel2"]
            / result["input"]["physical_area_voxel2"],
            "cut_nodes": out.removed,
            "nodes": int(grid.vertices(out.points).sum()),
            "roundtrip_max_steps": roundtrip(out),
        }


def reference(p, s, result, first):
    for k, uv, seconds in slim(p, s):
        name = f"slim{k}"
        result["seconds"][name].append(seconds)
        if first:
            result[name] = evaluate(p, s, uv)


def run(row, root, paired, repeats, index):
    p, s = read(get_mesh(root, row))
    h, w = p.shape[:2]
    bounds = window(p)
    if not paired:
        if bounds == (0, h, 0, w):
            return
        bounds = 0, h, 0, w
    y, stop, x, end = bounds
    p = np.ascontiguousarray(p[y:stop, x:end])
    print("Paired" if paired else "Large", row["id"], p.shape[:2], flush=True)
    base = evaluate(p, s)
    result = {
        "id": row["id"],
        "group": row["group"],
        "source_shape": [h, w],
        "bounds": list(bounds),
        "input": base,
        "seconds": {"flatten": [], "resample": []},
    }
    jobs = [proposed]
    if paired:
        if base["degenerate"]:
            raise ValueError("Singular source triangle in paired set")
        jobs.append(reference)
        result["seconds"].update(slim1=[], slim10=[])
    for k in range(repeats):
        for job in jobs if (index + k) % 2 == 0 else reversed(jobs):
            job(p, s, result, k == 0)
        print(
            " ",
            k + 1,
            {key: round(v[-1], 4) for key, v in result["seconds"].items()},
            flush=True,
        )
    return result


def warmup(paired):
    y, x = np.indices((20, 21), dtype="d")
    p = np.stack([1.15 * x, 0.89 * y, 40 + np.sin(x / 6)], 2)
    resample(p, flatten(p, 1))
    if paired:
        list(slim(p, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Verified local mesh collection")
    parser.add_argument("result", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--large",
        action="store_true",
        help="Full size of the cropped inputs, without SLIM",
    )
    parser.add_argument("--ids", nargs="+", help="Optional subset of input IDs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    paired = not args.large
    rows = manifest()
    if args.ids:
        rows = [r for r in rows if r["id"] in args.ids]
        if len(rows) != len(set(args.ids)):
            parser.error("Unknown ID")
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    if args.result.exists() and not args.resume:
        parser.error("Output already exists. Choose a new file or use --resume")
    packages = ["numpy", "scipy", "tifffile", "imagecodecs"] + (
        ["libigl"] if paired else []
    )
    config = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": {name: version(name) for name in packages},
        "manifest_sha256": hashlib.sha256(
            MANIFEST.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "repeats": args.repeats,
        "paired": paired,
        "ids": [r["id"] for r in rows],
    }
    output = {"run": config, "cases": []}
    if args.result.exists():
        output = json.loads(args.result.read_text(encoding="utf-8"))
        if output["run"] != config:
            parser.error("Run settings differ. Start a new report")
    completed = {m["id"] for m in output["cases"]}
    warmup(paired)
    for index, row in enumerate(rows):
        if row["id"] in completed:
            continue
        result = run(row, args.root, paired, args.repeats, index)
        if result is None:
            continue
        output["cases"].append(result)
        args.result.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.result.with_suffix(args.result.suffix + ".partial")
        tmp.write_text(
            json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        tmp.replace(args.result)
    print("Completed", len(output["cases"]), "cases")


if __name__ == "__main__":
    main()
