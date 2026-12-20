"""Reader and non-overwriting exporter for the TIFXYZ surface format."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile

from . import grid
from .drift import limit_drift
from .evidence import screen, volume_sampler
from .metrics import evaluate
from .raster import resample
from .solve import flatten
from .transfer import transfer


def _mask(path, shape):
    with tifffile.TiffFile(path) as tif:
        array = tif.asarray()
        if array.ndim == 3:
            if tif.pages[0].samplesperpixel <= 1:
                raise ValueError("Expected a single mask image")
            axis = 0 if tif.pages[0].planarconfig == 2 else 2
            array = array.take(0, axis=axis)
    if array.ndim != 2 or array.shape[0] % shape[0] or array.shape[1] % shape[1]:
        raise ValueError("Mask size must be an integer multiple of the coordinate grid")
    h, w = shape
    return (
        (array >= 255)
        .reshape(h, array.shape[0] // h, w, array.shape[1] // w)
        .all((1, 3))
    )


def read(source, input_step=None):
    """Return XYZ and the nominal pitch in voxels, using reciprocal density."""
    root = Path(source)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8-sig"))
    if meta.get("format") != "tifxyz":
        raise ValueError("Expected format tifxyz")
    if input_step is None:
        scale = np.asarray(meta["scale"], dtype=np.float64)
        if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Expected positive scale [column density, row density]")
        input_step = 1 / np.sqrt(scale[0] * scale[1])
    if not np.isfinite(input_step) or input_step <= 0:
        raise ValueError("Expected a positive nominal step")
    layers = [tifffile.imread(root / f"{axis}.tif") for axis in "xyz"]
    if any(a.ndim != 2 or a.dtype.kind not in "uif" for a in layers):
        raise ValueError("Coordinates must be single-channel real data")
    p = np.stack(layers, axis=-1).astype(np.float64)
    valid = grid.vertices(p)
    if (root / "mask.tif").is_file():
        valid &= _mask(root / "mask.tif", p.shape[:2])
    p[~valid] = -1
    return p, float(input_step)


def _write(root, name, p, step):
    valid = grid.vertices(p)
    if not valid.any():
        raise ValueError("Cannot save an empty surface")
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(
            root / f"{axis}.tif",
            np.where(valid, p[..., i], -1).astype("f"),
            metadata=None,
        )
    tifffile.imwrite(root / "mask.tif", valid.astype("u1") * 255, metadata=None)
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": name,
        "scale": [1 / step, 1 / step],
        "bbox": [p[valid].min(0).tolist(), p[valid].max(0).tolist()],
    }
    (root / "meta.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def export(
    source,
    destination,
    *,
    input_step=None,
    output_step=None,
    iterations=16,
    workers=1,
    max_nodes=8_000_000,
    save_mapping=True,
    max_drift=3.0,
    ct_npy=None,
    ct_origin=(0, 0, 0),
):
    """Create a new mesh next to a source. Keep input files and annotations intact."""
    src = Path(source).resolve(strict=True)
    target = Path(destination).resolve()
    if target.exists() or Path(destination).is_symlink():
        raise FileExistsError(target)
    if target.is_relative_to(src):
        raise ValueError("Keep the output outside the source directory")
    p, step = read(src, input_step)
    layout = flatten(p, step, iterations, workers)
    out = resample(p, layout, output_step, max_nodes=max_nodes)
    drift_report = None
    if max_drift is not None:
        out, drift_report = limit_drift(p, out, max_drift)
    ct_report = None
    if ct_npy is not None:
        ct = np.load(ct_npy, mmap_mode="r", allow_pickle=False)
        out, ct_report = screen(out, volume_sampler(ct, ct_origin))
        ct_report["origin_zyx"] = list(map(int, ct_origin))
    elif tuple(ct_origin) != (0, 0, 0):
        raise ValueError("A CT origin requires a CT volume")
    original = evaluate(p, step)
    after = evaluate(out.points, out.output_step)
    area = original["physical_area_voxel2"]
    if area <= 0:
        raise ValueError("Source has zero physical area")
    report = {
        "input_shape": list(p.shape[:2]),
        "output_shape": list(out.points.shape[:2]),
        "input_step": step,
        "output_step": out.output_step,
        "origin_in_output_steps": list(out.origin),
        "iterations": iterations,
        "limited_faces": layout.limited_faces,
        "margin_before_correction": layout.before_margin,
        "margin_after_correction": layout.after_margin,
        "corrections": layout.corrections,
        "displacement_fraction": layout.displacement_fraction,
        "nodes_removed_for_boundary": out.removed,
        "drift": drift_report,
        "ct_screen": ct_report,
        "input": original,
        "layout": evaluate(p, step, layout.uv),
        "export": after,
        "area_ratio_after_resampling": after["physical_area_voxel2"] / area,
        "mapping": "correspondence.npz" if save_mapping else None,
        "extra_channels_left_at_source": [],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".flatten-") as tmp:
        folder = Path(tmp) / "mesh"
        folder.mkdir()
        _write(folder, target.stem, out.points, out.output_step)
        for file in sorted(src.glob("*.tif")):
            if file.stem in ("x", "y", "z", "mask"):
                continue
            if file.name == "generations.tif":
                channel = tifffile.imread(file)
                if channel.shape == p.shape[:2]:
                    mapped = transfer(channel, out.source_rc, mode="nearest")
                    tifffile.imwrite(folder / file.name, mapped, metadata=None)
                    continue
            report["extra_channels_left_at_source"].append(file.name)
        if save_mapping:
            np.savez(
                folder / "correspondence.npz",
                source_uv=out.uv,
                source_valid=grid.vertices(p),
                output_to_source=out.source_rc,
            )
        (folder / "flatten.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        folder.rename(target)
    return report
