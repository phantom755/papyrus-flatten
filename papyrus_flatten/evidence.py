"""Optional CT support screen. This can withhold low-signal nodes. It never moves them."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.ndimage import label, map_coordinates

from . import grid
from .raster import Remap


def volume_sampler(volume, origin_zyx=(0, 0, 0)):
    """Construct an XYZ point sampler on a native-resolution ZYX NumPy array."""
    volume = np.asarray(volume)
    origin = np.asarray(origin_zyx)
    if (
        volume.ndim != 3
        or volume.dtype != np.uint8
        or origin.shape != (3,)
        or not np.isfinite(origin).all()
    ):
        raise ValueError("Supply a uint8 ZYX volume and a finite ZYX origin")

    def sample(xyz):
        pos = xyz[:, ::-1] - origin
        if not ((pos >= 0) & (pos < np.array(volume.shape) - 1)).all():
            raise ValueError("CT block lacks the required interpolation halo")
        return map_coordinates(
            volume, pos.T, order=1, output=np.float32, prefilter=False
        )

    return sample


def evidence(out: Remap, sample, ratio=0.50, min_cluster=3):
    """Mark sustained low CT response on a resampled mesh with one intensity scale.

    sample accepts (N,3) native XYZ coordinates and supplies N interpolated
    intensities on the 0–255 scale. The returned mask is true at flagged nodes.
    """
    if (
        not np.isfinite(ratio)
        or not 0 < ratio < 1
        or not isinstance(min_cluster, int)
        or min_cluster < 1
    ):
        raise ValueError("Expected a ratio in (0,1) and a positive cluster size")
    keep = grid.vertices(out.points)
    if not keep.any():
        raise ValueError("Empty export")
    cloud = out.points[keep].astype(np.float64)
    support = np.zeros(len(cloud), dtype="f")
    for i in range(0, len(cloud), 50000):
        q = cloud[i : i + 50000]
        response = support[i : i + len(q)]
        for dx in product((-2.0, 0.0, 2.0), repeat=3):
            values = np.asarray(sample(q + dx))
            if values.shape != (len(q),) or not ((values >= 0) & (values <= 255)).all():
                raise ValueError(
                    "Expected one finite CT response in [0,255] per sample"
                )
            np.maximum(response, values, out=response)
    med = float(np.median(support))
    if med <= 0:
        raise ValueError("Missing CT reference intensity")
    low = np.zeros_like(keep)
    low[keep] = support < ratio * med
    regions, n = label(low)
    sizes = np.bincount(regions.ravel(), minlength=n + 1)
    sizes[0] = 0
    weak = sizes[regions] >= min_cluster
    report = {
        "relative_limit": float(ratio),
        "reference": med,
        "threshold": float(ratio * med),
        "minimum_cluster": min_cluster,
        "low_nodes": int(low.sum()),
        "flagged_nodes": int(weak.sum()),
        "flagged_groups": int((sizes >= min_cluster).sum()),
    }
    return weak, report


def screen(out: Remap, sample, ratio=0.50, min_cluster=3):
    """Make a second copy withholding spatial clusters with weak CT support."""
    weak, report = evidence(out, sample, ratio, min_cluster)
    if not weak.any():
        return out, report
    valid = grid.vertices(out.points)
    if not grid.triangles(valid & ~weak).any():
        raise ValueError("CT screen would remove the whole patch")
    result = replace(out, points=out.points.copy(), source_rc=out.source_rc.copy())
    result.points[weak] = -1
    result.source_rc[weak] = -1
    return result, report
