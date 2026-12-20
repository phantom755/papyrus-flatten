# Work with a TIFXYZ segment

Keep the input intact. Work in a directory next to it and use a new folder name every time. A typical segment contains `meta.json` and three coordinate images named `x.tif`, `y.tif` and `z.tif`. The images must have equal 2D shapes. See the [community TIFXYZ format](https://github.com/ScrollPrize/villa/blob/main/lasagna/tifxyz_format.md).

## Try a synthetic example

From the repository root, with Python 3.11 or newer and the package installed, run

```sh
python -m examples.sheet demo
python -m papyrus_flatten demo/sheet.tifxyz demo/second.tifxyz --output-step 5
```

Open `demo/sheet.svg`. It shows physical grid lines on a synthetic cylinder sampled at irregular intervals. The example writes a source mesh with a notch and a hole and a fitted export, plus the metadata needed to repeat the fit. The source pitch is ten voxels. The second command repeats the calculation under a new name. A previously used destination causes an error.

## Convert a real segment

```sh
python -m papyrus_flatten source.tifxyz flattened.tifxyz --output-step 10 --workers 1
```

`--output-step` is in **native scan voxels per vertex interval**. By default the export uses the nominal input pitch. When `scale` is `[0.05, 0.05]` the input pitch is 20. A step of 10 gives about twice as many nodes in each direction. The rectangular output can then need roughly four times the memory for a given footprint. A smaller step helps preserve boundaries and folds. It cannot create measured detail beyond the source.

`scale` is a density. For unequal densities, the geometric mean of the two pitches supplies the nominal scalar unit. The 3D positions determine the actual directional stretches. For a verified metadata mistake you can pass `--input-step 20`. Confirm the correct physical spacing with the segment provider before doing so. Do not apply the override indiscriminately. The default cap of 8,000,000 output grid sites is a guard against unintended allocations. It can be changed with `--max-nodes`. It does not cap the size of input TIFFs. Large, sparse bounding boxes require substantial RAM.

An optional `mask.tif` enables a vertex only when every corresponding pixel of channel zero is at least 255. Integer multiples of the grid height and width are allowed independently. A missing mask imposes no additional restriction. Nonfinite XYZ and nonpositive Z are invalid even with a mask.

### Inspect the result

| File | What to check |
| --- | --- |
| `meta.json` | New identifier, reciprocal pitch, bounds of the exported samples |
| `x.tif`, `y.tif`, `z.tif` | Float32 XYZ in the original volume coordinate system, −1 at missing entries |
| `mask.tif` | 255 at a valid node and zero elsewhere |
| `flatten.json` | Fit statistics, area ratio, displacement limits, excluded nodes and omitted channels |
| `correspondence.npz` | Original-to-output and output-to-original coordinate maps, unless `--no-map` was used |
| `generations.tif` | If the input has this nodal field at the original grid resolution, values are transferred by largest barycentric weight |

Read the report before replacing any downstream path. Compare the p95 values in `input` and `layout` on the same faces. `export` measures the retained output triangles and has a different denominator. `area_ratio_after_resampling` compares the summed 3D triangle areas. It is an area ratio, not the fraction of exactly identical source locations. A low area ratio, substantial `displacement_fraction` reduction, many limited faces or a large `drift.peak_before` warrants checking the scan and using a finer grid. The drift section describes the geometry before any optional CT screen.

The exporter computes a new bounding box, name and scale. It does not copy unknown metadata, editing history, ink masks or high-resolution channels onto a grid with different coordinates. `extra_channels_left_at_source` lists unhandled `.tif` files. Keep the original directory and any associated sidecars. Load the new segment against the **same scan and native coordinate frame** in your surface viewer. Compare the original and export in the same XY slices, especially near open edges, turns and contacts. Regenerate CT renders at the new coordinates.

### Geometry controls

The default export compares the two piecewise-linear surfaces everywhere on the retained output triangles. `--max-drift 2` tightens the default limit from three native voxels to two. At a voxel pitch of 8.64 µm the default is 25.92 µm. It can leave holes where the regular output grid cannot represent a fold. `--no-drift-limit` skips this part of the calculation. It still enforces the mapped-domain boundary and centroid checks. The low-level `resample` function performs only those domain checks. Call `limit_drift` afterward for the 3D bound.

For the most faithful source representation, use `flatten` and keep the original 3D vertices with their new 2D locations. A uniform export is optional. The [algorithm notes](ALGORITHM.md) explain why changing the triangulation or interpolating across invalid points would invalidate the geometric checks.

## Use the arrays

```python
import numpy as np
from papyrus_flatten import read, flatten, resample, limit_drift, evaluate, transfer

points, pitch = read("demo/sheet.tifxyz")
layout = flatten(points, pitch)
print(evaluate(points, pitch, layout.uv)["p95"])

sampled = resample(points, layout, output_step=pitch / 2)
surface, drift_report = limit_drift(points, sampled, max_drift=3)
print(drift_report)
valid = surface.points[..., 2] > 0
rc = surface.source_rc[valid]
back = transfer(surface.uv, rc)
np.testing.assert_allclose(back, np.stack(np.nonzero(valid), 1), atol=1e-5)
```

`layout.uv` uses the nominal input pitch and a free translation. After sampling, `surface.uv` and `source_uv` in the NPZ are in **output index units**. The array `source_valid` flags measured source nodes. Invalid nodes also have finite planar coordinates for the extension through holes. Never use that extension as observed papyrus. A source vertex can project near an edge that lacks a retained output triangle. The forward map does not imply the existence of a corresponding output node.

```python
import numpy as np
from papyrus_flatten import transfer

with np.load("demo/flat.tifxyz/correspondence.npz", allow_pickle=False) as maps:
    rc = maps["output_to_source"]
    valid = maps["source_valid"]
    row_id = np.indices(valid.shape, dtype=np.int32)[0]
    output_rows = transfer(row_id, rc, mode="nearest", fill=-1)
    print(output_rows.shape, np.count_nonzero(output_rows >= 0))
```

The inverse stores a fractional source row and column for each active output sample and `(-1,-1)` where no value is available. `transfer` supports scalar and multichannel **nodal** fields. Linear interpolation returns float64. The nearest option selects a contributing vertex by largest barycentric weight, retaining the dtype. This is useful for discrete generation counts. The tie order is the right-angle vertex, lower left, then upper right. The fill value must be representable. A high-resolution image sampled in a different pixel convention needs its own explicit coordinate calibration. An old ink prediction projected onto a new surface is not new evidence.

## Optional low-signal copy

For a co-registered native 8-bit CT block saved as an uncompressed NumPy array in Z, Y, X order, a second run can withhold clusters with little nearby intensity. Supply the block origin **in native Z, Y, X order**. For example, if the block starts at Z 12000, Y 2300, X 4400, use

```sh
python -m papyrus_flatten patch.tifxyz screened.tifxyz --output-step 10 --ct-npy local-block.npy --ct-origin 12000 2300 4400
```

The input coordinates still use global XYZ. The block must include all requested coordinates and an interpolation halo of at least three voxels. Out-of-bounds requests fail. The check assumes local papyrus generally gives a stronger response than nearby voids. Contrast can vary across scans. A dark region can be tissue. Adjacent sheets can be bright. This is why the CT screen is opt-in and its result should be compared with the unscreened export.

For chunked storage, provide a vectorized sampler instead. `evidence(surface, sample)` returns a flag mask and report without changing the surface. `screen(surface, sample)` returns a remap with the flagged nodes omitted. The callback receives N × 3 float XYZ coordinates and returns N trilinearly interpolated values between 0 and 255. [The benchmark sampler](../bench/scan.py) demonstrates direct reads from a pinned subset of official Zarr blocks. Its assumptions about chunk dimensions and encoding are specific to those scans.
