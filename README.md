# Papyrus Flatten

**Refit a TIFXYZ surface on the CPU, keep its holes open and check how far the exported mesh strays from the original.** Papyrus Flatten produces another TIFXYZ directory, a report in native voxel units and two coordinate maps. No GPU or trained model is needed.

A fast planar fit is only part of the job. At a tight fold, new vertices can all land on the source while the straight faces between them cut through space. On [PHerc. 1447, segment 20260928183145](results/retention.json), the center of one new triangle missed its source by 29.95 voxels at the original grid pitch. This tool checks the entire triangle against the original, then omits nodes that would violate the requested limit.

[Quick start](#quick-start) · [Workflow and API](docs/WORKFLOW.md) · [How it works](docs/ALGORITHM.md) · [Measurements](results/TABLES.md) · [Reproduce the study](docs/VALIDATION.md) · [Data credits](docs/SOURCES.md)

![Known physical contours on a cylinder before and after fitting. The tear and hole remain open.](docs/sheet.svg)

The figure is a [synthetic example](examples/sheet.py). The benchmarks below use measured meshes from the Vesuvius Challenge and EduceLab-Scrolls.

## Quick start

Use Python 3.11 or newer in a clean environment. From the source directory run

```sh
python -m pip install .
python -m examples.sheet demo
python -m papyrus_flatten demo/sheet.tifxyz demo/repeat.tifxyz --output-step 5
```

For a real segment that stores one vertex per 20 voxels, try

```sh
python -m papyrus_flatten source.tifxyz result.tifxyz --output-step 10 --max-drift 3
```

Choose a new destination. The program leaves the source untouched. Open `result.tifxyz/flatten.json` first. It reports the fitted and exported length errors, the area ratio, and the largest 3D discrepancy before and after filtering. Inspect `mask.tif` for missing areas. Use the same native scan to check the new surface in XY. The [workflow](docs/WORKFLOW.md) explains metadata, memory limits, channel transfer and the optional CT screen.

If you can use a triangle mesh directly, keep the original XYZ and replace only its planar coordinates.

```python
from papyrus_flatten import read, flatten, evaluate

xyz, step = read("demo/sheet.tifxyz")
layout = flatten(xyz, step)
print(evaluate(xyz, step, layout.uv)["p95"])
```

## Measurements on seven scrolls

[The comparison](results/TABLES.md) includes 31 pairs on PHerc. 0009B, 0139, 0172, 0211, 0800, 0841 and 1447. The main quality measure is the 95th percentile of the largest directional length error on a triangle. The comparison uses the same 3,878,088 triangular faces for each method.

The mean of the 31 per-mesh 95th percentiles was **6.781% on input, 4.730% after ten SLIM iterations and 4.621% with Papyrus Flatten**. The proposed fit had lower error in 21 of the 31 cases, including nine of the 14 additional cases. The advantage is small and depends on the metric. At the 99th percentile SLIM did slightly better on average, 8.894% versus 8.992%. Neither method inverted a face in this comparison.

Map construction took substantially less time with the grid solver. The median of the paired time ratios was **184.7×** for ten SLIM iterations divided by our fit, and 30.2× for one iteration divided by our fit. Both ratios describe these specific implementations on one workstation. Export and file I/O are separate.

![Average p95 length error by scroll for the input, SLIM and Papyrus Flatten.](docs/paired.svg)

The reference is the Python binding of libigl 2.6.3 with symmetric Dirichlet energy. It starts at the same grid and runs for one or ten iterations. The timing comparison covers construction of each planar map. It excludes conversion to a new lattice, filtering, metrics and disk access. The reference implementation in VC3D has its own workflow. See [the protocol](docs/VALIDATION.md) for initialization, timing scope, machine load and per-case results.

Seven large inputs use matched 240 × 240 sections for the paired study. We also ran the proposed method on those **full meshes**. On the largest grid, 800 × 2,927 nodes, the median fit took 8.56 seconds on a Ryzen 9 5900XT. Its p95 length error changed from 14.21% to 11.71%. Some highly curved or damaged sheets remain distorted.

### What survives the conversion

With half the nominal pitch and the default three-voxel displacement limit, the 31 exports retained **99.08%** of input triangle area on average. The lowest ratio was **97.58%**. All 15,327,760 retained output faces passed the displacement check. At the original pitch the mean was 97.59% and the lowest ratio was 91.32%. A finer output grid costs more memory.

The bound compares two piecewise-linear surfaces at matched planar locations. Their triangles use the diagonal from lower left to upper right. A downstream tool that fills gaps or changes connectivity can break it. The check does not establish that the original mesh was on the right sheet.

## Inspect the real scans locally

This repository includes code and aggregate measurements. The [data terms](https://dl.ash2txt.org/LICENSE.txt) apply to the scans, so the fiber images and cross-sections are generated locally. Review those terms before downloading. The four-region comparison needs about 1.76 GB of CT blocks plus mesh files, generated images and temporary space.

```sh
python -m pip install ".[bench]"
python -m bench.render local/meshes local/blocks local/views --download
python -m bench.material local/meshes local/blocks local/views local/sections.json
python -m bench.gallery local/views local/compare.html
```

Open `local/compare.html`. Compare the input, SLIM, the fitted map and the regridded output in the same region. Switch between fiber texture, a single CT sample and a horizontal section. The images share a scale and an anchor. In **PHerc. 1447**, look at the tight right-hand turn in the XY slice. Both the original and the geometrically filtered export span a dark interval. The blue contour shows an optional screen withholding weakly supported samples.

![Comparison of low and high CT support before and after the optional screen.](docs/sections.svg)

The screen is off by default. On the 0841 review patch it removed about 11% of the already filtered area. The intensity checks are related to the screen's own criterion. They cannot distinguish missing material from every kind of damaged tissue. This project makes no claim of new text or improved ink recognition.

## Implementation

The [method](docs/ALGORITHM.md) alternates rotations with a discrete cosine transform solve on the entire grid. An explicit lower bound on the symmetric Jacobian rules out planar self-overlap, including across holes. The inverse sampler clips boundaries, checks triangle centroids and evaluates the 3D discrepancy at every kind of vertex of the two overlapping triangulations. The saved `correspondence.npz` maps source nodes to output positions and retained output samples back to their original fractional grid locations.

Run `python -m unittest discover -s tests -v` from the source directory. The tests include a direct singular-value check, an independent polygon-clipping implementation of the displacement calculation and a check that a subcell hole is not bridged. [Reproduction instructions](docs/VALIDATION.md) cover the full study and the optional viewer test.

## License and acknowledgments

[MIT](LICENSE) for the original software. Upstream terms apply to all data and third-party libraries. [Sources and credits](docs/SOURCES.md) identify the data providers, prior methods and use of AI assistance. This is a single-author project developed with OpenAI Codex.
