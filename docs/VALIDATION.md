# Validation and reproduction

The comparison asks whether a fast grid-specific method can recover local lengths comparable to a conventional optimization, and what geometric errors remain after writing a fresh TIFXYZ lattice. The scan review asks a different question about support in the original CT. No ink labels, OCR scores or transcription are used.

[Results by mesh](../results/TABLES.md) · [Paired measurements](../results/paired.json) · [Full-size runs](../results/large.json) · [Centroids](../results/retention.json) · [Drift filter](../results/guard.json) · [Review patches](../results/review.json) · [CT sections](../results/sections.json)

## Reproduce the geometry study

Review the [data terms](https://dl.ash2txt.org/LICENSE.txt) before downloading. Use a fresh local workspace and run from the repository root. The benchmark code lives outside the installable package. The following commands use Python 3.12. A version list is in [bench/versions.txt](../bench/versions.txt). The reference solver is optional for normal use.

```sh
python -m pip install ".[bench]"
python -m unittest discover -s tests -v
python -m bench.data local/meshes --download
python -m bench.measure local/meshes local/repeat/paired.json
python -m bench.measure local/meshes local/repeat/large.json --large
python -m bench.retention local/meshes local/repeat/retention.json
python -m bench.guard local/meshes local/repeat/guard.json
```

Both measurement commands checkpoint after each mesh. Add `--resume` to continue an interrupted measurement with identical settings and code. Paths to existing result files otherwise raise an error. To smoke-test one case, run

```sh
python -m bench.data local/meshes --download --ids 0800-20251029010146
python -m bench.measure local/meshes local/single.json --ids 0800-20251029010146 --repeats 1
```

### Sampling

[The manifest](../bench/meshes.json) fixes the public object prefixes, file sizes and SHA-256 digests. Each prefix is relative to the [Vesuvius open data bucket](https://vesuvius-challenge-open-data.s3.amazonaws.com/). The 124 coordinate and metadata files total 53,530,650 bytes. They contain no additional mask TIFF. The downloader verifies all four files for each segment, rejects unexpected local masks, and fails on a mismatched digest. A changed upstream asset may require an archived revision.

The development set consists of 17 previously available surfaces. It includes four from PHerc. 0009B, one from 0211, six from 0800, three from 0841 and three from 1447. It was a convenience sample. Geometry and timings from those inputs informed implementation decisions. Fourteen further cases were selected in identifier order for the layout test. We took every sixth matching PHerc. 0139 segment and every eighth PHerc. 0172 segment starting at index zero, seven per scan. For 0172 we used the first listed TIFXYZ variant of each selected segment. Layout settings were kept fixed. These two additional scrolls were subsequently examined while developing the **export** safeguards. The safeguards have no independent holdout claim.

The paired study uses the full grid up to 175,000 valid vertices. For larger grids it selects the 240 × 240 window with the largest number of valid nodes, breaking ties by distance to the grid center and then row-major order. This limits memory demand for the direct solver and affects all seven PHerc. 0172 segments. Entire segments and cropped segments can have different boundary effects. We include a separate unpaired run of all seven large grids. Each segment counts once in the main table. Neighboring surfaces on one scroll can be strongly correlated. These results are descriptive.

### Reference and timing

The baseline is [libigl](https://pypi.org/project/libigl/2.6.3/) 2.6.3 through the Python bindings. We use the symmetric Dirichlet objective motivated by [the VC3D flattening workflow](https://vesuviuschallenge.org/2026_open_problems). This measures the library routine in [compare.py](../bench/compare.py). It does not time the VC3D application or reproduce its complete initialization, postprocessing, configuration or engineering optimizations.

- Both fits use exactly the same valid source triangles. The identity reference is the original index grid. Physical input positions for SLIM are divided by the nominal pitch. Only incident vertices enter its compact mesh. The initialization is the source row and column. Constraints are empty and the penalty is zero.
- Each SLIM run measures the first and tenth iterates of a single trajectory. The tenth includes the first. The time includes compact topology construction, array conversion, precomputation and iterations. Copying the compact result back into a rectangular array and measuring distortion are outside the timer. Ten iterations are a fixed budget. They need not reach convergence or minimize the reported percentile.
- The proposed time includes grid validation, metric construction, all 16 fits and the whole-rectangle correction and final check. `resample` seconds measure the separate grid conversion with the source boundary check. The default CLI also performs 3D filtering, statistics, map transfer and file I/O. No headline map timing includes those extra steps. The guard file lists one additional timing for rasterization and one for the displacement filter at each pitch.
- The system used Windows x86-64 with an AMD Ryzen 9 5900XT and CPython 3.12.10. The transform worker count and common BLAS/OpenMP thread settings were one. Each solver received a small warm-up. Order alternated with case and repetition. We report three wall-clock observations per map and medians within cases. Time ratios divide each case's median SLIM seconds by its median Papyrus Flatten seconds. The overall ratio is the median of these paired ratios. The machine was also running other research jobs. Timing is indicative and will differ by solver build, hardware and load.
- Papyrus Flatten uses float32 for most iterative work and float64 for final UV coordinates and quality checks. The libigl reference uses the double-precision binding. This is a comparison of two practical configurations with different costs and objectives. There is no universal runtime bound relative to SLIM.

### Error metric

Let $D$ be the 3D differential normalized by pitch and let $J$ be the proposed or reference UV Jacobian. The two singular values of $D J^{-1}$ measure how a unit direction in the plane scales when mapped to the source. For each active triangle take

$$
e = \max\left(\,|\sigma_{\max}-1|,\,|\sigma_{\min}-1|\,\right).
$$

The code solves the equivalent generalized two-dimensional eigenproblem using the entries of the two metrics. The `p95` score is the 95th percentile of $e$ over triangles, with **equal weight per triangle**. An error of 0.10 means a worst-direction discrepancy of 10% on that face. The bidirectional variant uses $\max(\sigma_{\max},1/\sigma_{\min})-1$. It penalizes collapse more strongly. The evaluator also counts negative orientation and degeneracy. A degenerate face receives infinite error. A nonfinite quantile is serialized as null. The macro summaries weight each case equally.

The source, SLIM and proposed layout scores share the same faces. Export scores have a different denominator and cannot replace matched layout scores. `retention.json` measures the 3D distance from every unfiltered output centroid to the original position at that exact planar location. A centroid can miss a peak between nodes. `guard.json` reports the maximum over the triangle overlay, then checks every remaining centroid and every retained inverse-to-forward node correspondence. Source and output areas sum ordinary 3D triangle areas in voxel units. These checks measure fidelity to the input under a shared connectivity convention. They cannot prove a correct segmentation.

## Reproduce the private scan comparison

The optional review reads 839 uncompressed 128³ blocks from four native CT volumes, approximately 1.76 GB in total. [The block manifest](../bench/review.json) lists exact addresses and digests. Keep the cache and all image files private. The viewer is assembled locally from the data provider's files. It embeds the images for offline use. Open the HTML in a local browser.

```sh
python -m bench.render local/meshes local/blocks local/views --download
python -m bench.material local/meshes local/blocks local/views local/repeat/sections.json
python -m bench.gallery local/views local/compare.html
python -m bench.tables local/repeat --views local/views --table local/repeat/TABLES.md
```

To regenerate the table directly from the supplied aggregate files, run `python -m bench.tables results --table local/rebuilt.md` after creating `local`. If you have Node.js, run `node bench/check_gallery.cjs local/compare.html` for a simulated DOM check of all controls. It does not test rendering fidelity in a specific browser.

For a single quick image comparison, add `--scrolls 0800` to the render command. The four-panel PNGs are in the selected folder. The material comparison, self-contained HTML and table commands above expect all four rendered regions.

### Matched views

Take the first mesh in identifier order on each of PHerc. 0211, 0800, 0841 and 1447. Select a 57 × 57 window maximizing valid node count with ties resolved toward the center. The manifest stores exact half-open bounds, the nearest measured center vertex rounded to a native voxel, and scan pitch. Both optimizers use the whole mesh before restricting to the same window. The window spans 56 nominal lattice intervals per side, approximately 9.7–10.5 mm. The 1,216-pixel view is anchored at the same source node. Its fixed field of view can clip an outer edge.

The viewer shows the input, the tenth SLIM iterate, the proposed layout and the resampled output at half pitch. For each pixel we find the covering triangle and interpolate its XYZ position. The raw display samples its native CT location. The fiber view averages the center and two samples two voxels away along the local normal. It subtracts a broad Gaussian blur from a light one with standard deviations 12 and 0.65 pixels respectively, normalizing for mask coverage. Each scroll uses the input image's 1st and 99th percentiles for every method in that mode. The XY view intersects the actual triangles with the central native Z slice. The first three layouts share one contour. Only the grid conversion and optional screen can change it.

### Optional CT screen and its costs

The right-hand turn on PHerc. 1447 visibly crosses a low-density span in the original mesh. It motivated the optional CT screen. On PHerc. 0841, substantial material is also weakly supported. PHerc. 0211 and 0800 provide comparisons at other signal levels. The four regions are development checks.

We measured seven XY sections of each region at native Z offsets −384, −256, −128, 0, +128, +256 and +384. On each intersection segment we used equal-length bins no more than one voxel long. At the rounded midpoint of each bin we measured the maximum of **all 125 native voxels** in a 5³ neighborhood. Each entry in `sections.json` gives total contour length, length with maximum below 75 and length with maximum at least 120. These are lengths in native voxel units. They are pooled without a voxel-size correction. They use different sampling positions from the vertex filter, but both rely on the same intensity signal.

Across the 28 sections the optional check withheld 4.72% of total length, 88.45% of low-response length and 1.04% of high-response length. Excluding the four central slices yielded 4.49%, 88.75% and 1.04%. On PHerc. 0841 the screen left only about 89% of the geometry-filtered area. Weak response is an imperfect surrogate for missing material. The screen does not repair a jump, distinguish two bright adjacent layers or prove a gain in reading accuracy. It is off by default.
