# Reproduction tools

Start with the [validation protocol](../docs/VALIDATION.md). Run these modules **from the repository root**. Only the optional benchmark depends on libigl and Pillow.

| Module | Purpose |
| --- | --- |
| `bench.data` | Download and verify the original coordinate files |
| `bench.compare` | Define the paired sampling window and the libigl SLIM trajectory |
| `bench.measure` | Time map construction and evaluate the matched faces |
| `bench.retention` | Measure drift at all unfiltered output centroids |
| `bench.guard` | Evaluate the full displacement bound, coverage and coordinate round trips |
| `bench.scan` | Check the exact subset of native 128³ scan blocks |
| `bench.render` | Produce four local surface views and the matching transverse sections |
| `bench.material` | Check the optional CT screen on 28 sections |
| `bench.gallery` | Embed the local images into a private, offline HTML comparison |
| `bench.tables` | Rebuild the per-case tables and validate the saved set of cases |
| `bench.figures` | Rebuild the comparison SVGs from numerical results |

After running the comparisons, use `python -m bench.figures local/repeat local/plots` for the two aggregate charts. They contain no scan pixels. The HTML viewer and raw inputs must stay private.
