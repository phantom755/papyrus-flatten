# Reported measurements

[Read the per-mesh tables](TABLES.md) alongside the [validation protocol](../docs/VALIDATION.md). All files contain aggregate measurements or identifiers. No raw CT, coordinate arrays, predictions or ink labels are included.

- `paired.json` records the source, one and ten libigl SLIM iterations, and Papyrus Flatten on common triangles. Its `export` field measures the uniform grid before drift filtering.
- `large.json` gives the unpaired full-size PHerc. 0172 measurements.
- `retention.json` measures displacement at centroids with the drift filter off.
- `guard.json` measures drift and coverage with the filter on at two grid densities.
- `review.json` measures the cropped windows displayed in the local CT viewer.
- `sections.json` records the optional intensity screen and lengths on 28 XY sections. Each length triple gives total length, length with local maximum below 75 and length with local maximum at least 120.

Stretch errors and area ratios are stored as fractions. Multiplying by 100 gives percent. Timing samples are in seconds and physical coordinates are in native voxels.
