# Python package

The [public interface](__init__.py) separates layout, regular grid conversion and checks.

- [solve.py](solve.py) and [grid.py](grid.py) compute the planar map.
- [raster.py](raster.py) samples that map on a uniform grid with boundary checks.
- [drift.py](drift.py) measures and limits XYZ displacement over the mapped triangles.
- [evidence.py](evidence.py) optionally flags clusters with little CT signal.
- [metrics.py](metrics.py) measures local length distortion.
- [tifxyz.py](tifxyz.py) reads inputs and exports a new surface with both coordinate maps.
- [transfer.py](transfer.py) samples nodal channels using the stored inverse.

See [the workflow](../docs/WORKFLOW.md) for runnable examples and [the algorithm](../docs/ALGORITHM.md) for geometry assumptions.
