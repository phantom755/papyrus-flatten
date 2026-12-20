# Verification

Run `python -m unittest discover -s tests -v` from the repository root. The tests require no network access. The optional libigl and Pillow tests are skipped if their dependencies are absent.

The most important cross-checks use independent calculations.

* `test_metric.py` evaluates stretches by taking the SVD of a 3 × 2 derivative on each face.
* `test_transfer.py` solves small linear systems to check that samples and face interiors do not pass through holes.
* `test_drift.py` clips pairs of polygons to check the separate edge-intersection algorithm.
* `test_evidence.py` verifies the aligned volume sampler, native origin and connected low-signal clusters.
* `test_format.py` checks reciprocal scale, masks and safe file handling.
* `test_protocol.py` checks matched topology, manifest sizes, chunk transitions and the optional reference calls.

The [real data protocol](../docs/VALIDATION.md) includes a separate Node.js test of the local comparison page.
