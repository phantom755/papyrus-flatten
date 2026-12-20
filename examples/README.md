# A cylinder with missing material

Run `python -m examples.sheet demo` from the repository root after installing the package. Use a new directory name.

The example applies two analytic shears to the sampling lattice of a cylinder and removes two patches. The SVG plots known physical contours by inverting those shears. It never infers the contours from the solver output. You can compare `demo/sheet.tifxyz` with `demo/flat.tifxyz` and inspect `demo/flat.tifxyz/flatten.json` in a text editor.

[Generated illustration](../docs/sheet.svg) · [Workflow and API](../docs/WORKFLOW.md)
