# Sources and terms

The [MIT license](../LICENSE) covers this repository's original implementation and documentation. It grants no rights to the third-party scans, meshes, libraries or models referenced here. The project uses no trained model. It is an individual contribution developed with OpenAI Codex, which implemented the software, ran the experiments and drafted these notes at the submitter’s request.

## Scans and segments

Read the [Vesuvius Challenge terms](https://dl.ash2txt.org/LICENSE.txt) before accessing the data. The benchmark uses the [open data collection](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) and its [directory conventions](https://github.com/ScrollPrize/open-data). The [mesh manifest](../bench/meshes.json) identifies the precise published segments, and the [scan manifest](../bench/review.json) identifies the CT blocks used in the local visual comparison.

The original segmentations, including previously flattened inputs, belong to the contributing teams. The work here takes those meshes as given. It neither claims credit for tracing those sheets nor identifies new text. No source coordinate images, CT blocks, output surfaces or ink images are included. The public figures use either synthetic geometry or aggregate measurements. The reproduction scripts obtain data from the providers. Please keep local scan comparisons and renders private and follow the applicable disclosure and redistribution terms.

Data used in the preparation of this article were obtained from the EduceLab-Scrolls dataset.

- Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). arXiv.
- Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. [Vesuvius Challenge - CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Vesuvius Challenge.

## Technical references

- The [TIFXYZ specification](https://github.com/ScrollPrize/villa/blob/main/lasagna/tifxyz_format.md) defines coordinate images, scale, validity and mask behavior. The [VC3D workflow](https://vesuviuschallenge.org/tutorial_VC3D) explains the surrounding work on real surfaces.
- Ligang Liu, Lei Zhang, Yin Xu, Craig Gotsman and Steven J. Gortler (2008). [A Local/Global Approach to Mesh Parameterization](https://www.cs.harvard.edu/~sjg/papers/arap.pdf).
- Michael Rabinovich, Roi Poranne, Daniele Panozzo and Olga Sorkine-Hornung (2017). [Scalable Locally Injective Mappings](https://igl.ethz.ch/projects/slim/). The comparison calls [libigl](https://github.com/libigl/libigl/blob/main/include/igl/slim.cpp) through the [Python bindings](https://pypi.org/project/libigl/2.6.3/).
- The [Vesuvius Challenge discussion of open problems](https://vesuviuschallenge.org/2026_open_problems) describes the need for low-distortion parameterizations and the relationship between surface coordinates and physical fibers.
