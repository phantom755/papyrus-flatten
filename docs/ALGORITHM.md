# How the surface map is built

Papyrus Flatten takes a rectangular TIFXYZ lattice with invalid nodes, fits new planar coordinates, and constructs another regular TIFXYZ mesh. The plane is free to move at its boundary. The estimator uses only the three coordinate images and optional validity mask. A separate, opt-in CT check may omit low-signal clusters after the geometric work.

A stretched grid can make a round feature look like an ellipse. A different problem arises when saving that grid. Even when each exported node lands exactly on the source, a straight triangle between three such nodes can cut through a sharp fold. We check these two problems separately.

## Conventions

A node with index $(r,c)$ holds $P=(X,Y,Z)$ in native voxels. The nominal pitch $s$ is in voxels per lattice interval. We store planar coordinates in **row, column** order. Each cell has two possible triangles sharing the edge from its bottom left to its top right. They have right-angle vertices at the top left and bottom right of the index cell. A triangle is active when all three of its corners are valid. A missing fourth node does not preclude the other half of the cell.

On a triangle define $D=[P_r,P_c]/s$. These differences point in the increasing index directions on both halves of the cell. The $2\times2$ tensor $G=D^T D$ determines all local squared lengths.

## 1. Fit a planar length field

The goal is a planar map $F$ with Jacobian $J$ satisfying $J^T J \approx G$. Write $S$ for the positive semidefinite square root of $G$. A closed form keeps this computation cheap.

$$
S = \frac{G + \sqrt{\det G}\,I}{\sqrt{\operatorname{tr}(G)+2\sqrt{\det G}}}.
$$

We clamp small denominators and negative roundoff in the determinant, then clamp the length eigenvalues of $S$ to $[0.18,3]$. This limits the effect of isolated near-coincident points and tears on the fit. [The evaluator](../papyrus_flatten/metrics.py) uses the original, unclamped lengths. It counts rather than hides degeneracies. The software rejects a typical mean principal length outside $[0.37,2.7]$ to catch metadata such as a spacing written in the density field. This test may also reject legitimate extreme anisotropy.

Parameterize $F$ as the identity plus a two-component displacement $U$. Begin with a target rotation $R=I$. For each displacement component solve the least-squares gradient integration with target $RS-I$. On the next step compute the nearest proper planar rotation from $M=JS^T$. Its cosine and sine are proportional to $(M_{00}+M_{11}, M_{10}-M_{01})$, using a small denominator floor. Alternate ten times in the default 16-step fit.

The point of using the grid is that each gradient term uses vertical or horizontal edges. Each interior edge has two contributions. For the first solve we duplicate the sole contribution on outer edges. We initialize a missing face from the nearest active metric on the same side of a cell, or use identity if the entire side is absent. From step two onward the missing faces and exterior contributions use the **previous** edge difference. This acts as a proximal term. It keeps the matrix fixed as the targets change. No XYZ sample, annotation or output support is created inside a hole. Disconnected pieces still influence the planar placement of one another through the initialization and the regularization.

## 2. Integrate with a cosine transform

Let $L$ be the unweighted graph Laplacian of the full rectangle. Accumulate a signed divergence $B$ from the edge targets. The first solves have normal equations $2LU=B$. The type-II orthonormal discrete cosine transform diagonalizes this Laplacian. At frequency $(i,j)$ divide by

$$
2\left(4\sin^2\frac{\pi i}{2H} + 4\sin^2\frac{\pi j}{2W}\right).
$$

Set the constant mode to zero to choose a translation. The solver needs a rectangular set of arrays, no sparse factorization and no pinned point. An integration costs $O(HW\log(HW))$ and works in $O(HW)$ memory. Very sparse, extremely large bounding rectangles can still be expensive. This complexity statement applies to the integration, not the cost of enumerating raster samples or overlay intersections.

For the last six updates we emphasize compressed directions. Let $\ell\le h$ be the bounded eigenvalues of $S$, and let $k=(h/\ell)^{1/4}$. Construct $W$ in the eigenbasis of $S$. Its weights along the short and long directions are respectively $k/\sqrt{h\ell}$ and $1/(k\sqrt{h\ell})$, clamped to $[0.2,1.75]$. Use $M=JWS^T$ to update the rotation. Integrate $(RS-J)W$ as a displacement **increment** with zero residual on missing faces and unpaired boundary contributions. For other iteration counts, the last phase takes the smaller of six and half the requested iterations rounded down. The count is fixed. Convergence to a global optimum is not assumed.

## 3. Check the whole rectangle

A positive local determinant alone does not exclude overlap between distant patches. We require the smallest eigenvalue of $(J+J^T)/2$ to be at least $m=0.03$ on every triangle, **including those used only to extend the planar map through holes**.

When this value is below 0.035, lift the low eigenvalues of the symmetric part locally toward 0.18. Integrate the change with relaxation 1.65. Repeat up to 12 times. If the lowest eigenvalue $a$ is still too small, multiply the entire displacement by

$$
\alpha=\min\left(1,\frac{1-0.032}{\max(10^{-8},1-a)}\right).
$$

Blending toward the identity moves the worst symmetric eigenvalue to $1+\alpha(a-1)$. A final float64 check rejects the map if the bound fails. This constraint can cost some accuracy on regions that would benefit from substantial rotation. The saved report includes the initial margin, corrections and final fraction of the displacement.

**Why the test is global.** Given $x,y$ in the rectangle, put $d=y-x$. The map is continuous and affine on each triangle. Integrating the directional derivative along the segment gives

$$
d^T (F(y)-F(x)) = \int_0^1 d^T J(x+td)d\,dt \ge m\,\|d\|^2 .
$$

On an edge the two faces have the same tangential derivative. The segment stays inside the rectangle. Distinct points therefore cannot coincide in the plane. This concerns the planar map. A mistake or self-intersection in the input 3D sheet can remain.

## 4. Return to a regular lattice

Multiply the fitted planar coordinates by $s/s_{\rm out}$ and shift by the integer origin. For each active source triangle enumerate integer target points within its bounding box, solve the two-by-two inverse affine map and interpolate XYZ barycentrically. Store both directions of the correspondence. The source coordinates stay in float64, the new coordinate TIFFs are float32.

Keeping only covered **nodes** is insufficient. A new output face can bridge an unmeasured stripe or entirely enclose a small hole. We extract source edges incident to exactly one active triangle, then clip each mapped boundary segment against open output triangle interiors. A cut rejects the face. A second test requires its centroid to be covered. Once a face interior contains no boundary segment, the connected interior is on one side of the boundary and the centroid identifies which. We clear the right-angle corner of rejected faces. Some adjacent good faces can disappear too. Membership calculations use small floating-point tolerances. This reasoning depends on the stated triangulation. A downstream tool using another diagonal, a spline, hole filling or bilinear quads changes the surface.

## 5. Bound the added 3D error

For an exported face let $Q(t)$ be its linear XYZ interpolation, and let $P(F^{-1}(t))$ be the position of that same planar point on the source. In these expressions $F$ includes the output scale and origin. The quantity checked in [drift.py](../papyrus_flatten/drift.py) is

$$
\max_{t\ \mathrm{on\ face}}\ \| Q(t)-P(F^{-1}(t))\|_2 .
$$

Intersect that face with each mapped original triangle. On a nonempty intersection the difference is affine and its norm is convex. Every point of this convex polygon is a convex combination of polygon vertices, so the largest error occurs at a vertex. The routine measures all three types of vertices.

1. For output nodes we evaluate the stored inverse correspondence before rounding the 3D coordinates to float32.
2. For active original nodes we interpolate the exported surface at their projected locations.
3. For each active original edge we enumerate its intersections with the integer horizontal, vertical and anti-diagonal lines of the new mesh. We compare linear interpolation from each side at the same position. Both incident output faces receive the error. Endpoints suffice for collinear overlaps.

These checks evaluate the piecewise-linear maximum up to floating-point error. [Independent tests](../tests/test_drift.py) intersect triangle pairs by polygon clipping and compare the maxima, including coincidences and subcell peaks.

A face above the requested tolerance must lose at least one corner. A deterministic greedy pass starts with vertices incident to six violating faces, decreases to one and re-evaluates after each group. Coloring by $(r-c)\bmod 3$ ensures that no two vertices in a group share a triangle. We verify that no remaining face violates the threshold. This is a conservative cover, with no claim of minimizing the lost area. No neighbor is moved. An isolated valid node can remain without any incident face.

The default three-voxel limit is a geometric engineering choice. It does not certify that a sheet is authentic, that a separate layer is farther away, or that the input is accurate to three voxels. For maximum fidelity, use the planar map on the original triangles directly.

## 6. Optional CT evidence

When requested, [evidence.py](../papyrus_flatten/evidence.py) samples the native scan at offsets in $\{-2,0,2\}^3$ around every retained output vertex. Take the maximum at each node. Flag four-connected groups of at least three nodes whose maxima fall below half the median maximum for that patch. The screened export withholds those nodes. There is no displacement or interpolation across the resulting gaps. The feature assumes a correctly registered 8-bit scan with a reasonably consistent intensity scale, and mostly supported material. A dark sheet can be real. Adjacent bright material can hide a bad fit. Inspect a second unscreened copy alongside this result.

## Relationship to prior work

[Local/global mesh parameterization](https://www.cs.harvard.edu/~sjg/papers/arap.pdf) by Liu, Zhang, Xu, Gotsman and Gortler describes alternating local rotations and global solves. [Scalable Locally Injective Mappings](https://igl.ethz.ch/projects/slim/) by Rabinovich, Poranne, Panozzo and Sorkine-Hornung supplies the comparison method. The [Vesuvius Challenge discussion of open problems](https://vesuviuschallenge.org/2026_open_problems) describes the role of SLIM in virtual unwrapping. The [VC3D code](https://github.com/ScrollPrize/villa/blob/main/volume-cartographer/libs/flatboi/flatboi.cpp) includes application choices beyond the library operation measured here.

This implementation combines a fixed rectangular cosine solve with missing-face updates, a global monotonicity check and an explicit 3D interpolation error bound during TIFXYZ export. The distinctive use case is a perforated regular mesh that needs another regular sampling grid and traceable correspondences. The derivations above do not claim priority for the underlying numerical techniques.
