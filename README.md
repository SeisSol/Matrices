![badge](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/sebwolf-de/b9c4e4cac4b1c91e4645e5a319e18c9a/raw/seissol-matrices.json)

# SeisSol Matrices #

## Basis functions ##

We use the basis functions based on Jacobi polynomials as explained in appendix A of J. de la Puente, ‘Seismic Wave Simulation for Complex Rheologies on Unstructured Meshes’, PhD-Thesis, Ludwig-Maximilians-Universität München, Munich, 2008.


On triangles, we denote the polynomials as $\Phi_{k(p,q)}$, where $k$ is a multiindex, based on $p$ and $q$.
If we use basis functions for order $\mathcal{O}$, we have $\frac{1}{2} \times \mathcal{O} \times (\mathcal{O} + 1)$ basis functions.

On tetrahedrons, we denote the polynomials as $\Psi_{k(p,q,r)}$, where $l$ is a multiindex, based on $p$, $q$ and $r$.
If we use basis functions for order $\mathcal{O}$, we have $\frac{1}{6} \times \mathcal{O} \times (\mathcal{O} + 1) \times (\mathcal{O} + 2)$ basis functions.

## Matrices ##

### Discountinuos Galerkin matrices ###


| Notation           | Formula                                       | SeisSol            |
| ------------------ | --------------------------------------------- | ------------------ |
| $M_{kl}$           | $\int_T \Psi_k \Psi_l dx$                     | `M3`               |
|                    | $\int_T \Phi_k \Phi_l dx$                     | `M2`               |
| $F_{kl}^{-,j}$     | $\int_T \Psi_k \Psi_l dx$                     | `rT`               |

## Usage

Use poetry to install or use the package. In particular, consider the commands

```
# install
poetry install
# format files
poetry run black src
# run unit tests
poetry run coverage run -m nose2
```

## The matrix directory of SeisSol

`generate.py seissol` writes the files SeisSol's code generator reads from `codegen/matrices`, for one basis and
the orders asked for (see `seissol_matrices/seissol_directory.py` for the files and the tensors in them):

```
# the Dubiner basis, into the directory itself, with the points of the faults SeisSol has
poetry run python -m seissol_matrices.generate seissol --orders 2-20 \
    --output-dir codegen/matrices --reference-dir codegen/matrices
# another basis, into a directory of its own, compressed with xz
poetry run python -m seissol_matrices.generate seissol --basis bernstein --orders 2-10 \
    --output-dir codegen/matrices/bernstein --reference-dir codegen/matrices --compress
```

`--reference-dir` takes the points and weights of a fault from the files there, so that a fault keeps its points;
the other rules come from `quad_points`. For the Dubiner basis it also copies the files there that do not depend on
the basis and are not computed here, the matrices of the equations and the sampling directions
(`seissol_directory.SHARED_FILES`), so that a build of SeisSol can take the directory as it is, for instance one
with the orders above 8 only. `tools/compare_matrix_directories.py` compares two such directories file
by file: written for the orders 2 to 8, the three bases have the tensors of SeisSol's files, with the same zeros
and values within 1e-13 (the Bernstein basis within 2e-11, the rounding of its files there), apart from tensors
SeisSol does not read. The volume quadrature (the initial condition, the error of an analysis, the energies) is the
point set `ip`, Stroud's conical product with order + 1 points per direction, up to order 8, and above the point
set `qp`, the symmetric rule of degree 2 order, with 469 points at order 10 against 1331
(`seissol_directory.point_sets`); the rules among the point sets carry their weights (`vWeights`).

The generator writes the orders 2 to 20 in every basis. The mass matrices of the Bernstein basis have condition
numbers up to 2.5e11 (order 20), so its operators come exactly from `seissol_matrices/bernstein_exact.py`:
rationals in closed form inverted and multiplied with FLINT (python-flint), and the values at points applied to the
exact inverses in ball arithmetic of 192 bits, each rounded to double once. Beyond the tabulated rules (degree 20),
the bilinear forms are integrated with conical product rules of any degree; the fully symmetric rules reach degree 40 on the tetrahedron and 42 on the triangle
(`quad_rules/tetrahedron/README.md`, `quad_rules/triangle/README.md`), and the nodal points are computed for every
degree (`seissol_matrices/nodal_points.py`). An integral is zero where it is at most 1e-13 of the integral of the
absolute value of its integrand (`dg_matrices.vanish`), which separates the zeros from the smallest integrals up to
order 20.
