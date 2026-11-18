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
the other rules come from `quad_points`. `tools/compare_matrix_directories.py` compares two such directories file
by file: written for the orders 2 to 8, the three bases have the tensors of SeisSol's files, with the same zeros
and values within 1e-13 (the Bernstein basis within 2e-11), apart from tensors SeisSol does not read.

The generator writes the orders 2 to 20, the Bernstein basis the orders 2 to 10 (`generate.ORDER_LIMITS`: its
operators are solved with mass matrices whose condition number grows to 2.9e5 at order 10 and 4.5e6 at
order 12). Beyond the tabulated rules (degree 20), the bilinear forms are integrated with conical product rules of
any degree; the fully symmetric rules reach degree 40 on the tetrahedron and 42 on the triangle
(`quad_rules/tetrahedron/README.md`, `quad_rules/triangle/README.md`), and the nodal points are computed for every
degree (`seissol_matrices/nodal_points.py`). An integral is zero where it is at most 1e-13 of the integral of the
absolute value of its integrand (`dg_matrices.vanish`), which separates the zeros from the smallest integrals up to
order 20.
