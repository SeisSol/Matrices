#!/usr/bin/env python3

import numpy as np
from seissol_matrices import (
    basis_functions,
    bernstein_exact,
    dg_matrices,
    json_io,
    nodal_points,
)


class NodalBoundaryGenerator:
    """The matrices of a boundary condition given at the nodal points of a face
    (nodal_points.triangle of the degree of the scheme)."""

    def __init__(self, order, family="dubiner"):
        self.bf2_generator = basis_functions.generator(family, 2, order)
        self.dg2_generator = dg_matrices.dg_generator(order, d=2, family=family)
        self.dg3_generator = dg_matrices.dg_generator(order, d=3, family=family)

        self.nodes = nodal_points.triangle(order - 1)
        self.vandermonde = self.generate_Vandermonde()
        self.mass_matrix_2d = self.dg2_generator.mass_matrix()
        self.rTs = [self.dg3_generator.rT(faceid) for faceid in range(4)]

    def generate_Vandermonde(self):
        m = self.bf2_generator.number_of_basis_functions()
        assert self.nodes.shape[0] == m
        return self.bf2_generator.eval_all(self.nodes.T)

    def generate_V2mTo2n(self):
        return self.vandermonde

    def generate_V2nTo2m(self):
        if self.dg2_generator.exact():
            m = self.dg2_generator.degree()
            return bernstein_exact.solve(
                self.vandermonde,
                np.eye(self.vandermonde.shape[0]),
                left=bernstein_exact.mass(m, m, 2),
            )
        return self.mass_matrix_2d @ np.linalg.inv(self.vandermonde)

    def generate_MV2nTo2m(self):
        if self.dg2_generator.exact():
            return bernstein_exact.solve(
                self.vandermonde, np.eye(self.vandermonde.shape[0])
            )
        return np.linalg.inv(self.vandermonde)

    def generate_V3mTo2nFace(self, faceid):
        return self.vandermonde @ self.rTs[faceid]


def main():
    for order in range(2, 8):
        nb_generator = NodalBoundaryGenerator(order)
        filename = f"output/nodalBoundary_matrices_{order}.json"
        json_io.write_matrix(nb_generator.nodes, "nodes2D", filename)
        json_io.write_matrix(nb_generator.generate_V2mTo2n(), "V2mTo2n", filename)
        for faceid in range(4):
            json_io.write_matrix(
                nb_generator.generate_V3mTo2nFace(faceid),
                f"V3mTo2nFace({faceid})",
                filename,
            )


if __name__ == "__main__":
    main()
