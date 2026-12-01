#!/usr/bin/env python3

import numpy as np
import quad_rules.Quadrature
import quad_rules.SymmetricTet
from seissol_matrices import (
    basis_functions,
    bernstein_exact,
    dg_matrices,
    json_io,
    nodal_points,
)
from seissol_matrices.plasticity import stroud

UNIT_TETRAHEDRON = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)


class PlasticityGenerator:
    def __init__(self, order, family="dubiner"):
        self.family = family
        self.bf3_generator = basis_functions.generator(family, 3, order)
        self.dg3_generator = dg_matrices.dg_generator(order, d=3, family=family)
        self.order = order

    def quadrature_rule(self, mode):
        """
        The points and weights (on the unit tetrahedron) of the quadrature rule
        a mode projects with:
        ip:  the conical-product (Stroud) rule with order + 1 points per direction
        sq:  the fully symmetric rule with the fewest points that is exact for the
             product of two basis functions, i.e. up to degree 2 * (order - 1)
        sq3: the same for the product of three basis functions, i.e. up to degree
             3 * (order - 1), so that the projection of a source quadratic in the
             state is exact, and at least up to the degree of ip, 2 * order + 1,
             which is the higher one below order 4
        qp:  the same for the square of a polynomial of degree order, i.e. up to
             degree 2 * order: the error of the scheme leads with such a
             polynomial, so that the norm of an error is exact for its leading
             part, and a projection exact up to degree order + 1
        """
        assert mode in ["ip", "sq", "sq3", "qp"]
        if mode == "ip":
            return stroud.stroud(self.order + 1)
        if mode == "sq":
            degree = 2 * (self.order - 1)
        elif mode == "qp":
            degree = 2 * self.order
        else:
            degree = max(3 * (self.order - 1), 2 * self.order + 1)
        points, weights = quad_rules.SymmetricTet.SymmetricTet().find_best_rule(degree)
        return quad_rules.Quadrature.transform(points, weights, UNIT_TETRAHEDRON)

    def nodes(self, mode):
        assert mode in ["ip", "nb", "sq", "sq3", "qp"]
        if mode == "nb":
            nodes = nodal_points.tetrahedron(self.order - 1)
        else:
            nodes, _ = self.quadrature_rule(mode)

        return nodes

    def _basis(self, degree):
        if degree is None:
            return self.bf3_generator
        return basis_functions.generator(self.family, 3, degree + 1)

    def generate_Vandermonde(self, mode, degree=None):
        """The basis at the points, shape (points, functions): of the scheme, or of
        `degree` for the time derivatives of the predictor, which a basis that is
        not hierarchical represents with fewer functions of their own."""
        return self._basis(degree).eval_all(self.nodes(mode).T)

    def generate_VandermondeDerivative(self, mode):
        nodes = self.nodes(mode).T
        return np.stack([self.bf3_generator.eval_diff_all(nodes, k) for k in range(3)])

    def generate_Vandermonde_inv(self, mode, degree=None):
        """
        The map from values at the points back to the basis (of the scheme, or of
        `degree`): the inverse of the Vandermonde matrix for the nodal points (nb),
        and the L2 projection with the quadrature rule otherwise, M^-1 V^T W.
        """
        scheme = degree is None or degree == self.order - 1
        vandermonde = self.generate_Vandermonde(mode, degree)
        exact = self.dg3_generator.exact()
        if mode == "nb":
            if not scheme:
                raise ValueError(
                    "the nodal points are unisolvent for the degree of the scheme alone"
                )
            identity = np.eye(vandermonde.shape[0])
            if exact:
                return bernstein_exact.solve(vandermonde, identity)
            return np.linalg.solve(vandermonde, identity)
        _, weights = self.quadrature_rule(mode)
        moments = vandermonde.T * weights[None, :]
        if exact:
            return bernstein_exact.apply_inverse_mass(
                self.order - 1 if scheme else degree, 3, moments
            )
        if scheme:
            mass = self.dg3_generator.mass_matrix()
        else:
            mass = dg_matrices.dg_generator(degree + 1, 3, self.family).mass_matrix()
        return np.linalg.solve(mass, moments)


if __name__ == "__main__":
    for mode in ["nb", "ip", "sq", "sq3"]:
        for order in range(2, 9):
            generator = PlasticityGenerator(order)
            nodes = generator.nodes(mode)
            vandermonde = generator.generate_Vandermonde(mode)
            vandermondeDerivative = generator.generate_VandermondeDerivative(mode)
            vandermonde_inv = generator.generate_Vandermonde_inv(mode)
            filename = f"output/plasticity-{mode}-matrices-{order}.json"
            json_io.write_matrix(nodes, "vNodes", filename)
            json_io.write_matrix(vandermonde, "v", filename)
            json_io.write_matrix(vandermondeDerivative, "vD", filename)
            json_io.write_matrix(vandermonde_inv, "vInv", filename)
