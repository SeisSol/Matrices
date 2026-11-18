#!/usr/bin/env python3

import math
import unittest

import numpy as np
from flint import fmpq, fmpq_mat

from seissol_matrices import (
    bernstein_exact,
    bernstein_matrices,
    dg_matrices,
    plasticity_matrices,
)


class test_bernstein_exact(unittest.TestCase):
    def test_against_quadrature(self):
        # at low orders, where a solve in double holds, the exact operators are
        # those of the quadrature, to rounding
        for order in (2, 3, 5):
            m = order - 1
            generic = dg_matrices.dg_generator(order, 3, "bernstein")
            # a generator of the quadrature: the forms in double
            generic.exact = lambda: False
            generic.face_generator.exact = lambda: False
            exact = dg_matrices.dg_generator(order, 3, "bernstein")
            pairs = [(exact.mass_matrix(), generic.mass_matrix())]
            for d in range(3):
                pairs.append((exact.kDivM(d), generic.kDivM(d)))
                pairs.append((exact.kDivMT(d), generic.kDivMT(d)))
            for face in range(4):
                pairs.append((exact.rDivM(face), generic.rDivM(face)))
                pairs.append((exact.fMrT(face), generic.fMrT(face)))
                pairs.append((exact.rT(face), generic.rT(face)))
            for line in range(3):
                pairs.append((exact.fP(line), generic.fP(line)))
            for a, b in pairs:
                np.testing.assert_allclose(
                    a, b, rtol=0, atol=1e-13 * np.abs(b).max(), err_msg=f"order {order}"
                )
            np.testing.assert_allclose(
                exact.basis_integrals(),
                [1.0 / (6 * math.comb(m + 3, 3))] * bernstein_matrices.count(m, 3),
            )

    def test_inverse(self):
        # the inverse of the mass matrix is exact
        for m in (3, 9):
            for dim in (2, 3):
                product = bernstein_exact.inverse_mass(m, dim) * bernstein_exact.mass(
                    m, m, dim
                )
                n = bernstein_matrices.count(m, dim)
                identity = fmpq_mat(n, n)
                for i in range(n):
                    identity[i, i] = 1
                self.assertEqual(product, identity)

    def test_high_order_operators(self):
        # at order 14, beyond what a solve in double holds: the derivative is the
        # sparse operator E D, the lift is its factorisation, and the projection
        # from the points of the symmetric rule reproduces the basis
        order = 14
        m = order - 1
        generator = dg_matrices.dg_generator(order, 3, "bernstein")
        for d in range(3):
            exact = bernstein_matrices.elevation(m, 3) @ bernstein_matrices.derivative(
                m, 3, d
            )
            np.testing.assert_allclose(generator.kDivMT(d), exact, rtol=0, atol=1e-13)
        inverse = bernstein_exact.inverse_mass(m, 3)
        for face in range(4):
            lifting = inverse * bernstein_exact.trace(m, face).transpose()
            np.testing.assert_array_equal(
                generator.rDivM(face), bernstein_exact.to_numpy(lifting)
            )
            lift = bernstein_exact.to_numpy(lifting * bernstein_exact.mass(m, m, 2))
            np.testing.assert_allclose(
                lift,
                bernstein_matrices.lift(m, face),
                rtol=0,
                atol=1e-13 * np.abs(lift).max(),
            )
        plasticity = plasticity_matrices.PlasticityGenerator(order, "bernstein")
        v = plasticity.generate_Vandermonde("sq")
        vInv = plasticity.generate_Vandermonde_inv("sq")
        np.testing.assert_allclose(vInv @ v, np.eye(v.shape[1]), rtol=0, atol=1e-10)
        # the nodal points: a square system
        v = plasticity.generate_Vandermonde("nb")
        vInv = plasticity.generate_Vandermonde_inv("nb")
        np.testing.assert_allclose(vInv @ v, np.eye(v.shape[1]), rtol=0, atol=1e-8)

    def test_projection(self):
        # the derivative from degree 4 into degree 3, and the elevations
        for d in range(3):
            np.testing.assert_allclose(
                dg_matrices.projection(4, 5, "bernstein", d),
                bernstein_matrices.derivative(4, 3, d),
                rtol=0,
                atol=1e-14,
            )
        np.testing.assert_allclose(
            dg_matrices.projection(5, 4, "bernstein"),
            bernstein_matrices.elevation(4, 3),
            rtol=0,
            atol=1e-15,
        )

    def test_change_of_basis(self):
        # into the Bernstein basis and back, at order 12
        order = 12
        forth = dg_matrices.basis_change(order, 3, "dubiner", "bernstein")
        back = dg_matrices.basis_change(order, 3, "bernstein", "dubiner")
        np.testing.assert_allclose(
            back @ forth, np.eye(back.shape[0]), rtol=0, atol=1e-10
        )

    def test_rounding(self):
        # every result is rounded to the nearest double once
        third = fmpq_mat(1, 1, [fmpq(1, 3)])
        self.assertEqual(bernstein_exact.to_numpy(third)[0, 0], 1.0 / 3.0)
        # the mass matrix of degree 0 on the tetrahedron is 1/6
        result = bernstein_exact.apply_inverse_mass(0, 3, np.array([1.0 / 6.0]))
        self.assertEqual(result.shape, (1,))
        self.assertEqual(result[0], 1.0)
        self.assertEqual(
            bernstein_exact.solve(np.array([[3.0]]), np.array([[1.0]]))[0, 0], 1.0 / 3.0
        )


if __name__ == "__main__":
    unittest.main()
