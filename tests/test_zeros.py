#!/usr/bin/env python3

import unittest

import numpy as np

from seissol_matrices import bernstein_matrices, dg_matrices


def bernstein_derivative_pattern(degree, d):
    """Where the derivative d / d_x_d of the Bernstein basis of a degree, in the
    basis of that degree (elevation after stencil), does not vanish, summed in
    exact arithmetic."""
    stencil = {}
    for (b, c), value in bernstein_matrices.derivative_entries(degree, 3, d).items():
        stencil.setdefault(b, []).append((c, value))
    sums = {}
    for (a, b), weight in bernstein_matrices.elevation_entries(degree, 3).items():
        for c, value in stencil.get(b, []):
            sums[(a, c)] = sums.get((a, c), 0) + weight * value
    n = bernstein_matrices.count(degree, 3)
    pattern = np.zeros((n, n), dtype=bool)
    for (a, c), value in sums.items():
        pattern[a, c] = value != 0
    return pattern


class test_zeros(unittest.TestCase):
    def test_snap_zeros(self):
        tensor = np.array([[2.0, 1e-13], [-1.5e-12, -2.5e-12]])
        np.testing.assert_array_equal(
            dg_matrices.snap_zeros(tensor, 1e-12), [[2.0, 0.0], [0.0, -2.5e-12]]
        )
        np.testing.assert_array_equal(
            dg_matrices.snap_zeros(np.zeros((2, 3)), 1e-12), np.zeros((2, 3))
        )

    def test_vanish(self):
        # an integral vanishes by the integral of the absolute value of its
        # integrand, not by the largest integral
        weights = np.array([1.0, 1.0])
        f = np.array([[1.0, 2.0**20], [-1.0, 2.0**20]])
        g = np.array([[1.0, 2.0**-20], [1.0, 2.0**-20]])
        integrals, bound = dg_matrices.integrate("q,qa,qb->ab", weights, f, g)
        np.testing.assert_array_equal(integrals, [[0.0, 0.0], [2.0**21, 2.0]])
        np.testing.assert_array_equal(bound, [[2.0, 2.0**-19], [2.0**21, 2.0]])
        # the rounding of an integral that cancels
        integrals[0, 0] = 1e-15
        vanished = dg_matrices.vanish(integrals, bound)
        self.assertEqual(vanished[0, 0], 0.0)
        # small against the largest integral, not against its own integrand
        self.assertEqual(vanished[1, 1], 2.0)

    def test_diagonal_solve(self):
        # a diagonal mass matrix divides, and keeps the zeros of what it divides
        mass = np.diag([2.0, 0.5, 4.0])
        rhs = np.array([[1.0, 0.0], [0.0, 3.0], [1e-30, -2.0]])
        np.testing.assert_array_equal(
            dg_matrices.operator_solve(mass, rhs),
            [[0.5, 0.0], [0.0, 6.0], [2.5e-31, -0.5]],
        )
        np.testing.assert_array_equal(
            dg_matrices.operator_solve(mass, np.array([2.0, 1.0, 0.0])), [1.0, 2.0, 0.0]
        )

    def test_high_order_zeros(self):
        # at order 14 the derivatives have entries below 1e-10 of their largest
        # one; their zeros are where an exact rule with other points has them too
        from quad_rules.SymmetricTet import SymmetricTet

        order = 14
        generator = dg_matrices.dg_generator(order, 3)
        other = dg_matrices.dg_generator(order, 3)
        other.quadrule_finder = SymmetricTet().find_best_rule
        smallest = 1.0
        for d in range(3):
            first, second = generator.kDivMT(d), other.kDivMT(d)
            np.testing.assert_array_equal(first != 0, second != 0)
            smallest = min(
                smallest, np.abs(first[first != 0]).min() / np.abs(first).max()
            )
        self.assertLess(smallest, 1e-10)

    def test_bernstein_face(self):
        # the Bernstein polynomials that vanish on the slanted face vanish at its
        # points, whose barycentric coordinate there is 1 - x - y - z
        for order in range(2, 6):
            generator = dg_matrices.dg_generator(order, 3, "bernstein")
            exact = generator.face_generator.mass_matrix() @ bernstein_matrices.trace(
                order - 1, 3
            )
            np.testing.assert_array_equal(generator.fMrT(3) != 0, exact != 0)

    def test_orthogonal_basis(self):
        # the mass matrices of the orthogonal basis are diagonal, and what is
        # computed from them has its zeros where the integrals have theirs
        for order in range(2, 6):
            generator = dg_matrices.dg_generator(order, 3)
            for M in (generator.mass_matrix(), generator.face_generator.mass_matrix()):
                self.assertTrue(np.all(M == np.diag(np.diag(M))))
            for d in range(3):
                np.testing.assert_array_equal(
                    generator.kDivM(d) != 0, generator.stiffness_matrix(d) != 0
                )
            for side in range(4):
                np.testing.assert_array_equal(
                    generator.rDivM(side) != 0, generator.fMrT(side).T != 0
                )

    def test_bernstein_solved_operators(self):
        # solved with the dense mass matrices of the Bernstein basis, the derivative
        # and the traces vanish exactly where the exact operators do
        for order in range(2, 9):
            degree = order - 1
            generator = dg_matrices.dg_generator(order, 3, "bernstein")
            for d in range(3):
                np.testing.assert_array_equal(
                    generator.kDivMT(d) != 0,
                    bernstein_derivative_pattern(degree, d),
                    err_msg=f"order {order}, direction {d}",
                )
            for face in range(4):
                for ranks in dg_matrices.FACE_ORIENTATIONS:
                    np.testing.assert_array_equal(
                        generator.canonical_rT(face, ranks) != 0,
                        bernstein_matrices.trace(degree, face, ranks) != 0,
                        err_msg=f"order {order}, face {face}, orientation {ranks}",
                    )


if __name__ == "__main__":
    unittest.main()
