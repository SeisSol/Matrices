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
            dg_matrices.snap_zeros(tensor), [[2.0, 0.0], [0.0, -2.5e-12]]
        )
        np.testing.assert_array_equal(
            dg_matrices.snap_zeros(np.zeros((2, 3))), np.zeros((2, 3))
        )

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
