#!/usr/bin/env python3

import itertools
import math
import unittest

import numpy as np
from scipy.spatial import cKDTree

from seissol_matrices import basis_functions, nodal_points

DEGREES = range(0, 20)


def barycentric(points):
    return np.column_stack([1.0 - points.sum(axis=1), points])


class test_nodal_points(unittest.TestCase):
    def test_count_and_inside(self):
        for degree in DEGREES:
            triangle = nodal_points.triangle(degree)
            tetrahedron = nodal_points.tetrahedron(degree)
            self.assertEqual(triangle.shape, (math.comb(degree + 2, 2), 2))
            self.assertEqual(tetrahedron.shape, (math.comb(degree + 3, 3), 3))
            self.assertGreater(barycentric(triangle).min(), -1e-14)
            self.assertGreater(barycentric(tetrahedron).min(), -1e-14)

    def test_unisolvent(self):
        # the Vandermonde matrices of the orthonormal bases stay well conditioned
        for degree in DEGREES:
            for dim, points in (
                (2, nodal_points.triangle(degree)),
                (3, nodal_points.tetrahedron(degree)),
            ):
                basis = basis_functions.generator("dubiner-normalized", dim, degree + 1)
                condition = np.linalg.cond(basis.eval_all(points.T))
                self.assertLess(condition, 3e4, f"degree {degree}, dimension {dim}")

    def test_edges_are_gauss_lobatto(self):
        for degree in range(1, 20):
            expected = 0.5 * (nodal_points.gauss_lobatto(degree) + 1.0)
            triangle = nodal_points.triangle(degree)
            on_edge = np.sort(triangle[np.abs(triangle[:, 1]) < 1e-14, 0])
            np.testing.assert_allclose(on_edge, expected, atol=1e-14)
            tetrahedron = nodal_points.tetrahedron(degree)
            mask = (np.abs(tetrahedron[:, 1]) < 1e-14) & (
                np.abs(tetrahedron[:, 2]) < 1e-14
            )
            np.testing.assert_allclose(
                np.sort(tetrahedron[mask, 0]), expected, atol=1e-14
            )

    def test_symmetric(self):
        # every permutation of the vertices maps the points onto themselves
        for degree in DEGREES:
            for dim, points in (
                (2, nodal_points.triangle(degree)),
                (3, nodal_points.tetrahedron(degree)),
            ):
                lam = barycentric(points)
                tree = cKDTree(lam)
                for permutation in itertools.permutations(range(dim + 1)):
                    distance, _ = tree.query(lam[:, list(permutation)])
                    self.assertLess(distance.max(), 1e-13, f"degree {degree}")

    def test_lattice_order(self):
        # by rows of y (and layers of z), x fastest, as the equidistant points
        lattice = [(i, j) for j in range(4) for i in range(4 - j)]
        points = nodal_points.triangle(3)
        for (i, j), point in zip(lattice, points):
            if j == 0:
                self.assertAlmostEqual(point[1], 0.0, delta=1e-15)
            if i == 0:
                self.assertAlmostEqual(point[0], 0.0, delta=1e-15)
        points = nodal_points.tetrahedron(3)
        self.assertTrue(np.all(np.abs(points[:10, 2]) < 1e-15))
        np.testing.assert_allclose(points[-1], [0.0, 0.0, 1.0], atol=1e-15)


if __name__ == "__main__":
    unittest.main()
