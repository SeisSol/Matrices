#!/usr/bin/env python3

import math
import unittest
from fractions import Fraction

import numpy as np
from scipy.special import roots_jacobi

from quad_rules.GaussJacobi import GaussJacobi


def moment(a, k):
    """The integral of (1 - x)^a x^k over [-1, 1], exactly."""
    total = Fraction(0)
    for i in range(a + 1):
        power = k + i
        if power % 2 == 0:
            total += math.comb(a, i) * (-1) ** i * Fraction(2, power + 1)
    return total


class test_gauss_jacobi(unittest.TestCase):
    def test_exact(self):
        for a in (0, 1, 2):
            for n in (1, 2, 5, 21, 30, 40, 44):
                nodes, weights = GaussJacobi(a, 0).compute_nodes_and_weights(n)
                self.assertEqual(nodes.shape, (n,))
                self.assertTrue(np.all(np.diff(nodes) < 0), "descending nodes")
                self.assertGreater(weights.min(), 0.0)
                for k in range(2 * n):
                    exact = float(moment(a, k))
                    scale = float(sum(abs(moment(a, j)) for j in (k, k + 1)))
                    value = np.dot(weights, nodes**k)
                    self.assertLess(abs(value - exact), 1e-14 * scale, f"{a} {n} {k}")

    def test_nodes(self):
        # the nodes are those of scipy, to rounding
        for a in (0, 1, 2):
            for n in (3, 20, 40):
                nodes, _ = GaussJacobi(a, 0).compute_nodes_and_weights(n)
                reference, _ = roots_jacobi(n, a, 0)
                np.testing.assert_allclose(nodes[::-1], reference, rtol=0, atol=1e-15)

    def test_copies(self):
        # a caller may change what it is given without changing the next rule
        nodes, weights = GaussJacobi(0, 0).compute_nodes_and_weights(4)
        nodes[:] = 0.0
        again, _ = GaussJacobi(0, 0).compute_nodes_and_weights(4)
        self.assertTrue(np.all(again != 0.0))


if __name__ == "__main__":
    unittest.main()
