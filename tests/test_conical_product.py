#!/usr/bin/env python3

import math
import unittest

import numpy as np

from quad_rules import Quadrature
from quad_rules.ConicalProduct import ConicalProduct


class test_conical_product(unittest.TestCase):
    def test_exact(self):
        for dim, corners, degrees in (
            (2, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), (0, 7, 22, 41)),
            (3, np.eye(4, 3, -1), (0, 7, 22, 43)),
        ):
            for degree in degrees:
                points, weights = ConicalProduct(dim).find_best_rule(degree)
                self.assertGreater(weights.min(), 0.0)
                unit, unit_weights = Quadrature.transform(points, weights, corners)
                lam = np.column_stack([1.0 - unit.sum(axis=1), unit])
                self.assertGreater(lam.min(), 0.0)
                rng = np.random.default_rng(degree)
                for _ in range(20):
                    powers = rng.multinomial(degree, np.ones(dim + 1) / (dim + 1))[1:]
                    exact = math.prod(
                        math.factorial(p) for p in powers
                    ) / math.factorial(sum(powers) + dim)
                    value = np.dot(unit_weights, np.prod(unit**powers, axis=1))
                    self.assertLess(
                        abs(value - exact), 1e-13 * exact, f"{dim} {degree}"
                    )


if __name__ == "__main__":
    unittest.main()
