import math
from decimal import Decimal, localcontext
from functools import lru_cache

import numpy as np
from scipy.special import roots_jacobi

from quad_rules.QuadRule import QuadRule

#: The digits the nodes and weights are computed to before they are rounded to
#: double once.
DIGITS = 40


class GaussJacobi(QuadRule):
    """
    The Gauss-Jacobi rule with n points on [-1, 1] for the weight
    (1 - x)^alpha (1 + x)^beta (alpha, beta integers), exact up to degree
    2 n - 1, with the nodes in descending order; find_best_rule(n) is the rule
    with n points.

    The nodes are the roots of the Jacobi polynomial P_n, found by Newton's method
    in decimal arithmetic of DIGITS digits from the nodes of scipy, and the weights
    follow from

        w_i = 2^(a + b + 1) (n + a)! (n + b)! / ((n + a + b)! n!)
              / ((1 - x_i^2) P_n'(x_i)^2),

    so that both are rounded to double once, for any number of points.
    """

    def __init__(self, alpha, beta):
        self.a = alpha
        self.b = beta

    def compute_nodes_and_weights(self, n):
        nodes, weights = _rule(self.a, self.b, n)
        return nodes.copy(), weights.copy()


@lru_cache(maxsize=None)
def _rule(a, b, n):
    if n < 1:
        raise ValueError(f"a Gauss-Jacobi rule has at least one point, not {n}")
    guesses, _ = roots_jacobi(n, a, b)
    nodes = np.zeros(n)
    weights = np.zeros(n)
    with localcontext() as context:
        context.prec = DIGITS + 10
        factor = Decimal(
            2 ** (a + b + 1) * math.factorial(n + a) * math.factorial(n + b)
        ) / Decimal(math.factorial(n + a + b) * math.factorial(n))
        tolerance = Decimal(10) ** (-DIGITS - 2)
        for i, guess in enumerate(guesses[::-1]):
            x = Decimal(float(guess))
            for _ in range(50):
                step = jacobi_polynomial(n, a, b, x) / jacobi_derivative(n, a, b, x)
                x -= step
                if abs(step) < tolerance:
                    break
            else:
                raise ArithmeticError(
                    f"no convergence to node {i} of the Gauss-Jacobi rule "
                    f"({a}, {b}) with {n} points"
                )
            derivative = jacobi_derivative(n, a, b, x)
            weight = factor / ((1 - x * x) * derivative * derivative)
            nodes[i] = float(x)
            weights[i] = float(weight)
    if np.any(np.diff(nodes) >= 0):
        raise ArithmeticError(
            f"the nodes of the Gauss-Jacobi rule ({a}, {b}) with {n} points "
            "are not distinct"
        )
    return nodes, weights


def jacobi_polynomial(n, a, b, x):
    """P_n^(a, b)(x) by its three-term recurrence, in the arithmetic of x (float or
    Decimal) with integer a and b."""
    if n == 0:
        return x * 0 + 1
    p_1 = x * 0 + 1
    p = ((a - b) + (a + b + 2) * x) / 2
    for m in range(2, n + 1):
        p_2 = p_1
        p_1 = p
        c = 2 * m + a + b
        p = (
            (c - 1) * ((a * a - b * b) + c * (c - 2) * x) * p_1
            - 2 * (m + a - 1) * (m + b - 1) * c * p_2
        ) / (2 * m * (m + a + b) * (c - 2))
    return p


def jacobi_derivative(n, a, b, x):
    """The derivative of P_n^(a, b) at x, (n + a + b + 1) / 2 P_(n-1)^(a+1, b+1)(x)."""
    if n == 0:
        return x * 0
    return (n + a + b + 1) * jacobi_polynomial(n - 1, a + 1, b + 1, x) / 2


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    x = np.linspace(-1, 1, 101)
    n = 5
    y = [jacobi_polynomial(n, 0, 0, s) for s in x]
    dy = [jacobi_derivative(n, 0, 0, s) for s in x]
    nodes, weights = GaussJacobi(0, 0).compute_nodes_and_weights(n)
    plt.plot(x, y)
    plt.scatter(nodes, np.zeros(nodes.shape))
    plt.show()
