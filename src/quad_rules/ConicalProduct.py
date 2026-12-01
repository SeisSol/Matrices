import numpy as np

from quad_rules.GaussJacobi import GaussJacobi
from quad_rules.QuadRule import QuadRule


class ConicalProduct(QuadRule):
    """
    Stroud's conical product rules on the reference triangle (dim 2) or
    tetrahedron (dim 3), for any degree: the collapsed coordinates of the simplex
    each get a Gauss-Jacobi rule of n points, whose weight absorbs the Jacobian of
    the collapse, so that the rule with n points per direction is exact up to
    degree 2 n - 1. find_best_rule(degree) is the rule with the fewest points
    per direction for the degree.

    The points have positive weights and lie inside the element; they are not
    symmetric. The reference elements are those of quad_rules (see Quadrature).
    """

    def __init__(self, dim):
        if dim not in (2, 3):
            raise ValueError(f"no conical product rule in dimension {dim}")
        self.dim = dim

    def find_best_rule(self, degree):
        return self.compute_nodes_and_weights(max(degree, 0) // 2 + 1)

    def compute_nodes_and_weights(self, n):
        """The rule with n points per direction, on the reference element."""
        # the unit simplex: x_0 = (1 + t_0) / 2 with the weight (1 - t)^(dim - 1),
        # x_k = (1 + t_k) / 2 (1 - x_0 - ... - x_(k-1)) with (1 - t)^(dim - 1 - k)
        rules = [
            GaussJacobi(self.dim - 1 - k, 0).compute_nodes_and_weights(n)
            for k in range(self.dim)
        ]
        grids = np.meshgrid(*[nodes for nodes, _ in rules], indexing="ij")
        weights = np.ones([n] * self.dim)
        for k, (_, w) in enumerate(rules):
            shape = [1] * self.dim
            shape[k] = n
            weights = weights * w.reshape(shape)
        unit = np.zeros((n**self.dim, self.dim))
        remaining = np.ones(n**self.dim)
        for k in range(self.dim):
            unit[:, k] = 0.5 * (1.0 + grids[k].reshape(-1)) * remaining
            remaining = remaining - unit[:, k]
        # the collapse scales by 1/2 per direction and the weights by 1/2 more per
        # direction beyond the first for the factors (1 - x) absorbed into them;
        # the reference element has 2^dim times the measure of the unit simplex
        scale = 0.5 ** (self.dim * (self.dim + 1) // 2) * 2.0**self.dim
        return 2.0 * unit - 1.0, scale * weights.reshape(-1)
