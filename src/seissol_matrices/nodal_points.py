"""
The nodal points of the polynomials of a degree on the unit triangle and
tetrahedron: the warp & blend points of Warburton (T. Warburton, An explicit
construction of interpolation nodes on the simplex, J. Eng. Math. 56, 247–262,
2006), as Hesthaven and Warburton compute them (Nodal Discontinuous Galerkin
Methods, Springer, 2008, Nodes2D and Nodes3D), with their blending parameters
alpha optimised for the Lebesgue constant up to degree 15 and the fixed ones
beyond (5/3 on the triangle, 1 on the tetrahedron).

The points on an edge are the Gauss-Lobatto-Legendre points of the degree; on a
face of the tetrahedron they are warped as on the triangle, with the parameter
of the tetrahedron. They are ordered as the equidistant lattice they are warped
from: on the triangle by rows of y and within a row by x; on the tetrahedron by
layers of z, then by rows of y, then by x.
"""

import numpy as np
from scipy.special import eval_jacobi

from quad_rules.GaussJacobi import GaussJacobi

#: Hesthaven and Warburton's alpha of the triangle for the degrees 1 to 15.
ALPHA_TRIANGLE = (
    0.0000,
    0.0000,
    1.4152,
    0.1001,
    0.2751,
    0.9800,
    1.0999,
    1.2832,
    1.3648,
    1.4773,
    1.4959,
    1.5743,
    1.5770,
    1.6223,
    1.6258,
)

#: Hesthaven and Warburton's alpha of the tetrahedron for the degrees 1 to 15.
ALPHA_TETRAHEDRON = (
    0.0,
    0.0,
    0.0,
    0.1002,
    1.1332,
    1.5608,
    1.3413,
    1.2577,
    1.1603,
    1.10153,
    0.6080,
    0.4523,
    0.8856,
    0.8717,
    0.9655,
)


def gauss_lobatto(degree):
    """The degree + 1 Gauss-Lobatto-Legendre points on [-1, 1], ascending."""
    if degree == 1:
        return np.array([-1.0, 1.0])
    inner, _ = GaussJacobi(1, 1).compute_nodes_and_weights(degree - 1)
    return np.concatenate([[-1.0], inner[::-1], [1.0]])


def _warp_factor(degree, r):
    """The warp of the triangle along an edge (Warpfactor): the shift from the
    equidistant to the Gauss-Lobatto points, interpolated at r and divided by the
    blend 1 - r^2 inside the edge."""
    equidistant = np.linspace(-1.0, 1.0, degree + 1)
    normalised = [np.sqrt((2 * j + 1) / 2.0) for j in range(degree + 1)]
    vandermonde = np.array(
        [
            [eval_jacobi(j, 0, 0, x) * normalised[j] for j in range(degree + 1)]
            for x in equidistant
        ]
    )
    values = np.array(
        [eval_jacobi(j, 0, 0, r) * normalised[j] for j in range(degree + 1)]
    )
    lagrange = np.linalg.solve(vandermonde.T, values)
    warp = lagrange.T @ (gauss_lobatto(degree) - equidistant)
    inside = (np.abs(r) < 1.0 - 1.0e-10).astype(float)
    return warp / (1.0 - (inside * r) ** 2) + warp * (inside - 1.0)


def triangle(degree):
    """The (degree + 1)(degree + 2)/2 nodal points of the unit triangle (0, 0),
    (1, 0), (0, 1), shape (points, 2)."""
    if degree == 0:
        return np.array([[1.0 / 3.0, 1.0 / 3.0]])
    alpha = ALPHA_TRIANGLE[degree - 1] if degree <= 15 else 5.0 / 3.0
    l1 = []
    l3 = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            l1.append(i / degree)
            l3.append(j / degree)
    l1 = np.array(l1)
    l3 = np.array(l3)
    l2 = 1.0 - l1 - l3
    # the equilateral triangle, warped along its three edges
    x = -l2 + l3
    y = (-l2 - l3 + 2.0 * l1) / np.sqrt(3.0)
    warp1 = 4 * l2 * l3 * _warp_factor(degree, l3 - l2) * (1 + (alpha * l1) ** 2)
    warp2 = 4 * l1 * l3 * _warp_factor(degree, l1 - l3) * (1 + (alpha * l2) ** 2)
    warp3 = 4 * l1 * l2 * _warp_factor(degree, l2 - l1) * (1 + (alpha * l3) ** 2)
    x = x + warp1 + np.cos(2 * np.pi / 3) * warp2 + np.cos(4 * np.pi / 3) * warp3
    y = y + np.sin(2 * np.pi / 3) * warp2 + np.sin(4 * np.pi / 3) * warp3
    # back to the reference triangle (xytors) and to the unit one
    b1 = (np.sqrt(3.0) * y + 1.0) / 3.0
    b2 = (-3.0 * x - np.sqrt(3.0) * y + 2.0) / 6.0
    b3 = (3.0 * x - np.sqrt(3.0) * y + 2.0) / 6.0
    r = -b2 + b3 - b1
    s = -b2 - b3 + b1
    return np.column_stack([(r + 1.0) / 2.0, (s + 1.0) / 2.0])


def _edge_warp(degree, gauss, r):
    """The warp of the tetrahedron along an edge (evalwarp), as the Lagrange
    interpolant of the shifts from the equidistant points."""
    equidistant = np.array(
        [-1.0 + 2.0 * (degree + 1 - i) / degree for i in range(1, degree + 2)]
    )
    warp = np.zeros_like(r)
    for i in range(degree + 1):
        term = (gauss[i] - equidistant[i]) * np.ones_like(r)
        for j in range(1, degree):
            if i != j:
                term = term * (r - equidistant[j]) / (equidistant[i] - equidistant[j])
        if i != 0:
            term = -term / (equidistant[i] - equidistant[0])
        if i != degree:
            term = term / (equidistant[i] - equidistant[degree])
        warp = warp + term
    return warp


def _face_shift(degree, alpha, l1, l2, l3):
    """The warp & blend shift of a face (evalshift) in its two tangents."""
    gauss = -gauss_lobatto(degree)
    warp1 = 4 * l2 * l3 * _edge_warp(degree, gauss, l3 - l2) * (1 + (alpha * l1) ** 2)
    warp2 = 4 * l1 * l3 * _edge_warp(degree, gauss, l1 - l3) * (1 + (alpha * l2) ** 2)
    warp3 = 4 * l1 * l2 * _edge_warp(degree, gauss, l2 - l1) * (1 + (alpha * l3) ** 2)
    dx = warp1 + np.cos(2 * np.pi / 3) * warp2 + np.cos(4 * np.pi / 3) * warp3
    dy = np.sin(2 * np.pi / 3) * warp2 + np.sin(4 * np.pi / 3) * warp3
    return dx, dy


def tetrahedron(degree):
    """The (degree + 1)(degree + 2)(degree + 3)/6 nodal points of the unit
    tetrahedron (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), shape (points, 3)."""
    if degree == 0:
        return np.array([[0.25, 0.25, 0.25]])
    alpha = ALPHA_TETRAHEDRON[degree - 1] if degree <= 15 else 1.0
    tolerance = 1e-10
    lattice = [
        (i, j, k)
        for k in range(degree + 1)
        for j in range(degree + 1 - k)
        for i in range(degree + 1 - k - j)
    ]
    r, s, t = (-1.0 + 2.0 * np.array(lattice, dtype=float).T / degree)[[0, 1, 2]]
    b1 = (1 + t) / 2
    b2 = (1 + s) / 2
    b3 = -(1 + r + s + t) / 2
    b4 = (1 + r) / 2
    # the regular tetrahedron with the vertices v1, ..., v4
    v1 = np.array([-1.0, -1.0 / np.sqrt(3.0), -1.0 / np.sqrt(6.0)])
    v2 = np.array([1.0, -1.0 / np.sqrt(3.0), -1.0 / np.sqrt(6.0)])
    v3 = np.array([0.0, 2.0 / np.sqrt(3.0), -1.0 / np.sqrt(6.0)])
    v4 = np.array([0.0, 0.0, 3.0 / np.sqrt(6.0)])
    tangent1 = np.array([v2 - v1, v2 - v1, v3 - v2, v3 - v1])
    tangent2 = np.array(
        [
            v3 - 0.5 * (v1 + v2),
            v4 - 0.5 * (v1 + v2),
            v4 - 0.5 * (v2 + v3),
            v4 - 0.5 * (v1 + v3),
        ]
    )
    tangent1 = tangent1 / np.linalg.norm(tangent1, axis=1)[:, None]
    tangent2 = tangent2 / np.linalg.norm(tangent2, axis=1)[:, None]
    xyz = np.outer(b3, v1) + np.outer(b4, v2) + np.outer(b2, v3) + np.outer(b1, v4)
    shift = np.zeros_like(xyz)
    faces = [(b1, b2, b3, b4), (b2, b1, b3, b4), (b3, b1, b4, b2), (b4, b1, b3, b2)]
    for face, (la, lb, lc, ld) in enumerate(faces):
        warp1, warp2 = _face_shift(degree, alpha, lb, lc, ld)
        blend = lb * lc * ld
        denominator = (lb + 0.5 * la) * (lc + 0.5 * la) * (ld + 0.5 * la)
        inner = denominator > tolerance
        blend[inner] = (
            (1 + (alpha * la[inner]) ** 2) * blend[inner] / denominator[inner]
        )
        shift = (
            shift
            + np.outer(blend * warp1, tangent1[face])
            + np.outer(blend * warp2, tangent2[face])
        )
        # a point on the face and on an edge of it takes the warp of the face
        on_face = (la < tolerance) & (
            (lb > tolerance).astype(int)
            + (lc > tolerance).astype(int)
            + (ld > tolerance).astype(int)
            < 3
        )
        shift[on_face, :] = np.outer(warp1[on_face], tangent1[face]) + np.outer(
            warp2[on_face], tangent2[face]
        )
    xyz = xyz + shift
    # back to the reference tetrahedron (xyztorst) and to the unit one
    rhs = xyz.T - 0.5 * (v2 + v3 + v4 - v1)[:, None]
    matrix = np.column_stack([0.5 * (v2 - v1), 0.5 * (v3 - v1), 0.5 * (v4 - v1)])
    rst = np.linalg.solve(matrix, rhs)
    return ((rst + 1.0) / 2.0).T
