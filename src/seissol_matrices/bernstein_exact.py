"""
The operators of the Bernstein basis (basis_functions.BernsteinGenerator)
computed exactly, so that they hold up to order 20.

The mass matrices of the Bernstein basis have condition numbers of 2.9e5 at
order 10, 1.0e9 at order 16 and 2.5e11 at order 20, and an operator solved with
them in double is off by about that times the rounding. Here the integrals of
products of Bernstein polynomials are rationals in closed form,

    int B^p_a B^q_b = C(p, a) C(q, b) / C(p + q, a + b) |T| / binom(p + q + d, d)

over the unit simplex T of dimension d, with the multinomial coefficients C; so
are the derivatives, elevations and traces (bernstein_matrices). FLINT
(python-flint) inverts the mass matrices exactly (in 15 s at order 20; their
inverses have entries of some 50 bits) and multiplies the rationals exactly.
An operator that takes values at points, whose coordinates and weights are
doubles, is applied in ball arithmetic of PRECISION bits to the exact
inverse. Every result is rounded to double once.
"""

import functools
import math
from fractions import Fraction

import numpy as np
from flint import arb_mat, ctx, fmpq, fmpq_mat

from seissol_matrices import basis_functions, bernstein_matrices

#: The bits of the arithmetic in which values at points go through an exact
#: inverse: the inverse of the mass matrix and of a Vandermonde matrix of the
#: Bernstein basis cancel up to 1e10 or so of their entries at order 20, which
#: leaves more than 150 bits.
PRECISION = 192


def count(degree, dim):
    return bernstein_matrices.count(degree, dim)


def _full_indices(degree, dim):
    """The full multi-indices (a_0, ..., a_dim) of a degree, in the order of the
    basis."""
    return [
        (degree - sum(a),) + a for a in basis_functions.bernstein_indices(degree, dim)
    ]


@functools.lru_cache(maxsize=None)
def _factorials(n):
    return [math.factorial(k) for k in range(n + 1)]


def _multinomial(degree, a, factorials):
    value = factorials[degree]
    for ak in a:
        value //= factorials[ak]
    return value


@functools.lru_cache(maxsize=None)
def mass(degree_a, degree_b, dim):
    """The integrals of the products of the Bernstein polynomials of two degrees
    over the unit simplex of a dimension, exactly, shape (functions of degree_a,
    functions of degree_b)."""
    if degree_a < 0 or degree_b < 0:
        return fmpq_mat(max(count(degree_a, dim), 0), max(count(degree_b, dim), 0))
    factorials = _factorials(degree_a + degree_b)
    rows = _full_indices(degree_a, dim)
    columns = _full_indices(degree_b, dim)
    row_weights = [_multinomial(degree_a, a, factorials) for a in rows]
    column_weights = [_multinomial(degree_b, b, factorials) for b in columns]
    # |T| / binom(p + q + d, d) with |T| = 1 / d!
    scale = math.factorial(dim) * math.comb(degree_a + degree_b + dim, dim)
    entries = []
    for a, wa in zip(rows, row_weights):
        for b, wb in zip(columns, column_weights):
            ab = tuple(x + y for x, y in zip(a, b))
            entries.append(
                fmpq(wa * wb, _multinomial(degree_a + degree_b, ab, factorials) * scale)
            )
    return fmpq_mat(len(rows), len(columns), entries)


@functools.lru_cache(maxsize=None)
def inverse_mass(degree, dim):
    """The inverse of the mass matrix of a degree, exactly."""
    return mass(degree, degree, dim).inv()


def _from_entries(entries, shape):
    matrix = fmpq_mat(*shape)
    for (row, column), value in entries.items():
        matrix[row, column] = fmpq(value.numerator, value.denominator)
    return matrix


@functools.lru_cache(maxsize=None)
def derivative(degree, dim, direction):
    """d / d_x_direction from the degree into the one below, exactly."""
    return _from_entries(
        bernstein_matrices.derivative_entries(degree, dim, direction),
        (count(degree - 1, dim), count(degree, dim)),
    )


@functools.lru_cache(maxsize=None)
def elevation(degree, dim):
    """The elevation from the degree below into the degree, exactly."""
    return _from_entries(
        bernstein_matrices.elevation_entries(degree, dim),
        (count(degree, dim), count(degree - 1, dim)),
    )


def trace(degree, face, ranks=(0, 1, 2)):
    """The trace on a face (bernstein_matrices.trace), exactly."""
    indices = bernstein_matrices.trace_indices(degree, face, ranks)
    matrix = fmpq_mat(len(indices), count(degree, 3))
    for row, column in enumerate(indices):
        matrix[row, column] = 1
    return matrix


def face_permutation(degree, reparametrisation):
    """The face coefficients of f(y) with y = face_to_face_parametrisation(x,
    reparametrisation) as a function of x, from those of f, exactly."""
    indices = bernstein_matrices.face_permutation_indices(degree, reparametrisation)
    matrix = fmpq_mat(len(indices), len(indices))
    for row, column in enumerate(indices):
        matrix[row, column] = 1
    return matrix


def stiffness(degree, dim, direction):
    """K[a, b] = int d / d_x_direction B_a B_b, exactly."""
    if degree == 0:
        return fmpq_mat(1, 1)
    return derivative(degree, dim, direction).transpose() * mass(
        degree - 1, degree, dim
    )


def projection(target, source, dim, direction=None):
    """The coefficients in the degree target of a polynomial of the degree
    source, or of its derivative in a direction: the L2 projection, exactly."""
    if direction is None:
        moments = mass(target, source, dim)
    elif source == 0:
        moments = fmpq_mat(count(target, dim), 1)
    else:
        moments = mass(target, source - 1, dim) * derivative(source, dim, direction)
    return inverse_mass(target, dim) * moments


def integrals(degree, dim):
    """The integrals of the Bernstein polynomials of a degree, all |T| /
    binom(degree + dim, dim)."""
    value = Fraction(1, math.factorial(dim) * math.comb(degree + dim, dim))
    return np.full(count(degree, dim), float(value))


def to_numpy(matrix):
    """An exact matrix with every entry rounded to the nearest double."""
    values = [int(x.p) / int(x.q) for x in matrix.entries()]
    return np.array(values, dtype=float).reshape(matrix.nrows(), matrix.ncols())


def _round(result):
    """A matrix of balls with the midpoint of every entry rounded to the nearest
    double."""
    values = []
    for x in result.entries():
        mantissa, exponent = x.mid().man_exp()
        mantissa, exponent = int(mantissa), int(exponent)
        if exponent >= 0:
            values.append(float(mantissa << exponent))
        else:
            values.append(mantissa / (1 << -exponent))
    return np.array(values, dtype=float).reshape(result.nrows(), result.ncols())


def _balls(values):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    return arb_mat(values.tolist())


def apply(matrix, values):
    """matrix @ values for an exact matrix and doubles, in PRECISION bits,
    rounded to double; a vector stays a vector."""
    vector = np.ndim(values) == 1
    with _precision():
        result = _round(arb_mat(matrix) * _balls(values))
    return result[:, 0] if vector else result


def apply_inverse_mass(degree, dim, values):
    """The mass matrix of a degree solved with values (doubles): the exact
    inverse applied in PRECISION bits, rounded to double."""
    return apply(inverse_mass(degree, dim), values)


def solve(matrix, values, left=None):
    """left @ matrix^-1 @ values for a square matrix of doubles (a Vandermonde
    matrix of the Bernstein basis at points), in PRECISION bits, rounded to
    double; left is an exact matrix or None."""
    with _precision():
        solution = _balls(matrix).solve(_balls(values), algorithm="approx")
        if left is not None:
            solution = arb_mat(left) * solution
        return _round(solution)


class _precision:
    """The precision of FLINT's ball arithmetic set to PRECISION bits and reset
    afterwards."""

    def __enter__(self):
        self.previous = ctx.prec
        ctx.prec = PRECISION

    def __exit__(self, *exception):
        ctx.prec = self.previous
