import itertools

import numpy as np
import quad_rules.WitherdenVincentTri
import quad_rules.WitherdenVincentTet
import quad_rules.JaskowiecSukumar
import quad_rules.GaussJacobi
import quad_rules.Quadrature
from quad_rules.ConicalProduct import ConicalProduct


from seissol_matrices import base

from seissol_matrices import basis_functions, bernstein_exact


#: An integral at most this much of the integral of the absolute value of its
#: integrand vanishes. The rounding of the quadrature and of the basis stays
#: below 3e-14 of that integral up to order 20 (two exact rules with different
#: points agree to that), while an integral that does not vanish is above 1e-13
#: of it (at order 20, from cancellation in the integrand of the derivatives of
#: the Dubiner basis; above 1e-8 up to order 8). The largest integral of a form
#: is no measure: the integrals of the Dubiner basis span 16 orders of magnitude
#: at order 20, while the rounding of each scales with its own integrand.
ZERO_TOLERANCE = 1e-13


#: The highest order up to which an operator of the Bernstein basis may be solved
#: with its mass matrix in double, where bernstein_exact does not give it: the
#: forms with a material basis. The mass matrix has a condition number of 2.9e5
#: at order 10, where such an operator holds to 1e-10 and vanishes where the
#: exact one does; at order 12 neither holds.
BERNSTEIN_DOUBLE_LIMIT = 10


def integrate(subscripts, weights, *factors):
    """The integrals einsum(subscripts, weights, *factors) of a quadrature rule
    and the integrals of the absolute values of the integrands, which bound the
    rounding of each (see vanish)."""
    integrals = np.einsum(subscripts, weights, *factors, optimize=True)
    bound = np.einsum(
        subscripts,
        np.abs(weights),
        *[np.abs(factor) for factor in factors],
        optimize=True,
    )
    return integrals, bound


def vanish(integrals, bound, tolerance=ZERO_TOLERANCE):
    """The integrals with the ones of at most `tolerance` times their bound (the
    integral of the absolute value of their integrand) set to zero."""
    return np.where(np.abs(integrals) > tolerance * bound, integrals, 0.0)


def snap_zeros(tensor, tolerance):
    """The tensor with every entry of at most `tolerance` times its largest
    entry set to zero."""
    magnitude = np.abs(tensor)
    largest = magnitude.max() if magnitude.size > 0 else 0.0
    return np.where(magnitude > tolerance * largest, tensor, 0.0)


#: An entry at most this much of the largest one of an operator that a solve
#: with a dense mass matrix gives is zero. Up to order 8 and material order 3,
#: the solve leaves rounding below 1e-12 of the largest entry where such an
#: operator vanishes (the Bernstein mass matrix has a condition number of 2e4 at
#: order 8), while its smallest entry that does not vanish is at least 1e-9 of
#: it.
SOLVE_ZERO_TOLERANCE = 1e-10


def operator_solve(matrix, rhs):
    """matrix^-1 rhs for an operator between polynomial spaces (along the axis
    before the last one of rhs). A diagonal mass matrix divides each row, so that
    the operator vanishes exactly where rhs does; after a solve with a dense one,
    the entries where the operator vanishes are set to zero
    (SOLVE_ZERO_TOLERANCE)."""
    diagonal = np.diag(matrix)
    if np.all(matrix == np.diag(diagonal)):
        rhs = np.asarray(rhs)
        return rhs / (diagonal if rhs.ndim == 1 else diagonal[:, None])
    return snap_zeros(np.linalg.solve(matrix, rhs), SOLVE_ZERO_TOLERANCE)


def rule_finder(tabulated, dim):
    """The rule of a tabulated family for a degree (its find_best_rule), or the
    conical product rule of the dimension beyond the degrees of the family."""
    largest = max(tabulated.data)

    def find(degree):
        if degree <= largest:
            return tabulated.find_best_rule(degree)
        return ConicalProduct(dim).find_best_rule(degree)

    return find


def face_to_face_parametrisation(x, side):
    # implement Dumbser & Käser, 2006 Table 2 b)
    # chi = x[0,:]
    # tau = x[1,:]
    # y[0,:] = chi ~
    # y[1,:] = tau ~
    y = np.zeros((x.shape[0], x.shape[1]))
    if side == 0:
        y[0, :] = x[1, :]
        y[1, :] = x[0, :]
    elif side == 1:
        y[0, :] = 1 - x[0, :] - x[1, :]
        y[1, :] = x[1, :]
    elif side == 2:
        y[0, :] = x[0, :]
        y[1, :] = 1 - x[0, :] - x[1, :]
    return y


def volume_to_face_parametrisation(x, side):
    # implement Dumbser & Käser, 2006 Table 2 a)
    # chi = x[0,:]
    # tau = x[1,:]
    # y[0,:] = xi(j)
    # y[1,:] = eta(j)
    # y[2,:] = zeta(j)
    y = np.zeros((x.shape[0] + 1, x.shape[1]))
    if side == 0:
        y[0, :] = x[1, :]
        y[1, :] = x[0, :]
    elif side == 1:
        y[0, :] = x[0, :]
        y[2, :] = x[1, :]
    elif side == 2:
        y[1, :] = x[1, :]
        y[2, :] = x[0, :]
    elif side == 3:
        y[0, :] = 1 - x[0, :] - x[1, :]
        y[1, :] = x[0, :]
        y[2, :] = x[1, :]
    return y


def face_vertices(face):
    """The vertices of the tetrahedron at the points (0, 0), (1, 0), (0, 1) of a
    face, as volume_to_face_parametrisation places the face."""
    corners = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    points = volume_to_face_parametrisation(corners, face)
    vertices = np.vstack([np.zeros(3), np.eye(3)])
    return tuple(
        int(np.argmin(np.linalg.norm(vertices - points[:, s], axis=1)))
        for s in range(3)
    )


def opposite_vertex(face):
    """The vertex of the tetrahedron not on a face."""
    return ({0, 1, 2, 3} - set(face_vertices(face))).pop()


#: The orientations a face can have against its canonical frame, see
#: canonical_to_face_parametrisation.
FACE_ORIENTATIONS = tuple(itertools.permutations(range(3)))


def canonical_to_face_parametrisation(x, ranks):
    """
    A point x (2 x points) of a face in its canonical frame, in the coordinates of
    the face as a cell parametrises it (volume_to_face_parametrisation).

    The canonical frame of a face places the vertex with the smallest global ID at
    (0, 0), the next one at (1, 0) and the largest at (0, 1), so that both cells of
    the face see it alike. `ranks` is the orientation of the cell's face against
    it (one of FACE_ORIENTATIONS): the rank, among the three vertices of the face
    ordered by global ID, of the vertex the cell has at (0, 0), (1, 0), (0, 1).
    """
    canonical = [1.0 - x[0] - x[1], x[0], x[1]]
    local = [canonical[rank] for rank in ranks]
    return np.stack([local[1], local[2]])


def sorted_vertex_ranks(face):
    """The orientation of a face of a cell whose local vertices are ordered by
    their global IDs."""
    vertices = face_vertices(face)
    ordered = sorted(vertices)
    return tuple(ordered.index(vertex) for vertex in vertices)


### Generates matrices which are of general interest for DG methods:
### Mass and Stiffness matrices
### kDivM and kDivMT which are SeisSol specific
class dg_generator:
    """
    The matrices of the DG scheme on the reference tetrahedron (d = 3), triangle
    (d = 2) or interval (d = 1), for polynomials of degree o - 1 in the basis
    `family` (see basis_functions.FAMILIES).
    """

    def __init__(self, o, d, family="dubiner"):
        self.order = o
        self.dim = d
        self.family = family

        self.M = None
        self.K = self.dim * [None]

        self.generator_finder = lambda order: basis_functions.generator(
            family, self.dim, order
        )
        self.generator = self.generator_finder(self.order)
        if self.dim == 3:
            self.geometry = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )
            self.face_generator = dg_generator(o, 2, family)
            self.quadrule_finder = rule_finder(
                quad_rules.JaskowiecSukumar.JaskowiecSukumar(), 3
            )
        elif self.dim == 2:
            self.geometry = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            self.quadrule_finder = rule_finder(
                quad_rules.WitherdenVincentTri.WitherdenVincentTri(), 2
            )
        else:
            self.geometry = np.array([[0.0], [1.0]])
            self.quadrule_finder = quad_rules.GaussJacobi.GaussJacobi(
                0, 0
            ).find_best_rule

        self.nodes, self.weights = self.get_quadrature_rule(2 * self.order)

    def exact(self):
        """Whether the operators between polynomial spaces come from
        bernstein_exact: those of the Bernstein basis on the tetrahedron and on
        the triangle."""
        return self.family == "bernstein" and self.dim in (2, 3)

    def degree(self):
        return self.order - 1

    def solved_in_double(self):
        """Raises where an operator solved with the mass matrix in double does not
        hold (BERNSTEIN_DOUBLE_LIMIT)."""
        if self.family == "bernstein" and self.order > BERNSTEIN_DOUBLE_LIMIT:
            raise ValueError(
                "the forms of the Bernstein basis with a material basis hold up to "
                f"order {BERNSTEIN_DOUBLE_LIMIT}, not {self.order}"
            )

    def get_quadrature_rule(self, order):
        n, w = self.quadrule_finder(order)

        return quad_rules.Quadrature.transform(n, w, self.geometry)

    def multilinear_form(self, face, der, order=None, dim=None, side=None):
        """The form of form_and_bound, with the integrals that vanish set to zero
        (see vanish)."""
        return vanish(*self.form_and_bound(face, der, order, dim, side))

    def form_and_bound(self, face, der, order=None, dim=None, side=None):
        """
        Given an array der, we compute a tensor V[i...] of dimension
        len(der) defined by (given in C++ parameter pack notation)

        V[i...] = integral(1 * ... * f_i^(der))

        For example, to obtain a mass matrix, choose der = [None,None].
        For a stiffness matrix in x-direction, choose der = [0,None].
        For a trilinear form, choose der = [None,None,None].

        Optionally can supply different orders for the basis functions. (using the order parameter)
        If not given, the order will assumed to be self.order for all constituents.

        Moreover, we can opt to take a projected face basis instead of a volume basis via the
        side argument. If an entry is a negative number there, we assume a non-rotated face,
        otherwise the respective face side. If an entry is None, then we assume the respective volume term.

        Returns V and the integrals of the absolute values of its integrands, which
        bound its rounding (see integrate).
        """

        # we only support a first derivative at the moment
        assert np.all([d in (None, *(i for i in range(self.dim))) for d in der])

        if order is None:
            order = [self.order] * len(der)

        if side is None:
            side = [None] * len(der)

        if dim is None:
            dim = [2] * len(der) if face else [3] * len(der)

        assert len(order) == len(der)
        assert len(side) == len(der)

        def values(o, d, s, r, points):
            # the basis (or its derivative) of order o and dimension r at the
            # points, (points, functions), through the parametrisation a side asks for
            if r == 3:
                basis = self.generator_finder(o)
            else:
                basis = self.face_generator.generator_finder(o)
            if face:
                if r == 3:
                    points = self.volume_to_face_parametrisation(points, s)
                elif s is not None:
                    points = self.face_to_face_parametrisation(points, s)
            else:
                # volume * face does not make sense when evaluating on the whole volume
                assert r == 3
            if d is None:
                return basis.eval_all(points)
            return basis.eval_diff_all(points, d)

        if face:
            nodes, weights = self.face_generator.get_quadrature_rule(np.sum(order))
        else:
            nodes, weights = self.get_quadrature_rule(np.sum(order))
        points = nodes.T

        factors = [
            values(o, d, s, r, points) for o, d, s, r in zip(order, der, side, dim)
        ]
        letters = "abcdefghijklmnop"[: len(factors)]
        subscripts = "q," + ",".join(f"q{a}" for a in letters) + "->" + letters
        return integrate(subscripts, weights, *factors)

    def basis_integrals(self):
        """The integrals of the basis functions over the reference element. In an
        orthogonal basis whose first function is constant they vanish but for the
        first one; in other bases every coefficient adds to the mean of the cell."""
        if self.exact():
            return bernstein_exact.integrals(self.degree(), self.dim)
        return self.multilinear_form(False, [None], order=[self.order])

    def mass_matrix(self):
        if not np.any(self.M == None):
            return self.M

        if self.exact():
            m = self.degree()
            self.M = bernstein_exact.to_numpy(bernstein_exact.mass(m, m, self.dim))
        else:
            self.M = self.multilinear_form(False, [None, None])
        return self.M

    def stiffness_matrix(self, dim):
        if not np.any(self.K[dim] == None):
            return self.K[dim]

        if self.exact():
            self.K[dim] = bernstein_exact.to_numpy(
                bernstein_exact.stiffness(self.degree(), self.dim, dim)
            )
        else:
            self.K[dim] = self.multilinear_form(False, [dim, None])
        return self.K[dim]

    def kDivM(self, dim, matorder=None):
        if matorder is None and self.exact():
            m = self.degree()
            return bernstein_exact.to_numpy(
                bernstein_exact.inverse_mass(m, 3)
                * bernstein_exact.stiffness(m, 3, dim)
            )
        mass = self.mass_matrix()
        if matorder is None:
            stiffness = self.stiffness_matrix(dim)
            return operator_solve(mass, stiffness)

        self.solved_in_double()

        stiffness = self.multilinear_form(
            False, [None, dim, None], order=[matorder, self.order, self.order]
        )
        return base.material_index_last(operator_solve(mass, stiffness))

    def kDivMT(self, dim, matorder=None):
        if matorder is None and self.exact():
            # M^-1 K^T is the derivative, raised back into the degree
            m = self.degree()
            return bernstein_exact.to_numpy(
                bernstein_exact.elevation(m, 3) * bernstein_exact.derivative(m, 3, dim)
            )
        mass = self.mass_matrix()
        if matorder is None:
            stiffness = self.stiffness_matrix(dim)
            return operator_solve(mass, stiffness.T)

        self.solved_in_double()

        # the material sits inside the derivative, so the weak form transpose
        # picks up the term in which the material basis is differentiated
        differentiated_material, material_bound = self.form_and_bound(
            False, [dim, None, None], order=[matorder, self.order, self.order]
        )
        differentiated_basis, basis_bound = self.form_and_bound(
            False, [None, None, dim], order=[matorder, self.order, self.order]
        )
        sT = vanish(
            differentiated_material + differentiated_basis,
            material_bound + basis_bound,
        )
        return base.material_index_last(operator_solve(mass, sT))

    def face_to_face_parametrisation(self, x, side):
        return face_to_face_parametrisation(x, side)

    def face_times_face_mass_matrix(self, side):
        assert self.dim == 3
        return self.multilinear_form(True, [None, None], side=[None, side], dim=[2, 2])

    def fP(self, side):
        if self.exact():
            m = self.degree()
            return bernstein_exact.to_numpy(
                bernstein_exact.mass(m, m, 2)
                * bernstein_exact.face_permutation(m, side)
            )
        return self.face_times_face_mass_matrix(side)

    def volume_to_face_parametrisation(self, x, side):
        return volume_to_face_parametrisation(x, side)

    def volume_times_face_mass_matrix(self, side):
        assert self.dim == 3
        return self.multilinear_form(True, [None, None], side=[None, side], dim=[2, 3])

    def fMrT(self, side):
        if self.exact():
            m = self.degree()
            return bernstein_exact.to_numpy(
                bernstein_exact.mass(m, m, 2) * bernstein_exact.trace(m, side)
            )
        return self.volume_times_face_mass_matrix(side)

    def rT(self, side):
        if self.exact():
            return bernstein_exact.to_numpy(bernstein_exact.trace(self.degree(), side))
        matrix = self.volume_times_face_mass_matrix(side)
        mass = self.face_generator.mass_matrix()
        return operator_solve(mass, matrix)

    def canonical_rT(self, face, ranks):
        """
        The trace on a face in the face basis of its canonical frame: the same
        coefficients from both cells of the face, whatever their numbering
        (see canonical_to_face_parametrisation). A cell whose face has the
        orientation `ranks` reads its trace there with this matrix.
        """
        assert self.dim == 3
        if self.exact():
            return bernstein_exact.to_numpy(
                bernstein_exact.trace(self.degree(), face, ranks)
            )
        nodes, weights = self.face_generator.get_quadrature_rule(2 * self.order)
        x = nodes.T
        local = canonical_to_face_parametrisation(x, ranks)
        volume = self.generator.eval_all(volume_to_face_parametrisation(local, face))
        face_values = self.face_generator.generator.eval_all(x)
        moments = vanish(*integrate("q,qa,qb->ab", weights, face_values, volume))
        return operator_solve(self.face_generator.mass_matrix(), moments)

    def canonical_rDivM(self, face, ranks):
        """M^-1 canonical_rT^T, which takes what a flux gives in the canonical frame
        of a face back into the cell, as rDivM does from the cell's own frame."""
        if self.exact():
            m = self.degree()
            return bernstein_exact.to_numpy(
                bernstein_exact.inverse_mass(m, 3)
                * bernstein_exact.trace(m, face, ranks).transpose()
            )
        return operator_solve(self.mass_matrix(), self.canonical_rT(face, ranks).T)

    def rDivM(self, side, matorder=None):
        assert self.dim == 3
        if matorder is None and self.exact():
            m = self.degree()
            return bernstein_exact.to_numpy(
                bernstein_exact.inverse_mass(m, 3)
                * bernstein_exact.trace(m, side).transpose()
            )
        mass = self.mass_matrix()
        if matorder is None:
            matrix = self.rT(side).T
            return operator_solve(mass, matrix)

        self.solved_in_double()

        # the material is a field of the cell, read on the face like the basis
        prematrix = self.multilinear_form(
            True,
            [None, None, None],
            order=[matorder, self.order, self.order],
            side=[side, None, side],
            dim=[3, 2, 3],
        )
        facemass = self.face_generator.mass_matrix()
        matrix = np.linalg.solve(facemass, prematrix).transpose((0, 2, 1))
        return base.material_index_last(operator_solve(mass, matrix))

    def collocate_volume(self, points):
        return base.collocate(self.generator, points)

    def collocate_face(self, points, side):
        # points are meant to be 2D here

        # this method wants dim × npoints; but points is given the other way. So, we transpose it twice
        projected = self.volume_to_face_parametrisation(points.T, side).T
        return base.collocate(self.generator, projected)


def projection(target, source, family, direction=None, dim=3):
    """
    The matrix P with c_target = P c_source that takes the coefficients of a
    polynomial in the basis of order `source` of a family, or those of its
    derivative in a direction, into the basis of order `target`: the L2
    projection M_target^-1 int phi_target (d / d_x_direction) phi_source, exact
    where the basis of the target holds the polynomial.
    """
    if family == "bernstein" and dim in (2, 3):
        return bernstein_exact.to_numpy(
            bernstein_exact.projection(target - 1, source - 1, dim, direction)
        )
    generator = dg_generator(max(target, source), dim, family)
    form = generator.multilinear_form(False, [None, direction], order=[target, source])
    return operator_solve(dg_generator(target, dim, family).mass_matrix(), form)


def basis_change(order, dim, source, target):
    """
    The matrix T with c_target = T c_source for the same polynomial of degree
    order - 1 on the reference element of the dimension, in the basis families
    source and target: M_target^-1 int phi_target phi_source. Into the Bernstein
    basis, it is the inverse of the change out of it, solved in the arithmetic
    of bernstein_exact, since its mass matrix would amplify the rounding of the
    integrals.
    """
    if target == "bernstein" and source != target:
        backwards = basis_change(order, dim, target, source)
        return bernstein_exact.solve(backwards, np.eye(backwards.shape[0]))
    generator = dg_generator(order, dim, target)
    nodes, weights = generator.get_quadrature_rule(2 * order)
    points = nodes.T
    phi_target = generator.generator.eval_all(points)
    phi_source = basis_functions.generator(source, dim, order).eval_all(points)
    moments = vanish(*integrate("q,qa,qb->ab", weights, phi_target, phi_source))
    return operator_solve(generator.mass_matrix(), moments)


if __name__ == "__main__":
    from seissol_matrices import json_io

    # generator = dg_generator(3, 3)
    # xml_io.write_matrix(generator.kDivM(2), "kDivM(2)", "kdivm.xml")
    for order in [2, 7]:
        filename = f"mass_{order}.json"
        face_generator = dg_generator(order, 2)
        mass_2 = face_generator.mass_matrix()
        mass_2_inv = np.linalg.solve(mass_2, np.eye(mass_2.shape[0]))
        json_io.write_matrix(mass_2, "M2", filename)
        json_io.write_matrix(mass_2_inv, "M2inv", filename)

        volume_generator = dg_generator(order, 3)
        mass_3 = volume_generator.mass_matrix()
        num_elements = mass_3.shape[0]
        mass_3_inv = np.linalg.solve(mass_3, np.eye(mass_3.shape[0]))
        rDivM_2 = volume_generator.rDivM(0)
        print(mass_3)
        json_io.write_matrix(mass_3, "M3", filename)
        json_io.write_matrix(mass_3_inv, "M3inv", filename)
        json_io.write_matrix(rDivM_2, "rDivM(0)", f"matrices_{num_elements}.json")
