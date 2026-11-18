"""
The matrix directory of SeisSol (codegen/matrices) for one basis and some
orders: the files SeisSol's code generator reads, under their names, with the
tensors it reads from them.

The Dubiner basis has the directory itself. Another basis has a directory of
its own in there, named after it, with the files that depend on the basis and a
basis.json that states what its matrices may be relied on for
(basis_functions.describe); SeisSol takes the other files from the directory of
the Dubiner basis (codegen/kernels/basis.py), so that the time basis of the
predictor (stp_<order>.json) and the points of the visualisation (vtkbase.json)
are written with the Dubiner basis alone.

For an order N, whose basis has the degree N - 1:

aderdg-N.xml
    fMrT(f), fP(l), kDivM(j), kDivMT(j), rDivM(f), rT(f) (dg_matrices).
mass-N.json
    M2, M2inv, M3, M3inv, and beyond the Dubiner basis the integrals of the basis
    functions (basisIntegrals, 1 x functions), since the first coefficient is not
    the mean of a cell there.
lower-N.json
    Beyond the Dubiner basis: kDivMTDegree(m,j), the derivative in the direction
    j from the basis of degree m (1 to N - 1) into the one of degree m - 1, and
    elevateDegree(m) and embedDegree(m), the basis of degree m (0 to N - 2) in
    the one of degree m + 1 and in the one of the cell.
dr_<rule>_matrices_N.json
    quadpoints, quadweights, resample, V3mTo2n(a,b), V3mTo2nTWDivM(a,b) of a
    fault (dr_matrices), for the rules stroud, dunavant and symmetric that the
    order has (quad_points.dr_rules).
face-sq-matrices-N.json
    faceQuadPoints, faceQuadWeights, V2mToFaceQuad, VFaceQuadTo2m,
    V3mToFaceQuad(f) of the symmetric rule of the faces (face_quadrature).
plasticity-<set>-matrices-N.json
    vNodes, v, vD, vInv for the point sets of the order (point_sets: nb, sq,
    and ip up to order 8 or qp above, plasticity_matrices), beyond the Dubiner
    basis the projections onto the lower degrees m (vInvDegree(m), 0 to N - 2)
    for the rules among them, and the weights of the rules on the unit
    tetrahedron (vWeights, summing to 1/6).
nodal/nodalBoundary_matrices_N.json
    V2mTo2n, MV2nTo2m, V2nTo2m, nodes2D, V3mTo2nFace(f) (nodal_boundary).
nodal/gravitational_energy_matrices_N.xml
    V2mTo2JacobiQuad, the face basis at the points of Stroud's rule of N + 1
    points per direction.
stp_N.json
    Z, wHat, timeInt of the time basis (stp_matrices), with the Dubiner basis.

A reference directory of the same layout (SeisSol's) gives the points of a
fault where it has the file of the rule and order, so that a fault keeps its
points whatever the basis and whatever the rules of quad_points would choose.
It also gives the files of the directory of the Dubiner basis that do not
depend on the basis and that are not computed here (SHARED_FILES), so that the
directory is complete for a build of SeisSol.
"""

import glob
import json
import os
import shutil
import time

import numpy as np

from seissol_matrices import (
    basis_functions,
    json_io,
    quad_points,
    vtk_points,
    xml_io,
)
from seissol_matrices.dg_matrices import dg_generator, operator_solve, projection
from seissol_matrices.dr_matrices import dr_generator
from seissol_matrices.energy import generate_V2mTo2n
from seissol_matrices.face_quadrature import FaceQuadratureGenerator
from seissol_matrices.nodal_boundary import NodalBoundaryGenerator
from seissol_matrices.plasticity_matrices import PlasticityGenerator
from seissol_matrices.stp_matrices import stp_generator

#: The rules of a fault SeisSol is built with (DR_QUAD_RULE), as far as an order
#: has them.
DR_RULES = ("stroud", "dunavant", "symmetric")

#: The point sets of the plasticity and of the material (PLASTICITY_METHOD, and
#: the points a material is sampled at), and of the volume quadrature (the
#: initial condition, the error of an analysis, the energies): ip or qp.
POINT_SETS = ("ip", "nb", "sq", "qp")

#: The orders whose volume quadrature is the point set ip, Stroud's conical
#: product of order + 1 points per direction, exact up to degree 2 order + 1.
#: Above, it is qp, the symmetric rule of degree 2 order, which is exact for
#: the square of the leading part of an error as well: 1331 against 469 points
#: at order 10, 2197 against 756 at order 12, 9261 against 3815 at order 20,
#: where the basis and the projection at ip would take 0.85 GB compressed and
#: two dense tensors of 114 MB each in the generated code.
STROUD_ORDERS = range(2, 9)

#: The files of the directory of the Dubiner basis that do not depend on the
#: basis and that are not computed here: the matrices of the equations and the
#: directions an anisotropic material is sampled in.
SHARED_FILES = ("equation-*.json", "sampling_directions.json")


def point_sets(order):
    """The point sets of an order: nb and sq, and ip up to order 8 or qp above
    (STROUD_ORDERS)."""
    volume = "ip" if order in STROUD_ORDERS else "qp"
    return tuple(mode for mode in POINT_SETS if mode in ("nb", "sq", volume))


class given_rule(quad_points.quadrature):
    """A rule of a fault given by its points and weights on the unit triangle."""

    def __init__(self, name, points, weights):
        self.name = name
        self.n = len(weights)
        self._points = np.asarray(points, dtype=float)
        self._weights = np.asarray(weights, dtype=float).reshape(-1)

    def points(self):
        return self._points

    def weights(self):
        return self._weights


def aderdg(order, family):
    """The matrices of the volume and of the faces (aderdg-N.xml)."""
    generator = dg_generator(order, 3, family)
    tensors = {}
    for face in range(4):
        tensors[f"fMrT({face})"] = generator.fMrT(face)
    for line in range(3):
        tensors[f"fP({line})"] = generator.fP(line)
    for direction in range(3):
        tensors[f"kDivM({direction})"] = generator.kDivM(direction)
        tensors[f"kDivMT({direction})"] = generator.kDivMT(direction)
    for face in range(4):
        tensors[f"rDivM({face})"] = generator.rDivM(face)
        tensors[f"rT({face})"] = generator.rT(face)
    return tensors


def mass(order, family):
    """The mass matrices and their inverses (mass-N.json)."""
    generator = dg_generator(order, 3, family)
    face_mass = generator.face_generator.mass_matrix()
    volume_mass = generator.mass_matrix()
    tensors = {
        "M2": face_mass,
        "M2inv": operator_solve(face_mass, np.eye(face_mass.shape[0])),
        "M3": volume_mass,
        "M3inv": operator_solve(volume_mass, np.eye(volume_mass.shape[0])),
    }
    if family != "dubiner":
        tensors["basisIntegrals"] = generator.basis_integrals()[None, :]
    return tensors


def lower(order, family):
    """The derivatives and elevations between the degrees and the embeddings of
    the lower degrees into the basis of the cell (lower-N.json)."""
    tensors = {}
    for degree in range(1, order):
        for direction in range(3):
            tensors[f"kDivMTDegree({degree},{direction})"] = projection(
                degree, degree + 1, family, direction
            )
    for degree in range(order - 1):
        tensors[f"elevateDegree({degree})"] = projection(degree + 2, degree + 1, family)
        tensors[f"embedDegree({degree})"] = projection(order, degree + 1, family)
    return tensors


def dr(order, family, rule):
    """The matrices of a fault for a rule (dr_<rule>_matrices_N.json)."""
    generator = dr_generator(order, rule, family)
    tensors = {
        "quadpoints": generator.quadpoints(),
        "quadweights": generator.quadweights(),
        "resample": generator.resample(),
    }
    for a in range(4):
        for b in range(4):
            tensors[f"V3mTo2n({a},{b})"] = generator.V3mTo2n(a, b)
            tensors[f"V3mTo2nTWDivM({a},{b})"] = generator.V3mTo2nTWDivM(a, b)
    return tensors


def face_quadrature(order, family):
    """The matrices of a flux at the points of the faces
    (face-sq-matrices-N.json)."""
    generator = FaceQuadratureGenerator(order, family)
    tensors = {
        "faceQuadPoints": generator.points,
        "faceQuadWeights": generator.weights,
        "V2mToFaceQuad": generator.generate_V2mToFaceQuad(),
        "VFaceQuadTo2m": generator.generate_VFaceQuadTo2m(),
    }
    for face in range(4):
        tensors[f"V3mToFaceQuad({face})"] = generator.generate_V3mToFaceQuad(face)
    return tensors


def plasticity(order, family, mode):
    """The basis at a point set and the projection from it
    (plasticity-<set>-matrices-N.json)."""
    generator = PlasticityGenerator(order, family)
    tensors = {
        "vNodes": generator.nodes(mode),
        "v": generator.generate_Vandermonde(mode),
        "vD": generator.generate_VandermondeDerivative(mode),
        "vInv": generator.generate_Vandermonde_inv(mode),
    }
    if family != "dubiner" and mode != "nb":
        for degree in range(order - 1):
            tensors[f"vInvDegree({degree})"] = generator.generate_Vandermonde_inv(
                mode, degree
            )
    if mode != "nb":
        _, tensors["vWeights"] = generator.quadrature_rule(mode)
    return tensors


def nodal_boundary(order, family):
    """The matrices of a boundary condition at the nodal points of a face
    (nodal/nodalBoundary_matrices_N.json)."""
    generator = NodalBoundaryGenerator(order, family)
    tensors = {
        "V2mTo2n": generator.generate_V2mTo2n(),
        "MV2nTo2m": generator.generate_MV2nTo2m(),
        "V2nTo2m": generator.generate_V2nTo2m(),
        "nodes2D": generator.nodes,
    }
    for face in range(4):
        tensors[f"V3mTo2nFace({face})"] = generator.generate_V3mTo2nFace(face)
    return tensors


def gravitational_energy(order, family):
    """The face basis at the points of Stroud's rule
    (nodal/gravitational_energy_matrices_N.xml)."""
    rule = quad_points.stroud(order + 1)
    return {"V2mTo2JacobiQuad": generate_V2mTo2n(order, rule, family)}


def stp(order):
    """The time basis of the predictor (stp_N.json)."""
    generator = stp_generator(order)
    return {
        "Z": generator.Z(),
        "wHat": np.linalg.solve(generator.S, generator.w()).reshape(-1),
        "timeInt": generator.time_int().reshape(-1),
    }


def vtkbase(degree):
    """The points of the visualisation up to a degree (vtkbase.json)."""
    tensors = {}
    for d in range(degree + 1):
        tensors[f"vtk2d({d})"] = vtk_points.vtk_lagrange_2d(d).T
        tensors[f"vtk3d({d})"] = vtk_points.vtk_lagrange_3d(d).T
    return tensors


def find(directory, filename):
    """The path of a file in a directory, plain or compressed with xz, or None."""
    if directory is None:
        return None
    for candidate in (filename, filename + ".xz"):
        path = os.path.join(directory, candidate)
        if os.path.exists(path):
            return path
    return None


def fault_rule(order, name, reference=None):
    """The rule of a fault: the points and weights of the reference directory
    where it has the file, else the rule of quad_points.dr_rules, or None where
    the order has neither."""
    path = find(reference, f"dr_{name}_matrices_{order}.json")
    if path is not None:
        points = json_io.read_tensor("quadpoints", path)
        weights = json_io.read_tensor("quadweights", path)
        return given_rule(name, points, weights)
    return quad_points.dr_rules(order).get(name)


def shared_files(reference):
    """The paths of the files of SHARED_FILES in a reference directory, plain or
    compressed with xz."""
    paths = []
    for pattern in SHARED_FILES:
        for candidate in (pattern, pattern + ".xz"):
            paths += sorted(glob.glob(os.path.join(reference, candidate)))
    return paths


def files(order, family, reference=None, dr_rules=DR_RULES):
    """The files of an order as (relative path, writer, tensors): writer(tensors(),
    path) writes one, so that the tensors of one file are computed at a time."""
    yield f"aderdg-{order}.xml", xml_io.write_file, lambda: aderdg(order, family)
    yield f"mass-{order}.json", json_io.write_file, lambda: mass(order, family)
    if family != "dubiner":
        yield f"lower-{order}.json", json_io.write_file, lambda: lower(order, family)
    for name in dr_rules:
        rule = fault_rule(order, name, reference)
        if rule is not None:
            yield (
                f"dr_{name}_matrices_{order}.json",
                json_io.write_file,
                lambda rule=rule: dr(order, family, rule),
            )
    yield (
        f"face-sq-matrices-{order}.json",
        json_io.write_file,
        lambda: face_quadrature(order, family),
    )
    for mode in point_sets(order):
        yield (
            f"plasticity-{mode}-matrices-{order}.json",
            json_io.write_file,
            lambda mode=mode: plasticity(order, family, mode),
        )
    yield (
        f"nodal/nodalBoundary_matrices_{order}.json",
        json_io.write_file,
        lambda: nodal_boundary(order, family),
    )
    yield (
        f"nodal/gravitational_energy_matrices_{order}.xml",
        xml_io.write_file,
        lambda: gravitational_energy(order, family),
    )
    if family == "dubiner":
        yield f"stp_{order}.json", json_io.write_file, lambda: stp(order)


def write(family, orders, directory, reference=None, compress=False, log=None):
    """
    Writes the matrix directory of SeisSol for a basis family and orders into a
    directory (the directory itself for the Dubiner basis, the one of the basis
    in it otherwise), compressed with xz if asked, with the points of a fault
    from a reference directory where it has them (see fault_rule), and for the
    Dubiner basis the files of SHARED_FILES copied from there as they are.
    log(path, seconds) hears of every file written.
    """
    os.makedirs(os.path.join(directory, "nodal"), exist_ok=True)
    suffix = ".xz" if compress else ""
    if family == "dubiner":
        start = time.time()
        path = os.path.join(directory, "vtkbase.json" + suffix)
        json_io.write_file(vtkbase(max(8, max(orders) - 1)), path)
        if log is not None:
            log(path, time.time() - start)
        for source in [] if reference is None else shared_files(reference):
            start = time.time()
            path = os.path.join(directory, os.path.basename(source))
            if os.path.exists(path) and os.path.samefile(source, path):
                continue
            shutil.copyfile(source, path)
            if log is not None:
                log(path, time.time() - start)
    else:
        with open(os.path.join(directory, "basis.json"), "w") as f:
            json.dump(basis_functions.describe(family), f, indent=2)
            f.write("\n")
    for order in orders:
        for name, writer, tensors in files(order, family, reference):
            start = time.time()
            path = os.path.join(directory, name + suffix)
            writer(tensors(), path)
            if log is not None:
                log(path, time.time() - start)
