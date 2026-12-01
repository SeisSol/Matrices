#!/usr/bin/env python3

import json
import math
import os
import shutil
import tempfile
import unittest

import numpy as np

from seissol_matrices import (
    basis_functions,
    generate,
    json_io,
    quad_points,
    seissol_directory,
    xml_io,
)


def names(path):
    """The names of the tensors of a matrix file, in their order."""
    if ".xml" in path:
        return [matrix.attrib["name"] for matrix in xml_io.read_xml(path)]
    return [tensor["name"] for tensor in json_io.read_json(path)]


def contents_of(path):
    with open(path, "rb") as f:
        return f.read()


class test_seissol_directory(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.directory)

    def write(self, family, orders, **kwargs):
        target = os.path.join(self.directory, family)
        seissol_directory.write(family, orders, target, **kwargs)
        return target

    def test_dubiner(self):
        target = self.write("dubiner", [2, 3])
        order = 3
        expected = {
            "vtkbase.json",
            f"aderdg-{order}.xml",
            f"mass-{order}.json",
            f"dr_stroud_matrices_{order}.json",
            f"dr_dunavant_matrices_{order}.json",
            f"dr_symmetric_matrices_{order}.json",
            f"face-sq-matrices-{order}.json",
            f"plasticity-ip-matrices-{order}.json",
            f"plasticity-nb-matrices-{order}.json",
            f"plasticity-sq-matrices-{order}.json",
            f"stp_{order}.json",
        }
        present = set(os.listdir(target))
        self.assertTrue(expected <= present, expected - present)
        self.assertNotIn("basis.json", present)
        self.assertNotIn(f"lower-{order}.json", present)
        self.assertEqual(
            sorted(os.listdir(os.path.join(target, "nodal"))),
            [f"gravitational_energy_matrices_{o}.xml" for o in (2, 3)]
            + [f"nodalBoundary_matrices_{o}.json" for o in (2, 3)],
        )
        self.assertEqual(
            names(os.path.join(target, f"mass-{order}.json")),
            ["M2", "M2inv", "M3", "M3inv"],
        )
        self.assertEqual(
            names(os.path.join(target, f"stp_{order}.json")), ["Z", "wHat", "timeInt"]
        )
        aderdg = names(os.path.join(target, f"aderdg-{order}.xml"))
        self.assertEqual(len(aderdg), 21)
        self.assertEqual(aderdg[:3], ["fMrT(0)", "fMrT(1)", "fMrT(2)"])
        # the visualisation reaches degree 8 whatever the orders
        self.assertEqual(
            names(os.path.join(target, "vtkbase.json"))[-2:], ["vtk2d(8)", "vtk3d(8)"]
        )
        # the inverse of the mass matrix
        M3 = json_io.read_tensor("M3", os.path.join(target, f"mass-{order}.json"))
        M3inv = json_io.read_tensor("M3inv", os.path.join(target, f"mass-{order}.json"))
        np.testing.assert_allclose(M3 @ M3inv, np.eye(M3.shape[0]), atol=1e-13)

    def test_other_basis(self):
        target = self.write("bernstein", [3], compress=True)
        order = 3
        with open(os.path.join(target, "basis.json")) as f:
            self.assertEqual(json.load(f), basis_functions.describe("bernstein"))
        self.assertFalse(os.path.exists(os.path.join(target, f"stp_{order}.json.xz")))
        self.assertFalse(os.path.exists(os.path.join(target, "vtkbase.json.xz")))
        lower = os.path.join(target, f"lower-{order}.json.xz")
        self.assertEqual(
            names(lower),
            [f"kDivMTDegree({m},{j})" for m in (1, 2) for j in range(3)]
            + ["elevateDegree(0)", "embedDegree(0)"]
            + ["elevateDegree(1)", "embedDegree(1)"],
        )
        # the derivative from degree 2 and the elevation into it are the sparse
        # operators of the Bernstein basis
        from seissol_matrices import bernstein_matrices

        np.testing.assert_allclose(
            json_io.read_tensor("kDivMTDegree(2,1)", lower),
            bernstein_matrices.derivative(2, 3, 1),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            json_io.read_tensor("elevateDegree(1)", lower),
            bernstein_matrices.elevation(2, 3),
            atol=1e-12,
        )
        self.assertEqual(
            names(os.path.join(target, f"mass-{order}.json.xz"))[-1], "basisIntegrals"
        )
        for mode, extra in (("ip", True), ("sq", True), ("nb", False)):
            path = os.path.join(target, f"plasticity-{mode}-matrices-{order}.json.xz")
            self.assertEqual(
                names(path)[4:],
                ["vInvDegree(0)", "vInvDegree(1)", "vWeights"] if extra else [],
            )
            if extra:
                self.assertAlmostEqual(
                    json_io.read_tensor("vWeights", path).sum(), 1.0 / 6.0, delta=1e-15
                )
        self.assertEqual(
            names(
                os.path.join(target, "nodal", f"gravitational_energy_matrices_3.xml.xz")
            ),
            ["V2mTo2JacobiQuad"],
        )

    def test_reference_points(self):
        # a fault takes its points from the reference directory where it has them
        reference = os.path.join(self.directory, "reference")
        os.makedirs(reference)
        rule = quad_points.stroud(3)
        json_io.write_file(
            {"quadpoints": rule.points(), "quadweights": rule.weights()},
            os.path.join(reference, "dr_dunavant_matrices_2.json"),
        )
        target = self.write("dubiner-normalized", [2], reference=reference)
        filename = os.path.join(target, "dr_dunavant_matrices_2.json")
        np.testing.assert_array_equal(
            json_io.read_tensor("quadpoints", filename), rule.points()
        )
        symmetric = json_io.read_tensor(
            "quadpoints", os.path.join(target, "dr_symmetric_matrices_2.json")
        )
        np.testing.assert_array_equal(symmetric, quad_points.symmetric(4).points())

    def test_shared_files(self):
        # the directory of the Dubiner basis takes the matrices of the equations
        # and the sampling directions from the reference directory as they are
        reference = os.path.join(self.directory, "reference")
        os.makedirs(reference)
        contents = {
            "equation-elastic.json": b"[]\n",
            "equation-acoustic.json.xz": b"\xfd7zXZ",
            "sampling_directions.json": b"[1]\n",
            "aderdg-2.xml": b"<matrices/>\n",
        }
        for name, content in contents.items():
            with open(os.path.join(reference, name), "wb") as f:
                f.write(content)
        target = self.write("dubiner", [2], reference=reference)
        for name, content in contents.items():
            path = os.path.join(target, name)
            if name.startswith("aderdg"):
                self.assertNotEqual(contents_of(path), content)
            else:
                self.assertEqual(contents_of(path), content, name)
        # another basis takes them from the directory of the Dubiner basis
        other = self.write("bernstein", [2], reference=reference)
        self.assertFalse(os.path.exists(os.path.join(other, "equation-elastic.json")))
        # the reference directory itself
        seissol_directory.write("dubiner", [2], reference, reference=reference)
        self.assertEqual(
            contents_of(os.path.join(reference, "equation-elastic.json")),
            b"[]\n",
        )

    def test_volume_points(self):
        # the volume quadrature is ip up to order 8, qp above
        for order, volume in ((8, "ip"), (9, "qp"), (20, "qp")):
            found = [
                name
                for name, *_ in seissol_directory.files(order, "dubiner")
                if name.startswith("plasticity-")
            ]
            self.assertEqual(
                found,
                [
                    f"plasticity-{mode}-matrices-{order}.json"
                    for mode in ("ip", "nb", "sq", "qp")
                    if mode in ("nb", "sq", volume)
                ],
            )

    def test_volume_rule(self):
        # qp is exact for the square of a polynomial of the degree of the order,
        # with positive weights at interior points
        order = 9
        tensors = seissol_directory.plasticity(order, "dubiner", "qp")
        points, weights = tensors["vNodes"], tensors["vWeights"]
        self.assertEqual(len(weights), 352)
        self.assertTrue((weights > 0).all())
        barycentric = np.column_stack([1 - points.sum(axis=1), points])
        self.assertTrue((barycentric > 0).all())
        monomials = [(a, b, 2 * order - a - b) for a in range(4) for b in range(4)]
        for a, b, c in monomials:
            # the integral of x^a y^b z^c over the unit tetrahedron
            exact = (
                math.factorial(a)
                * math.factorial(b)
                * math.factorial(c)
                / math.factorial(a + b + c + 3)
            )
            value = weights @ (
                points[:, 0] ** a * points[:, 1] ** b * points[:, 2] ** c
            )
            self.assertAlmostEqual(value / exact, 1.0, delta=1e-12)
        # the projection from the points
        np.testing.assert_allclose(
            tensors["vInv"] @ tensors["v"], np.eye(tensors["v"].shape[1]), atol=1e-12
        )

    def test_rules_of_an_order(self):
        # the Dunavant rules end at order 9
        self.assertEqual(
            [
                name
                for name, *_ in seissol_directory.files(10, "dubiner")
                if "dr_" in name
            ],
            ["dr_stroud_matrices_10.json", "dr_symmetric_matrices_10.json"],
        )


class test_generate_seissol(unittest.TestCase):
    def test_orders(self):
        directory = tempfile.mkdtemp()
        try:
            generate.main(
                ["seissol", "--orders", "2", "--output-dir", directory, "--compress"]
            )
            self.assertTrue(os.path.exists(os.path.join(directory, "aderdg-2.xml.xz")))
            self.assertFalse(os.path.exists(os.path.join(directory, "aderdg-3.xml.xz")))
            # orders up to 20; options of seissol alone
            for arguments in (
                ["seissol", "--orders", "21"],
                ["ader", "--compress"],
            ):
                with self.assertRaises(SystemExit):
                    generate.main(arguments + ["--output-dir", directory])
        finally:
            shutil.rmtree(directory)


if __name__ == "__main__":
    unittest.main()
