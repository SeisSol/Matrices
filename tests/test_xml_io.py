#!/usr/bin/env python3

import unittest
import numpy as np
import os

from seissol_matrices import xml_io


class test_xml_io(unittest.TestCase):
    def test_write_read_one_matrix(self):
        filename = "random.xml"
        original_name = "random"
        original_matrix = np.random.rand(5, 5)
        xml_io.write_matrix(original_matrix, original_name, filename)
        read_matrix = xml_io.read_matrix(original_name, filename)
        for i in range(original_matrix.shape[0]):
            for j in range(original_matrix.shape[1]):
                self.assertAlmostEqual(original_matrix[i, j], read_matrix[i, j])
        os.remove(filename)

    def test_write_file(self):
        # in one pass: for one matrix the layout write_matrix gives a new file,
        # plain or compressed
        matrix = np.where(np.random.rand(4, 5) < 0.5, 0.0, np.random.rand(4, 5))
        matrices = {"M(0)": matrix, "none": np.zeros((2, 3)), "two": matrix.T}
        try:
            xml_io.write_matrix(matrix, "M(0)", "piecewise.xml")
            xml_io.write_file({"M(0)": matrix}, "once.xml")
            with open("piecewise.xml") as f, open("once.xml") as g:
                self.assertEqual(f.read(), g.read())
            xml_io.write_file(matrices, "once.xml.xz")
            for name, written in matrices.items():
                np.testing.assert_array_equal(
                    xml_io.read_matrix(name, "once.xml.xz"), written
                )
        finally:
            for filename in ("piecewise.xml", "once.xml", "once.xml.xz"):
                if os.path.exists(filename):
                    os.remove(filename)

    def test_write_read_several_matrices(self):
        filename = "random.xml"
        original_names = ["random", "two", "three"]
        original_matrix = [
            np.random.rand(5, 5),
            np.random.rand(2, 3),
            np.random.rand(3, 2),
        ]
        for matrix, name in zip(original_matrix, original_names):
            xml_io.write_matrix(matrix, name, filename)

        for matrix, name in zip(original_matrix, original_names):
            read_matrix = xml_io.read_matrix(name, filename)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    self.assertAlmostEqual(matrix[i, j], read_matrix[i, j])
        os.remove(filename)
