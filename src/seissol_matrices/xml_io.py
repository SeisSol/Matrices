import lzma
import os
import xml.dom.minidom as md
import xml.etree.ElementTree as ET

import numpy as np

from seissol_matrices import json_io


def read_xml(filename):
    opener = lzma.open if filename.endswith(".xz") else open
    with opener(filename, "rt") as f:
        lines = f.readlines()
    file_txt = " ".join([line for line in lines])
    tree = ET.ElementTree(ET.fromstring(file_txt))
    root = tree.getroot()
    return root


def write_xml(root, filename):
    # coud use the following and remove dom, but ET.indent is a python 3.9 feature
    # ET.indent(root, "  ")
    xmlstr = ET.tostring(
        root, encoding="utf8", method="xml", xml_declaration=True
    ).decode("utf-8")
    dom = md.parseString(xmlstr)
    pretty_xmlstr = dom.toprettyxml()
    with open(filename, "w+") as f:
        f.write(pretty_xmlstr)
        f.write("\n")


def create_empty_xml_file(filename):
    root = ET.Element("matrices")
    write_xml(root, filename)


def write_matrix(matrix, matrixname, filename):
    if not os.path.exists(filename):
        create_empty_xml_file(filename)

    root = read_xml(filename)
    if not root.tag == "matrices":
        raise ValueError(
            "Try to append matrix to an XML file, which does not have <matrices> as root tag."
        )

    rows, columns = matrix.shape
    matrix_root = ET.SubElement(
        root, "matrix", {"name": matrixname, "columns": str(columns), "rows": str(rows)}
    )
    for r in range(rows):
        for c in range(columns):
            if np.abs(matrix[r, c]) > 1e-14:
                ET.SubElement(
                    matrix_root,
                    "entry",
                    {
                        "column": str(c + 1),
                        "row": str(r + 1),
                        "value": str(matrix[r, c]),
                    },
                )
    write_xml(root, filename)


def write_file(matrices, filename):
    """Writes the matrices {name: array} as the only content of a file, in the
    layout write_matrix gives a new file (from the entries above 1e-14, by rows),
    in one pass and compressed with xz where the name of the file ends with
    .xz."""
    with json_io.open_text(filename, json_io.count_entries(matrices)) as f:
        f.write('<?xml version="1.0" ?>\n<matrices>\n')
        for name, matrix in matrices.items():
            matrix = np.asarray(matrix, dtype=float)
            rows, columns = matrix.shape
            head = f'\t<matrix name="{name}" columns="{columns}" rows="{rows}"'
            r, c = np.nonzero(np.abs(matrix) > 1e-14)
            if r.size == 0:
                f.write(head + "/>\n")
                continue
            f.write(head + ">\n")
            f.write(
                "".join(
                    f'\t\t<entry column="{j + 1}" row="{i + 1}" value="{repr(v)}"/>\n'
                    for i, j, v in zip(r.tolist(), c.tolist(), matrix[r, c].tolist())
                )
            )
            f.write("\t</matrix>\n")
        f.write("</matrices>\n\n")


def read_matrix(matrixname, filename):
    root = read_xml(filename)
    if not root.tag == "matrices":
        raise ValueError("Root element is not `matrices`")

    for matrix_root in root:
        if matrix_root.tag == "matrix" and matrix_root.attrib["name"] == matrixname:
            rows = int(matrix_root.attrib["rows"])
            columns = int(matrix_root.attrib["columns"])
            matrix = np.zeros((rows, columns))

            for child in matrix_root:
                if child.tag == "entry":
                    row = int(child.attrib["row"]) - 1
                    column = int(child.attrib["column"]) - 1
                    value = float(child.attrib["value"])
                    matrix[row, column] = value

            return matrix
    raise ValueError(f"Matrix with name {matrixname} not found in {filename}.")
