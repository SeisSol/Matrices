#!/usr/bin/env python3
"""
Convert the rules of Worku, Hicken and Zingg from SummationByParts.jl into the
text format of src/quad_rules/triangle and src/quad_rules/tetrahedron.

SummationByParts.jl stores each rule in
pi_quadrature_data/high_precision/<tri|tet>/expanded/<tri|tet>_q<degree>_n<points>_ext.dat:
two header lines with the number of orbits of each kind, then one block per
point, separated by blank lines, with its coordinates on the reference element
(-1, -1), (1, -1), (-1, 1) or (-1, -1, -1), (1, -1, -1), (-1, 1, -1),
(-1, -1, 1) and its weight, one value per line, to 128 digits; the weights sum
to the area 2 or the volume 4/3.

The conversion runs in decimal arithmetic and rounds every value once to 40
significant digits: the barycentric coordinates l_k = (x_k + 1) / 2 for k > 0,
l_0 = 1 - l_1 - ... - l_dim, and the weights scaled to sum to 1. The points keep
their order.

    python tools/import_worku_hicken_zingg_rules.py <SummationByParts.jl> \\
        --commit <hash> --degrees 22-40 tet src/quad_rules/tetrahedron/worku-hicken-zingg
"""

import argparse
import os
import re
from decimal import Decimal, localcontext

PATTERN = re.compile(r"^(?P<shape>tri|tet)_q(?P<degree>\d+)_n(?P<points>\d+)_ext\.dat$")

DIGITS = 40

#: The orbits of the vertex permutations by the names of the header of the
#: source, with the names of quad_rules.SymmetricTri and SymmetricTet.
ORBITS = {
    "tri": [("centroid", "S1"), ("numS21", "S3"), ("numS111", "S6")],
    "tet": [
        ("centroid", "S1"),
        ("numS31", "S4"),
        ("numS22", "S6"),
        ("numS211", "S12"),
        ("numS1111", "S24"),
    ],
}

#: What a header says of the element and of the conversion.
ELEMENTS = {
    "tri": {
        "name": "triangle",
        "vertices": "(-1,-1), (1,-1), (-1,1)",
        "coordinates": "(l1, l2) = ((x + 1) / 2, (y + 1) / 2), l0 = 1 - l1 - l2, weight / 2",
        "columns": "l0 l1 l2 weight",
        "scale": Decimal(1) / Decimal(2),
    },
    "tet": {
        "name": "tetrahedron",
        "vertices": "(-1,-1,-1), (1,-1,-1), (-1,1,-1), (-1,-1,1)",
        "coordinates": (
            "(l1, l2, l3) = ((x + 1) / 2, (y + 1) / 2, (z + 1) / 2), "
            "l0 = 1 - l1 - l2 - l3, weight * 3 / 4"
        ),
        "columns": "l0 l1 l2 l3 weight",
        "scale": Decimal(3) / Decimal(4),
    },
}


def read_source(path, dim):
    """The orbit counts {name: count} of the header and the points as lists of
    dim coordinates and the weight, as decimals."""
    with open(path) as f:
        lines = [line.strip() for line in f]
    names = lines[0].split()
    values = re.findall(r"(\S+)\s+\(\d+\)", lines[1])
    counts = {}
    for name, value in zip(names, values):
        counts[name] = (
            (1 if value == "true" else 0) if name == "centroid" else int(value)
        )
    blocks = []
    block = []
    for line in lines[2:]:
        if line:
            block.append(Decimal(line))
        elif block:
            blocks.append(block)
            block = []
    if block:
        blocks.append(block)
    for block in blocks:
        if len(block) != dim + 1:
            raise ValueError(f"{path}: a point with {len(block)} values")
    return counts, blocks


def convert(blocks, scale):
    """The barycentric coordinates and weights of the points, each rounded once
    to DIGITS significant digits."""
    rows = []
    with localcontext() as context:
        context.prec = 200
        for block in blocks:
            *coordinates, weight = block
            tail = [(x + 1) / 2 for x in coordinates]
            head = 1 - sum(tail)
            rows.append([head] + tail + [weight * scale])
    with localcontext() as context:
        context.prec = DIGITS
        return [[+value for value in row] for row in rows]


def header(shape, degree, points, counts, commit):
    element = ELEMENTS[shape]
    orbits = " ".join(
        f"{ours}x{counts[theirs]}"
        for theirs, ours in ORBITS[shape]
        if counts.get(theirs, 0) > 0
    )
    return [
        f"# Fully symmetric rule for the {element['name']}, degree {degree}, "
        f"{points} points, positive weights, points inside",
        "# source: Z. A. Worku, J. E. Hicken, D. W. Zingg, Very high-order symmetric "
        "positive-interior quadrature rules",
        "# on triangles and tetrahedra, arXiv:2409.02027, 2024; data of "
        "SummationByParts.jl (MIT license),",
        f"# pi_quadrature_data/high_precision/{shape}/expanded at commit {commit}; "
        "see README.md",
        f"# orbits: {orbits}",
        f"# converted in decimal arithmetic from the {element['name']} "
        f"{element['vertices']}:",
        f"# {element['coordinates']}",
        f"# columns: {element['columns']} (barycentric coordinates; the weights "
        "sum to 1)",
    ]


def degrees(text):
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("source", help="a checkout of SummationByParts.jl")
    parser.add_argument("shape", choices=sorted(ELEMENTS))
    parser.add_argument("output", help="the directory to write the rules into")
    parser.add_argument("--commit", required=True, help="the commit of the checkout")
    parser.add_argument("--degrees", type=degrees, required=True, help="e.g. 1-40")
    args = parser.parse_args()

    directory = os.path.join(
        args.source, "pi_quadrature_data", "high_precision", args.shape, "expanded"
    )
    found = {}
    for filename in os.listdir(directory):
        match = PATTERN.match(filename)
        if match:
            found[int(match["degree"])] = (filename, int(match["points"]))
    dim = 2 if args.shape == "tri" else 3
    os.makedirs(args.output, exist_ok=True)
    for degree in args.degrees:
        filename, points = found[degree]
        counts, blocks = read_source(os.path.join(directory, filename), dim)
        if len(blocks) != points:
            raise ValueError(f"{filename}: {len(blocks)} points")
        rows = convert(blocks, ELEMENTS[args.shape]["scale"])
        lines = header(args.shape, degree, points, counts, args.commit)
        lines += [" ".join(str(value) for value in row) for row in rows]
        target = os.path.join(
            args.output, f"worku-hicken-zingg-n{points}-d{degree}.txt"
        )
        with open(target, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
