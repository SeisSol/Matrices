#!/usr/bin/env python3
"""
Compare two matrix directories of SeisSol file by file: a reference (such as
SeisSol's codegen/matrices, or the directory of a basis in it) and one the
generator wrote (generate.py seissol).

For every file of the reference of the orders asked for (with its nodal/
subdirectory), the tool reads the tensors of both files, plain or compressed
with xz, and reports the tensors that are missing or added, the shapes that
differ, the entries that are zero in one file and not in the other, and the
largest difference of the values, relative to the largest entry of the tensor.

    python tools/compare_matrix_directories.py <reference> <generated> --orders 2-8
"""

import argparse
import json
import lzma
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np


def read(path):
    """The tensors of a JSON or XML matrix file, {name: array}."""
    opener = lzma.open if path.endswith(".xz") else open
    with opener(path, "rt") as f:
        text = f.read()
    tensors = {}
    if ".xml" in os.path.basename(path):
        for matrix in ET.fromstring(text).iter("matrix"):
            shape = (int(matrix.get("rows")), int(matrix.get("columns")))
            tensor = np.zeros(shape)
            for entry in matrix.iter("entry"):
                tensor[int(entry.get("row")) - 1, int(entry.get("column")) - 1] = float(
                    entry.get("value")
                )
            tensors[matrix.get("name")] = tensor
        return tensors
    for raw in json.loads(text):
        if "shape" in raw:
            shape = tuple(int(n) for n in raw["shape"])
        else:
            shape = (int(raw["rows"]),)
            if "columns" in raw:
                shape += (int(raw["columns"]),)
        tensor = np.zeros(shape)
        for entry in raw["entries"]:
            index = tuple(int(i) - 1 for i in entry[: len(shape)])
            # files written as rows x columns may give a vector a column index
            if len(entry) - 1 > len(shape) and any(
                int(i) != 1 for i in entry[len(shape) : -1]
            ):
                raise ValueError(f"{path}: {raw['name']} has an entry out of shape")
            tensor[index] = float(entry[-1])
        tensors[raw["name"]] = tensor
    return tensors


def find(directory, filename):
    for candidate in (filename, filename + ".xz"):
        path = os.path.join(directory, candidate)
        if os.path.exists(path):
            return path
    return None


def compare(reference, generated, zero):
    """Lines describing what differs between two files, and the largest relative
    difference of their values."""
    lines = []
    largest = 0.0
    for name in sorted(set(reference) - set(generated)):
        lines.append(f"missing {name}")
    for name in sorted(set(generated) - set(reference)):
        lines.append(f"added {name}")
    for name in sorted(set(reference) & set(generated)):
        a, b = reference[name], generated[name]
        if a.shape != b.shape:
            if a.size == b.size and a.reshape(-1).shape == b.reshape(-1).shape:
                a, b = a.reshape(-1), b.reshape(-1)
            else:
                lines.append(f"{name}: shape {a.shape} against {b.shape}")
                continue
        scale = max(np.abs(a).max(initial=0.0), np.abs(b).max(initial=0.0), 1e-300)
        only_reference = (np.abs(a) > zero * scale) & (b == 0)
        only_generated = (np.abs(b) > zero * scale) & (a == 0)
        if only_reference.any() or only_generated.any():
            size = max(
                np.abs(a[only_reference]).max(initial=0.0),
                np.abs(b[only_generated]).max(initial=0.0),
            )
            lines.append(
                f"{name}: {int(only_reference.sum())} entries only in the reference, "
                f"{int(only_generated.sum())} only generated, up to {size / scale:.1e}"
            )
        largest = max(largest, np.abs(a - b).max(initial=0.0) / scale)
    return lines, largest


def orders(text):
    first, _, last = text.partition("-")
    return set(range(int(first), int(last or first) + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("reference")
    parser.add_argument("generated")
    parser.add_argument("--orders", type=orders, default=orders("2-8"))
    parser.add_argument(
        "--zero",
        type=float,
        default=1e-12,
        help="entries up to this much of the largest one of a tensor count as zero "
        "where the other file has none",
    )
    args = parser.parse_args()

    pattern = re.compile(r"[-_](\d+)\.(json|xml)(\.xz)?$")
    worst = 0.0
    problems = 0
    for subdirectory in ("", "nodal"):
        directory = os.path.join(args.reference, subdirectory)
        if not os.path.isdir(directory):
            continue
        for filename in sorted(os.listdir(directory)):
            match = pattern.search(filename)
            if match is None or int(match[1]) not in args.orders:
                continue
            plain = filename[:-3] if filename.endswith(".xz") else filename
            relative = os.path.join(subdirectory, plain)
            other = find(args.generated, relative)
            if other is None:
                print(f"{relative}: not generated")
                problems += 1
                continue
            lines, largest = compare(
                read(os.path.join(directory, filename)), read(other), args.zero
            )
            worst = max(worst, largest)
            problems += len(lines)
            status = "; ".join(lines) if lines else "same tensors and zeros"
            print(f"{relative}: {status}; values within {largest:.1e}")
    print(f"largest relative difference {worst:.1e}, {problems} findings")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
