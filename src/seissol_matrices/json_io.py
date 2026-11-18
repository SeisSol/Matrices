import itertools
import json
import lzma
import os
import re

import numpy as np


def read_json(filename):
    opener = lzma.open if filename.endswith(".xz") else open
    with opener(filename, "rt") as f:
        lines = f.readlines()
    file_txt = " ".join([line for line in lines])
    return json.loads(file_txt)


def write_json(content, filename):
    file_content = json.dumps(content, indent="  ")
    file_content = re.sub(r"\n  \s+", " ", file_content)
    with open(filename, "w+") as f:
        f.write(file_content)


def create_empty_json_file(filename):
    write_json([], filename)


def _entries(tensor):
    """The entries above 1e-14 of a tensor, as 1-based indices and the value."""
    entries = []
    for index in itertools.product(*[range(dim) for dim in tensor.shape]):
        if np.abs(tensor[tuple(index)]) > 1e-14:
            entries.append([i + 1 for i in index] + [str(tensor[tuple(index)])])
    return entries


#: The files with at most this many entries (some 10 MB of text) are compressed
#: with the preset 6 of xz, the larger ones with the preset 1: xz -6 writes 1.2
#: MB/s of a matrix file, xz -1 17 MB/s, for files some 15% larger.
SMALL_FILE_ENTRIES = 1 << 18


def open_text(filename, entries=0):
    """A file to write text into, compressed with xz where its name ends with
    .xz, with a preset by the number of entries it is to hold
    (SMALL_FILE_ENTRIES)."""
    if filename.endswith(".xz"):
        preset = 6 if entries <= SMALL_FILE_ENTRIES else 1
        return lzma.open(filename, "wt", preset=preset)
    return open(filename, "w")


def count_entries(tensors):
    """The number of entries above 1e-14 of the tensors {name: array}, which the
    files hold."""
    return sum(
        int(np.count_nonzero(np.abs(np.asarray(t, dtype=float)) > 1e-14))
        for t in tensors.values()
    )


#: The entries formatted and written at a time.
CHUNK = 1 << 16


def _write_tensor(f, name, tensor):
    """Writes one tensor as write_json lays it out, from its entries above 1e-14
    (see _entries), in chunks of entries."""
    tensor = np.asarray(tensor, dtype=float)
    indices = np.nonzero(np.abs(tensor) > 1e-14)
    values = tensor[indices]
    shape = ", ".join(str(n) for n in tensor.shape)
    f.write(f'  {{ "name": "{name}", "shape": [ {shape} ], "entries": ')
    if values.size == 0:
        f.write("[]\n  }")
        return
    f.write("[ ")
    for start in range(0, values.size, CHUNK):
        stop = min(start + CHUNK, values.size)
        rows = np.column_stack([index[start:stop] + 1 for index in indices])
        if start > 0:
            f.write(", ")
        f.write(
            ", ".join(
                "[ " + ", ".join(map(str, row)) + f', "{repr(value)}" ]'
                for row, value in zip(rows.tolist(), values[start:stop].tolist())
            )
        )
    f.write(" ]\n  }")


def write_file(tensors, filename):
    """Writes the tensors {name: array} as the only content of a file, in the
    layout write_tensors gives a new file, in one pass and compressed with xz
    where the name of the file ends with .xz."""
    with open_text(filename, count_entries(tensors)) as f:
        f.write("[\n")
        for i, (name, tensor) in enumerate(tensors.items()):
            if i > 0:
                f.write(",\n")
            _write_tensor(f, name, tensor)
        f.write("\n]")


def write_tensor(tensor, tensorname, filename):
    if not os.path.exists(filename):
        create_empty_json_file(filename)

    tensor_list = read_json(filename)
    assert isinstance(tensor_list, list)

    m = {"name": tensorname, "shape": tensor.shape, "entries": _entries(tensor)}
    tensor_list.append(m)
    write_json(tensor_list, filename)


def write_tensors(tensors, filename):
    """Writes the tensors {name: array} into one file at once, appending them to
    the tensors the file has."""
    tensor_list = read_json(filename) if os.path.exists(filename) else []
    assert isinstance(tensor_list, list)
    for tensorname, tensor in tensors.items():
        tensor = np.asarray(tensor)
        tensor_list.append(
            {"name": tensorname, "shape": tensor.shape, "entries": _entries(tensor)}
        )
    write_json(tensor_list, filename)


def read_tensor(tensorname, filename):
    tensor_list = read_json(filename)
    for raw_tensor in tensor_list:
        if raw_tensor["name"] == tensorname:
            # we still support the old format here
            if "rows" in raw_tensor:
                shape = [int(raw_tensor["rows"])]
                if "columns" in raw_tensor:
                    shape += [int(raw_tensor["columns"])]
            else:
                shape = [int(dim) for dim in raw_tensor["shape"]]

            dims = len(shape)
            tensor = np.zeros(shape)
            for entry in raw_tensor["entries"]:
                index = tuple(entry[i] - 1 for i in range(dims))
                value = entry[-1]
                tensor[index] = value
            return tensor
    raise ValueError(f"Tensor with name {tensorname} not found in {filename}.")


# legacy function names


def write_matrix(tensor, tensorname, filename):
    write_tensor(tensor, tensorname, filename)


def read_matrix(tensorname, filename):
    return read_tensor(tensorname, filename)
