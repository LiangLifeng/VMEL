"""I/O contracts and reviewed E03-A numerical routines."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


PREVIOUS = Path(__file__).resolve().parents[1] / "e03"
sys.path.insert(0, str(PREVIOUS))
from rarefaction import MISSING, fit_pca, fit_pcoa, read_crosswalk, sha256  # noqa: E402
from landscape import parse_values  # noqa: E402
import jsd_landmarks  # noqa: E402


def clean(value):
    value = (value or "").strip()
    return "" if value.lower() in MISSING | {"n/a", "unavailable"} else value


def table(path, columns=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if columns is not None and not set(columns) <= set(reader.fieldnames or ()):
            raise ValueError(f"missing required fields in {Path(path).name}")
        return [{k: clean(row[k]) for k in columns} if columns is not None else row for row in reader]


def keyed(path, columns, key):
    rows = table(path, columns)
    result = {row[key]: row for row in rows}
    if len(rows) != len(result) or "" in result:
        raise ValueError(f"duplicate or blank key in {Path(path).name}")
    return result


def write_tsv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def same_profiles(values):
    """Exact closed float64-vector equality, with signed zeros canonicalized by the reader."""
    import hashlib

    seen, indices, inverse = {}, [], np.empty(len(values), dtype=int)
    for i, row in enumerate(values):
        digest = hashlib.sha256(row.tobytes()).digest()
        if digest not in seen:
            seen[digest] = len(indices)
            indices.append(i)
        elif not np.array_equal(values[indices[seen[digest]]], row):
            raise ValueError("profile digest collision")
        inverse[i] = seen[digest]
    return np.asarray(indices, dtype=int), inverse, np.bincount(inverse)


def quantile(values, q):
    return float(np.quantile(values, q)) if len(values) else None
