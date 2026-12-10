"""Access the pinned VMEL study inputs and source modules."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent
sys.path.insert(0,str(VALIDATION/"e04"))
from core import Frozen, file_records, read_tsv, sha256, write_json, write_tsv

# Import the existing E04 core before resolving similarly named analysis modules.
sys.path[:0] = [str(VALIDATION/name) for name in ("e04_rarefaction","e04r1","e03")]
from null_audit import archive_reference
from rarefaction import fit_pca, transform
from sampling import known


def json_at(path):
    return json.loads(Path(path).read_text())


R1 = json_at(VALIDATION/"e04r1/parameters.json")
E04 = json_at(VALIDATION/"e04/parameters.json")
CONFIG = json_at(HERE/"parameters.json")
GRIDS = tuple(R1["grid_sizes"])
MAIN = R1["primary_grid"]
INTERVAL = tuple(R1["reference_quantiles"])


def matrix_digest(matrix):
    digest = hashlib.sha256()
    digest.update(np.asarray(matrix.shape,dtype="<i8").tobytes())
    for arr,dtype in zip((matrix.indptr,matrix.indices,matrix.data),("<i8","<i8","<f8"),strict=True):
        digest.update(np.asarray(arr,dtype=dtype).tobytes())
    return digest.hexdigest()


def index_digest(indices):
    return hashlib.sha256(np.asarray(indices,dtype="<i8").tobytes()).hexdigest()


def receipt(directory, name, **items):
    files = file_records(directory,sorted(p for p in directory.rglob("*") if p.is_file()))
    write_json(directory/name,dict(items,files=files))


def verified(directory, name):
    result = json_at(directory/name)
    for relative, proof in result["files"].items():
        path = directory/relative
        if path.stat().st_size != proof["bytes"] or sha256(path) != proof["sha256"]:
            raise ValueError(f"Frozen artifact differs: {relative}")
    return result


def load_inputs(args):
    return Frozen(args.e03b,args.e03c,args.e03c_delivery,E04)


def metadata_fields():
    return ("site","assay","age","country","region","sequencing_platform","library_strategy","detection_method")
