"""Primary-fit metadata, fixed comparison witness and label joins."""

from collections import defaultdict
import json

import numpy as np
from scipy.spatial.distance import cdist

from models import dense_rows, hellinger
from prepare import read_tsv
from run_primary import FAMILIES, grid


def primary_records(run, config):
    records = []
    for family in FAMILIES:
        stage = run / family
        manifest = json.loads((stage / "manifest.json").read_text())
        if manifest["family"] != family or manifest["planned"] != len(grid(family, config)):
            raise ValueError(f"incomplete expected primary grid for {family}")
        entries = sorted((stage / "fits").glob("*.json"))
        if len(entries) != manifest["planned"]:
            raise ValueError(f"missing primary fit dispositions for {family}")
        records.extend(json.loads(path.read_text()) for path in entries)
    return records


def load_primary_model(run, record):
    with np.load(run / record["family"] / "fits" / (record["fit_id"] + ".npz")) as saved:
        return {key: saved[key] for key in saved.files}


def winning_starts(records):
    """Retain the least training-objective completed start per parameter cell."""
    groups = defaultdict(list)
    for row in records:
        if row.get("objective") is not None:
            groups[row["family"], row["dimension"], row["m"]].append(row)
    return {key: min(rows, key=lambda r: (r["status"] not in ("converged", "single_center"), r["objective"], r["seed"]))
            for key, rows in groups.items()}


def witness(x, config):
    indexes = np.random.default_rng(config["seed"] + 391).choice(
        x.shape[0], size=min(config["comparison_witness_n"], x.shape[0]), replace=False)
    y = hellinger(dense_rows(x, indexes))
    return indexes, cdist(y, y)


def historic_labels(input_dir):
    legacy = read_tsv(input_dir / "historical_nmf.tsv")
    if any(int(row["analysis_index"]) != i for i, row in enumerate(legacy)):
        raise ValueError("historical labels and sample row order are inconsistent")
    classes = sorted({row["nmf_group"] for row in legacy if row["nmf_group"]})
    code = {k: i for i, k in enumerate(classes)}
    return np.array([code.get(row["nmf_group"], -1) for row in legacy])
