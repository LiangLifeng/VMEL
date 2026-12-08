"""Verify the E03-B artifacts and construct the E03-C read-only input snapshot."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.sparse import csr_matrix, save_npz


FIELDS = ("sample_id", "cohort", "subject", "biosample", "analysis_index")
INPUTS = ("audit/closed.npy", "audit/admitted.tsv", "audit/feature_universe.txt",
          "audit/composition_groups.npz", "geometry/coordinates.npz")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_tsv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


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


def file_records(directory, paths):
    return {str(path.relative_to(directory)): {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in paths}


def prepare(config, out):
    landscape = Path(config["landscape"])
    manifest = json.loads((landscape / "manifest.json").read_text())
    if manifest["source_commit"] != config["landscape_commit"]:
        raise ValueError("E03-B analysis source commit mismatch")
    for name in INPUTS:
        if sha256(landscape / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"E03-B frozen input SHA-256 mismatch: {name}")
    closed = np.load(landscape / "audit/closed.npy", mmap_mode="r")
    n, p = config["admitted_n"], config["feature_n"]
    if closed.shape != (n, p) or not np.isfinite(closed).all() or closed.min() < 0:
        raise ValueError("invalid E03-B input composition matrix")
    if np.max(abs(closed.sum(axis=1) - 1.)) > 1e-10:
        raise ValueError("input matrix is outside the frozen closure tolerance")
    features = (landscape / "audit/feature_universe.txt").read_text().splitlines()
    rows = read_tsv(landscape / "audit/admitted.tsv")
    if len(rows) != n or len(set(row["sample_id"] for row in rows)) != n or len(set(features)) != p:
        raise ValueError("missing or duplicate samples or species")
    if any(row["analysis_index"] != str(i) for i, row in enumerate(rows)):
        raise ValueError("sample order does not match the E03-B index")
    with np.load(landscape / "geometry/coordinates.npz") as archive:
        xyz = archive["hellinger"][:, :3]
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError("invalid frozen Hellinger plotting coordinates")
    legacy = {}
    for row in read_tsv(config["historical_nmf"]):
        sample, group = row["sample_id"], row["nmf_group"]
        if sample in legacy and legacy[sample] != group:
            raise ValueError("conflicting historical NMF labels for one sample")
        legacy[sample] = group
    out.mkdir()
    x = csr_matrix(closed)
    save_npz(out / "closed_csr.npz", x, compressed=False)
    np.save(out / "hellinger_plot.npy", xyz)
    write_tsv(out / "samples.tsv", ({field: row[field] for field in FIELDS} for row in rows), FIELDS)
    write_tsv(out / "historical_nmf.tsv", ({"analysis_index": i, "nmf_group": legacy.get(row["sample_id"], "")}
                                          for i, row in enumerate(rows)), ("analysis_index", "nmf_group"))
    for name in ("feature_universe.txt", "composition_groups.npz"):
        shutil.copyfile(landscape / "audit" / name, out / name)
    counts = Counter(legacy.get(row["sample_id"], "") for row in rows)
    unknown = counts.pop("", 0)
    write_json(out / "manifest.json", {
        "E03B_source_commit": manifest["source_commit"], "E03B_input_sha256": {n: manifest["files"][n]["sha256"] for n in INPUTS},
        "historical_label_source_sha256": sha256(config["historical_nmf"]),
        "n": n, "p": p, "nnz": int(x.nnz), "historical_label_matches": n - unknown,
        "historical_label_counts": dict(counts), "historical_label_unknown": unknown,
        "known_subjects": len({row["subject"] for row in rows if row["subject"]}),
        "known_subject_rows": sum(bool(row["subject"]) for row in rows),
        "files": file_records(out, sorted(out.iterdir())),
    })
    print(f"Frozen E03-B input verified: {n} profiles, {p} species, {x.nnz} nonzeros; {n-unknown} historical labels", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.config.read_text()), args.output)
