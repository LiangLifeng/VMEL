#!/usr/bin/env python3
"""Render the existing E02 coordinates without recomputing their model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from landscape import METHODS, plot_panels, sha256


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coordinates", "assignments", "metadata", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    assignment = rows(args.assignments)
    metadata = {r["sample_id"]: r for r in rows(args.metadata)}
    with np.load(args.coordinates) as archive:
        coordinates = {method: archive[method] for method in METHODS}
    if len({r["sample_id"] for r in assignment}) != len(assignment):
        raise ValueError("duplicate sample assignment")
    if any(len(value) != len(assignment) for value in coordinates.values()):
        raise ValueError("coordinates and assignment length differ")
    category_columns = {
        "dominant_species": [r["dominant_species"] for r in assignment],
        "cohort": [r["cohort_id"] for r in assignment],
        "existing_nmf_cst": [metadata[r["sample_id"]].get("nmf_cst") or "Unknown" for r in assignment],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"plot_only": True, "samples": len(assignment), "inputs_sha256": {
        key: sha256(getattr(args, key)) for key in ("coordinates", "assignments", "metadata")
    }, "plots_sha256": {}}
    for label, categories in category_columns.items():
        image = args.output / f"{label}.png"
        plot_panels(image, coordinates, categories, label, "Development pilot")
        result["plots_sha256"][image.name] = sha256(image)
    (args.output / "render_manifest.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
