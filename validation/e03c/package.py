"""Keep complete evidence private and export auditable aggregate review tables."""

import argparse
import json
from pathlib import Path
import shutil

from prepare import file_records, read_tsv, sha256, write_json, write_tsv


AGGREGATES = ("model_comparison.tsv", "reconstruction_summary.tsv", "stability_summary.tsv",
              "split_summary.tsv", "draw_summary.tsv", "pam_approximation.tsv")
OPERATIONAL = {"seconds", "fit_seconds", "projection_and_error_seconds"}


def package(run, delivery, public, analyzed, rendered):
    public.mkdir()
    for name in AGGREGATES:
        rows = read_tsv(delivery / name)
        data = [{key: val if val else "NA" for key, val in row.items() if key not in OPERATIONAL} for row in rows]
        write_tsv(public / name, data)
    summary = json.loads((delivery / "diagnostics.json").read_text())
    summary.pop("stage_receipts")
    write_json(public / "diagnostics.json", summary)
    shutil.copyfile(delivery / "figures/figure_selections.json", public / "figure_selections.json")
    write_json(public / "manifest.json", {"kind": "aggregate_only", "analysis_source_commit": analyzed,
                                         "delivery_source_commit": rendered,
                                         "files": file_records(public, sorted(public.iterdir()))})
    sources = {label: (run / label / "source.sha").read_text().strip()
               for label in ("reconstruction", "nested", "medoid", "stability")}
    sources["primary"] = (run / "primary.sha").read_text().strip()
    candidates = [file for prefix in ("raw_fkm/fits", "hellinger_fkm/fits", "nmf/fits", "reconstruction/simplex_weights",
                                     "nested/fits", "medoid/fits", "stability/holdout_models", "stability/sensitivity_models")
                  for file in sorted((run / prefix).iterdir()) if file.is_file()]
    write_json(delivery / "manifest.json", {
        "analysis_source_commits": sources, "delivery_source_commit": rendered,
        "parameters_sha256": sha256(run / "config.json"), "frozen_input_manifest_sha256": sha256(run / "input/manifest.json"),
        "files": file_records(delivery, sorted(file for file in delivery.rglob("*") if file.is_file())),
        "private_model_artifacts": file_records(run, candidates),
    })
    print(f"Packaged {len(candidates)} private fit and coefficient artifacts with an aggregate-only review", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("public", type=Path)
    parser.add_argument("analyzed")
    parser.add_argument("rendered")
    args = parser.parse_args()
    package(args.run, args.delivery, args.public, args.analyzed, args.rendered)
