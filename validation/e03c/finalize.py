"""Validate model artifacts and assemble the E03-C delivery tables."""

import argparse
import ast
from collections import Counter
import csv
from importlib.metadata import version
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.sparse import load_npz

from compare import concordance, hard_labels, representation_agreement
from mixtures import paired_reconstruction
from models import dense_rows
from prepare import file_records, read_tsv, sha256, write_json, write_tsv
from records import historic_labels, load_primary_model, primary_records, winning_starts, witness
from run_primary import FAMILIES, grid
from splits import cohort_split


def validate_run(run, config, primary, nested, medoids, holdouts, sample_rows, out):
    n, p = config["admitted_n"], config["feature_n"]
    jobs = [line.split("\t") for line in (run / "jobs.tsv").read_text().splitlines()]
    needed = {"probe", *FAMILIES, "reconstruction", "nested", "medoid", "stability"}
    observed = {job[0]: job[1] for job in jobs if job[0] in needed}
    if observed.keys() != needed:
        raise ValueError("missing required E03-C job receipts")
    for task, job in observed.items():
        if (run / f"log/{task}.{job}.status").read_text().split("\t", 1)[0] != "0":
            raise ValueError(f"unsuccessful stage receipt: {task}")
    if {family: sum(row["family"] == family for row in primary) for family in FAMILIES} != {
            family: len(grid(family, config)) for family in FAMILIES}:
        raise ValueError("primary model dispositions differ from required grid")
    for family in FAMILIES:
        root = run / family
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["source_commit"] != (run / "primary.sha").read_text().strip():
            raise ValueError("primary model commit mismatch")
        for name, expected in manifest["files"].items():
            f = root / name
            if f.stat().st_size != expected["bytes"] or sha256(f) != expected["sha256"]:
                raise ValueError(f"primary bitmap or model evidence changed: {f.name}")
    expected_nested = len(config["nmf_ranks"]) * len(config["k_values"]) * len(config["seeds"])
    expected_pam = len(config["k_values"]) * len(config["seeds"])
    if len(nested) != expected_nested or sum(row["family"] == "pam_sqrt_jsd" for row in medoids) != expected_pam:
        raise ValueError("C05 or C06 grid cardinality mismatch")
    expected_cohort = sum(len(grid(family, config)) for family in FAMILIES) + len(config["sensitivity_dimensions"]) ** 2 + 1 + len(config["sensitivity_dimensions"])
    with np.load(run / "stability/split_indices.npz") as splits:
        for cohort in config["held_out_cohorts"]:
            train, query, related = cohort_split(sample_rows, cohort)
            for suffix, indexes in (("train", train), ("test", query), ("related", related)):
                np.testing.assert_array_equal(indexes, splits[f"{cohort}_{suffix}"])
            records = [row for row in holdouts if row["cohort"] == cohort]
            if len(records) != expected_cohort:
                raise ValueError(f"cohort projection condition count mismatch: {cohort}")
            if any(int(row["test_n"]) != len(query) for row in records):
                raise ValueError(f"held-out denominator mismatch: {cohort}")
            # All projected test arrays retain member order and their exact dimensions.
            for row in records:
                with np.load(run / "stability/holdout_models" / f"{row['fit_id']}.npz") as model:
                    np.testing.assert_array_equal(model["test_indexes"], query)
                    k = int(row["dimension"])
                    if model["weights"].shape != (len(query), k) or model["basis"].shape != (k, p):
                        raise ValueError("held-out profile or basis shape mismatch")
                    if not np.isfinite(model["weights"]).all() or not np.isfinite(model["basis"]).all():
                        raise ValueError("nonfinite held-out result")
                    np.testing.assert_allclose(model["common_weights"].sum(axis=1), 1., atol=1e-8)
    with np.load(Path(config["landscape"]) / "geometry/coordinates.npz") as b02:
        np.testing.assert_array_equal(np.load(run / "input/hellinger_plot.npy"), b02["hellinger"][:, :3])
    proof = {"n": n, "p": p, "stage_receipts": observed, "primary_grid": len(primary), "nested_grid": len(nested),
             "pam_grid": expected_pam, "cohort_holdouts": len(holdouts), "E03B_plot_coordinates": "identical"}
    write_json(out / "verification.json", proof)
    return proof


def component_rows(run, primary, nested, features, out, n):
    headers = ["fit_id", "family", "dimension", "m", "seed", "component", "basis_scale", *features]
    with (out / "ecological_centers.tsv").open("w", newline="") as raw, (out / "nmf_components.tsv").open("w", newline="") as nmf:
        writers = {"fkm": csv.writer(raw, delimiter="\t", lineterminator="\n"),
                   "nmf": csv.writer(nmf, delimiter="\t", lineterminator="\n")}
        for writer in writers.values():
            writer.writerow(headers)
        for fit in [*primary, *nested]:
            name, family, k = fit["fit_id"], fit["family"], int(fit["dimension"])
            if fit["status"] in ("failed", "too_few_defined_nmf_weight_rows", "upstream_nmf_unavailable"):
                continue
            if family == "nmf_fkm":
                with np.load(run / "nested/fits" / f"{name}.npz") as model:
                    arrays = {key: model[key] for key in model.files}
            else:
                arrays = load_primary_model(run, fit)
            basis = arrays["basis"]
            weights = arrays["weights"]
            if basis.shape != (k, len(features)) or weights.shape != (n, k):
                raise ValueError(f"full-fit shape inconsistency for {name}")
            if not np.isfinite(weights).all() or not np.isfinite(basis).all() or basis.min() < 0 or weights.min() < 0:
                raise ValueError(f"invalid full-fit factors for {name}")
            factor_scale = arrays["raw_h"].sum(axis=1) if family == "nmf" else np.ones(k)
            np.testing.assert_allclose(weights.sum(axis=1), (weights.sum(axis=1) > 0).astype(int), atol=1e-8)
            np.testing.assert_allclose(basis.sum(axis=1), (factor_scale > 0).astype(int), atol=1e-8)
            if family == "nmf":
                np.testing.assert_allclose(arrays["raw_h"], basis * factor_scale[:, None], atol=1e-12)
                np.testing.assert_allclose(arrays["rescaled_w"], arrays["raw_w"] * factor_scale, atol=1e-12)
            elif family == "hellinger_fkm":
                from models import composition_centers

                np.testing.assert_allclose(composition_centers(arrays["centers"], family), basis, atol=1e-13)
            for at, center in enumerate(basis):
                writers["nmf" if family == "nmf" else "fkm"].writerow(
                    [name, family, k, fit["m"], fit["seed"], at + 1, factor_scale[at], *center])


def medoid_comparisons(run, config, primary, medoids):
    x = load_npz(run / "input/closed_csr.npz")
    ix, _ = witness(x, config)
    old = historic_labels(run / "input")
    best = winning_starts(primary)
    relations, errors = [], []
    for k in config["k_values"]:
        candidates = [row for row in medoids if row["family"] == "pam_sqrt_jsd" and int(row["dimension"]) == k]
        selected = min(candidates, key=lambda row: (row["status"] != "converged", float(row["objective"]), int(row["seed"])))
        with np.load(run / "medoid/fits" / f"{selected['fit_id']}.npz") as archive:
            labels, medoid = archive["labels"], archive["medoid_indexes"]
        basis = dense_rows(x, medoid)
        w = np.eye(k)[labels]
        weights, loss, diagnostics = paired_reconstruction(x, {"basis": basis, "weights": w}, "pam_sqrt_jsd")
        np.save(run / "medoid/fits" / f"{selected['fit_id']}.common_weights.npy", weights)
        selected.update(native_rmse=loss["native"]["rmse_per_feature"], common_rmse=loss["common"]["rmse_per_feature"])
        errors.extend(dict(selected, reconstruction=kind, **value, **diagnostics) for kind, value in loss.items())
        for family in FAMILIES:
            fit = best[family, k, None if family == "nmf" else 2.]
            model = load_primary_model(run, fit)
            labels_other, _ = hard_labels(model["weights"])
            measures = concordance(labels, labels_other)
            aligned = representation_agreement(basis, model["basis"], w[ix], model["weights"][ix])
            relations.append(dict(comparison="pam_vs_continuous_matched_dimension", family=family, dimension=k,
                                  fit_id=fit["fit_id"], reference_fit=selected["fit_id"], **measures,
                                  **{key: val for key, val in aligned.items() if key not in measures}))
        relations.append(dict(comparison="pam_vs_historical_labels", family="historical_nmf_cst", dimension=k,
                              reference_fit=selected["fit_id"], fit_id="historical_nmf_cst", **concordance(labels, old)))
    return relations, errors


def normalize_flags(row):
    flags = row.get("degeneracy")
    if flags and flags.startswith("["):
        row["degeneracy"] = ",".join(ast.literal_eval(flags))
    return row


def summarize(config, run, out):
    out.mkdir()
    sample_rows = read_tsv(run / "input/samples.tsv")
    features = (run / "input/feature_universe.txt").read_text().splitlines()
    primary = primary_records(run, config)
    nested = read_tsv(run / "nested/model_comparison.tsv")
    medoids = read_tsv(run / "medoid/model_comparison.tsv")
    holdouts = read_tsv(run / "stability/model_comparison.tsv")
    verification = validate_run(run, config, primary, nested, medoids, holdouts, sample_rows, out)
    component_rows(run, primary, nested, features, out, len(sample_rows))
    comparison, errors = medoid_comparisons(run, config, primary, medoids)
    overall = read_tsv(run / "reconstruction/model_comparison.tsv") + nested + medoids + holdouts
    losses = [row for stage in ("reconstruction", "nested", "stability") for row in read_tsv(run / stage / "reconstruction_summary.tsv")]
    stability = [row for stage in ("nested", "medoid", "stability") for row in read_tsv(run / stage / "stability_summary.tsv")]
    write_tsv(out / "model_comparison.tsv", map(normalize_flags, overall))
    write_tsv(out / "reconstruction_summary.tsv", map(normalize_flags, [*losses, *errors]))
    write_tsv(out / "stability_summary.tsv", [*stability, *comparison])
    for name in ("split_summary.tsv", "draw_summary.tsv"):
        shutil.copyfile(run / "stability" / name, out / name)
    shutil.copyfile(run / "medoid/pam_approximation.tsv", out / "pam_approximation.tsv")
    manifest = json.loads((run / "input/manifest.json").read_text())
    diagnostics = {
        **verification, "historical_matched_n": manifest["historical_label_matches"],
        "historical_unknown_n": manifest["historical_label_unknown"],
        "status_by_family_scope": [{"family": a, "scope": b, "status": c, "n": d} for (a, b, c), d in
                                   sorted(Counter((row["family"], row["scope"], row["status"]) for row in overall).items())],
        "model_rows": len(overall), "reconstruction_rows": len(losses) + len(errors),
        "stability_rows": len(stability) + len(comparison),
        "primary_simplex_unverified_rows": sum(int(row.get("simplex_unverified_rows") or 0) for row in overall
                                               if row["family"] in FAMILIES and row["scope"] == "global_description"),
        "heldout_simplex_unverified_rows": sum(int(row.get("simplex_unverified_rows") or 0) for row in holdouts),
        "NMF_max_reconstruction_rescale_error": max(row["reconstruction_rescale_max_abs_error"] for row in primary if row["family"] == "nmf"),
        "software": {pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-learn", "matplotlib", "plotly")},
    }
    write_json(out / "diagnostics.json", diagnostics)
    print(f"verified and assembled {len(overall)} models, {len(losses)+len(errors)} reconstruction rows and "
          f"{len(stability)+len(comparison)} stability rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(json.loads(args.config.read_text()), args.run, args.output)
