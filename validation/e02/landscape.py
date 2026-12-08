#!/usr/bin/env python3
"""Audit a feature-by-sample profile and fit an exact, bounded PCoA pilot."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr

METHODS = ("euclidean", "hellinger", "sqrt_jsd")
MISSING = {"", "na", "nan", "null", "none", "not available", "-", "."}
SGB_LABEL = re.compile(r"(?:[fg]_.+_u)?SGB_?\d+", flags=re.IGNORECASE)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_values(fields):
    try:
        values = np.asarray(fields, dtype=np.float64)
        missing = np.isnan(values)
    except ValueError:
        values = np.full(len(fields), np.nan)
        missing = np.zeros(len(fields), dtype=bool)
        for i, item in enumerate(fields):
            if item.strip().lower() in MISSING:
                missing[i] = True
            else:
                try:
                    values[i] = float(item)
                except ValueError:
                    pass
    invalid = (~np.isfinite(values) & ~missing) | (values < 0)
    return values, missing, invalid


def profile(path, prefill, selected=()):
    """Scan each input once. Keep full numeric rows only for selected samples."""
    feature_ids, rows = [], []
    with Path(path).open() as observed, Path(prefill).open() as original:
        head = observed.readline().rstrip("\r\n").split("\t")
        if original.readline().rstrip("\r\n").split("\t") != head:
            raise ValueError("filled and pre-fill sample columns differ")
        ids = head[1:]
        if not ids or len(set(ids)) != len(ids) or any(not x for x in ids):
            raise ValueError("empty or conflicting sample identifiers")
        positions = {value: i for i, value in enumerate(ids)}
        columns = np.array([positions[s] for s in selected], dtype=int)
        mass = np.zeros(len(ids))
        named_mass = np.zeros(len(ids))
        filled_invalid = np.zeros(len(ids), dtype=bool)
        source_conflict = np.zeros(len(ids), dtype=bool)
        prefill_invalid_samples = np.zeros(len(ids), dtype=bool)
        total_positive = total_zero = prefill_missing = prefill_invalid = 0
        for line_number, (filled, raw) in enumerate(
            itertools.zip_longest(observed, original), start=2
        ):
            if filled is None or raw is None:
                raise ValueError("filled and pre-fill feature counts differ")
            f = filled.rstrip("\r\n").split("\t")
            r = raw.rstrip("\r\n").split("\t")
            if len(f) != len(head) or len(r) != len(head) or f[0] != r[0] or not f[0]:
                raise ValueError(f"malformed or unaligned feature at input line {line_number}")
            feature_ids.append(f[0])
            values, filled_missing, invalid = parse_values(f[1:])
            original_values, source_missing, source_invalid = parse_values(r[1:])
            observed_good = ~(filled_missing | invalid)
            raw_conflict = (
                (~source_missing & ~source_invalid & (values != original_values))
                | (source_missing & (values != 0))
            )
            source_conflict |= raw_conflict
            prefill_invalid_samples |= source_invalid
            filled_invalid |= ~observed_good
            clean = np.where(observed_good, values, 0)
            mass += clean
            if f[0].startswith("s__"):
                named_mass += clean
            total_positive += np.count_nonzero(observed_good & (values > 0))
            total_zero += np.count_nonzero(observed_good & (values == 0))
            prefill_missing += np.count_nonzero(source_missing)
            prefill_invalid += np.count_nonzero(source_invalid)
            if len(columns):
                rows.append(values[columns])
    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("duplicate feature identifier")
    if not feature_ids:
        raise ValueError("empty feature table")
    valid = ~(filled_invalid | source_conflict | prefill_invalid_samples)
    positive = valid & (mass > 0)
    unresolved = np.divide(mass - named_mass, mass, out=np.zeros_like(mass), where=positive)
    stats = {
        "samples": len(ids),
        "features": len(feature_ids),
        "named_species_features": sum(x.startswith("s__") for x in feature_ids),
        "positive_cells": int(total_positive),
        "zero_filled_cells": int(total_zero),
        "prefill_missing_cells": int(prefill_missing),
        "prefill_invalid_cells": int(prefill_invalid),
        "invalid_sample_profiles": int(np.count_nonzero(filled_invalid)),
        "prefill_invalid_samples": int(np.count_nonzero(prefill_invalid_samples)),
        "source_disagreement_samples": int(np.count_nonzero(source_conflict)),
        "zero_mass_samples": int(np.count_nonzero(valid & (mass == 0))),
        "positive_complete_samples": int(np.count_nonzero(positive)),
        "profile_mass_quantiles": quantiles(mass[positive]),
        "non_named_species_profile_mass_fraction_quantiles": quantiles(unresolved[positive]),
        "zero_fill_semantics": "source missing and explicit zero counted separately; assessability not established by fill",
    }
    return ids, feature_ids, np.asarray(rows).T, positive, mass, stats


def quantiles(values):
    return np.quantile(values, (0, 0.25, 0.5, 0.75, 1)).tolist() if len(values) else None


def strict_metadata(path, matrix_ids):
    required = {"sample_id", "subject_id", "cohort_id", "specimen_site", "life_stage", "pregnancy"}
    records = {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("metadata lacks required columns: " + ", ".join(sorted(required)))
        for row in reader:
            key = row["sample_id"]
            if not key or key in records:
                raise ValueError("empty or duplicated metadata sample ID")
            records[key] = row
    ids = set(matrix_ids)
    linked = ids & records.keys()
    result = {
        "profile_only": len(ids - records.keys()),
        "metadata_only": len(records.keys() - ids),
        "joined": len(linked),
    }
    eligible = {}
    for key in sorted(linked):
        row = records[key]
        criteria = (
            ("unknown_site", row["specimen_site"].strip().lower() in MISSING),
            ("out_of_scope_site", row["specimen_site"] != "vaginal"),
            ("unknown_life_stage", row["life_stage"].strip().lower() in MISSING),
            ("out_of_scope_life_stage", row["life_stage"] != "reproductive_age"),
            ("unknown_pregnancy", row["pregnancy"].strip().lower() in MISSING),
            ("out_of_scope_pregnancy", row["pregnancy"] != "nonpregnant"),
            ("missing_subject", row["subject_id"].strip().lower() in MISSING),
            ("missing_cohort", row["cohort_id"].strip().lower() in MISSING),
        )
        reason = next((name for name, fails in criteria if fails), None)
        if reason:
            result[reason] = result.get(reason, 0) + 1
        else:
            eligible[key] = row
    result["eligible_metadata"] = len(eligible)
    return eligible, result


def split(eligible, train_limit, test_limit, seed):
    """Hold out subjects, grouping repeated samples deterministically."""
    def rank(value):
        return hashlib.sha256(f"{seed}\t{value}".encode()).digest()

    grouped = {}
    for key, row in eligible.items():
        grouped.setdefault(row["subject_id"], []).append(key)
    subjects = sorted(grouped, key=rank)
    if len(subjects) < 5:
        raise ValueError("fewer than five independent eligible subjects")
    def take_balanced(subject_keys, limit):
        ranked = [sorted(grouped[s], key=rank) for s in subject_keys]
        balanced = (
            key for round_ in itertools.zip_longest(*ranked)
            for key in round_ if key is not None
        )
        return list(itertools.islice(balanced, limit))

    n_test = max(1, len(subjects) // 5)
    return take_balanced(subjects[n_test:], train_limit), take_balanced(subjects[:n_test], test_limit)


def pair_distances(left, right, method):
    if method == "hellinger":
        return cdist(np.sqrt(left), np.sqrt(right)) / math.sqrt(2)
    if method == "euclidean":
        return cdist(left, right)
    js = cdist(left, right, metric="jensenshannon") / math.sqrt(math.log(2))
    return js**2 if method == "jsd" else js


def fit_pcoa(d):
    """Classical scaling and fixed-reference cross-distance projection."""
    squared = d**2
    means = squared.mean(axis=0)
    centered = -0.5 * (squared - means - means[:, None] + means.mean())
    eigenvalues, vectors = np.linalg.eigh(centered)
    tolerance = max(1e-12, 1e-10 * np.max(np.abs(eigenvalues)))
    positive = eigenvalues > tolerance
    negative = eigenvalues < -tolerance
    axes = np.flatnonzero(positive)[-3:][::-1]
    loadings = vectors[:, axes] / np.sqrt(eigenvalues[axes])
    for axis in range(loadings.shape[1]):
        if loadings[np.argmax(abs(loadings[:, axis])), axis] < 0:
            loadings[:, axis] *= -1

    def project(other):
        cross_sq = other**2
        centered_cross = -0.5 * (
            cross_sq - cross_sq.mean(axis=1, keepdims=True) - means + means.mean()
        )
        return centered_cross @ loadings

    total = float(eigenvalues[positive].sum())
    diagnostics = {
        "eigenvalues_descending": eigenvalues[::-1].tolist(),
        "eigenvalue_absolute_tolerance": float(tolerance),
        "positive_rank": int(positive.sum()),
        "negative_rank": int(negative.sum()),
        "first_three_positive_inertia": (eigenvalues[axes] / total).tolist() if total else [],
        "negative_absolute_inertia_fraction": (
            float(-eigenvalues[negative].sum() / np.abs(eigenvalues[positive | negative]).sum())
            if total or negative.any() else None
        ),
    }
    coordinates = vectors[:, axes] * np.sqrt(eigenvalues[axes])
    for axis in range(loadings.shape[1]):
        if np.dot(coordinates[:, axis], loadings[:, axis]) < 0:
            coordinates[:, axis] *= -1
    error = float(np.max(abs(coordinates - project(d)), initial=0))
    if error > 1e-8:
        raise ValueError(f"training-row projection failed: max absolute error {error}")
    diagnostics["training_projection_max_abs_error"] = error
    return coordinates, project, diagnostics, means, loadings


def landscape(values, train_count):
    training, held = values[:train_count], values[train_count:]
    coordinates, audit, models = {}, {}, {}
    for method in (*METHODS, "jsd"):
        square = pair_distances(training, training, method)
        train_xy, project, details, means, loadings = fit_pcoa(square)
        held_d = pair_distances(held, training, method)
        held_xy = project(held_d)
        witness = project(held_d[:1])
        if not np.allclose(witness, held_xy[:1], atol=1e-10, rtol=0):
            raise ValueError("projection changed when batched with other rows")
        audit[method] = details
        if method in METHODS:
            coordinates[method] = np.concatenate([train_xy, held_xy])
            models[method + "_squared_distance_means"] = means
            models[method + "_loadings"] = loadings
    agreement = {}
    if len(values) > 2:
        for left, right in itertools.combinations(METHODS, 2):
            a, b = pdist(coordinates[left]), pdist(coordinates[right])
            if np.ptp(a) and np.ptp(b):
                agreement[f"{left}__{right}"] = float(spearmanr(a, b).statistic)
    return coordinates, audit, agreement, models


def plot_panels(path, coordinates, categories, label, title):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    values, counts = np.unique(categories, return_counts=True)
    top = [values[i] for i in np.argsort(-counts, kind="stable")[:8]]
    groups = np.asarray([x if x in top else "Other" for x in categories])
    order = list(dict.fromkeys([*top, *groups]))
    figure = plt.figure(figsize=(17.5, 5.6))
    grid = figure.add_gridspec(
        1, 4, width_ratios=(1, 1, 1, 0.68), left=0.04, right=0.985,
        top=0.84, bottom=0.12, wspace=0.31,
    )
    axis_labels = {"euclidean": "Euclidean", "hellinger": "Hellinger", "sqrt_jsd": "√JSD"}
    for index, (method, points) in enumerate(coordinates.items()):
        axis = figure.add_subplot(grid[0, index], projection="3d")
        axis.set_title(axis_labels[method], pad=10)
        axis.zaxis.labelpad = 3
        axis.set(xlabel="PCoA 1", ylabel="PCoA 2", zlabel="PCoA 3")
        padded = np.pad(points, ((0, 0), (0, 3 - points.shape[1])))
        lo, hi = padded.min(axis=0), padded.max(axis=0)
        midpoint = (lo + hi) / 2
        halfwidth = max(float(np.max(hi - lo)) * 0.53, 1e-12)
        axis.set(xlim=(midpoint[0] - halfwidth, midpoint[0] + halfwidth),
                 ylim=(midpoint[1] - halfwidth, midpoint[1] + halfwidth),
                 zlim=(midpoint[2] - halfwidth, midpoint[2] + halfwidth))
        axis.set_box_aspect((1, 1, 1))
        for group in order:
            selected = padded[groups == group]
            axis.scatter(*selected.T, s=12, alpha=0.65, label=group.removeprefix("s__"))
    handles, labels = axis.get_legend_handles_labels()
    legend_axis = figure.add_subplot(grid[0, 3])
    legend_axis.set_axis_off()
    legend_axis.legend(handles, labels, title=label.replace("_", " "), fontsize=8,
                       loc="center left", frameon=False)
    figure.suptitle(title, y=0.94)
    figure.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.22)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abundance", type=Path, required=True)
    parser.add_argument("--prefill", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--train-limit", type=int, default=384)
    parser.add_argument("--test-limit", type=int, default=96)
    args = parser.parse_args()
    if not (4 <= args.train_limit <= 384 and 1 <= args.test_limit <= 96):
        parser.error("pilot limits are train 4–384, test 1–96")
    args.output.mkdir(parents=True, exist_ok=False)
    ids, features, _, valid, _, audit = profile(args.abundance, args.prefill)
    report = {"profile": audit, "inputs_sha256": {
        "abundance": sha256(args.abundance), "prefill": sha256(args.prefill),
    }}
    if args.metadata:
        rows, metadata_summary = strict_metadata(args.metadata, ids)
        report["metadata"] = metadata_summary
        keep = {key for key, passed in zip(ids, valid, strict=True) if passed}
        rows = {key: row for key, row in rows.items() if key in keep}
        report["inputs_sha256"]["metadata"] = sha256(args.metadata)
    else:
        rows = {}
        report["metadata"] = {"status": "admission_metadata_unavailable"}
    report["admitted_after_profile_and_metadata_qc"] = len(rows)
    report["design"] = {"seed": args.seed, "train_limit": args.train_limit, "test_limit": args.test_limit}
    report["ordination_status"] = "not_evaluated_insufficient_admitted_subjects"
    if len({r["subject_id"] for r in rows.values()}) >= 5:
        train, test = split(rows, args.train_limit, args.test_limit, args.seed)
        selected = train + test
        if {rows[x]["subject_id"] for x in train} & {rows[x]["subject_id"] for x in test}:
            raise ValueError("subject overlap")
        _, _, values, _, _, _ = profile(args.abundance, args.prefill, selected)
        # Same reference catalog across this pilot. Do not use held-out
        # columns to decide the analyzed feature set.
        species = np.array([
            feature.startswith("s__") and len(feature) > 3
            or SGB_LABEL.fullmatch(feature) is not None
            for feature in features
        ])
        values = values[:, species]
        retained_mass = values.sum(axis=1)
        if np.any(retained_mass <= 0):
            raise ValueError("admitted pilot sample has no eligible species-level mass")
        closed = values / retained_mass[:, None]
        xy, diagnostics, agreement, models = landscape(closed, len(train))
        names = np.asarray(features)[species]
        if not len(names):
            raise ValueError("no species-level feature IDs meet the pilot contract")
        dominant = names[np.argmax(closed, axis=1)]
        groups = {"dominant_species": dominant, "cohort": [rows[key]["cohort_id"] for key in selected]}
        if any(rows[key].get("nmf_cst") for key in selected):
            groups["existing_nmf_cst"] = [rows[key].get("nmf_cst") or "Unknown" for key in selected]
        for label, categories in groups.items():
            plot_panels(args.output / f"{label}.png", xy, categories, label, "Development pilot")
        np.savez_compressed(args.output / "sample_coordinates.npz", **xy)
        np.savez_compressed(
            args.output / "frozen_model.npz",
            training_profiles=closed[:len(train)], feature_ids=names,
            metric_names=np.array(METHODS), numeric_mask=np.asarray(species),
            source_feature_ids=np.asarray(features), **models
        )
        with (args.output / "sample_assignments.tsv").open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("sample_id", "subject_id", "cohort_id", "role", "dominant_species", "retained_mass"))
            for key, dom, amount in zip(selected, dominant, retained_mass, strict=True):
                row = rows[key]
                writer.writerow((key, row["subject_id"], row["cohort_id"], "training" if key in train else "holdout", dom, amount))
        (args.output / "feature_universe.txt").write_text("\n".join(names) + "\n")
        report.update(
            ordination_status="development_pilot_subject_holdout",
            training_samples=len(train), heldout_samples=len(test), species=len(names),
            heldout_role="internal_subject_holdout", geometry=diagnostics,
            training_subjects=len({rows[key]["subject_id"] for key in train}),
            heldout_subjects=len({rows[key]["subject_id"] for key in test}),
            external_cohort_status="not_evaluated",
            analysis_feature_rule="fixed named species and stable numeric SGB labels",
            unnamed_sgb_features_retained=sum(SGB_LABEL.fullmatch(name) is not None for name in names),
            excluded_non_species_feature_count=len(features) - len(names),
            species_with_nonzero_training_mass=int(np.count_nonzero(closed[:len(train)].sum(axis=0))),
            retained_profile_mass_quantiles=quantiles(retained_mass),
            embedding_distance_spearman=agreement,
        )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
