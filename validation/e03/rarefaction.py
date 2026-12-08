#!/usr/bin/env python3
"""Fit frozen ecological references and refit at nested audited sample sizes."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys
from time import monotonic

import numpy as np
from scipy.linalg import eigh, orthogonal_procrustes
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e02"))
from landscape import MISSING, fit_pcoa, pair_distances, profile, sha256  # noqa: E402
import jsd_landmarks  # noqa: E402


PCA_METHODS = ("euclidean", "hellinger")
SIZES = (480, 1000, 2000, 5000, 10000)
ROLE = {"training", "holdout", "population"}
CATEGORIES = ("dominant_species", "nmf_cst", "clinical_phenotype", "cohort_id")


def keyed_tsv(path):
    records = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["sample_id"]
            if not key or key in records:
                raise ValueError(f"empty or duplicate sample key in {path.name}")
            records[key] = row
    return records


def nested_order(records, seed):
    """Keep cohort proportions while prioritizing first observations per sampling unit."""
    def rank(key):
        return hashlib.sha256(f"{seed}\t{key}".encode()).digest()

    grouped = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(records):
        grouped[row["cohort_id"]][row.get("sampling_unit") or row["subject_id"]].append(i)
    cohort_ids = sorted(grouped, key=rank)
    ranked = []
    for cohort in cohort_ids:
        subjects = grouped[cohort]
        sorted_subjects = sorted(subjects, key=rank)
        visits = [sorted(subjects[s], key=lambda i: rank(records[i]["sample_id"])) for s in sorted_subjects]
        order = [i for round_ in itertools.zip_longest(*visits) for i in round_ if i is not None]
        ranked.extend(((i + 0.5) / len(order), rank(cohort), index) for i, index in enumerate(order))
    return np.asarray([index for _, _, index in sorted(ranked)], dtype=int)


def fit_pca(values, indices, weights=None, axes=10):
    """Exact leading PCA via the smaller centered Gram matrix, in PCoA units."""
    training = values[indices].copy() if isinstance(indices, slice) else values[indices]
    mean = np.average(training, axis=0, weights=weights)
    training -= mean
    if weights is not None:
        training *= np.sqrt(weights)[:, None]
    in_sample_space = len(training) < training.shape[1]
    gram = training @ training.T if in_sample_space else training.T @ training
    last = len(gram) - 1
    eigenvalues, vectors = eigh(gram, subset_by_index=(max(0, last - axes + 1), last))
    tolerance = max(1e-12, 1e-10 * float(eigenvalues[-1]))
    keep = np.flatnonzero(eigenvalues > tolerance)[::-1]
    eigenvalues = eigenvalues[keep]
    basis = vectors[:, keep]
    if in_sample_space:
        basis = (training.T @ basis) / np.sqrt(eigenvalues)
    sign_anchor = np.argmax(abs(basis), axis=0)
    basis *= np.sign(basis[sign_anchor, np.arange(len(keep))])
    if not np.allclose(basis.T @ basis, np.eye(len(keep)), rtol=0, atol=1e-7):
        raise ValueError("PCA axes failed orthonormality check")
    total = float(gram.trace())
    return mean, basis, {
        "leading_eigenvalues": eigenvalues.tolist(),
        "relative_inertia": (eigenvalues / total).tolist(),
        "total_inertia": total,
        "axis_tolerance": tolerance,
        "gram_side": len(gram),
    }


def transform(closed, method):
    return np.sqrt(closed) / math.sqrt(2) if method == "hellinger" else closed


def aligned_error(reference, candidate, align_rows):
    """Coordinate difference after a rigid registration using training rows only."""
    ref_origin = reference[align_rows].mean(axis=0)
    new_origin = candidate[align_rows].mean(axis=0)
    rotation, _ = orthogonal_procrustes(candidate[align_rows] - new_origin,
                                        reference[align_rows] - ref_origin)
    residual = (candidate - new_origin) @ rotation + ref_origin - reference
    return np.linalg.norm(residual, axis=1)


def three_axes(scores):
    return np.pad(scores[:, :3], ((0, 0), (0, max(0, 3 - scores.shape[1]))))


def rank_agreement(a, b):
    return float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None


def compare(reference, candidate, training, rng):
    reference, candidate = three_axes(reference), three_axes(candidate)
    errors = aligned_error(reference, candidate, training)
    witness = rng.choice(len(reference), min(480, len(reference)), replace=False)
    return {"train_aligned_rmse_to_full": float(np.sqrt(np.mean(errors[training] ** 2))),
            "holdout_aligned_rmse_to_full": float(np.sqrt(np.mean(errors[~training] ** 2))) if (~training).any() else None,
            "distance_spearman_to_full": rank_agreement(pdist(reference[witness]), pdist(candidate[witness])),
            "comparison_rows": len(witness)}


def occupancy(points, training, indices, previous):
    """Count occupied voxels within the frozen training reference extent."""
    lo = points[training].min(axis=0)
    span = np.maximum(points[training].max(axis=0) - lo, 1e-8)
    cells = np.floor(12 * (points[indices] - lo) / span).astype(int)
    outside = ((points[indices] < lo) | (points[indices] > lo + span)).any(axis=1)
    counts = Counter(map(tuple, np.clip(cells[~outside], 0, 11)))
    keys = set(counts)
    return keys, {"occupied_voxels": len(keys), "new_occupied_voxels": len(keys - previous),
                  "rows_outside_training_extent": int(outside.sum()),
                  "largest_voxel_rows": max(counts.values(), default=0)}


def read_crosswalk(path, names):
    treated = {}
    if path:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                key, lineage = row["feature_id"], row["lineage"]
                if key in treated or key not in names or lineage not in ("Gardnerella", "Other_Bifidobacterium") or not row["source"]:
                    raise ValueError("invalid, duplicate or unmatched Gardnerella crosswalk row")
                treated[key] = lineage
    return treated


def pairwise_gradients(closed, names, records, levels, crosswalk=None):
    crosswalk = crosswalk or {}
    groups = {
        "Lc": [i for i, name in enumerate(names) if re.match(r"^s__Lactobacillus_crispatus(?:$|[_ ])", name)],
        "Li": [i for i, name in enumerate(names) if re.match(r"^s__Lactobacillus_iners(?:$|[_ ])", name)],
        "Gardnerella": [i for i, name in enumerate(names)
                        if crosswalk.get(name) == "Gardnerella" or re.search(r"^s__Gardnerella[_ ]|(?:^|_)g_Gardnerella_", name)],
    }
    unresolved = [i for i, name in enumerate(names) if name not in crosswalk and
                  re.search(r"^s__Bifidobacterium_(?:sp\d+|vaginale(?:_[A-Z])?)$|(?:^|_)g_Bifidobacterium_", name)]
    totals = {k: closed[:, cols].sum(axis=1) for k, cols in groups.items()}
    results = []
    for left, right in itertools.combinations(groups, 2):
        if not groups[left] or not groups[right]:
            results.append({"pair": f"{left}–{right}", "status": "feature_mapping_unavailable"})
            continue
        mass = totals[left] + totals[right]
        for label, indices in levels.items():
            if indices is None:
                continue
            for bound in (0.50, 0.80, 0.95):
                kept = indices[mass[indices] >= bound]
                bin_ids = np.minimum((10 * totals[right][kept] / mass[kept]).astype(int), 9)
                bins = []
                for bin_index in range(10):
                    selected = kept[bin_ids == bin_index]
                    bins.append({"sample_count": len(selected),
                                 "known_participants": len({records[i]["subject_id"] for i in selected if records[i]["subject_id"]}),
                                 "sampling_units": len({records[i]["sampling_unit"] for i in selected}),
                                 "cohorts": len({records[i]["cohort_id"] for i in selected})})
                results.append({"pair": f"{left}–{right}", "level": label, "minimum_pair_mass": bound,
                                "total_rows": len(indices), "bins_in_right_fraction_order": bins})
    unresolved_mass = closed[np.ix_(levels["all"], unresolved)].sum(axis=1)
    return {"features": {k: [names[i] for i in cols] for k, cols in groups.items()},
            "verified_other_bifidobacterium_labels": [name for name, lineage in crosswalk.items() if lineage == "Other_Bifidobacterium"],
            "unresolved_bifidobacterium_lineage_labels": [names[i] for i in unresolved],
            "unresolved_profile_mass_quantiles": np.quantile(unresolved_mass, (0.5, 0.95, 1)).tolist(),
            "diagnostics": results}


def run(args):
    start = monotonic()
    admitted = keyed_tsv(args.admission)
    historical = keyed_tsv(args.e02_assignments)
    selected = sorted(admitted)
    ids, names, values, valid, _, audit = profile(args.abundance, args.prefill, selected)
    frozen_features = args.feature_order.read_text().splitlines()
    if names != frozen_features:
        raise ValueError("HVMGC features differ from the frozen E02 feature order")
    if not set(admitted) <= {key for key, ok in zip(ids, valid, strict=True) if ok}:
        raise ValueError("admitted row failed paired profile QC")
    if not historical or not historical.keys() <= admitted.keys():
        raise ValueError("historical reference rows are missing from admission")
    records = [admitted[key] for key in selected]
    crosswalk = read_crosswalk(args.gardnerella_crosswalk, names)
    roles = defaultdict(set)
    specimens = set()
    for row in records:
        population = row["role"] == "population"
        if not population and (row["specimen_site"], row["life_stage"], row["pregnancy"]) != ("vaginal", "reproductive_age", "nonpregnant"):
            raise ValueError("admitted row violates the primary-stratum contract")
        if row["role"] not in ROLE:
            raise ValueError("invalid sample role")
        if row["cohort_id"].strip().lower() in MISSING:
            raise ValueError("unresolved cohort provenance")
        if population:
            if not row.get("sampling_unit") or not row.get("admission_basis"):
                raise ValueError("population rows require a sampling unit and documented admission basis")
        else:
            if any(row[key].strip().lower() in MISSING for key in ("subject_id", "specimen_id")):
                raise ValueError("unresolved admitted participant or specimen identity")
            if row["specimen_id"] in specimens:
                raise ValueError("admission includes a duplicate physical specimen")
            specimens.add(row["specimen_id"])
            row["sampling_unit"] = row["subject_id"]
        if row["subject_id"]:
            roles[row["subject_id"]].add(row["role"])
    if any(len(role) != 1 for role in roles.values()):
        raise ValueError("subject split overlap")
    for key, witness in historical.items():
        if any(admitted[key][field] != witness[field] for field in ("subject_id", "cohort_id", "role")):
            raise ValueError("E02 role or identity mismatch")
    retained = values.sum(axis=1)
    closed = values / retained[:, None]
    witnessed_training = np.array([row["role"] == "training" for row in records])
    population = np.array([row["role"] == "population" for row in records])
    frame = population if population.any() else np.ones(len(records), dtype=bool)
    training = population if population.any() else witnessed_training
    frame_indices = np.flatnonzero(frame)
    overlay = np.flatnonzero(~frame)
    if training.sum() < 4 or (~training).sum() < 1:
        raise ValueError("insufficient training or holdout rows for fixed-reference comparison")
    by_key = {key: i for i, key in enumerate(selected)}
    legacy = np.array([by_key[key] for key in historical])
    legacy_train = legacy[witnessed_training[legacy]]
    order = frame_indices[nested_order([records[i] for i in frame_indices], args.seed)]
    ordered_train = order[training[order]]
    levels = {str(n): order[:n] if n <= len(order) else None for n in SIZES}
    levels["all"] = order
    co_subjects = defaultdict(set)
    subject_visits = Counter()
    for idx in np.flatnonzero(training):
        row = records[idx]
        co_subjects[row["cohort_id"]].add(row["sampling_unit"])
        subject_visits[(row["cohort_id"], row["sampling_unit"])] += 1
    weights = np.array([1 / (len(co_subjects[records[i]["cohort_id"]]) *
                            subject_visits[(records[i]["cohort_id"], records[i]["sampling_unit"])])
                        for i in np.flatnonzero(training)])
    weights *= len(weights) / weights.sum()

    manifest_inputs = {name: sha256(getattr(args, name)) for name in
                       ("abundance", "prefill", "admission", "feature_order", "e02_assignments")}
    if args.gardnerella_crosswalk:
        manifest_inputs["gardnerella_crosswalk"] = sha256(args.gardnerella_crosswalk)
    qc_elapsed = monotonic() - start
    print(f"QC complete: {len(ids)} candidates, {len(records)} admitted, {len(names)} features", flush=True)
    output = args.output
    with (output / "landscape_samples.tsv").open("w", newline="") as stream:
        fields = ("sample_id", "subject_id", "specimen_id", "cohort_id", "role", "dominant_species",
                  "nmf_cst", "clinical_phenotype", "retained_mass", "nested_order", "e02_anchor",
                  "sampling_unit", "admission_basis", "in_rarefaction_frame")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        reverse_order = np.full(len(records), -1, dtype=int)
        reverse_order[order] = np.arange(len(order))
        for i, dominant in enumerate(np.argmax(closed, axis=1)):
            writer.writerow(dict(records[i], dominant_species=names[dominant], retained_mass=retained[i],
                                 nested_order=reverse_order[i], e02_anchor=int(selected[i] in historical),
                                 in_rarefaction_frame=int(frame[i])))

    results, coordinates, models, refits = {}, {}, {"feature_ids": np.asarray(names)}, {}
    rng = np.random.default_rng(args.seed)
    for method in (*PCA_METHODS, "sqrt_jsd"):
        begun = monotonic()
        if method == "sqrt_jsd":
            active = np.any(closed > 0, axis=0)
            jsd_values = np.ascontiguousarray(closed[:, active])
            landmarks, validation = None, None
            if len(ordered_train) > args.max_exact_jsd_rows:
                landmarks, validation = jsd_landmarks.validate(
                    jsd_values, ordered_train[:args.max_exact_jsd_rows],
                    [row["sampling_unit"] for row in records], args.seed, args.jsd_workers)
            if validation and landmarks is None:
                results[method] = {"status": "landmark_validation_failed", "landmark_validation": validation}
                continue
            xy, diagnostics, refs, means, loadings = jsd_landmarks.fit(
                jsd_values, ordered_train, np.arange(len(closed)), landmarks, args.jsd_workers)
            diagnostics["landmark_validation"] = validation
            models.update(jsd_training_profiles=closed[refs], jsd_means=means, jsd_loadings=loadings,
                          jsd_reference_indices=refs)
            equivalence = None
            balance = None
        else:
            transformed = transform(closed, method)
            mean, loadings, diagnostics = fit_pca(transformed, training)
            xy = (transformed - mean) @ loadings
            models.update({method + "_mean": mean, method + "_loadings": loadings})
            _, project, _, _, _ = fit_pcoa(pair_distances(closed[legacy_train], closed[legacy_train], method))
            expected = project(pair_distances(closed[legacy], closed[legacy_train], method))
            witness_mean, witness_axes, _ = fit_pca(transformed, legacy_train, axes=3)
            observed = (transformed[legacy] - witness_mean) @ witness_axes
            errors = aligned_error(expected, observed, witnessed_training[legacy])
            equivalence = float(errors.max())
            if equivalence > 1e-8:
                raise ValueError(f"{method} E02 PCA/PCoA alignment failed at {equivalence:.3g}")
            balanced_mean, balanced_axes, _ = fit_pca(transformed, training, weights=weights)
            balanced = (transformed - balanced_mean) @ balanced_axes
            balance = compare(xy, balanced, training, rng)
            coordinates[method + "_balanced"] = balanced
        coordinates[method] = xy
        scale = {}
        used = set()
        for label, idx in levels.items():
            if idx is None:
                scale[label] = {"status": "above_audited_denominator"}
                continue
            train_idx = idx[training[idx]]
            if len(train_idx) < 4:
                scale[label] = {"status": "insufficient_training_rows"}
                continue
            projected = np.concatenate((idx, overlay))
            if len(idx) == len(order):
                refit, diag = xy[projected], diagnostics
            elif method == "sqrt_jsd":
                count = landmarks if len(train_idx) > args.max_exact_jsd_rows else None
                refit, diag, *_ = jsd_landmarks.fit(jsd_values, train_idx, projected, count, args.jsd_workers)
            else:
                submean, basis, diag = fit_pca(transformed, train_idx)
                refit = (transformed[projected] - submean) @ basis
            refits[f"{method}_{label}"] = refit
            refits[f"rows_{label}"] = projected
            used, cells = occupancy(three_axes(xy), training, idx, used)
            scale[label] = dict(cells, total_rows=len(idx), training_rows=len(train_idx),
                                known_participants=len({records[i]["subject_id"] for i in idx if records[i]["subject_id"]}),
                                sampling_units=len({records[i]["sampling_unit"] for i in idx}),
                                cohorts=len({records[i]["cohort_id"] for i in idx}),
                                comparator_rows=len(overlay),
                                scale_inertia=(diag.get("relative_inertia") or diag.get("first_three_positive_inertia")),
                                **compare(xy[projected], refit, training[projected], rng))
        results[method] = {"status": "computed", "reference_fit": diagnostics, "scales": scale,
                           "e02_pca_pcoa_max_aligned_error": equivalence, "balanced_reference": balance,
                           "elapsed_seconds": monotonic() - begun}
        print(f"{method} finished in {results[method]['elapsed_seconds']:.2f} seconds", flush=True)

    np.savez_compressed(output / "coordinates.npz", **coordinates)
    np.savez_compressed(output / "refit_coordinates.npz", **refits)
    np.savez_compressed(output / "frozen_reference.npz", **models)
    witness = rng.choice(frame_indices, min(480, len(order)), replace=False)
    geometry_agreement = {}
    original = {method: pair_distances(closed[witness], closed[witness], method)
                for method in results if results[method]["status"] == "computed"}
    pairs = np.triu_indices(len(witness), 1)
    for first, second in itertools.combinations((k for k in results if results[k]["status"] == "computed"), 2):
        geometry_agreement[f"{first}__{second}"] = {
            "original_distance_spearman": rank_agreement(original[first][pairs], original[second][pairs]),
            "three_axis_distance_spearman": rank_agreement(pdist(coordinates[first][witness, :3]),
                                                            pdist(coordinates[second][witness, :3])),
            "witness_rows": len(witness),
        }
    duplicate_values = Counter(hashlib.sha256(closed[i].tobytes()).hexdigest() for i in frame_indices)
    units = Counter(records[i]["sampling_unit"] for i in frame_indices)
    report = {"input_sha256": manifest_inputs, "seed": args.seed, "profile_audit": audit,
              "audited_admitted_rows": len(records), "training_rows": int(training.sum()),
              "holdout_rows": int((~training).sum()), "unique_participants": len(roles),
              "landscape_rows": len(order), "natural_population_frame": bool(population.any()),
              "overlay_rows": len(overlay), "frame_units": len(units),
              "frame_repeated_sampling_units": sum(count > 1 for count in units.values()),
              "frame_identical_profile_groups": sum(count > 1 for count in duplicate_values.values()),
              "frame_identical_profile_excess_rows": sum(count - 1 for count in duplicate_values.values()),
              "cohort_rows": dict(Counter(row["cohort_id"] for row in records)),
              "label_coverage": {key: sum(records[i].get(key, "").strip().lower() not in MISSING for i in frame_indices)
                                 for key in ("nmf_cst", "clinical_phenotype")},
              "historical_e02_rows": len(historical), "qc_and_load_seconds": qc_elapsed,
              "methods": results, "geometry_agreement": geometry_agreement,
              "gradients": pairwise_gradients(closed, names, records, levels, crosswalk),
              "elapsed_seconds": monotonic() - start}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("abundance", "prefill", "admission", "feature-order", "e02-assignments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--max-exact-jsd-rows", type=int, default=1600)
    parser.add_argument("--jsd-workers", type=int, default=1)
    parser.add_argument("--gardnerella-crosswalk", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
