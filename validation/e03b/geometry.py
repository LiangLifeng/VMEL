"""B02 global fixed geometry and promotion checks for the landmark approximation."""

from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from common import fit_pca, jsd_landmarks, table, write_json, write_tsv
from rarefaction import aligned_error, pair_distances, three_axes


PCA = ("euclidean", "hellinger")
METHODS = (*PCA, "sqrt_jsd")


def select_landmarks(values, rows, workers, seed, candidates, witness_size):
    """Use separate sampling units for two bounded exact numerical comparisons."""
    rng = np.random.default_rng(seed)
    unique_units = {}
    for i, row in enumerate(rows):
        key = row["subject"] or f"run:{row['sample_id']}"
        unique_units.setdefault(key, []).append(i)
    unit_ids = list(unique_units)
    witness_size = min(witness_size, len(unit_ids) // 2)
    chosen_units = rng.choice(len(unit_ids), 2 * witness_size, replace=False)
    all_witness = np.array([rng.choice(unique_units[unit_ids[i]]) for i in chosen_units], dtype=int)
    groups = [r["subject"] or f"run:{r['sample_id']}" for r in rows]
    first, other = all_witness[:witness_size], all_witness[witness_size:]
    count, training = jsd_landmarks.validate(values, first, groups, seed, workers, candidates)
    if count is None:
        return None, {"first": training, "second": None}
    usable = tuple(n for n in candidates if n >= count)
    chosen, checking = jsd_landmarks.validate(values, other, groups, seed + 1, workers, usable)
    proof = {"first": training, "second": checking, "common_units": 0}
    if chosen and chosen != count:
        confirm, evidence = jsd_landmarks.validate(values, first, groups, seed, workers, (chosen,))
        proof["first_confirmation"] = evidence
        if confirm is None:
            return None, proof
    return chosen, proof


def old_reference_comparison(old, rows, coordinates, rng):
    prior = table(Path(old) / "landscape_samples.tsv")
    matched = {row["sample_id"]: i for i, row in enumerate(rows)}
    pairs = [(i, matched[row["sample_id"]]) for i, row in enumerate(prior)
             if row["in_rarefaction_frame"] == "1" and row["sample_id"] in matched]
    before, after = np.array(pairs).T
    witness = rng.choice(len(before), min(600, len(before)), replace=False)
    result = []
    with np.load(Path(old) / "coordinates.npz") as earlier:
        for method, values in coordinates.items():
            x = three_axes(earlier[method][before])
            y = three_axes(values[after])
            err = aligned_error(x, y, np.arange(len(x)))
            result.append(dict(comparison="accepted_E03A_vs_E03B_same_records", first=method, second=method,
                               matched_rows=len(before), witness_rows=len(witness),
                               original_distance_spearman="", axis3_distance_spearman=spearmanr(pdist(x[witness]), pdist(y[witness])).statistic,
                               aligned_rmse=float(np.sqrt(np.mean(err ** 2)))))
    return result


def geometry(config, audit, out, workers):
    x = np.load(audit / "closed.npy", mmap_mode="r")
    rows = table(audit / "admitted.tsv")
    seed = config["seed"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    coords, reports, models = {}, {}, {}
    for method in PCA:
        values = x if method == "euclidean" else np.sqrt(x) / np.sqrt(2.)
        mean, basis, report = fit_pca(values, order)
        coords[method] = (values - mean) @ basis
        reports[method] = report
        models[method + "_mean"] = mean
        models[method + "_basis"] = basis
        print(f"B02 fitted {method}", flush=True)
    active = np.any(x > 0, axis=0)
    values = np.ascontiguousarray(x[:, active])
    landmarks, fidelity = select_landmarks(values, rows, workers, seed, tuple(config["landmark_candidates"]), config["jsd_witness"])
    reports["landmark_fidelity"] = fidelity
    reports["landmark_count"] = landmarks
    if landmarks:
        y, report, refs, means, loadings = jsd_landmarks.fit(values, order, np.arange(len(x)), landmarks, workers)
        coords["sqrt_jsd"] = y
        reports["sqrt_jsd"] = {k: v for k, v in report.items() if k != "eigenvalues_descending"}
        models.update(jsd_indices=refs, jsd_means=means, jsd_loadings=loadings, jsd_active=active)
        print(f"B02 fitted sqrt-JSD with {landmarks} landmarks after both witness checks", flush=True)
    else:
        reports["sqrt_jsd"] = {"status": "fidelity_gate_failed"}
        print("B02 retained the failed landmark checks", flush=True)
    compare = []
    witness = rng.choice(len(x), min(600, len(x)), replace=False)
    triangle = np.triu_indices(len(witness), 1)
    native = {m: pair_distances(x[witness], x[witness], m)[triangle] for m in coords}
    for i, first in enumerate(coords):
        for other in list(coords)[i + 1:]:
            compare.append(dict(comparison="matched_global_rows", first=first, second=other,
                                matched_rows=len(x), witness_rows=len(witness),
                                original_distance_spearman=spearmanr(native[first], native[other]).statistic,
                                axis3_distance_spearman=spearmanr(pdist(three_axes(coords[first][witness])), pdist(three_axes(coords[other][witness]))).statistic,
                                aligned_rmse=""))
    if config.get("e03a_reference"):
        compare.extend(old_reference_comparison(config["e03a_reference"], rows, coords, rng))
    np.savez_compressed(out / "coordinates.npz", **coords)
    np.savez_compressed(out / "fixed_reference.npz", **models)
    write_tsv(out / "geometry_comparison.tsv", compare)
    write_json(out / "geometry_diagnostics.json", reports)
