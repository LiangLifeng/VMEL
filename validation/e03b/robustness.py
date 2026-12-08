"""B06 replicated rarefaction and matched-size sensitivity analyses."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon, pdist
from scipy.stats import spearmanr

from common import fit_pca, jsd_landmarks, quantile, table, write_json, write_tsv
from density import histogram_counts, squared_block
from rarefaction import three_axes


def balanced_order(groups, rng):
    pools = defaultdict(list)
    for i, group in enumerate(groups):
        pools[group].append(i)
    sequence = [rng.permutation(pools[group]) for group in rng.permutation(sorted(pools))]
    return np.asarray([values[i] for i in range(max(map(len, sequence))) for values in sequence if i < len(values)], dtype=int)


def make_design(rows, unique, config):
    n = len(rows)
    full = np.arange(n)
    yield "global_full", "all", 0, full
    cohorts = [r["cohort"] for r in rows]
    subjects = defaultdict(list)
    for i, row in enumerate(rows):
        if row["subject"]:
            subjects[row["subject"]].append(i)
    observed_subject_rows = np.asarray([i for visits in subjects.values() for i in visits], dtype=int)
    countries = np.asarray([r["country"] for r in rows])
    selected_countries = [k for k, c in Counter(countries).most_common() if k != "unknown" and c >= 400][:6]
    known_cohorts = config["country_independent_cohorts"]
    design_size = min(config["sensitivity_size"], n, len(unique))
    equal_size = min(400, *(Counter(cohorts)[k] for k in known_cohorts)) if known_cohorts else 0
    for repeat in range(1, config["repeats"] + 1):
        rng = np.random.default_rng(config["seed"] + 7919 * repeat)
        random_order = rng.permutation(n)
        for size in config["sizes"]:
            if size < n:
                yield "pooled_rarefaction", "all", repeat, random_order[:size]
        yield "cohort_balanced", "equal_quota_until_exhaustion", repeat, balanced_order(cohorts, rng)[:design_size]
        yield "pooled_matched", "composition_and_cohort", repeat, random_order[:design_size]
        yield "identical_compositions_one_each", "matched_size", repeat, rng.choice(unique, design_size, replace=False)
        if repeat == 1:
            yield "identical_compositions_one_each", "all_unique", repeat, rng.permutation(unique)
            yield "pooled_matched", "all_unique_size", repeat, random_order[:len(unique)]
        if len(subjects) >= 12:
            yield "known_subject_balanced", "verified_subjects", repeat, np.asarray([rng.choice(subjects[k]) for k in sorted(subjects)])
            yield "known_subject_pooled", "verified_subjects", repeat, rng.choice(observed_subject_rows, len(subjects), replace=False)
        for country in selected_countries:
            yield "country_fixed_n", country, repeat, rng.choice(np.flatnonzero(countries == country), 400, replace=False)
        if equal_size >= 50:
            for cohort in known_cohorts:
                yield "separate_source_cohort_fixed_n", cohort, repeat, rng.choice(np.flatnonzero(np.asarray(cohorts) == cohort), equal_size, replace=False)


def refine_and_compare(values, target, selected, baseline, rng):
    mean, basis, _ = fit_pca(values, selected, axes=3)
    refit = (values[target] - mean) @ basis
    x, y = three_axes(baseline[target]), three_axes(refit)
    ids = rng.choice(len(x), min(400, len(x)), replace=False)
    return refit, float(spearmanr(pdist(x[ids]), pdist(y[ids])).statistic)


def robustness(config, audit, geo, out, workers):
    x = np.load(audit / "closed.npy", mmap_mode="r")
    h = np.sqrt(x) / np.sqrt(2.)
    rows = table(audit / "admitted.tsv")
    with np.load(audit / "composition_groups.npz") as compositions:
        unique = compositions["unique"]
    with np.load(geo / "coordinates.npz") as data:
        reference = {k: data[k] for k in data.files}
    import json

    method = json.loads((geo / "geometry_diagnostics.json").read_text())
    landmark_count = method["landmark_count"]
    jsd_data = np.ascontiguousarray(x[:, np.any(x > 0, axis=0)]) if landmark_count else None
    rng = np.random.default_rng(config["seed"] + 9109)
    witness = rng.choice(len(x), min(480, len(x)), replace=False)
    witness_sq = squared_block(h[witness], h)
    witness_sq[np.arange(len(witness)), witness] = np.inf
    _, reference_cells, flat = histogram_counts(reference["hellinger"][:, :3], 18)
    pool_metrics, repeated, embeddings = [], [], {}
    for label, stratum, repeat, indexes in make_design(rows, unique, config):
        run_id = f"{label}_{stratum}_{repeat}_{len(indexes)}"
        safe_id = f"draw_{len(pool_metrics):03d}"
        density = None
        if len(indexes) > 30:
            density = np.sqrt(np.partition(witness_sq[:, indexes], 29, axis=1)[:, 29])
        cells = np.bincount(flat[indexes], minlength=len(reference_cells))
        counts = Counter(rows[i]["cohort"] for i in indexes)
        known = [rows[i]["subject"] for i in indexes if rows[i]["subject"]]
        base = dict(draw=safe_id, comparison=label, stratum=stratum, repeat=repeat, n=len(indexes),
                    cohort_labels=len(counts), largest_cohort_fraction=max(counts.values()) / len(indexes),
                    known_subjects=len(set(known)), known_subject_rows=len(known), occupied_reference_cells=int(np.count_nonzero(cells)),
                    grid_normalized_sqrt_jsd=float(jensenshannon(cells, reference_cells, base=2)),
                    fixed_witness_median_k30=quantile(density, .5) if density is not None else None)
        for name in ("hellinger", "euclidean", "sqrt_jsd"):
            if name not in reference:
                continue
            # Three independent sqrt-JSD refits complement five repeats of both exact PCA geometries.
            if name == "sqrt_jsd" and not (label in ("global_full", "pooled_rarefaction") and repeat <= config["jsd_repeats"]):
                continue
            prior = three_axes(reference[name][indexes])
            if label == "global_full":
                fit, agreement = prior, 1.
            elif name == "sqrt_jsd":
                rank = landmark_count if len(indexes) > config["exact_jsd_limit"] else None
                fit, _, *_ = jsd_landmarks.fit(jsd_data, indexes, indexes, rank, workers)
                i = rng.choice(len(fit), min(400, len(fit)), replace=False)
                agreement = float(spearmanr(pdist(prior[i]), pdist(fit[i])).statistic)
            else:
                fit, agreement = refine_and_compare(h if name == "hellinger" else x, indexes, indexes, reference[name], rng)
            repeated.append(dict(base, geometry=name, axis3_refit_spearman=agreement))
            embeddings[f"{safe_id}_{name}_fixed"] = prior
            embeddings[f"{safe_id}_{name}_refit"] = fit
        embeddings[safe_id + "_rows"] = indexes
        pool_metrics.append(dict(base, label=run_id))
        if label in ("global_full", "pooled_rarefaction"):
            print(f"B06 {label} replicate {repeat} n={len(indexes)}", flush=True)
    write_tsv(out / "robustness_summary.tsv", repeated)
    write_json(out / "draw_manifest.json", pool_metrics)
    np.savez_compressed(out / "replicate_coordinates.npz", **embeddings)
