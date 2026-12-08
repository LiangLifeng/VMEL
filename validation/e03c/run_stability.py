"""C07 conditional stability, matched draws and train-only cohort projection."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import load_npz

from compare import common_silhouette, hard_labels, representation_agreement
from mixtures import paired_reconstruction
from models import dense_rows, fit_fkm, fixed_fkm, fixed_nmf, hellinger
from pam import distance_matrix, pam_grid, project_distances
from prepare import read_tsv, write_json, write_tsv
from records import load_primary_model, primary_records, winning_starts, witness
from run_primary import FAMILIES, fit_id, fit_primary, grid
from splits import cohort_split, sensitivity_draws


def initialize(root, config, out, folds, draws):
    global ROOT, CONFIG, OUTPUT, X, HX, FOLDS, DRAWS, WITNESS, BEST, COHORT_WITNESSES
    ROOT, CONFIG, OUTPUT, FOLDS, DRAWS = root, config, out, folds, draws
    X = load_npz(root / "input/closed_csr.npz")
    HX = hellinger(X)
    WITNESS, _ = witness(X, config)
    BEST = winning_starts(primary_records(root, config))
    COHORT_WITNESSES = {}
    for cohort, (_, test, _) in folds.items():
        positions = np.random.default_rng(config["seed"]).choice(len(test), min(config["comparison_witness_n"], len(test)),
                                                                 replace=False)
        hv = dense_rows(HX, test[positions])
        COHORT_WITNESSES[cohort] = positions, cdist(hv, hv)


def project(test, view, model, family, m):
    if family == "nmf":
        result, info = fixed_nmf(test, model["raw_h"], CONFIG["nmf"])
        return dict(result, raw_h=model["raw_h"]), info
    memberships, _ = fixed_fkm(view, model["centers"], m)
    row_error = float(np.max(abs(memberships.sum(axis=1) - 1.)))
    if row_error > 1e-8:
        raise ValueError("fixed FKM membership failed its holdout row-sum check")
    return dict(weights=memberships, centers=model["centers"], basis=model["basis"]), {
        "max_projected_membership_row_sum_error": row_error}


def summarize_holdout(record, test, projection, cohort, extra=None):
    start = monotonic()
    simple, metrics, diagnostics = paired_reconstruction(X[test], projection, record["family"])
    labels, ties = hard_labels(projection["weights"])
    indices, distances = COHORT_WITNESSES[cohort]
    record.update(test_n=len(test), native_rmse=metrics["native"]["rmse_per_feature"],
                  common_rmse=metrics["common"]["rmse_per_feature"], undefined_projected_weight_rows=int(np.sum(labels < 0)),
                  projected_near_tie_rows=int(np.sum(ties & (labels >= 0))), silhouette_witness_n=len(indices),
                  common_hellinger_silhouette=common_silhouette(distances, labels[indices]),
                  projection_and_error_seconds=monotonic() - start, **diagnostics)
    if extra:
        record.update(extra)
    np.savez(OUTPUT / "holdout_models" / f"{record['fit_id']}.npz", test_indexes=test, common_weights=simple, **projection)
    return record, [dict(record, reconstruction=kind, **value) for kind, value in metrics.items()]


def holdout_primary(task):
    cohort, family, k, m, seed = task
    train, test, related = FOLDS[cohort]
    started = monotonic()
    geometry = HX if family == "hellinger_fkm" else X
    model, info = fit_primary(X[train], geometry[train], family, k, m, seed, CONFIG)
    fixed, projection_info = project(X[test], geometry[test], model, family, m)
    record = dict(fit_id=f"{cohort}_{fit_id(family, k, m, seed)}", scope="cohort_holdout",
                  family=family, cohort=cohort, dimension=k, m=m, seed=seed, train_n=len(train), linked_n=len(related),
                  objective=info["objective"], status=info["status"], iterations=info["iterations"],
                  degeneracy=",".join(info["degeneracy"]), fit_seconds=monotonic() - started, **projection_info)
    return summarize_holdout(record, test, fixed, cohort)


def sensitivity_fit(task):
    label, repeat, size, family, k = task
    train = DRAWS[label, repeat, size]
    m = None if family == "nmf" else 2.
    seed = CONFIG["seeds"][repeat - 1]
    geom = HX if family == "hellinger_fkm" else X
    start = monotonic()
    model, info = fit_primary(X[train], geom[train], family, k, m, seed, CONFIG)
    fixed, _ = project(X[WITNESS], geom[WITNESS], model, family, m)
    selected = BEST[family, k, m]
    ref = load_primary_model(ROOT, selected)
    metrics = representation_agreement(ref["basis"], fixed["basis"], ref["weights"][WITNESS], fixed["weights"])
    name = f"{label}_{repeat}_{size}_{fit_id(family, k, m, seed)}"
    np.savez(OUTPUT / "sensitivity_models" / f"{name}.npz", **fixed)
    return dict(comparison="sensitivity_vs_full_fixed_witness", fit_id=name, reference_fit=selected["fit_id"],
                family=family, dimension=k, m=m, seed=seed, stratum=label, repeat=repeat, train_n=len(train),
                objective=info["objective"], status=info["status"], iterations=info["iterations"],
                degeneracy=",".join(info["degeneracy"]), seconds=monotonic() - start, **metrics)


def holdout_nested(task):
    cohort, rank, upstream = task
    train, test, related = FOLDS[cohort]
    with np.load(OUTPUT / "holdout_models" / f"{upstream}.npz") as model:
        h = model["raw_h"].copy()
    fit_train, _ = fixed_nmf(X[train], h, CONFIG["nmf"])
    fit_test, fixed = fixed_nmf(X[test], h, CONFIG["nmf"])
    defined_train = fit_train["weights"].sum(axis=1) > 0
    defined_test = fit_test["weights"].sum(axis=1) > 0
    out = []
    for k in CONFIG["sensitivity_dimensions"]:
        if defined_train.sum() < k:
            raise ValueError("nested cohort holdout has insufficient nonzero normalized NMF weights")
        seed, m = CONFIG["seeds"][0], CONFIG["nested_fkm_m"]
        fitted, info = fit_fkm(fit_train["weights"][defined_train], k, m, seed, CONFIG["fkm"])
        latents, _ = fixed_fkm(fit_test["weights"][defined_test], fitted["centers"], m)
        u = np.zeros((len(test), k))
        u[defined_test] = latents
        basis = fitted["centers"] @ fit_train["basis"]
        name = f"{cohort}_nested_r{rank:02d}_k{k:02d}"
        record = dict(fit_id=name, scope="cohort_holdout", family="nmf_fkm", cohort=cohort, dimension=k, nmf_rank=rank,
                      upstream_fit=upstream, train_n=len(train), defined_training_rows=int(defined_train.sum()),
                      linked_n=len(related), m=m, seed=seed, objective=info["objective"], iterations=info["iterations"],
                      status=info["status"], degeneracy=",".join(info["degeneracy"]))
        output_model = dict(basis=basis, centers=fitted["centers"], weights=u, eligible=defined_test)
        out.append(summarize_holdout(record, test, output_model, cohort, fixed))
    return out


def holdout_medoid(cohort):
    train, test, related = FOLDS[cohort]
    x_train, x_test = X[train], X[test]
    ks = [1, *CONFIG["sensitivity_dimensions"]]
    selected = {}
    for seed in CONFIG["seeds"][:CONFIG["sensitivity_repeats"]]:
        rng = np.random.default_rng(seed)
        pool = rng.choice(len(train), min(len(train), CONFIG["pam_pool_size"]), replace=False)
        fits = pam_grid(distance_matrix(x_train, pool), ks)
        medoids = np.unique(np.concatenate([pool[result[0]] for result in fits.values()]))
        distances = project_distances(x_train, medoids)
        for k, (centers, trace, status) in fits.items():
            chosen = pool[centers]
            objective = float(distances[:, np.searchsorted(medoids, chosen)].min(axis=1).sum())
            key = (status != "converged", objective, seed)
            if k not in selected or key < selected[k][0]:
                selected[k] = (key, chosen, len(pool), status, len(trace) - 1)
    union = np.unique(np.concatenate([train[entry[1]] for entry in selected.values()]))
    # Cross-distance only: holdout profiles do not enter candidate selection.
    from scipy.spatial.distance import cdist

    d = cdist(x_test.toarray(), dense_rows(X, union), "jensenshannon") / np.sqrt(np.log(2.))
    out = []
    for k, (key, chosen, size, status, iterations) in selected.items():
        original = train[chosen]
        distance = d[:, np.searchsorted(union, original)]
        name = f"{cohort}_pam_k{k:02d}"
        record = dict(fit_id=name, scope="cohort_holdout", family="pam_sqrt_jsd", cohort=cohort, dimension=k,
                      train_n=len(train), linked_n=len(related), candidate_pool_n=size, seed=key[-1], status=status,
                      objective=key[1], objective_units="sum_sqrt_jsd", test_mean_sqrt_jsd=float(distance.min(axis=1).mean()),
                      iterations=iterations, estimator="CLARA_sampled_training_medoids")
        model = dict(basis=dense_rows(X, original), weights=np.eye(k)[distance.argmin(axis=1)], medoid_indexes=original)
        out.append(summarize_holdout(record, test, model, cohort))
    return out


def full_stability(run, records, reference, indexes):
    pairs = []
    for row in records:
        key = (row["family"], row["dimension"], row["m"])
        if row.get("objective") is not None and row["fit_id"] != reference[key]["fit_id"]:
            pairs.append(("seed_stability", reference[key], row))
    for (family, k, m), row in reference.items():
        if family != "nmf" and m != 2. and (family, k, 2.) in reference:
            pairs.append(("fuzzifier_sensitivity", reference[family, k, 2.], row))
        if (family, k - 1, m) in reference:
            pairs.append(("adjacent_dimension", reference[family, k - 1, m], row))
        if family == "raw_fkm" and (other := reference.get(("hellinger_fkm", k, m))):
            pairs.append(("raw_vs_hellinger", row, other))
        if family == "nmf" and (other := reference.get(("raw_fkm", k, 2.))):
            pairs.append(("raw_fkm_vs_nmf_matched_dimension", other, row))
    cache = {}
    for label, first, second in pairs:
        pair = []
        for row in (first, second):
            key = row["fit_id"]
            if key not in cache:
                model = load_primary_model(run, row)
                cache[key] = (model["basis"], model["weights"][indexes])
            pair.append(cache[key])
        metrics = representation_agreement(pair[0][0], pair[1][0], pair[0][1], pair[1][1])
        yield dict(comparison=label, family=second["family"], dimension=second["dimension"], m=second["m"],
                   reference_dimension=first["dimension"], reference_m=first["m"], reference_fit=first["fit_id"],
                   fit_id=second["fit_id"], status=second["status"], **metrics)


def matched_sensitivity(rows, out):
    partner = {"cohort_quota": "pooled_scale", "one_per_exact_composition": "pooled_scale",
               "one_per_exact_composition_full": "pooled_at_unique_size", "one_per_verified_subject": "verified_subject_pooled"}
    lookup = {(row["stratum"], row["repeat"], row["train_n"], row["family"], row["dimension"]): row for row in rows}
    for candidate in rows:
        label = partner.get(candidate["stratum"])
        key = (label, candidate["repeat"], candidate["train_n"], candidate["family"], candidate["dimension"])
        if key not in lookup:
            continue
        reference = lookup[key]
        a, b = (out / "sensitivity_models" / (row["fit_id"] + ".npz") for row in (reference, candidate))
        with np.load(a) as expected, np.load(b) as replacement:
            result = representation_agreement(expected["basis"], replacement["basis"], expected["weights"], replacement["weights"])
        yield dict(comparison="sensitivity_vs_matched_pool", family=candidate["family"], dimension=candidate["dimension"],
                   stratum=candidate["stratum"], train_n=candidate["train_n"], repeat=candidate["repeat"],
                   reference_fit=reference["fit_id"], fit_id=candidate["fit_id"], **result)


def run(config, root, out, workers):
    out.mkdir()
    (out / "holdout_models").mkdir()
    (out / "sensitivity_models").mkdir()
    rows = read_tsv(root / "input/samples.tsv")
    with np.load(root / "input/composition_groups.npz") as groups:
        unique, inverse = groups["unique"], groups["inverse"]
    folds = {cohort: cohort_split(rows, cohort) for cohort in config["held_out_cohorts"]}
    draws = {(label, repeat, len(indexes)): indexes for label, repeat, indexes in sensitivity_draws(rows, unique, config)}
    fold_indexes = {}
    split_rows = []
    for name, (train, test, related) in folds.items():
        fold_indexes.update({f"{name}_train": train, f"{name}_test": test, f"{name}_related": related})
        split_rows.append(dict(cohort=name, train_n=len(train), test_n=len(test), related_n=len(related),
                               overlapping_verified_subjects=0, overlapping_registered_biosamples=0,
                               test_with_known_subject=sum(bool(rows[i]["subject"]) for i in test),
                               test_distinct_known_subjects=len({rows[i]["subject"] for i in test if rows[i]["subject"]}),
                               exact_composition_in_training=int(np.isin(inverse[test], inverse[train]).sum())))
    np.savez(out / "split_indices.npz", **fold_indexes)
    write_tsv(out / "split_summary.tsv", split_rows)
    np.savez(out / "draw_indices.npz", **{f"{label}_{repeat}_{size}": indexes for (label, repeat, size), indexes in draws.items()})
    draw_counts = []
    for (label, repeat, size), indexes in draws.items():
        counts = Counter(rows[i]["cohort"] for i in indexes)
        draw_counts.append(dict(stratum=label, repeat=repeat, n=size, cohort_count=len(counts),
                                largest_source_fraction=max(counts.values()) / len(indexes),
                                known_subjects=len({rows[i]["subject"] for i in indexes if rows[i]["subject"]})))
    write_tsv(out / "draw_summary.tsv", draw_counts)
    main = [(cohort, family, *cell) for cohort in folds for family in FAMILIES for cell in grid(family, config)]
    trials = [(*design, family, k) for design in draws for family in FAMILIES for k in config["sensitivity_dimensions"]]
    heldout, reconstruction, sensitivity = [], [], []
    args = (root, config, out, folds, draws)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize, initargs=args) as executor:
        for i, (fit, metrics) in enumerate(executor.map(holdout_primary, main), 1):
            heldout.append(fit)
            reconstruction.extend(metrics)
            if i % 50 == 0 or i == len(main):
                print(f"C07 primary cohort holdouts {i}/{len(main)}", flush=True)
        for i, result in enumerate(executor.map(sensitivity_fit, trials), 1):
            sensitivity.append(result)
            if i % 35 == 0 or i == len(trials):
                print(f"C07 matched sensitivity refits {i}/{len(trials)}", flush=True)
        anchors = []
        for cohort in folds:
            for k in config["sensitivity_dimensions"]:
                fits = [row for row in heldout if row["cohort"] == cohort and row["family"] == "nmf" and row["dimension"] == k]
                best = min(fits, key=lambda row: (row["status"] != "converged", row["objective"], row["seed"]))
                anchors.append((cohort, k, best["fit_id"]))
        for batches in (executor.map(holdout_nested, anchors), executor.map(holdout_medoid, folds)):
            for batch in batches:
                for fit, metrics in batch:
                    heldout.append(fit)
                    reconstruction.extend(metrics)
    catalog = primary_records(root, config)
    x = load_npz(root / "input/closed_csr.npz")
    sample, _ = witness(x, config)
    write_tsv(out / "model_comparison.tsv", heldout)
    write_tsv(out / "reconstruction_summary.tsv", reconstruction)
    write_tsv(out / "stability_summary.tsv",
              [*full_stability(root, catalog, winning_starts(catalog), sample), *sensitivity, *matched_sensitivity(sensitivity, out)])
    write_json(out / "diagnostics.json", {"fully_held_out_primary_fits": len(main), "held_out_models": len(heldout),
                                         "sensitivity_refits": len(sensitivity), "cohort_splits": split_rows})
    print(f"C07 completed {len(heldout)} held-out fits and {len(sensitivity)} stability refits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.run, args.output, args.workers)
