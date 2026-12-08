"""C06 √JSD PAM with CLARA candidates, exact witnesses and legacy CST comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import load_npz

from compare import common_silhouette, concordance
from pam import distance_matrix, pam_grid, project_distances
from prepare import write_json, write_tsv
from records import historic_labels, witness


def initialize(root, config, out):
    global X, CONFIG, OUTPUT, INDEXES, DISTANCES, LEGACY
    CONFIG, OUTPUT = config, out
    X = load_npz(root / "input/closed_csr.npz")
    INDEXES, DISTANCES = witness(X, config)
    LEGACY = historic_labels(root / "input")


def validate_approximation(x, config):
    n = config["pam_witness_n"]
    rng = np.random.default_rng(config["seed"] + 523)
    checks = []
    for replicate in range(1, 3):
        pool = rng.choice(x.shape[0], n, replace=False)
        d = distance_matrix(x, pool)
        ks = config["k_values"]
        exact = pam_grid(d, ks)
        for sub_n in config["pam_witness_pools"]:
            sub = rng.choice(n, sub_n, replace=False)
            models = pam_grid(d[np.ix_(sub, sub)], ks)
            for k in ks:
                reference, ref_trace, ref_state = exact[k]
                local, _, state = models[k]
                candidate = sub[local]
                cost = d[:, candidate].min(axis=1).sum()
                reference_labels = d[:, reference].argmin(axis=1)
                candidate_labels = d[:, candidate].argmin(axis=1)
                concord = concordance(reference_labels, candidate_labels)
                checks.append(dict(comparison="CLARA_vs_full_PAM_on_witness", replicate=replicate,
                                   witness_n=n, candidate_pool_n=sub_n, dimension=k, exact_local_objective=ref_trace[-1],
                                   projected_candidate_objective=float(cost),
                                   relative_objective_gap=float((cost - ref_trace[-1]) / ref_trace[-1]),
                                   exact_status=ref_state, candidate_status=state, ari=concord["ari"], nmi=concord["nmi"],
                                   shared_medoids=len(np.intersect1d(reference, candidate))))
        print(f"C06 completed exact √JSD PAM approximation witness {replicate}", flush=True)
    return checks


def fit_one_subset(seed):
    rng = np.random.default_rng(seed)
    start = monotonic()
    pool = rng.choice(X.shape[0], CONFIG["pam_pool_size"], replace=False)
    d = distance_matrix(X, pool)
    fits = pam_grid(d, CONFIG["k_values"])
    union = np.unique(np.concatenate([pool[fit[0]] for fit in fits.values()]))
    distances = project_distances(X, union)
    batch = []
    for k, (centers, trace, status) in fits.items():
        medoids = pool[centers]
        d_to_model = distances[:, np.searchsorted(union, medoids)]
        labels = d_to_model.argmin(axis=1)
        closest = d_to_model[np.arange(X.shape[0]), labels]
        record_id = f"pam_sqrt_jsd_{k:02d}_{seed}"
        np.savez(OUTPUT / "fits" / f"{record_id}.npz", medoid_indexes=medoids, labels=labels, radius=closest,
                 training_pool=pool, subset_objective_trace=np.asarray(trace))
        legacy = concordance(labels, LEGACY)
        counts = np.bincount(labels, minlength=k)
        batch.append(dict(fit_id=record_id, family="pam_sqrt_jsd", scope="global_description", dimension=k, seed=seed,
                          status=status, estimator="CLARA_sampled_medoid_candidates", candidate_pool_n=len(pool),
                          train_n=X.shape[0], feature_n=X.shape[1], iterations=len(trace) - 1,
                          subset_objective=trace[-1], objective=float(closest.sum()),
                          objective_units="sum_sqrt_jsd", mean_sqrt_jsd_to_medoid=float(closest.mean()),
                          degeneracy="medoid_without_winner" if np.any(counts == 0) else "",
                          common_hellinger_silhouette=common_silhouette(DISTANCES, labels[INDEXES]),
                          silhouette_witness_n=len(INDEXES), historic_matched_n=legacy["matched_n"],
                          historic_ari=legacy["ari"], historic_nmi=legacy["nmi"]))
    print(f"C06 PAM candidate subset with seed {seed} completed in {monotonic() - start:.2f}s", flush=True)
    return batch


def run(config, root, out, workers):
    out.mkdir()
    (out / "fits").mkdir()
    x = load_npz(root / "input/closed_csr.npz")
    verified = validate_approximation(x, config)
    write_tsv(out / "pam_approximation.tsv", verified)
    args = (root, config, out)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize, initargs=args) as executor:
        fits = [row for batch in executor.map(fit_one_subset, config["seeds"]) for row in batch]
    old = historic_labels(root / "input")
    legacy_n = int((old >= 0).sum())
    indexes, distances = witness(x, config)
    labels = dict(fit_id="historical_nmf_cst", family="historical_nmf_cst", scope="observed_labels", status="observed",
                  train_n=legacy_n, dimension=len(set(old[old >= 0])), feature_n=x.shape[1],
                  silhouette_witness_n=int(np.count_nonzero(old[indexes] >= 0)),
                  common_hellinger_silhouette=common_silhouette(distances, old[indexes]),
                  historical_label_unknown=int((old < 0).sum()))
    write_tsv(out / "model_comparison.tsv", [*fits, labels])
    # Compare each candidate seed with the lowest projected objective at its K.
    concordances = []
    for k in config["k_values"]:
        candidates = [fit for fit in fits if fit["dimension"] == k]
        selected = min(candidates, key=lambda row: row["objective"])
        with np.load(out / "fits" / (selected["fit_id"] + ".npz")) as data:
            anchor = data["labels"]
        for fit in candidates:
            with np.load(out / "fits" / (fit["fit_id"] + ".npz")) as data:
                scores = concordance(anchor, data["labels"])
            concordances.append(dict(comparison="pam_sampling_seed", family="pam_sqrt_jsd",
                                     reference_fit=selected["fit_id"], fit_id=fit["fit_id"], dimension=k,
                                     relative_objective_gap=(fit["objective"] - selected["objective"]) / selected["objective"],
                                     **scores))
    write_tsv(out / "stability_summary.tsv", concordances)
    write_json(out / "diagnostics.json", {"historical_label_coverage": legacy_n, "pam_witness_checks": len(verified),
                                         "pam_estimator": "CLARA with PAM BUILD and exact SWAP within each subset",
                                         "valencia": "excluded_pending_validated_Sylph_GTDB_to_16S_phylotype_mapping"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.run, args.output, args.workers)
