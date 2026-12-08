"""C05 FKM on training-selected normalized NMF composition weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import load_npz

from compare import common_silhouette, concordance, hard_labels, representation_agreement
from mixtures import error_summary
from models import fit_fkm, reconstruction
from prepare import write_json, write_tsv
from records import historic_labels, load_primary_model, primary_records, winning_starts, witness


def initialize(root, out, config):
    global ROOT, OUTPUT, CONFIG, X, INDEXES, DISTANCES, LEGACY, BEST
    ROOT, OUTPUT, CONFIG = root, out, config
    X = load_npz(root / "input/closed_csr.npz")
    INDEXES, DISTANCES = witness(X, config)
    LEGACY = historic_labels(root / "input")
    BEST = winning_starts(primary_records(root, config))


@lru_cache(maxsize=24)
def retrieve(family, dimension, m):
    key = (family, dimension, m)
    fit = BEST[key]
    return fit, load_primary_model(ROOT, fit)


def nested_fit(parameters):
    rank, k, seed = parameters
    m = CONFIG["nested_fkm_m"]
    name = f"nested_r{rank:02d}_k{k:02d}_{seed}"
    shared = dict(fit_id=name, family="nmf_fkm", scope="global_description", dimension=k, nmf_rank=rank, m=m, seed=seed)
    start = monotonic()
    if ("nmf", rank, None) not in BEST:
        diagnostic = dict(shared, status="upstream_nmf_unavailable")
        write_json(OUTPUT / "fits" / f"{name}.json", diagnostic)
        return diagnostic, [], []
    fit, nmf = retrieve("nmf", rank, None)
    usable = nmf["weights"].sum(axis=1) > 0.
    if int(usable.sum()) < k:
        diagnostic = dict(shared, status="too_few_defined_nmf_weight_rows", upstream_fit=fit["fit_id"])
        write_json(OUTPUT / "fits" / f"{name}.json", diagnostic)
        return diagnostic, [], []
    latent, info = fit_fkm(nmf["weights"][usable], k, m, seed, CONFIG["fkm"])
    weights = np.zeros((X.shape[0], k))
    weights[usable] = latent["weights"]
    basis = latent["centers"] @ nmf["basis"]
    np.testing.assert_allclose(basis.sum(axis=1), 1., rtol=0, atol=1e-9)
    np.savez(OUTPUT / "fits" / f"{name}.npz", basis=basis, centers=latent["centers"],
             weights=weights, eligible=usable, objective_trace=latent["objective_trace"])
    labels, ties = hard_labels(weights)
    legacy = concordance(labels, LEGACY)
    native = error_summary(reconstruction(X[usable], weights[usable], basis), X.shape[1], weights[usable].sum(axis=1))
    diagnostic = dict(shared, upstream_fit=fit["fit_id"], train_n=int(usable.sum()), feature_n=X.shape[1],
                      **{key: value for key, value in info.items() if key != "undefined_weight_rows"})
    diagnostic.update(seconds=monotonic() - start, undefined_weight_rows=int((~usable).sum()),
                      near_tie_rows=int((ties & usable).sum()), historic_matched_n=legacy["matched_n"],
                      historic_ari=legacy["ari"], historic_nmi=legacy["nmi"], native_rmse=native["rmse_per_feature"],
                      common_hellinger_silhouette=common_silhouette(DISTANCES, labels[INDEXES]),
                      silhouette_witness_n=len(INDEXES))
    write_json(OUTPUT / "fits" / f"{name}.json", diagnostic)
    compare = []
    for family in ("raw_fkm", "hellinger_fkm"):
        if (family, k, m) not in BEST:
            continue
        ref, original = retrieve(family, k, m)
        observed, _ = hard_labels(original["weights"])
        full = concordance(observed, labels)
        match = representation_agreement(original["basis"], basis, original["weights"][INDEXES], weights[INDEXES])
        compare.append(dict(comparison="nested_vs_direct", fit_id=name, reference_fit=ref["fit_id"], family=family,
                            nmf_rank=rank, dimension=k, m=m, seed=seed, matched_n=full["matched_n"], ari=full["ari"],
                            nmi=full["nmi"], **{key: value for key, value in match.items()
                                                if key not in ("matched_n", "ari", "nmi")}))
    return diagnostic, compare, [dict(shared, train_n=int(usable.sum()), reconstruction="native", **native)]


def run(config, root, out, workers):
    out.mkdir()
    (out / "fits").mkdir()
    tasks = list(product(config["nmf_ranks"], config["k_values"], config["seeds"]))
    fits, comparisons, errors = [], [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize, initargs=(root, out, config)) as executor:
        for i, (fit, relation, error) in enumerate(executor.map(nested_fit, tasks), 1):
            fits.append(fit)
            comparisons.extend(relation)
            errors.extend(error)
            if i % 50 == 0 or i == len(tasks):
                print(f"C05 finished {i}/{len(tasks)} nested fit dispositions", flush=True)
    write_tsv(out / "model_comparison.tsv", fits)
    write_tsv(out / "stability_summary.tsv", comparisons)
    write_tsv(out / "reconstruction_summary.tsv", errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.run, args.output, args.workers)
