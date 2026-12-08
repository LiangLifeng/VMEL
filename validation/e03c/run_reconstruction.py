"""C04 full-grid native and shared simplex reconstruction comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import load_npz

from compare import common_silhouette, concordance, hard_labels
from mixtures import paired_reconstruction
from prepare import write_json, write_tsv
from records import historic_labels, load_primary_model, primary_records, witness


def initialize(run, config, output):
    global RUN, X, INDEXES, DISTANCES, LEGACY, OUTPUT
    RUN, OUTPUT = run, output
    X = load_npz(run / "input/closed_csr.npz")
    INDEXES, DISTANCES = witness(X, config)
    LEGACY = historic_labels(run / "input")


def evaluate(record):
    start = monotonic()
    shared = {key: record.get(key) for key in ("fit_id", "family", "dimension", "m", "seed", "status",
                                               "objective", "iterations", "train_n", "feature_n", "seconds")}
    shared["scope"] = "global_description"
    shared["degeneracy"] = ",".join(record.get("degeneracy", []))
    if record["status"] == "failed":
        return shared, [dict(shared, reconstruction="not_available")], {}
    model = load_primary_model(RUN, record)
    weights, metrics, proof = paired_reconstruction(X, model, record["family"])
    np.save(OUTPUT / "simplex_weights" / f"{record['fit_id']}.npy", weights)
    labels, ties = hard_labels(model["weights"])
    matching = concordance(labels, LEGACY)
    shared.update(common_hellinger_silhouette=common_silhouette(DISTANCES, labels[INDEXES]),
                  silhouette_witness_n=len(INDEXES), native_rmse=metrics["native"]["rmse_per_feature"],
                  common_rmse=metrics["common"]["rmse_per_feature"], historic_matched_n=matching["matched_n"],
                  historic_ari=matching["ari"], historic_nmi=matching["nmi"], near_tie_rows=int(ties.sum()),
                  undefined_weight_rows=record["undefined_weight_rows"], **proof)
    comparisons = [dict(shared, reconstruction=kind, **value) for kind, value in metrics.items()]
    progress = dict(fit_id=record["fit_id"], reconstruction_seconds=monotonic() - start)
    return shared, comparisons, progress


def run(config, root, out, workers):
    started = monotonic()
    records = primary_records(root, config)
    out.mkdir()
    (out / "simplex_weights").mkdir()
    summary, reconstruct, times = [], [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize, initargs=(root, config, out)) as executor:
        for i, (fit, rows, metric) in enumerate(executor.map(evaluate, records), 1):
            summary.append(fit)
            reconstruct.extend(rows)
            if metric:
                times.append(metric)
            if i % 25 == 0 or i == len(records):
                print(f"C04 evaluated {i}/{len(records)} primary dispositions", flush=True)
    write_tsv(out / "model_comparison.tsv", summary)
    write_tsv(out / "reconstruction_summary.tsv", reconstruct)
    write_json(out / "diagnostics.json", {"time_seconds": monotonic() - started, "conditions": times,
                                         "failed_fit_rows": sum(row["status"] == "failed" for row in summary),
                                         "rows_with_unverified_simplex_kkt": sum(row.get("simplex_unverified_rows", 0) for row in summary)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.run, args.output, args.workers)
