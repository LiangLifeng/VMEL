"""Run one E03-C primary family with isolated, reproducible starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import traceback

import numpy as np
from scipy.sparse import load_npz

from models import composition_centers, fit_fkm, fit_nmf, hellinger
from prepare import file_records, write_json, write_tsv


FAMILIES = ("raw_fkm", "hellinger_fkm", "nmf")


def fit_id(family, k, m, seed):
    return f"{family}_{k:02d}_{str(m).replace('.', 'p') if m is not None else 'na'}_{seed}"


def grid(family, config):
    dimension, m = (config["nmf_ranks"], [None]) if family == "nmf" else (config["k_values"], config["m_values"])
    return list(product(dimension, m, config["seeds"]))


def fit_primary(raw, view, family, dimension, m, seed, config, check_all=False):
    if family == "nmf":
        return fit_nmf(raw, dimension, seed, config["nmf"], check_all)
    arrays, result = fit_fkm(view, dimension, m, seed, config["fkm"])
    arrays["basis"] = composition_centers(arrays["centers"], family)
    return arrays, result


def initialize(input_dir, family, config, out):
    global RAW, VIEW, FAMILY, CONFIG, OUTPUT
    FAMILY, CONFIG, OUTPUT = family, config, out
    RAW = load_npz(input_dir / "closed_csr.npz")
    VIEW = hellinger(RAW) if family == "hellinger_fkm" else RAW


def fit_one(parameters):
    k, m, seed = parameters
    name = fit_id(FAMILY, k, m, seed)
    record = dict(fit_id=name, family=FAMILY, dimension=k, m=m, seed=seed, train_n=RAW.shape[0],
                  feature_n=RAW.shape[1])
    start = monotonic()
    try:
        arrays, diagnostic = fit_primary(RAW, VIEW, FAMILY, k, m, seed, CONFIG, check_all=True)
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("primary model produced nonfinite factors or traces")
        np.savez(OUTPUT / f"{name}.npz", **arrays)
        record.update(diagnostic)
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
        (OUTPUT / f"{name}.failure.txt").write_text(traceback.format_exc())
    record["seconds"] = monotonic() - start
    write_json(OUTPUT / f"{name}.json", record)
    return record


def run(input_dir, output, config, family, workers, source):
    output.mkdir()
    fits = output / "fits"
    fits.mkdir()
    tasks = grid(family, config)
    args = (input_dir, family, config, fits)
    results = []
    # Workers each own one sparse input. Starts write separate immutable artifacts.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize, initargs=args) as executor:
        for i, record in enumerate(executor.map(fit_one, tasks), 1):
            results.append(record)
            if i % 10 == 0 or i == len(tasks) or record["status"] == "failed":
                print(f"{family} completed {i}/{len(tasks)}; {record['fit_id']} {record['status']} "
                      f"{record['seconds']:.2f}s", flush=True)
    fields = ("fit_id", "family", "dimension", "m", "seed", "train_n", "feature_n", "status", "objective",
              "iterations", "seconds", "undefined_weight_rows", "min_component_distance")
    write_tsv(output / "primary_fits.tsv", ({k: row.get(k) for k in fields} for row in results), fields)
    write_json(output / "manifest.json", {"source_commit": source, "family": family, "planned": len(tasks),
                                         "workers": workers, "files": file_records(output, sorted(fits.iterdir()))})
    if not any(row["status"] != "failed" for row in results):
        raise RuntimeError("all primary fits failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    run(args.input, args.output, json.loads(args.config.read_text()), args.family, args.workers, args.source_commit)
