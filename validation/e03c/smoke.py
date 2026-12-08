"""Verify frozen-input subset fits and benchmark a larger real-data projection."""

import argparse
import json
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
from scipy.sparse import load_npz

from models import fixed_fkm, fixed_nmf, hellinger, reconstruction
from prepare import write_json
from run_primary import FAMILIES, fit_primary


def smoke(config, input_dir, out, rscript=None):
    out.mkdir()
    x = load_npz(input_dir / "closed_csr.npz")
    rng = np.random.default_rng(config["seed"])
    checks, benchmarks = [], []
    selection = rng.choice(x.shape[0], size=480, replace=False)
    take = x[selection[:360]]
    query = x[selection[360:]]
    for family in FAMILIES:
        train_view = hellinger(take) if family == "hellinger_fkm" else take
        query_view = hellinger(query) if family == "hellinger_fkm" else query
        model, result = fit_primary(take, train_view, family, 5, 2., config["seeds"][0], config, check_all=True)
        if family == "nmf":
            fitted, _ = fixed_nmf(query, model["raw_h"], config["nmf"])
            projection = fitted["weights"]
            assert np.isfinite(reconstruction(query, fitted["raw_w"], model["raw_h"])).all()
        else:
            projection, _ = fixed_fkm(query_view, model["centers"], 2.)
            rebuilt, _ = fixed_fkm(train_view, model["centers"], 2.)
            np.testing.assert_allclose(rebuilt, model["weights"], atol=1e-10)
            np.testing.assert_allclose(projection.sum(axis=1), 1., atol=1e-8)
        assert projection.shape == (120, 5)
        checks.append(dict(family=family, training=360, query=120, **result))
        if rscript and family == "raw_fkm":
            fields = "\t".join(f"x{i}" for i in range(query.shape[1]))
            np.savetxt(out / "r_query.tsv", query.toarray(), fmt="%.17g", delimiter="\t", header=fields, comments="")
            np.savetxt(out / "r_centers.tsv", model["centers"], fmt="%.17g", delimiter="\t", header=fields, comments="")
            parent = Path(__file__).resolve().parent
            subprocess.run([rscript, "--vanilla", str(parent / "check_e01_projection.R"),
                            str(parent.parent / "e01/fkm_model.R"), str(out / "r_query.tsv"), str(out / "r_centers.tsv"),
                            "2", str(out / "r_membership.tsv")], check=True)
            reference = np.loadtxt(out / "r_membership.tsv", delimiter="\t")
            delta = float(np.max(abs(reference - projection)))
            if delta > 1e-6:
                raise ValueError("R E01 fixed membership witness exceeded the protocol tolerance")
            checks[-1]["E01_R_membership_max_abs_error"] = delta
        print(f"480-profile witness passed for {family}", flush=True)
    bigger = x[rng.choice(x.shape[0], size=4000, replace=False)]
    for family in FAMILIES:
        view = hellinger(bigger) if family == "hellinger_fkm" else bigger
        start = monotonic()
        _, result = fit_primary(bigger, view, family, 10, 2., config["seeds"][1], config, check_all=True)
        row = dict(family=family, n=bigger.shape[0], seconds=monotonic() - start, **result)
        benchmarks.append(row)
        print(f"4,000 profiles {family} {row['seconds']:.2f}s, "
              f"{row['iterations']} iterations, status {row['status']}", flush=True)
    write_json(out / "report.json", {"small_input": checks, "scale_probe": benchmarks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rscript")
    args = parser.parse_args()
    smoke(json.loads(args.config.read_text()), args.input, args.output, args.rscript)
