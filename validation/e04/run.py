"""Run frozen-input verification and size-gated composition nulls."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from core import (BINS, Frozen, HERE, focal_abundance, gradient_values, pair_metrics, rng_for, sha256,
                  species_profile, write_json, write_tsv)
from nulls import Margins, Permutations, chain_ensemble, diagnose, dirichlet, fit_dirichlet, load_kernel

ARMS = ("N0", "N1", "N2a", "N2b")


def joint_count(focal, valid):
    result = []
    for _, mass, ratio in gradient_values(focal):
        defined = valid & np.isfinite(ratio)
        hist, _, _ = np.histogram2d(mass[defined], ratio[defined], bins=(BINS, BINS))
        result.append(hist)
    return np.stack(result)


def low_dimensional(config, out):
    data = {}
    for n_dimensions in (3, 4):
        for alpha in config["n0_alphas"]:
            rng = rng_for(config, 0, n_dimensions, int(alpha * 100))
            data[f"p{n_dimensions}_alpha{alpha:g}"] = dirichlet(2000, np.full(n_dimensions, alpha), rng)
    np.savez_compressed(out / "low_dimensional.npz", **data)


def n0_draw(frozen, alpha, n, replicate, retain):
    rng = rng_for(frozen.config, 1, n, replicate)
    focal_parts, shapes, coordinates = [], [], []
    pooled = np.zeros(frozen.x.shape[1])
    detected = np.zeros(frozen.x.shape[1], dtype=np.int64)
    max_error = 0.
    for start in range(0, n, 384):
        x = dirichlet(min(384, n - start), alpha, rng)
        focal_parts.append(focal_abundance(x, frozen.focal_columns))
        shapes.append(np.column_stack(species_profile(x)))
        pooled += x.sum(axis=0)
        detected += np.count_nonzero(x, axis=0)
        max_error = max(max_error, float(np.max(abs(x.sum(axis=1) - 1.))))
        if retain:
            coordinates.append(frozen.project(x)[:, :3])
    values = np.concatenate(shapes)
    species_mean = np.asarray(frozen.x.mean(axis=0)).ravel()
    prevalence = np.bincount(frozen.x.indices, minlength=frozen.x.shape[1]) / frozen.x.shape[0]
    metrics = dict(status="pass" if max_error <= 5e-14 else "closure_failed", n=n, empty_rows=0,
                   closed_max_abs_error=max_error, taxon_mean_absolute_drift=float(np.mean(abs(pooled/n-species_mean))),
                   prevalence_mean_absolute_drift=float(np.mean(abs(detected/n-prevalence))),
                   active_slots_rounded_to_zero=int(n * (alpha > 0).sum() - values[:, 0].sum()),
                   richness_mean=float(values[:, 0].mean()), richness_median=float(np.median(values[:, 0])),
                   dominant_mass_mean=float(values[:, 1].mean()), dominant_mass_median=float(np.median(values[:, 1])),
                   shannon_mean=float(values[:, 2].mean()), shannon_median=float(np.median(values[:, 2])))
    return np.concatenate(focal_parts), metrics, np.concatenate(coordinates) if retain else None


def null_stage(frozen, arm, n, out, prior=None):
    cfg = frozen.config
    full = n == frozen.x.shape[0]
    repetitions = (cfg["n0_full_repeats"] if arm == "N0" else cfg["full_repeats"]) if full else cfg["pilot_repeats"]
    metrics, scopes, audit, diag, trace, failures = [], [], [], [], [], []
    out.mkdir(parents=True)
    if full and prior is not None:
        pilot = json.loads((prior / f"pilot-2000-{arm}" / "stage.json").read_text())
        if pilot["status"] != "pass":
            write_json(out / "stage.json", dict(arm=arm, n=n, requested=repetitions, valid=0,
                                               status="pilot_unavailable", pilot_reason=pilot["status"]))
            return
    ix = np.arange(n) if full else frozen.draws[f"pooled_scale_1_{n}"]
    x = frozen.x[ix]
    groups = frozen.groups[ix]
    elapsed = time.monotonic()
    focal_real = focal_abundance(x, frozen.focal_columns)
    metrics += [dict(arm="observed", replicate=0, **row) for row in pair_metrics(focal_real)]
    realized_joint = joint_count(focal_real, np.ones(n, dtype=bool))
    simulated_joint = np.zeros_like(realized_joint)
    safe = True
    if arm == "N0":
        alpha, fit = fit_dirichlet(frozen.x[frozen.training])
        write_json(out / "dirichlet_fit.json", fit)
        np.save(out / "alpha.npy", alpha)
        if n == cfg["pilot_sizes"][0]:
            low_dimensional(cfg, out)
    elif arm == "N1":
        permuter = Permutations(x, groups)
        margins = Margins(x, groups, cfg)
        cohort_names = np.unique(frozen.cohorts)
        write_tsv(out / "n1_permutation_freedom.tsv", [dict(r, cohort=cohort_names[r["cohort_index"]])
                                                       for r in permuter.freedoms()])
    else:
        kernel = load_kernel(out)
        chains, margins, diag, trace, safe = chain_ensemble(x, groups, frozen.focal_columns, arm, cfg, kernel, n)

    successful = 0
    retained_chain_metrics = {key: [[] for _ in range(cfg["n2_chains"])] for key in ("T_G", "T_L")}
    retained = out / "witness_inputs"
    retained.mkdir()
    for rep in range(repetitions if safe else 0):
        start = time.monotonic()
        if arm == "N0":
            focal, receipt, scores = n0_draw(frozen, alpha, n, rep, retain=(rep == 0))
            valid = np.ones(n, dtype=bool)
        elif arm == "N1":
            simulated, pre, mass = permuter.draw(rng_for(cfg, 2, n, rep))
            valid = mass > 0
            receipt = margins.audit(simulated, arm, pre, mass)
            focal = focal_abundance(simulated, frozen.focal_columns)
        else:
            chain = chains[rep % len(chains)]
            chain.step(cfg["n2_draw_spacing_sweeps"])
            simulated = chain.matrix()
            receipt = margins.audit(simulated, arm)
            receipt.update(chain=rep % len(chains), sweeps=chain.sweeps)
            valid = np.ones(n, dtype=bool)
            focal = focal_abundance(simulated, frozen.focal_columns)
        audit.append(dict(arm=arm, replicate=rep, seconds=time.monotonic()-start, **receipt))
        if receipt["status"] != "pass":
            failures.append(dict(replicate=rep, reason=receipt["status"]))
            continue

        if rep == 0:
            plot_scores = scores if arm == "N0" else frozen.project(simulated[valid])[:, :3]
            np.save(out / "display_coordinates.npy", plot_scores)
        if arm != "N0" and (full and rep < 20 or not full and rep == 0):
            sparse.save_npz(retained / f"rep-{rep:03d}.npz", simulated)
        simulated_joint += joint_count(focal, valid)
        observed_metrics = pair_metrics(focal, valid)
        metrics.extend(dict(arm=arm, replicate=rep, **row) for row in observed_metrics)
        if arm.startswith("N2"):
            for row in observed_metrics:
                if row["threshold"] == .8 and row["metric"] in retained_chain_metrics:
                    retained_chain_metrics[row["metric"]][rep % len(chains)].append(row["value"])
        if full:
            for scope, indexes in frozen.scopes.items():
                if scope == "all" or arm == "N0" and scope.startswith("holdout"):
                    continue
                scopes.extend(dict(arm=arm, replicate=rep, scope=scope, **row)
                              for row in pair_metrics(focal[indexes], valid[indexes]))
        successful += 1
        if successful == 1 or successful % 20 == 0:
            print(f"{arm} n={n} completed null draws {successful}/{repetitions}", flush=True)

    retained_mixing = True
    if arm.startswith("N2") and safe:
        for statistic, chain_values in retained_chain_metrics.items():
            common = min(map(len, chain_values))
            proof = diagnose([values[:common] for values in chain_values])
            if full:
                retained_mixing &= (proof["status"] == "ok" and proof["rhat"] <= cfg["n2_max_rhat"]
                                    and proof["ess"] >= cfg["n2_min_ess"])
            diag.append(dict(arm=arm,n=n,record="retained_draw_mixing",statistic=statistic,
                             draw_count_used=common*len(chains),**proof))
        for chain_number, chain in enumerate(chains):
            for state in chain.diagnostics(per_cohort=True):
                diag.append(dict(arm=arm,n=n,record="retained_end_state",chain=chain_number,**state))

    if full:
        for scope, indexes in frozen.scopes.items():
            if scope == "all":
                continue
            scopes.extend(dict(arm="observed", replicate=0, scope=scope, **row)
                          for row in pair_metrics(focal_real[indexes]))
    for name, rows in (("null_constraint_audit.tsv", audit), ("null_chain_diagnostics.tsv", diag),
                       ("null_chain_traces.tsv", trace), ("null_replicate_metrics.tsv", metrics),
                       ("cohort_null_metrics.tsv", scopes), ("failures.tsv", failures)):
        if rows:
            write_tsv(out / name, rows)
    np.savez_compressed(out / "pair_joint_histograms.npz", observed=realized_joint, simulated=simulated_joint)
    if not safe or not retained_mixing:
        status = "insufficient_mixing"
    else:
        status = "pass" if successful == repetitions else "incomplete_valid_draws"
    write_json(out / "stage.json", dict(arm=arm, n=n, requested=repetitions, valid=successful, status=status,
                                       failed_attempts=len(failures), elapsed_seconds=time.monotonic()-elapsed,
                                       retained_mixing_pass=retained_mixing if arm.startswith("N2") and safe and full else None,
                                       rng_seed=cfg["seed"], parameters_sha256=sha256(HERE / "parameters.json")))
    print(f"{arm} n={n} {status} {successful}/{repetitions}", flush=True)


def load_frozen(args):
    config = json.loads(args.parameters.read_text())
    return Frozen(args.e03b, args.e03c, args.e03c_delivery, config)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e03b", type=Path, required=True)
    parser.add_argument("--e03c", type=Path, required=True)
    parser.add_argument("--e03c-delivery", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, default=HERE / "parameters.json")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main():
    parser = arguments()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze")
    sim = commands.add_parser("null")
    sim.add_argument("arm", choices=ARMS)
    sim.add_argument("size")
    sim.add_argument("--pilot-root", type=Path)
    args = parser.parse_args()
    frozen = load_frozen(args)
    if args.command == "freeze":
        args.output.mkdir(parents=True)
        frozen.verify(args.output)
        print("E03-B/C certified inputs and observed T_G, T_L reproduced", flush=True)
    else:
        n = frozen.x.shape[0] if args.size == "full" else int(args.size)
        if args.size == "full" and args.pilot_root is None:
            parser.error("full nulls require the pilot evidence directory")
        null_stage(frozen, args.arm, n, args.output, args.pilot_root)


if __name__ == "__main__":
    main()
