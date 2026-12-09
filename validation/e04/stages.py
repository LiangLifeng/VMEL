"""Run E04 observed, matched refit and independent-cohort stages."""

import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from core import focal_abundance, read_tsv, rng_for, sha256, write_json, write_tsv
from geometry import fixed_geometry, independent_geometry, neighbourhood_witness, observed_geometry
from nulls import Margins, Permutations, dirichlet
from rank_models import FAMILIES, RANK_STEPS, alignment_rows, best_fits, fkm_pairs, observed_holdouts, observed_models, region_comparison
from run import ARMS, arguments, load_frozen


def ready_inputs(frozen, root, n, repeat):
    witnesses = {}
    availability = []
    usable = np.ones(frozen.x.shape[0], dtype=bool)
    for arm in ARMS:
        stage = root / f"full-{arm}"
        receipt = json.loads((stage / "stage.json").read_text())
        if arm == "N0" and receipt["status"] == "pass":
            witnesses[arm] = np.load(stage / "alpha.npy")
            continue
        path = stage / "witness_inputs" / f"rep-{repeat:03d}.npz"
        if receipt["status"] == "pass" and path.exists():
            matrix = sparse.load_npz(path)
            usable &= np.diff(matrix.indptr) > 0
            witnesses[arm] = matrix
        else:
            availability.append(dict(arm=arm, status=receipt["status"], full_valid=receipt["valid"],
                                     reason="full_stage_or_retained_draw_unavailable"))
    rng = rng_for(frozen.config, 8, n, repeat)
    keep = rng.choice(np.flatnonzero(usable), n, replace=False)
    matrices = {"observed": frozen.x[keep]}
    for index, (arm, value) in enumerate(witnesses.items()):
        matrices[arm] = sparse.csr_matrix(dirichlet(n, value, rng_for(frozen.config, 9, n, repeat))) \
            if arm == "N0" else value[keep]
    return matrices, availability, int((~usable).sum())


def append_stage(out, groups):
    for name, rows in groups:
        if rows:
            write_tsv(out / name, rows)


def matched_witness(frozen, root, n, repeat, out):
    config = frozen.config
    elapsed = time.monotonic()
    matrices, failures, missing_rows = ready_inputs(frozen, root, n, repeat)
    witness = rng_for(config,10,n,repeat).choice(n, config["geometry_witness"], replace=False)
    alignments, redundancies, regional, geometry, fits = [], [], [], [], []
    # Each arm receives the same size, witness positions, fitting settings and start seeds.
    for arm, matrix in matrices.items():
        meta = dict(scope="matched_refit", arm=arm, n=n, repeat=repeat,
                    globally_ineligible_rows_from_empty_null=missing_rows)
        fixed = frozen.project(matrix)[:, :3]
        geometry.extend(fixed_geometry(matrix, fixed, frozen, meta))
        geometry.extend(neighbourhood_witness(matrix, fixed, witness, meta))
        geometry.extend(independent_geometry(matrix, witness, frozen, meta))
        for family in FAMILIES:
            settings = config["refit_ranks"] if family == "nmf" else config["refit_k"]
            models, receipt = best_fits(matrix, frozen, family, settings, meta, config["refit_starts"], out / "fit_errors.log")
            fits.extend(receipt)
            if family == "nmf":
                for one, two in (*RANK_STEPS, (3,10)):
                    alignments.extend(alignment_rows(models, one, two, meta, frozen.focal_columns, frozen.names))
                regional.extend(region_comparison(matrix, models, meta, focal_abundance(matrix, frozen.focal_columns),
                                                  RANK_STEPS, (.8,)))
            else:
                for k, fit in models.items():
                    redundancies.extend(fkm_pairs(fit, dict(meta, family=family, dimension=k, m=2.,
                                                           status=fit["status"], fit_id=fit["fit_id"])))
        print(f"matched n={n} replicate={repeat} arm={arm} complete", flush=True)
    append_stage(out, (("nmf_rank_alignment.tsv",alignments), ("fkm_redundancy.tsv",redundancies),
                       ("regional_reconstruction.tsv",regional), ("geometry_density_summary.tsv",geometry),
                       ("refit_disposition.tsv",fits), ("unavailable_arms.tsv",failures)))
    write_json(out / "stage.json", dict(n=n, repeat=repeat, evaluated=list(matrices), unavailable=failures,
                                       recorded_model_starts=len(fits), elapsed_seconds=time.monotonic()-elapsed))


def cohort_checks(frozen, out):
    observed_holdouts(frozen, out)
    # Test marginal nulls *within* the independently sampled sensitivity populations.
    # This is separate from source-conditional draws restricted to these same rows.
    audit_rows, pair_rows = [], []
    subset = ["cohort_quota_1_5000", "one_per_exact_composition_1_5000", "pooled_scale_1_5000"]
    subset.extend(f"{method}_{rep}_49" for rep in (1,2,3)
                  for method in ("one_per_verified_subject", "verified_subject_pooled"))
    from core import pair_metrics
    for scope_id, scope in enumerate(subset):
        ix = frozen.scopes[scope]
        test, source = frozen.x[ix], frozen.groups[ix]
        if scope.startswith("one_per_verified_subject"):
            subjects = frozen.subjects[ix]
            if len(set(subjects)) != len(ix) or "" in subjects:
                raise ValueError("verified-subject sensitivity is not one confirmed visit per person")
        perm = Permutations(test, source)
        margins = Margins(test, source, frozen.config)
        for rep in range(frozen.config["pilot_repeats"]):
            closed, pre, mass = perm.draw(rng_for(frozen.config, 13, scope_id, rep))
            audit = margins.audit(closed, "N1", pre, mass)
            audit_rows.append(dict(scope=scope, replicate=rep, arm="N1", **audit))
            if audit["status"] == "pass":
                pair_rows.extend(dict(scope=scope, replicate=rep, arm="N1",
                                      sensitivity="permutation_inside_matched_subsample", **row)
                                 for row in pair_metrics(focal_abundance(closed, frozen.focal_columns), mass>0))
        pair_rows.extend(dict(scope=scope, replicate=0, arm="observed",
                              sensitivity="permutation_inside_matched_subsample", **row)
                         for row in pair_metrics(focal_abundance(test,frozen.focal_columns)))
    append_stage(out, (("subsample_n1_constraint_audit.tsv",audit_rows), ("subsample_n1_pair_metrics.tsv",pair_rows)))
    file = frozen.c / "delivery-1039946/stability_summary.tsv"
    if sha256(file) != frozen.c_manifest["files"]["stability_summary.tsv"]["sha256"]:
        raise ValueError("frozen E03-C sensitivity comparison hash changed")
    matched = [row for row in read_tsv(file) if row["comparison"] == "sensitivity_vs_matched_pool"]
    if not matched:
        raise ValueError("expected archived source and exact-composition sensitivities")
    write_tsv(out / "archived_model_sensitivity.tsv",matched)
    write_json(out / "stage.json", dict(status="complete", holdouts=frozen.config["holdouts"],
                                       marginal_null_subsamples=len(subset), reused_model_sensitivity_rows=len(matched)))


def main():
    parser = arguments()
    stages = parser.add_subparsers(dest="stage",required=True)
    stages.add_parser("observed")
    stages.add_parser("holdout")
    witness = stages.add_parser("witness")
    witness.add_argument("root", type=Path)
    witness.add_argument("size", type=int)
    witness.add_argument("repeat", type=int)
    args = parser.parse_args()
    frozen = load_frozen(args)
    out = args.output
    out.mkdir(parents=True)
    if args.stage == "observed":
        observed_models(frozen,out)
        observed_geometry(frozen,out)
        write_json(out / "stage.json", dict(status="complete", shape=frozen.x.shape))
    elif args.stage == "holdout":
        cohort_checks(frozen,out)
    else:
        matched_witness(frozen,args.root,args.size,args.repeat,out)


if __name__ == "__main__":
    main()
