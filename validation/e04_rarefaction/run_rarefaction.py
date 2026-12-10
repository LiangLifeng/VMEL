"""Execute VMEL E04-R1.1 against the frozen E03/E04/R1 artifacts."""

import json
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e04"))
from core import file_records, focal_abundance, sha256, summarize, write_json, write_tsv
from run import arguments, load_frozen
sys.path.insert(0,str(HERE.parent/"e04r1"))
from render_rarefaction import landscape_figures
from fullspace import run_fullspace
from grid_analysis import run_grid
from landscape_measures import Landscape, cohort_matching, independent_density, pool_residual, summarize_density
from null_audit import archive_reference, build_null, grad_flags
from sampling import build_pools, cohorts_per_prefix, composition_codes, identity_components, identity_summary
from sampling import sizes_for, validate_orders


def memory_kib():
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(used / 1024) if sys.platform == "darwin" else int(used)


def residual_summary(rows, out, names):
    from collections import defaultdict
    metrics = ["delta_L1","delta_L1_half_pp","delta_correlation","reference_mass_sign_agreement",
               "T_L_delta_pp","T_G_delta_pp","T_L_delta_bias_pp","T_G_delta_bias_pp"]
    metrics.extend(region + suffix for region in names for suffix in ("_mass","_delta_pp","_delta_bias_pp"))
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("pool","reference","n"))
        grouped[key].append(row)
    summary = []
    for (pool,ref,n), values in grouped.items():
        for metric in metrics:
            vs = [r[metric] for r in values if r[metric] is not None]
            summary.append(dict(pool=pool,reference=ref,n=n,metric=metric,status="ok" if vs else "undefined",
                                method="full_null_slice",**summarize(vs)))
    write_tsv(out/"residual_summary.tsv",summary)


def run(args):
    config = json.loads((HERE/"parameters.json").read_text())
    out = args.output
    out.mkdir()
    start = mark = monotonic()
    timings = []

    def passed(stage, **details):
        nonlocal mark
        now = monotonic()
        timings.append(dict(stage=stage,status="pass",seconds=now-mark,peak_RSS_KiB=memory_kib(),**details))
        mark = now

    frozen = load_frozen(args)
    frozen.verify(out)
    region = archive_reference(frozen,args.e04_run,args.r1_ab,out,config)
    focal = focal_abundance(frozen.x,frozen.focal_columns)
    real_flags = grad_flags(focal,config["grid_primary_gradient_threshold"])
    identities = identity_components(frozen.rows)
    exact = composition_codes(frozen.x)
    if len(np.unique(exact)) != 18714:
        raise ValueError("exact composition deduplication differs from the frozen universe")
    grouped_exact = identity_components(frozen.rows,exact)
    pools, inventory = build_pools(frozen,exact,config)
    identity_summary(out,frozen,inventory,identities)
    sizes = config["pilot_sizes"] if args.pilot else config["sizes"]
    repeats = config["pilot_repeats"] if args.pilot else config["repeats"]
    full = not args.pilot
    orders = {}
    layout = []
    for index, pool in enumerate(pools):
        draws = pool.orders(config,frozen.rows,repeats,index)
        validate_orders(pool,draws)
        orders[pool.name] = draws
        layout.append(dict(pool=pool.name,pool_index=index,capacity=len(pool.population),
                           effective_order_length=len(draws[0]),valid_repeats=len(draws),method=pool.method,
                           sizes=sizes_for(len(draws[0]),sizes,full)))
    np.savez_compressed(out/"sampling_indices.npz", **{name:np.asarray(order) for name,order in orders.items()})
    write_tsv(out/"source_quota.tsv", cohorts_per_prefix(frozen.cohorts,orders["Q"],layout[3]["sizes"]))
    passed("A_frozen_inputs_and_sampling",records=frozen.x.shape[0],features=frozen.x.shape[1],
           nonzero=frozen.x.nnz,exact_unique=len(np.unique(exact)),effective_repeats=repeats)

    axes, density, grid_thresholds, display = run_grid(frozen,out,pools,orders,sizes,config,full,focal,(real_flags==3).any(axis=1))
    passed("C1_fixed_grid_and_analytic_validation", effective_repeats=repeats)
    expected, null_flags, null_reps = build_null(frozen,args.e04_run,out,config,region,focal,args.pilot)
    passed("C2_N2b_certification_and_row_slice_cache",effective_repeats=null_reps)
    fullspace_cuts, comparisons, distance_error = run_fullspace(
        frozen,out,pools,sizes,config,identities,grouped_exact,args.pilot)
    passed("C2_exact_fullspace_and_identity_isolation",direct_D_squared_max_abs_error=distance_error,
           effective_repeats=config["pilot_repeats"] if args.pilot else config["fullspace_repeats"])

    landscape = Landscape(region,expected,real_flags,null_flags,frozen,config)
    residual, regional = pool_residual(landscape,pools,orders,sizes,full)
    write_tsv(out/"residual_convergence.tsv",residual)
    residual_summary(residual,out,landscape.names)
    density.extend(regional)
    independent = independent_density(frozen,axes[landscape.bins],comparisons,inventory,identities,sizes,config,repeats,out)
    density.extend(independent)
    write_tsv(out/"density_convergence.tsv",density)
    summaries, tv_cuts = summarize_density(density,config)
    write_tsv(out/"density_summary.tsv",summaries)
    write_tsv(out/"saturation_thresholds.tsv", [*grid_thresholds,*fullspace_cuts,*tv_cuts])
    passed("C2_C3_density_and_residual_convergence",effective_repeats=repeats)
    cohort_matching(landscape,frozen,inventory,identities,config,repeats,out)
    passed("C3_cohort_size_matching",effective_repeats=repeats)
    landscape_figures(out,landscape.bins,display,region,args.pilot)
    passed("render_aggregate_figures")
    write_json(out/"parameters.json",config)
    timings.append(dict(stage="total_python",status="pass",seconds=monotonic()-start,peak_RSS_KiB=memory_kib(),
                        output_bytes_before_manifests=sum(p.stat().st_size for p in out.iterdir())))
    write_tsv(out/"runtime_and_validation.tsv",timings)
    inputs = dict(region[-1],r1_manifest_sha256=sha256(args.r1_ab/"manifest.json"),
                  e03b_manifest_sha256=sha256(frozen.b/"manifest.json"),
                  e03c_manifest_sha256=sha256(args.e03c_delivery),
                  region_mask_sha256=sha256(args.r1_ab/"region_grid.npz"),
                  samples_sha256=sha256(frozen.input("samples.tsv")),
                  feature_order_sha256=sha256(frozen.input("feature_universe.txt")),
                  n2b_operator_sha256=sha256(HERE.parent/"e04/nulls.py"))
    dispositions = dict(config["optional_stages"],unknown_identity="kept_explicit_unverified",
                        public_geometric_cell_threshold="not_applied_local_review_only")
    write_json(out/"sampling_manifest.json",dict(schema=config["schema"],source_commit=args.commit,
               development_base=config["development_base"],task="VMEL E04-R1.1",status="pass",
               run="pilot" if args.pilot else "formal",inputs=inputs,groups=layout,
               grid_bounds=region[0].tolist(),shape=list(frozen.x.shape),nnz=frozen.x.nnz,
               rng_derivation="numpy.default_rng(SeedSequence([seed, stage, arm, ...]))",
               reference_weights={"global_records":"equal record weights",
                                  "own_records":"equal record weights within pool",
                                  "own_equal_source_weight":"same total weight per observed source"},
               null={"method":"full_null_slice","repetitions":null_reps,"matched_row_order":True,
                     "mode":"archived_first_twenty" if args.pilot else "verified_deterministic_replay",
                     "subset_margins_guaranteed":False},
               versions={"python":sys.version.split()[0],"numpy":np.__version__,"scipy":scipy.__version__},
               dispositions=dispositions,private_artifacts=["sampling_indices.npz","fullspace_indices.npz",
                        "null_slices.npz","cohort_matched_indices.npz","tv_split_indices.npz"],
               files=file_records(out,sorted(out.iterdir()))))
    print(f"Landscape rarefaction {'pilot' if args.pilot else 'formal'} passed at {args.commit}",flush=True)


def main():
    parser = arguments()
    for key in ("e04-run","r1-ab"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--pilot",action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
