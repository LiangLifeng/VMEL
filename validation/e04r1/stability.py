"""Audit local NMF weight stability after the spatial residual grid is locked."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from time import monotonic

import numpy as np

from audit import HERE, arguments, load_frozen
from core import file_records, read_tsv, sha256, summarize, write_json, write_tsv
from field import grid_index
from rank_models import e03_settings, match_components
from run_primary import fit_primary
from stages import ready_inputs


ARMS = ("observed","N2b")


def load_regions(ab, parameters):
    manifest = json.loads((ab/"manifest.json").read_text())
    if (manifest["pilot"] or manifest["parameters"] != parameters or manifest["repetitions"] != 199
            or manifest["n"] != 19689):
        raise ValueError("R1-C requires the completed full A/B audit")
    path = ab/"region_grid.npz"
    if sha256(path) != manifest["files"][path.name]["sha256"]:
        raise ValueError("R1 A/B region grid was changed")
    with np.load(path) as arrays:
        grid = {key:arrays[key] for key in arrays.files}
    return grid, manifest["displayed_regions"], sha256(path)


def evaluated_regions(matrix, frozen, grid, selected):
    coordinates = frozen.project(matrix)[:,:3]
    cell = grid_index(coordinates,grid["bounds"],int(grid["bins"]))
    names = grid["names"][grid["labels"][cell]]
    masks = {"ALL": np.ones(matrix.shape[0],dtype=bool),
             "EXCESS": np.char.startswith(names,"E"), "DEFICIT":np.char.startswith(names,"D"),
             "OTHER":names=="OTHER","OUTSIDE":names=="OUTSIDE"}
    masks.update({key:names==key for key in selected})
    return masks


def local_weight_distance(first, second):
    """Total variation between aligned simplex weight coordinates per row."""
    match = match_components(first,second)
    a,b = first["weights"],second["weights"]
    defined = (a.sum(axis=1)>0) & (b.sum(axis=1)>0)
    if match is None:
        return np.full(len(a),np.nan)
    groups,_ = match
    aligned = np.column_stack([b[:,groups[i]].sum(axis=1) for i in range(a.shape[1])])
    distance = .5*abs(a-aligned).sum(axis=1)
    if not np.allclose(aligned.sum(axis=1),b.sum(axis=1),rtol=0.,atol=1e-12):
        raise ValueError("rank matching does not preserve total weight")
    return np.where(defined,distance,np.nan)


def comparison_rows(fits, masks, size, repetition, arm):
    winners = {}
    dimensions = sorted(fits)
    for k in dimensions:
        accepted = [(seed,record,model) for seed,record,model in fits[k] if record["status"]=="converged"]
        if accepted:
            winners[k] = min(accepted,key=lambda row:(row[1]["objective"],row[0]))
        entries = list(combinations(accepted,2))
        if not entries:
            entries = [(None,None)]
        for ref,other in entries:
            yield from weight_rows(ref,other,masks,"within_rank_seeds",k,k,size,repetition,arm)
    for a,b in ((3,4),(4,5),(5,10),(3,10)):
        yield from weight_rows(winners.get(a),winners.get(b),masks,"cross_rank",a,b,size,repetition,arm)


def weight_rows(left,right,masks,mode,a,b,size,repetition,arm):
    distance = local_weight_distance(left[2],right[2]) if left and right else None
    for name,mask in masks.items():
        values = distance[mask] if distance is not None else []
        summary = summarize(values)
        status = "ok" if summary["n_defined"] else "empty_or_unavailable_region"
        if left is None or right is None:
            status = "converged_fit_pair_unavailable"
        yield dict(n=size,repeat=repetition,arm=arm,comparison=mode,rank_left=a,rank_right=b,
                   seed_left=left[0] if left else None,seed_right=right[0] if right else None,
                   region=name,n_region=int(mask.sum()),status=status,**summary)


def run_witness(frozen, prior, ab, out, params, size, repetition, commit):
    start = monotonic()
    grid,selected,grid_sha = load_regions(ab,params)
    matrices,missing,count_excluded = ready_inputs(frozen,prior,size,repetition)
    if missing or set(ARMS) - matrices.keys():
        raise ValueError("prior E04 matched design is incomplete")
    expected = {(r["arm"],int(r["dimension"]),int(r["seed"])):r
                for r in read_tsv(prior/f"witness-{size}-{repetition}/refit_disposition.tsv")
                if r["family"]=="nmf" and r["arm"] in ARMS}
    config = frozen.config
    out.mkdir(parents=True)
    settings = e03_settings()
    models, results = [], []
    for arm in ARMS:
        matrix = matrices[arm]
        if matrix.shape[0]!=size:
            raise ValueError("E04 witness size did not reproduce")
        masks = evaluated_regions(matrix,frozen,grid,selected)
        fits = defaultdict(list)
        for rank in config["refit_ranks"]:
            for seed in config["refit_starts"]:
                model, receipt = fit_primary(matrix,matrix,"nmf",rank,None,seed,settings)
                archived = expected[arm,rank,seed]
                delta = receipt["objective"]-float(archived["objective"])
                check = receipt["status"]==archived["status"] and np.isclose(
                    receipt["objective"],float(archived["objective"]),atol=1e-9,rtol=1e-8)
                models.append(dict(n=size,repeat=repetition,arm=arm,rank=rank,seed=seed,
                                   status=receipt["status"],archived_status=archived["status"],
                                   objective=receipt["objective"],archived_objective=archived["objective"],
                                   objective_delta=delta,verified_archive=bool(check),
                                   iterations=receipt["iterations"],degeneracy=",".join(receipt["degeneracy"])))
                fits[rank].append((seed,receipt,model))
        results.extend(comparison_rows(fits,masks,size,repetition,arm))
    write_tsv(out/"fit_checks.tsv",models)
    if len(models)!=len(expected) or not all(r["verified_archive"] for r in models):
        raise ValueError("one or more NMF refits differ from archived E04 objectives/status")
    write_tsv(out/"regional_stability.tsv",results)
    write_json(out/"stage.json",dict(commit=commit,n=size,repeat=repetition,models=len(models),region_grid_sha256=grid_sha,
                                     excluded_null_empty_rows=count_excluded,elapsed_seconds=monotonic()-start,
                                     files=file_records(out,sorted(out.glob("*.tsv")))))
    print(f"R1-C validated {len(models)} E04 NMF starts n={size} repeat={repetition}",flush=True)


def paired_summary(rows, minimum, repetitions):
    across_seed_pairs = defaultdict(list)
    offered = set()
    for row in rows:
        key = tuple(row[k] for k in ("n","comparison","rank_left","rank_right","region"))
        offered.add(key)
        if row["status"]=="ok" and int(row["n_defined"])>=minimum:
            across_seed_pairs[key,int(row["repeat"]),row["arm"]].append(float(row["mean"]))
    fields = ("n","comparison","rank_left","rank_right","region")
    for key in sorted(offered):
        a,b = ([np.mean(across_seed_pairs[key,r,arm]) if across_seed_pairs.get((key,r,arm)) else np.nan
                for r in range(repetitions)] for arm in ARMS)
        a,b = np.asarray(a),np.asarray(b)
        matched = np.isfinite(a) & np.isfinite(b)
        values = b[matched]-a[matched]
        result = dict(zip(fields,key,strict=True),n_paired=int(matched.sum()),n_requested=repetitions,
                      min_defined_rows_per_arm=minimum,
                      observed_median=float(np.median(a[matched])) if np.any(matched) else None,
                      n2b_median=float(np.median(b[matched])) if np.any(matched) else None,
                      status="defined" if np.any(matched) else "no_matched_region_with_support")
        result.update({f"n2b_minus_real_{k}":v for k,v in summarize(values).items()})
        yield result


def collect(ab, witness_root, out, params, commit):
    _,_,grid_sha = load_regions(ab,params)
    all_fits, all_summary, records = [],[],[]
    n_repeats = params["stability_repeats"]
    for size in params["stability_sizes"]:
        for repetition in range(n_repeats):
            directory = witness_root/f"witness-{size}-{repetition}"
            record = json.loads((directory/"stage.json").read_text())
            if record["region_grid_sha256"]!=grid_sha or record["commit"]!=commit:
                raise ValueError("R1-C witness provenance changed")
            for name, target in (("fit_checks.tsv",all_fits),("regional_stability.tsv",all_summary)):
                path = directory/name
                if sha256(path) != record["files"][name]["sha256"]:
                    raise ValueError(f"R1-C witness output changed: {size} {repetition} {name}")
                target.extend(read_tsv(path))
            records.append(record)
    if len(all_fits) != sum(r["models"] for r in records):
        raise ValueError("incomplete model grid")
    out.mkdir()
    write_tsv(out/"r1c_fit_checks.tsv",all_fits)
    write_tsv(out/"r1c_regional_stability.tsv",all_summary)
    write_tsv(out/"r1c_paired_stability.tsv",paired_summary(all_summary,params["stability_min_region_n"],n_repeats))
    write_json(out/"manifest.json",dict(commit=commit,n_witnesses=len(records),fits=len(all_fits),
               fit_status=dict(Counter(r["status"] for r in all_fits)),region_grid_sha256=grid_sha,
               files=file_records(out,sorted(out.glob("*.tsv")))))
    print(f"Combined {len(records)} R1-C witnesses and {len(all_fits)} verified starts",flush=True)


def main():
    parser = arguments()
    parser.add_argument("--e04-run",type=Path,required=True)
    parser.add_argument("--ab",type=Path,required=True)
    parser.add_argument("--commit",required=True)
    commands = parser.add_subparsers(dest="command",required=True)
    witness = commands.add_parser("witness")
    witness.add_argument("--size",type=int,required=True)
    witness.add_argument("--repeat",type=int,required=True)
    gather = commands.add_parser("collect")
    gather.add_argument("--witness-root",type=Path,required=True)
    args = parser.parse_args()
    params = json.loads((HERE/"parameters.json").read_text())
    if args.command=="witness":
        run_witness(load_frozen(args),args.e04_run,args.ab,args.output,params,args.size,args.repeat,args.commit)
    else:
        collect(args.ab,args.witness_root,args.output,params,args.commit)


if __name__=="__main__":
    main()
