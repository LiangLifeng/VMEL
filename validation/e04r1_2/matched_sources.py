"""Equal-size source comparisons on an already certified train-only landscape."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.distance import jensenshannon

from context import CONFIG, GRIDS, MAIN, load_inputs, receipt, sha256, verified, write_tsv
from core import rng_for, summarize
from field import count_cells, grid_index
from fullspace import evaluate, sqrt_profiles
from grid_analysis import coverage, prefix_counts, total_variation
from identity_audit import read_split
from sampling import drop_related, first_per_code, identity_components, known, one_visit, quota_order
from train_space import Axes, TRACK_B


def inventory(rows, cohorts, choices):
    region = {"H":np.flatnonzero(cohorts=="inhouse_China"),"O":np.flatnonzero(cohorts!="inhouse_China")}
    linked=choices["known_link"]
    exact,identity=choices["exact"],choices["identity"]
    schemes={}
    for tag in ("records","identity_component_one","known_subject_one_visit",
                "known_component_only","unknown_no_keys","exact_unique"):
        donors={}
        for j,(name,ix) in enumerate(region.items()):
            if tag=="records":
                donors[name]=ix
            elif tag=="identity_component_one":
                donors[name]=first_per_code(ix,identity)
            elif tag=="known_subject_one_visit":
                members=np.array([i for i in ix if known(rows[i]["subject"])],dtype=int)
                donors[name]=one_visit(members,rows,rng_for(CONFIG,70,j))
            elif tag=="known_component_only":
                donors[name]=first_per_code(ix[linked[ix]],identity)
            elif tag=="unknown_no_keys":
                donors[name]=ix[~linked[ix]]
            else:
                donors[name]=first_per_code(ix,exact)
        donors["Q"]=donors["O"]
        schemes[tag]=donors
    return schemes


def make_orders(pool,donor,rows,stage,scheme,arm,reps):
    result=[]
    for rep in range(reps):
        rng=rng_for(CONFIG,stage,scheme,arm,rep)
        order=quota_order(donor,rows,rng) if pool=="Q" else rng.permutation(donor)
        if len(np.unique(order))!=len(donor) or not np.array_equal(np.sort(order),donor):
            raise ValueError("invalid source permutation")
        result.append(order)
    return np.asarray(result)


def source_weights(cohorts):
    _,flat,counts=np.unique(cohorts,return_inverse=True,return_counts=True)
    return 1./(len(counts)*counts[flat])


def references(cells,bins,donors,train,frozen):
    table={}
    for region in ("strict_train_reference","H","O"):
        subset=train if region=="strict_train_reference" else donors[region]
        cnt=count_cells(cells[subset],bins)
        table[region]=(cnt,cnt/cnt.sum())
    q=donors["Q"]
    mass=np.bincount(cells[q],weights=source_weights(frozen.cohorts[q]),minlength=bins**3+1)
    table["O_equal_source_weight"]=(count_cells(cells[q],bins),mass)
    return table


def stratified_cover(counts,reference_count,weight):
    stats={k:v for support in (1,5,10) for k,v in coverage(counts,weight,support).items()}
    for name,mask in (("singleton",reference_count==1),("low_2_to_4",(reference_count>=2)&(reference_count<5)),
                      ("common_ge_5",reference_count>=5)):
        w=weight * mask
        w[-1]=0.
        m=coverage(counts,w,1)
        stats[name+"_voxel"]=m["voxel_1"]
        stats[name+"_conditional_mass"]=m["mass_conditional_1"]
    return stats


def summarize_pool(values, columns):
    return [dict(zip(columns,key,strict=True),**summarize(data)) for key,data in values.items()]


def source_grid(frozen,choices,inventory,axes,zones,out):
    cells={k:grid_index(axes.project(frozen.x),axes.bounds,k) for k in GRIDS}
    geo, density, region, capacity, saved, quotas = defaultdict(list),defaultdict(list),defaultdict(list),[],{},[]
    train=choices["records_train"]
    levels=CONFIG["source_sizes"]
    names,labels=zones
    eligible=frozen.cohorts
    for index,(scheme,donors) in enumerate(inventory.items()):
        limit=min(map(len,donors.values()))
        sizes=[n for n in levels if n<=limit]
        for name,pool in donors.items():
            capacity.extend(dict(scheme=scheme,pool=name,n=n,capacity=len(pool),common_capacity=limit,
                                known_link_records=int(choices["known_link"][pool].sum()),
                                status="evaluated" if n<=limit else "not_reached")
                            for n in levels)
        if not sizes:
            continue
        orders={pool:make_orders(pool,d, frozen.rows,71,index,arm,CONFIG["source_repeats"])
                for arm,(pool,d) in enumerate(donors.items())}
        saved.update({f"{scheme}/{name}":order for name,order in orders.items()})
        for rep,order in enumerate(orders["Q"]):
            for n in sizes:
                cohorts,counts=np.unique(eligible[order[:n]],return_counts=True)
                quotas.extend(dict(scheme=scheme,repeat=rep,n=n,cohort=cohort,records=count)
                              for cohort,count in zip(cohorts,counts,strict=True))
        for bins,c in cells.items():
            ref=references(c,bins,donors,train,frozen)
            for pool,order_bank in orders.items():
                for order in order_bank:
                    for n,counts in prefix_counts(c,order,sizes,bins):
                        prefix=(scheme,pool,bins,n)
                        prob=counts/n
                        for name,(count_ref,weight) in ref.items():
                            for key,value in stratified_cover(counts,count_ref,weight).items():
                                k=(*prefix,name,key)
                                if value is not None:
                                    geo[k].append(value)
                            if bins==MAIN:
                                density[(*prefix,name,"TV")].append(total_variation(prob,weight))
                                density[(*prefix,name,"JSD_base2")].append(float(jensenshannon(prob,weight,base=2)**2))
                        if bins==MAIN:
                            cnt=np.bincount(labels,weights=counts,minlength=len(names))
                            for j,name in enumerate(names):
                                region[(*prefix,name,"count")].append(cnt[j])
                                region[(*prefix,name,"fraction")].append(cnt[j]/n)
                        geo[(*prefix,"geometry","outside_fraction")].append(prob[-1])
        print(f"N-matched fixed-grid metrics {scheme}: {len(sizes)} levels",flush=True)
    write_tsv(out/"source_capacity.tsv",capacity)
    write_tsv(out/"source_quota.tsv",quotas)
    write_tsv(out/"source_rarefaction_summary.tsv",summarize_pool(geo,("scheme","source","grid","n","reference","metric")))
    write_tsv(out/"source_density_reference.tsv",summarize_pool(density,("scheme","source","grid","n","reference","metric")))
    write_tsv(out/"source_region_occupancy.tsv",summarize_pool(region,("scheme","source","grid","n","train_region","metric")))
    np.savez_compressed(out/"source_sampling_indices.npz",**saved)
    c=cells[MAIN]
    strict_reference=count_cells(c[train],MAIN)/len(train)
    per_cohort=[]
    for cohort in np.unique(eligible):
        pool=np.flatnonzero(eligible==cohort)
        counts=count_cells(c[pool],MAIN)
        measure=coverage(counts,strict_reference,1)
        for j,name in enumerate(names):
            assigned=int(counts[labels==j].sum())
            per_cohort.append(dict(cohort=cohort,records=len(pool),train_region=name,count=assigned,fraction=assigned/len(pool),
                                   **measure,known_link_count=int(choices["known_link"][pool].sum())))
    write_tsv(out/"source_cohort_strict_reference.tsv",per_cohort)
    return c


def query_comparison(frozen,choices,donors,cell,out):
    points=sqrt_profiles(frozen.x)
    exact_link=identity_components(frozen.rows,choices["exact"])
    levels=CONFIG["source_sizes"]
    cuts=np.linspace(0,1,101)
    distances, density, feasible, cdf, iso={},defaultdict(list),[],[],{}
    qs=("H","O")
    bins=MAIN
    for scheme, (name,pools) in enumerate(donors.items()):
        for domain,query_source in enumerate(qs):
            identity=exact_link if name=="exact_unique" else choices["identity"]
            rng=rng_for(CONFIG,72,scheme,domain)
            source=pools[query_source]
            query_n=min(CONFIG["source_witness_n"],len(source)//3)
            query=rng.permutation(source)[:query_n]
            sources={key:drop_related(pool,query,identity) for key,pool in pools.items()}
            common=min(map(len,sources.values())) if query_n else 0
            sizes=[n for n in levels if n<=common]
            for key,rows in sources.items():
                feasible.extend(dict(scheme=name,query_domain=query_source,train_source=key,query_n=query_n,
                                     n=n,capacity=len(rows),matched_capacity=common,
                                     unknown_query_records=int((~choices["known_link"][query]).sum()),
                                     status="evaluated" if n in sizes else "not_reached")
                                for n in levels)
            if not sizes:
                continue
            iso[f"{name}/{query_source}/test"]=query
            query_grid=count_cells(cell[query],bins)/query_n
            for arm,(key,source) in enumerate(sources.items()):
                if np.intersect1d(identity[source],identity[query]).size:
                    raise ValueError("source query leakage")
                order=make_orders(key,source,frozen.rows,73,scheme,domain*3+arm,CONFIG["source_repeats"])
                iso[f"{name}/{query_source}/{key}/orders"]=order
                reps=CONFIG["source_knn_repeats"]
                radii=evaluate(points,query,source,order[:reps],sizes,(1,10,30),CONFIG["source_knn_block"])
                np.savez_compressed(out/f"distances-{scheme}-{query_source}-{key}.npz",
                                    sizes=np.asarray(sizes),radii=radii)
                for j,n in enumerate(sizes):
                    for k,neighbors in enumerate((1,10,30)):
                        raw=radii[:,j,:,k]
                        estimates=np.quantile(raw,[.50,.90,.95,.99],axis=1).T
                        info=dict(scheme=name,query_domain=query_source,train_source=key,n=n,k=neighbors,
                                  query_n=query_n,train_capacity=len(source),matched_train_capacity=common)
                        for m,metric in enumerate(("p50","p90","p95","p99")):
                            distances[name,query_source,key,n,neighbors,metric]=dict(info,metric=metric,**summarize(estimates[:,m]))
                        distances[name,query_source,key,n,neighbors,"zero"]=dict(info, metric="zero",
                                        **summarize(np.mean(raw==0,axis=1)))
                        frequency=np.stack([np.searchsorted(np.sort(values),cuts,side="right")/query_n for values in raw])
                        for p,radius in enumerate(cuts):
                            cdf.append(dict(info,distance=radius,**summarize(frequency[:,p])))
                for order_row in order:
                    for n,counts in prefix_counts(cell,order_row,sizes,bins):
                        prob=counts/n
                        density[name,query_source,key,n,query_n,"TV"].append(total_variation(prob,query_grid))
                        density[name,query_source,key,n,query_n,"JSD_base2"].append(float(jensenshannon(prob,query_grid,base=2)**2))
                print(f"Matched queries {name} {key} training to {query_source} query: {len(sizes)} levels",flush=True)
    write_tsv(out/"source_query_capacity.tsv",feasible)
    write_tsv(out/"source_density_matched.tsv",summarize_pool(density,("scheme","query_domain","training_pool","n","query_n","metric")))
    write_tsv(out/"source_fullspace_matched.tsv",distances.values())
    write_tsv(out/"source_fullspace_ecdf.tsv",cdf)
    np.savez_compressed(out/"source_query_indices.npz",**iso)


def run(args):
    start=monotonic()
    frozen=load_inputs(args)
    _,choices=read_split(frozen,args)
    protected=verified(args.freeze,"freeze_manifest.json")
    checked=verified(args.review,"checksums.json")
    if (protected["split_manifest_sha256"] != sha256(args.split/"split_manifest.json")
        or checked["receipts"]["freeze"] != sha256(args.freeze/"freeze_manifest.json")
        or checked["pilot"] or not checked["strict_main_ready"]):
        raise ValueError("source comparison requires the verified formal primary fold")
    p=args.freeze/"records"/TRACK_B
    axes=Axes.load(p/"axes.npz")
    with np.load(p/f"grid_{MAIN}.npz") as z:
        zone=z["region_names"],z["labels"]
    args.output.mkdir()
    pools=inventory(frozen.rows,frozen.cohorts,choices)
    coords=source_grid(frozen,choices,pools,axes,zone,args.output)
    query_comparison(frozen,choices,pools,coords,args.output)
    from render_sources import render
    render(args.output)
    receipt(args.output,"checksums.json",status="pass",exact_primary_sha256=sha256(args.review/"checksums.json"),
            primary_fold_sha=args.commit,source_commit=args.source_commit,elapsed_sec=monotonic()-start,
            source_repeats=CONFIG["source_repeats"],fullspace_repeats=CONFIG["source_knn_repeats"],
            supported_witness_source="known_component_exclusions_apply_where_recorded")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",default=CONFIG["primary_cohort"])
    for name in ("e03b","e03c","e03c-delivery","split","freeze","review","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--source-commit",required=True)
    run(parser.parse_args())


if __name__=="__main__":
    main()
