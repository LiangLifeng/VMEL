"""Tabulate pair contrast decomposition, residual regions, and sensitivity."""

import numpy as np

from core import BINS, PAIR_NAMES, write_tsv
from field import (VIEWS, connected_regions, contrast, focal_groups, project_counts,
                   scale_support, signed_support, voxel_centres)
from render_residual import paired_figure, signed_figures


GROUPS = ("Lc","Li","Gardnerella","Other")


def composition_tables(out, observed, references, observed_joint, null_joint, n, config):
    interval = config["reference_quantiles"]
    records = []
    for row in observed:
        value = row["value"]
        ref_rows = references[row["metric"],row["threshold"]]
        values = [r["value"] for r in ref_rows if r["value"] is not None]
        denominators = [r["denominator"] for r in ref_rows if "denominator" in r]
        low, hi = np.quantile(values,interval) if values else (None,None)
        mean = float(np.mean(values)) if values else None
        records.append(dict(row, rc_n=len(values), null_mean=mean, null_q025=low, null_q975=hi,
                            null_mean_denominator=np.mean(denominators) if denominators else None,
                            difference_pp=100*(value-mean) if value is not None and mean is not None else None))
    write_tsv(out/"r1a_gradient_contrasts.tsv",records)
    by_key = {(r["metric"],r["threshold"]):r["difference_pp"] for r in records}
    decomposed = []
    for statistic,added in (("T_G","Li-G"),("T_L","Lc-Li")):
        levels = sorted({r["threshold"] for r in records})
        for threshold in levels:
            parts = [by_key[added,threshold],by_key["Lc-G",threshold]]
            total = by_key[statistic,threshold]
            defined = total is not None and all(v is not None for v in parts)
            if defined and not np.isclose(total,parts[0]-parts[1],atol=1e-11,rtol=0.):
                raise ValueError("the arithmetic-mean contrast does not decompose")
            for metric,mult,v in zip((added,"Lc-G"),(1,-1),parts,strict=True):
                decomposed.append(dict(statistic=statistic,threshold=threshold,pair=metric,
                                       signed_contribution_pp=mult*v if defined else None,
                                       total_difference_pp=total,status="defined" if defined else "undefined_pair"))
    write_tsv(out/"r1a_gradient_decomposition.tsv",decomposed)
    mean,low,high,delta = contrast(observed_joint,null_joint,n,interval)
    bins = len(BINS)-1
    write_tsv(out/"r1a_pair_joint_residual.tsv",(
        dict(pair=pair,mass_lo=BINS[i],mass_hi=min(1.,BINS[i+1]),ratio_lo=BINS[j],
             ratio_hi=min(1.,BINS[j+1]),observed_n=int(observed_joint[k,i,j]),null_mean_count=mean[k,i,j],
             null_q025_count=low[k,i,j],null_q975_count=high[k,i,j],delta_pp=delta[k,i,j],denominator=n)
        for k,pair in enumerate(PAIR_NAMES) for i in range(bins) for j in range(bins)))
    paired_figure(observed_joint,mean,delta,BINS,PAIR_NAMES,config,out/"r1a_pair_composition_residual.png")


def within(values, total):
    return values/total if total else None


def aggregate_regions(regions, ids, observed, simulated, delta, bounds, bins, n,
                      real_mass, null_mass, names, columns, interval):
    all_regions = [*regions,dict(index=0,region="OTHER",sign=0,cells=np.flatnonzero(ids==0)),
                   dict(index=int(ids[-1]),region="OUTSIDE",sign=0,cells=np.array([bins**3]))]
    region_rows, taxon_rows = [], []
    reps = simulated.shape[0]
    for zone in all_regions:
        ix = zone["cells"]
        real_n = int(observed[ix].sum())
        draws = simulated[:,ix].sum(axis=1)
        pool_n = int(draws.sum())
        expected = pool_n/reps
        low,high = np.quantile(draws,interval)
        real_sums = real_mass.abundance[ix].sum(axis=0)
        sim_sums = null_mass.abundance[ix].sum(axis=0)
        real_presence = real_mass.presence[ix].sum(axis=0)
        sim_presence = null_mass.presence[ix].sum(axis=0)
        species_delta = (real_sums - sim_sums/reps)*(100/n)
        difference = (real_n-expected)*(100/n)
        if not np.isclose(species_delta.sum(),difference,atol=4e-10,rtol=0.):
            raise ValueError(f"species flux fails to account for occupancy: {zone['region']}")
        groups = focal_groups(species_delta,columns)
        a = within(focal_groups(real_sums,columns),real_n)
        b = within(focal_groups(sim_sums,columns),pool_n)
        summary = dict(region=zone["region"],index=zone["index"],sign=zone["sign"],voxels=len(ix),
                       real_count=real_n,null_expected_count=expected,null_q025_count=low,null_q975_count=high,
                       real_mass_pct=100*real_n/n,null_mass_pct=100*expected/n,delta_pp=difference,
                       composition_status="both_defined" if real_n and pool_n else
                       "observed_empty" if pool_n else "null_empty" if real_n else "both_empty")
        if zone["sign"] and np.any(abs(delta[ix])>0):
            center = np.average(voxel_centres(bounds,bins,ix),axis=0,weights=abs(delta[ix]))
            summary.update({f"pc{i+1}":float(value) for i,value in enumerate(center)})
        for j,name in enumerate(GROUPS):
            summary[f"{name}_delta_pp"] = groups[j]
            summary[f"{name}_mean_real"] = a[j] if a is not None else None
            summary[f"{name}_mean_null"] = b[j] if b is not None else None
        direction = zone["sign"] or 1
        taxon_order = np.argsort(-direction*species_delta,kind="stable")
        prominent = [j for j in taxon_order if direction*species_delta[j] > 0][:3]
        summary["top_residual_species"] = ",".join(names[j] for j in prominent)
        region_rows.append(summary)
        for j in taxon_order:
            if real_presence[j] + sim_presence[j] == 0:
                continue
            taxon_rows.append(dict(region=zone["region"],species=names[j],
                                   real_count=real_n,null_expected_count=expected,
                                   observed_mean_abundance=real_sums[j]/real_n if real_n else None,
                                   n2b_mean_abundance=sim_sums[j]/pool_n if pool_n else None,
                                   observed_detection_count=int(real_presence[j]),
                                   n2b_mean_detection_count=sim_presence[j]/reps,
                                   observed_prevalence=real_presence[j]/real_n if real_n else None,
                                   n2b_prevalence=sim_presence[j]/pool_n if pool_n else None,
                                   delta_mass_pp=species_delta[j]))
    if not np.isclose(sum(r["delta_pp"] for r in region_rows),0.,atol=1e-10,rtol=0.):
        raise ValueError("assigned region differences do not conserve occupancy")
    return all_regions,region_rows,taxon_rows


def sensitivity_rows(regions, scopes, interval):
    for scope,(indices,observed,simulations) in scopes.items():
        n = len(indices)
        for zone in regions:
            ix = zone["cells"]
            value = int(observed[ix].sum())
            counts = simulations[:,ix].sum(axis=1)
            mean,q025,q975,delta = contrast(value,counts,n,interval)
            yield dict(region=zone["region"],comparison=scope,value=delta,n=n,observed_count=value,
                       n2b_expected_count=mean,n2b_q025_count=q025,n2b_q975_count=q975,
                       definition="real minus N2b occupancy in percentage points")


def write_flux(path, regions, observed, simulated, threshold):
    rows = []
    if observed is not None and simulated is not None:
        for zone in regions:
            ix = zone["cells"]
            a = observed[:,ix].sum(axis=1)
            b = simulated[:,ix].sum(axis=1)
            a = np.append(a,[a[2]-a[1], a[0]-a[1]])
            b = np.append(b,[b[2]-b[1], b[0]-b[1]])
            for metric,x,y in zip((*PAIR_NAMES,"T_G","T_L"),a,b,strict=True):
                rows.append(dict(region=zone["region"],metric=metric,threshold=threshold,
                                 contribution_obs_pp=100*x,contribution_n2b_pp=100*y,delta_pp=100*(x-y),
                                 status="defined"))
    else:
        rows.append(dict(status="undefined_pair_denominator"))
    write_tsv(path,rows)


def spatial_tables(review, directory, frozen, bounds, observed_counts, simulation_counts,
                   real_mass, null_mass, scopes, obs_flux, sim_flux, config):
    size = config["primary_grid"]
    interval = config["reference_quantiles"]
    minimum = config["region_min_count"]
    observed = observed_counts[size]
    null = simulation_counts[size]
    n = int(observed.sum())
    mean,low,high,delta = contrast(observed,null,n,interval)
    sign = signed_support(observed,mean,low,high,minimum)
    regions,ids = connected_regions(sign,delta,size)
    all_regions,summary,taxa = aggregate_regions(regions,ids,observed,null,delta,bounds,size,n,
                                                real_mass,null_mass,frozen.names,frozen.focal_columns,interval)
    labels = np.empty(len(summary),dtype="U20")
    for row in summary:
        labels[row["index"]] = row["region"]
    np.savez_compressed(directory/"region_grid.npz",labels=ids,names=labels,bounds=bounds,bins=size)
    write_tsv(review/"r1b_region_summary.tsv",summary)
    write_tsv(review/"r1b_region_species.tsv",taxa)
    write_flux(review/"r1b_region_gradient_contributions.tsv", all_regions,obs_flux,sim_flux,
               config["composition_band_threshold"])
    xyz = voxel_centres(bounds,size,np.arange(size**3))
    voxel_rows = []
    for i,count in enumerate(observed):
        row = dict(voxel=i,region=labels[ids[i]],observed_count=int(count),null_mean_count=mean[i],
                   null_q025_count=low[i],null_q975_count=high[i],delta_pp=delta[i],
                   supported=max(count,mean[i])>=minimum,sign=int(sign[i]),outside=i==size**3)
        if i < size**3:
            row.update({f"pc{j+1}":v for j,v in enumerate(xyz[i])})
        voxel_rows.append(row)
    write_tsv(review/"r1b_voxel_residuals.tsv",voxel_rows)

    other_signs = {}
    scale_summary = []
    for k,reps in simulation_counts.items():
        obs = observed_counts[k]
        expected,q1,q2,difference = contrast(obs,reps,n,interval)
        directions = signed_support(obs,expected,q1,q2,minimum)
        if k != size:
            other_signs[k] = directions
        scale_summary.append(dict(grid=k,total_variation_pp=float(.5*np.abs(difference).sum()),
                                  outside_observed=int(obs[-1]),outside_n2b_mean=float(expected[-1]),
                                  enriched_voxels=int((directions[:-1]>0).sum()),
                                  depleted_voxels=int((directions[:-1]<0).sum())))
    write_tsv(review/"r1b_grid_sensitivity.tsv",scale_summary)
    scoped = list(scale_support(regions,delta,other_signs,size))
    scoped.extend(sensitivity_rows(all_regions,scopes,interval))
    write_tsv(review/"r1b_region_sensitivity.tsv",scoped)

    view_data = []
    projected_rows = []
    for view in VIEWS:
        measured = project_counts(observed,size,view)
        replicas = project_counts(null,size,view)
        em,el,eh,ed = contrast(measured,replicas,n,interval)
        support = np.maximum(em,measured)>=minimum
        for i,j in np.ndindex(ed.shape):
            projected_rows.append(dict(axis_x=view[0]+1,axis_y=view[1]+1,i=i,j=j,observed_count=int(measured[i,j]),
                                       null_mean_count=em[i,j],null_q025_count=el[i,j],null_q975_count=eh[i,j],
                                       delta_pp=ed[i,j],supported=bool(support[i,j])))
        view_data.append((view,ed,support))
    write_tsv(review/"r1b_projected_residuals.tsv",projected_rows)
    selected = []
    for side in (1,-1):
        selected.extend([r for r in summary if r["sign"]==side][:config["display_regions_per_sign"]])
    signed_figures(bounds,view_data,selected,xyz,delta,observed,mean,low,high,sign,labels[ids],
                   n,review)
    return dict(grid_resolutions=scale_summary,occupied_real_voxels=int(np.count_nonzero(observed[:-1])),
                positive_regions=int(sum(r["sign"]>0 for r in regions)),
                negative_regions=int(sum(r["sign"]<0 for r in regions)),
                displayed_regions=[r["region"] for r in selected],
                mass_conservation_pp=float(delta.sum()))
