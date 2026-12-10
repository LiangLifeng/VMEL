"""Project held-out records onto a certified training mask and estimate their own null."""

from collections import defaultdict
from time import monotonic

import numpy as np

from context import CONFIG, GRIDS, INTERVAL, MAIN, receipt, sha256, transform, verified, write_tsv
from core import focal_abundance, pair_metrics, rng_for
from field import count_cells, grid_index
from null_ensemble import estimate_null
from sampling import first_per_code, known, one_visit
from train_space import Axes, TRACK_A, TRACK_B, composition_signatures, distances


def evaluation_scopes(rows, connected, exact, known_link):
    n = len(rows)
    positions = np.arange(n)
    keys = np.flatnonzero(known_link)
    subjects = np.array([known(r["subject"]) for r in rows])
    specimens = np.flatnonzero([known(r["biosample"]) for r in rows])
    witnesses = first_per_code(specimens,np.array([r["biosample"] for r in rows]))
    return {"all":positions,"known_link_records":keys,
            "known_subject_one_visit":one_visit(positions[subjects],rows,rng_for(CONFIG,61)),
            "known_identity_components":first_per_code(keys,connected),
            "known_biosample_one_record":witnesses,
            "unknown_subject_records":positions[~subjects],"unknown_both_records":positions[~known_link],
            "exact_unique_nested":first_per_code(positions,exact)}


def count_by_grid(coords, axes, bins):
    cell = grid_index(coords,axes.bounds,bins)
    detected = count_cells(cell,bins)
    if detected.sum()!=len(coords) or not np.isfinite(coords).all():
        raise ValueError("invalid held-out coordinates or mass denominator")
    return cell,detected


def null_summary(counts,n,replicate_counts):
    reality = dict(observed_count=int(counts),observed_fraction=float(counts/n) if n else None)
    if not n or replicate_counts is None:
        return dict(reality,null_expected_count=None,null_q025=None,null_q975=None,
                    null_expected_fraction=None,delta_pp=None,null_draws_used=0)
    qlo,qhi=np.quantile(replicate_counts,INTERVAL)
    expected=float(np.mean(replicate_counts))
    return dict(reality,null_expected_count=expected,null_q025=qlo,null_q975=qhi,
                null_expected_fraction=expected/n,delta_pp=(counts-expected)*100/n,
                null_draws_used=len(replicate_counts))


def region_scope_rows(names, labels, cells, simulated_cells, scopes, **base):
    observed=labels[cells]
    simulated=labels[simulated_cells] if simulated_cells is not None else None
    rows=[]
    for scope,ix in scopes.items():
        for j,name in enumerate(names):
            nums=int(np.count_nonzero(observed[ix]==j))
            reps=np.count_nonzero(simulated[:,ix]==j,axis=1) if simulated is not None and len(ix) else None
            state="empty_identity_stratum" if not len(ix) else "observed_and_null" if simulated is not None else \
                    "strict_test_null_not_estimable"
            label="cohort_specific_refit" if scope=="all" else "cohort_specific_null_slice"
            rows.append(dict(base,scope=scope,n=len(ix),train_region=name,status=state,null_estimation=label,
                             **null_summary(nums,len(ix),reps)))
    return rows


def describe_composition(x, focal_columns, assigned, names, train_signatures, train_n, **base):
    sig, counts = composition_signatures(x,assigned,len(names))
    f = focal_abundance(x,focal_columns)
    lc,li,gardnerella=focal_columns
    other=np.setdiff1d(np.arange(x.shape[1]),[lc,li,*gardnerella])
    f=np.column_stack((f,np.asarray(x[:,other].sum(axis=1)).ravel()))
    rows=[]
    for j,name in enumerate(names):
        at=assigned==j
        n=int(counts[j])
        for i,col in enumerate(("Lc","Li","Gardnerella","Other")):
            rows.append(dict(base,train_region=name,feature_group=col,n_in_region=n,
                             mean_abundance=float(f[at,i].mean()) if n else None,
                             detected=int(np.count_nonzero(f[at,i]>0)) if n else 0,
                             prevalence=float(np.mean(f[at,i]>0)) if n else None,
                             fullspace_signature_Hellinger=distances(sig[j],train_signatures[j])
                             if n and train_n[j] else None,
                             status="observed_signature" if n else "empty_region"))
    return rows,sig,counts


def measure_holdout(frozen,args,choices,out,repetitions):
    started=monotonic()
    freeze=verified(args.freeze,"freeze_manifest.json")
    if (freeze["source_commit"]!=args.commit or freeze["cohort"]!=args.cohort or
        freeze["split_manifest_sha256"]!=sha256(args.split/"split_manifest.json") or
        freeze["retained_draw_target"]!=repetitions or not freeze["train_only_for_strict"]):
        raise ValueError("the frozen coordinate and mask receipt disagrees with the requested evaluation")
    occupancy, composition, voxel_rows, projections, contrasts, status = [],[],[],[],[],{}
    track_masks = (TRACK_A,TRACK_B)
    for arm in ("records","exact_unique"):
        member=choices[arm+"_test"]
        x=frozen.x[member]
        n=x.shape[0]
        records=[frozen.rows[i] for i in member]
        subsets=evaluation_scopes(records,choices["identity"][member],choices["exact"][member],choices["known_link"][member])
        paths={track:args.freeze/arm/track for track in track_masks}
        geom={track:Axes.load(path/"axes.npz") for track,path in paths.items()}
        coordinates={track:spec.project(x) for track,spec in geom.items()}
        real={}
        for track,spec in geom.items():
            independent=(transform(x.toarray(),"hellinger")-spec.mean)@spec.basis
            error=float(np.max(np.abs(independent-coordinates[track])))
            if error>3e-12:
                raise ValueError("holdout projection differs from direct frozen PCA calculation")
            if not np.array_equal(spec.project(x),coordinates[track]):
                raise ValueError("holdout coordinates did not reproduce")
            for bins in GRIDS:
                real[track,bins]=count_by_grid(coordinates[track],spec,bins)
                outside=int(real[track,bins][1][-1])
                projections.append(dict(arm=arm,track=track,grid=bins,n_test=n,outside=outside,outside_fraction=outside/n,
                                        frozen_axes_sha256=sha256(paths[track]/"axes.npz"),
                                        dense_witness_max_abs_error=error,strict_coordinate_fit=track==TRACK_B))
        cell_draws={(track,bins):np.empty((repetitions,n),dtype=np.uint16) for track in track_masks for bins in GRIDS}
        est=defaultdict(list)

        def tally(rep,matrix):
            for track,spec in geom.items():
                coords=spec.project(matrix)
                for bins in GRIDS:
                    cell_draws[track,bins][rep]=grid_index(coords,spec.bounds,bins)
            for row in pair_metrics(focal_abundance(matrix,frozen.focal_columns)):
                if row["value"] is not None:
                    est[row["metric"],row["threshold"]].append(row["value"])

        arm_dir=out/arm
        arm_dir.mkdir()
        null=estimate_null(x,frozen.cohorts[member],frozen.focal_columns,args.cohort,arm,"test",
                           repetitions,arm_dir/"test_null",tally)
        status[arm]=dict(training_mask=freeze["arms"][arm]["masks_frozen"],test_null_status=null["status"],
                         test_null_available=null["available"],observed_n=n,test_draws_used=null["used_draws"])
        for row in pair_metrics(focal_abundance(x,frozen.focal_columns)):
            vals=est[row["metric"],row["threshold"]] if null["available"] else []
            val=row["value"]
            average=float(np.mean(vals)) if vals else None
            contrasts.append(dict(cohort=args.cohort,arm=arm,**row,null_mean=average,null_valid=len(vals),
                                  delta_pp=100*(val-average) if val is not None and average is not None else None))
        for track,path in paths.items():
            for bins in GRIDS:
                cells,counts=real[track,bins]
                info=dict(cohort=args.cohort,arm=arm,track=track,grid=bins,test_null_status=null["status"])
                test_draws=cell_draws[track,bins] if null["available"] else None
                state=path/f"grid_{bins}.npz"
                if state.is_file():
                    with np.load(state) as training:
                        labels,names=training["labels"],training["region_names"]
                    occupancy.extend(region_scope_rows(names,labels,cells,test_draws,subsets,**info))
                    if bins==MAIN:
                        with np.load(path/"signatures.npz") as training:
                            vals, train_n=training["signature"],training["records"]
                        details,signatures,observed_n=describe_composition(
                            x,frozen.focal_columns,labels[cells],names,vals,train_n,**info)
                        composition.extend(details)
                        np.savez_compressed(arm_dir/f"{track}_holdout_signatures.npz",names=names,
                                            signature=signatures,n=observed_n)
                else:
                    occupancy.append(dict(info,scope="all",train_region="unavailable",n=n,
                                          status="no_frozen_training_mask"))
                if bins==MAIN:
                    draws=np.stack([count_cells(v,bins) for v in test_draws]) if test_draws is not None else None
                    for cell,count in enumerate(counts):
                        voxel_rows.append(dict(info,cell=cell,outside=cell==bins**3,n=n,
                                               **null_summary(count,n,draws[:,cell] if draws is not None else None)))
                    np.savez_compressed(arm_dir/f"{track}_observed_grid.npz",observed=counts)
        print(f"{args.cohort} {arm} test null {null['status']}",flush=True)
    write_tsv(out/"test_projection_audit.tsv",projections)
    write_tsv(out/"holdout_region_occupancy.tsv",occupancy)
    write_tsv(out/"holdout_region_null.tsv",
              [r for r in occupancy if r["scope"]=="all"])
    write_tsv(out/"identity_sensitivity.tsv",[r for r in occupancy if r["grid"]==MAIN])
    write_tsv(out/"exact_composition_sensitivity.tsv",[r for r in occupancy if r["grid"]==MAIN and r["arm"]=="exact_unique"])
    write_tsv(out/"holdout_region_composition.tsv",composition,
              None if composition else ["cohort","arm","track","train_region","status"])
    write_tsv(out/"holdout_voxel_residuals.tsv",voxel_rows)
    write_tsv(out/"holdout_gradient_contrasts.tsv",contrasts)
    ready_main=status["records"]["test_null_available"] and status["records"]["training_mask"]
    final="strict_test_null_not_estimable" if not status["records"]["test_null_available"] else \
          "training_region_not_estimable" if not status["records"]["training_mask"] else "measured"
    receipt(out,"holdout_manifest.json",cohort=args.cohort,source_commit=args.commit,arms=status,
            freeze_manifest_sha256=sha256(args.freeze/"freeze_manifest.json"),
            strict_main_ready=ready_main,strict_main_disposition=final,
            retained_draw_target=repetitions,seconds=monotonic()-started)
