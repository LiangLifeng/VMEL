"""Learn coordinate systems, discover training regions and freeze their masks."""

from dataclasses import dataclass
from time import monotonic

import numpy as np

from context import CONFIG, GRIDS, INTERVAL, MAIN, R1, fit_pca, index_digest, matrix_digest, read_tsv
from context import json_at, receipt, sha256, transform, write_tsv
from core import checked, rng_for
from field import connected_regions, contrast, count_cells, grid_index, signed_support
from fullspace import sqrt_profiles
from null_ensemble import estimate_null

TRACK_A = "frozen_axis_compatibility"
TRACK_B = "strict_train_only"


@dataclass
class Axes:
    mean: np.ndarray
    basis: np.ndarray
    bounds: np.ndarray

    def project(self, x):
        root = sqrt_profiles(x)
        root.data /= np.sqrt(2.)
        return root @ self.basis - self.mean @ self.basis

    def save(self, path):
        np.savez_compressed(path,mean=self.mean,basis=self.basis,bounds=self.bounds)

    @classmethod
    def load(cls,path):
        with np.load(path) as x:
            return cls(x["mean"],x["basis"],x["bounds"])


def freeze_pca(matrix, seed):
    values = transform(matrix.toarray(),"hellinger")
    order = np.random.default_rng(seed).permutation(len(values))
    mean, basis, stats = fit_pca(values,order)
    if basis.shape[1] < 3:
        raise ValueError("training evidence supplies fewer than three supported PCA axes")
    dense_coords = (values-mean) @ basis[:,:3]
    bounds = np.stack((dense_coords.min(axis=0),dense_coords.max(axis=0)))
    axes = Axes(mean,basis[:,:3],bounds)
    error = float(np.max(np.abs(axes.project(matrix)-dense_coords)))
    if error > 3e-12:
        raise ValueError("strict train-only sparse projection differs from the dense E03-B definition")
    return axes, dense_coords, stats, index_digest(order), error


def sign_lookup(names):
    return {name:1 if name.startswith("E") else -1 if name.startswith("D") else 0 for name in names}


def composition_signatures(x, assignments, n_region):
    signature = np.zeros((n_region,x.shape[1]))
    counts = np.bincount(assignments,minlength=n_region)
    if len(counts) != n_region or counts.sum() != x.shape[0]:
        raise ValueError("region assignments do not partition all records")
    for j in np.flatnonzero(counts):
        signature[j] = np.asarray(x[assignments==j].mean(axis=0)).ravel()
    return signature, counts


def distances(a,b):
    return float(np.linalg.norm(np.sqrt(a/2.)-np.sqrt(b/2.)))


def region_matching(names, signature, counts, global_names, global_signature, global_counts,
                    threshold, cell_labels=None, historical=None):
    """Report every candidate and an independent per-reference match status."""
    pairs, summary = [], []
    local_sign, all_sign = sign_lookup(names), sign_lookup(global_names)
    for g,ref in enumerate(global_names):
        if not all_sign[ref]:
            continue
        considered = []
        for j,name in enumerate(names):
            if local_sign[name]!=all_sign[ref] or not counts[j] or not global_counts[g]:
                continue
            value = distances(signature[j],global_signature[g])
            compat = None
            if cell_labels is not None:
                a,b = cell_labels==j,historical==g
                compat = float(np.count_nonzero(a&b)/np.count_nonzero(a|b))
            considered.append(dict(global_region=ref,train_region=name,hellinger=value,threshold=threshold,
                                   eligible=value<=threshold,train_observed_records=int(counts[j]),
                                   geometric_jaccard_on_shared_grid=compat))
        considered.sort(key=lambda row:(row["hellinger"],row["train_region"]))
        matches = [row for row in considered if row["eligible"]]
        status = "matched" if len(matches)==1 else "ambiguous" if matches else "unmatched"
        for rank,row in enumerate(considered,start=1):
            pairs.append(dict(row,rank=rank,matching_status=status))
        summary.append(dict(global_region=ref,matching_status=status,n_candidates=len(matches),
                            train_candidates=",".join(row["train_region"] for row in matches),
                            nearest_train_region=considered[0]["train_region"] if considered else None,
                            nearest_hellinger=considered[0]["hellinger"] if considered else None,
                            reference_records=int(global_counts[g])))
    return summary,pairs


def global_signatures(frozen, ab):
    with np.load(ab/"region_grid.npz") as x:
        labels,names,bounds=(x[k] for k in ("labels","names","bounds"))
    proof=json_at(ab/"manifest.json")
    table=checked(ab,proof["files"],"review/r1b_region_species.tsv")
    global_sig=np.zeros((len(names),len(frozen.names)))
    global_n=np.zeros(len(names),dtype=np.int64)
    k={name:i for i,name in enumerate(names)}
    features={name:i for i,name in enumerate(frozen.names)}
    for row in read_tsv(table):
        region=k[row["region"]]
        global_n[region]=int(row["real_count"])
        if row["observed_mean_abundance"]:
            global_sig[region,features[row["species"]]]=float(row["observed_mean_abundance"])
    if not np.allclose(global_sig[global_n>0].sum(axis=1),1.,atol=2e-12,rtol=0):
        raise ValueError("archived full-dimensional region signatures do not close")
    return labels,names,global_sig,global_n,bounds


def summarize_train_grid(x, coords, axes, simulations, bins, track, arm):
    real_cells=grid_index(coords,axes.bounds,bins)
    real=count_cells(real_cells,bins)
    if real.sum()!=x.shape[0] or not np.all(simulations.sum(axis=1)==x.shape[0]):
        raise ValueError("training grid mass does not account for all records")
    mean,low,high,delta=contrast(real,simulations,x.shape[0],INTERVAL)
    sign=signed_support(real,mean,low,high,R1["region_min_count"])
    regions,labels=connected_regions(sign,delta,bins)
    names=np.array(["OTHER",*[r["region"] for r in regions],"OUTSIDE"])
    if abs(delta.sum())>2e-10 or labels[-1]!=len(names)-1:
        raise ValueError("training residual mass or overflow label invalid")
    diag=[]
    for j,name in enumerate(names):
        inside=labels==j
        expected=simulations[:,inside].sum(axis=1)
        quantile=np.quantile(expected,INTERVAL)
        diag.append(dict(track=track,arm=arm,grid=bins,train_region=name,status="frozen",voxels=int(inside.sum()),
                         observed_count=int(real[inside].sum()),n_train=x.shape[0],null_draws=len(simulations),
                         observed_fraction=float(real[inside].sum()/x.shape[0]),
                         null_expected_count=float(expected.mean()),null_q025=quantile[0],null_q975=quantile[1],
                         delta_pp=float(delta[inside].sum())))
    return names,labels,real_cells,diag,(real,mean,low,high,delta,sign)


def discover(frozen, args, split_proof, choices, out, repetitions):
    started = monotonic()
    global_labels,global_names,global_sig,global_count,global_bounds=global_signatures(frozen,args.r1_ab)
    global_pca=json_at(frozen.b_file("geometry/geometry_diagnostics.json"))["hellinger"]
    summary, matches, comparisons, pca_audit, tracked = [],[],[],[],{}
    plot_axes = Axes(frozen.reference["hellinger_mean"],frozen.reference["hellinger_basis"][:,:3],global_bounds)
    for arm in ("records","exact_unique"):
        partition=out/arm
        partition.mkdir()
        train=choices[arm+"_train"]
        x=frozen.x[train]
        seed=int(rng_for(CONFIG,53,("records","exact_unique").index(arm)).integers(2**32))
        strict,strict_coords,pca,order_sha,error=freeze_pca(x,seed)
        geometry={TRACK_A:plot_axes,TRACK_B:strict}
        observed={TRACK_A:frozen.real_coords["hellinger"][train,:3],TRACK_B:strict_coords}
        if not np.allclose(plot_axes.project(x),observed[TRACK_A],rtol=0,atol=3e-12):
            raise ValueError("compatibility coordinates did not reproduce")
        dot=strict.basis.T@plot_axes.basis
        angles=np.degrees(np.arccos(np.clip(np.linalg.svd(dot,compute_uv=False),-1.,1.)))
        for axis in range(3):
            pca_audit.append(dict(arm=arm,track=TRACK_B,axis=axis+1,n_train=x.shape[0],
                                  source_rows_sha256=index_digest(train),train_matrix_sha256=matrix_digest(x),
                                  training_order_sha256=order_sha,pca_seed=seed,gram_side=pca["gram_side"],
                                  explained_inertia=pca["relative_inertia"][axis],eigenvalue=pca["leading_eigenvalues"][axis],
                                  sign_anchor_feature=frozen.names[np.argmax(np.abs(strict.basis[:,axis]))],
                                  sparse_to_dense_max_abs_error=error))
            for g_axis in range(3):
                comparisons.append(dict(arm=arm,strict_axis=axis+1,global_axis=g_axis+1,
                                        loading_dot=dot[axis,g_axis],absolute_dot=abs(dot[axis,g_axis]),
                                        global_inertia=global_pca["relative_inertia"][g_axis],
                                        strict_inertia=pca["relative_inertia"][axis],
                                        principal_angle_deg=angles[axis] if g_axis==axis else None))
        grid_counts={(track,bins):np.empty((repetitions,bins**3+1),dtype=np.int32)
                     for track in geometry for bins in GRIDS}

        def tally(rep,simulation):
            for track,spec in geometry.items():
                coords=spec.project(simulation)
                for bins in GRIDS:
                    grid_counts[track,bins][rep]=count_cells(grid_index(coords,spec.bounds,bins),bins)

        for track,spec in geometry.items():
            (partition/track).mkdir()
            spec.save(partition/track/"axes.npz")
        train_null=estimate_null(x,frozen.cohorts[train],frozen.focal_columns,args.cohort,arm,"train",
                                 repetitions,partition/"train_null",tally)
        tracked[arm]=dict(train_null_status=train_null["status"],masks_frozen=train_null["available"],
                          train_records=len(train),used_draws=train_null["used_draws"])
        for track,spec in geometry.items():
            location=partition/track
            for bins in GRIDS:
                if not train_null["available"]:
                    summary.append(dict(arm=arm,track=track,grid=bins,status="no_training_null_region_mask",n_train=len(train)))
                    continue
                nm,labels,cells,rows,voxel=summarize_train_grid(
                    x,observed[track],spec,grid_counts[track,bins],bins,track,arm)
                summary.extend(rows)
                real,mean,lo,hi,delta,sign=voxel
                np.savez_compressed(location/f"grid_{bins}.npz",region_names=nm,labels=labels,
                                    observed=real,mean=mean,low=lo,high=hi,delta=delta,sign=sign,
                                    null_counts=grid_counts[track,bins])
                if bins==MAIN:
                    sig,n=composition_signatures(x,labels[cells],len(nm))
                    np.savez_compressed(location/"signatures.npz",region_names=nm,signature=sig,records=n)
                    compat=track==TRACK_A
                    status,pairs=region_matching(nm,sig,n,global_names,global_sig,global_count,
                                                 CONFIG["signature_matching_distance"],labels if compat else None,
                                                 global_labels if compat else None)
                    matches.extend(dict(arm=arm,track=track,**r) for r in status)
                    if pairs:
                        write_tsv(location/"matching_candidates.tsv",pairs)
        print(f"{args.cohort} {arm} training discovery {train_null['status']}",flush=True)
    write_tsv(out/"pca_train_only_audit.tsv",pca_audit)
    write_tsv(out/"axis_comparison.tsv",comparisons)
    write_tsv(out/"region_discovery_train.tsv",summary)
    write_tsv(out/"region_signature_matching.tsv",matches,
              None if matches else ["arm","track","global_region","matching_status"])
    receipt(out,"freeze_manifest.json",cohort=args.cohort,source_commit=args.commit,
            split_manifest_sha256=sha256(args.split/"split_manifest.json"),
            algorithms={"strict": "E03-B Hellinger transform and exact leading PCA with deterministic training sign",
                        "compatibility":"E03-B historical full Global axis and bounds",
                        "mask":"R1 frozen support and 6-face connection"},
            feature_order_sha256=split_proof["inputs"]["frozen_feature_order"]["sha256"],
            train_only_for_strict=True,retained_draw_target=repetitions,arms=tracked,
            seconds=monotonic()-started)
