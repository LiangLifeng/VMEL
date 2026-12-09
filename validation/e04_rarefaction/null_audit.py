"""Verify and condense archived or deterministically replayed E04 N2b draws."""

import json

import numpy as np
from scipy import sparse

from audit import checked_metrics, n2b_provenance, n2b_stream
from core import (BINS, METRICS, PAIR_NAMES, THRESHOLDS, checked, focal_abundance, gradient_values,
                  pair_metrics, read_tsv, write_tsv)
from field import connected_regions, contrast, count_cells, grid_index, signed_support
from run import joint_count


def grad_flags(focal, threshold=.8):
    flags = np.empty((len(focal), len(PAIR_NAMES)), dtype=np.uint8)
    for j, (_, total, ratio) in enumerate(gradient_values(focal)):
        eligible = np.isfinite(ratio) & (total >= threshold)
        flags[:,j] = eligible + 2 * (eligible & (ratio >= .2) & (ratio < .8))
    return flags


def gradient_ratios(nums, dens):
    rates = np.divide(nums, dens, out=np.full(dens.shape, np.nan), where=dens > 0)
    return np.concatenate((rates, (rates[...,2] - rates[...,1])[...,None],
                           (rates[...,0] - rates[...,1])[...,None]), axis=-1)


def observed_histogram_audit(focal, joint, out):
    rows = []
    for j, (pair, mass, ratio) in enumerate(gradient_values(focal)):
        finite = np.isfinite(ratio)
        for threshold in THRESHOLDS:
            idx = round(threshold * (len(BINS)-1))
            hm, hn = int(joint[j,idx:,:].sum()), int(joint[j,idx:,8:32].sum())
            m = finite & (mass >= threshold)
            n = m & (ratio >= .2) & (ratio < .8)
            bm = finite & (mass >= BINS[idx])
            bn = bm & (ratio >= BINS[8]) & (ratio < BINS[32])
            assert np.count_nonzero(bm) == hm and np.count_nonzero(bn) == hn
            corrective_mass = int(m.sum()) - hm
            corrective_middle = int(n.sum()) - hn
            assert corrective_mass == (m & ~bm).sum() - (bm & ~m).sum()
            assert corrective_middle == (n & ~bn).sum() - (bn & ~n).sum()
            rows.append(dict(pair=pair, threshold=threshold, sample_numerator=int(n.sum()),
                             sample_denominator=int(m.sum()), old_histogram_numerator=hn, old_histogram_denominator=hm,
                             numerator_boundary_correction=corrective_middle,
                             denominator_boundary_correction=corrective_mass, mass_histogram_edge=BINS[idx],
                             middle_histogram_left=BINS[8], middle_histogram_right=BINS[32],
                             double_zero=np.count_nonzero(mass == 0.), empty=0))
    write_tsv(out / "gradient_boundary_audit.tsv", rows)


def archive_reference(frozen, prior, ab, out, config):
    manifest = json.loads((ab / "manifest.json").read_text())
    if (manifest["commit"] != config["r1_ab_commit"] or manifest["n"] != frozen.x.shape[0]
            or manifest["p"] != frozen.x.shape[1] or manifest["repetitions"] != config["n2b_full"]):
        raise ValueError("R1 full A/B receipt disagrees with the approved lineage")
    file = checked(ab, manifest["files"], "region_grid.npz")
    with np.load(file) as region:
        bounds, bins, labels, names = (region[key] for key in ("bounds","bins","labels","names"))
    bins = int(bins)
    xy = frozen.real_coords["hellinger"][:, :3]
    assert bins == config["primary_grid"] and np.array_equal(bounds, np.stack((xy.min(0), xy.max(0))))
    assert len(labels) == bins**3 + 1 and names[labels[-1]] == "OUTSIDE"
    assert list(names) == ["OTHER", *[f"E{i:02d}" for i in range(1, 14)], *[f"D{i:02d}" for i in range(1, 17)], "OUTSIDE"]
    vfile = checked(ab, manifest["files"], "review/r1b_voxel_residuals.tsv")
    archived = read_tsv(vfile)
    assert [int(row["voxel"]) for row in archived] == list(range(len(labels)))
    assert [row["region"] for row in archived] == names[labels].tolist()
    obs = np.array([int(row["observed_count"]) for row in archived])
    null = np.array([float(row["null_mean_count"]) for row in archived])
    delta = (obs - null) / frozen.x.shape[0] * 100.
    assert abs(delta.sum()) < 1e-10
    actual = grid_index(xy, bounds, bins)
    assert np.array_equal(count_cells(actual, bins), obs)
    measures = []
    for name, target in zip(("E01", "E02", "D01", "D02"), (7.90,3.07,-7.24,-5.82), strict=True):
        keep = names[labels] == name
        value = delta[keep].sum()
        if abs(value - target) > .012:
            raise ValueError(f"published R1 region {name} differs")
        measures.append(dict(metric=name, observed=obs[keep].sum(), archived_N2b_mean=null[keep].sum(),
                             delta_pp=value, status="pass"))
    measures.append(dict(metric="mass_conservation_includes_OUTSIDE", observed=obs.sum(),
                         archived_N2b_mean=null.sum(), delta_pp=delta.sum(), status="pass"))
    write_tsv(out / "r1_region_audit.tsv", measures)
    legacy = prior / "full-N2b"
    provenance = n2b_provenance(prior, legacy, False, config["n2b_full"], frozen, len(xy))
    if provenance != manifest["E04_inputs"]:
        raise ValueError("E04 inputs differ from the historical R1 A/B receipt")
    return bounds, bins, labels, names, actual, null, provenance


def build_null(frozen, prior, out, config, region, focal, pilot):
    bounds, bins, labels, names, _, archived_null, _ = region
    legacy = prior / "full-N2b"
    repetitions = config["n2b_pilot"] if pilot else config["n2b_full"]
    n = frozen.x.shape[0]
    legacy_pairs = {(row["arm"], int(row["replicate"]),row["metric"],float(row["threshold"])):row
                    for row in read_tsv(legacy / "null_replicate_metrics.tsv")}
    checked_metrics(legacy_pairs, pair_metrics(focal), "observed", 0)
    with np.load(legacy / "pair_joint_histograms.npz") as archive:
        observed, historical = archive["observed"], archive["simulated"]
    real_joint = joint_count(focal, np.ones(n,dtype=bool))
    if not np.array_equal(real_joint, observed):
        raise ValueError("archived observed histograms differ")
    observed_histogram_audit(focal, real_joint, out)
    null_cells = np.empty((repetitions, n), dtype=np.uint16)
    flags = np.empty((repetitions,n,len(PAIR_NAMES)), dtype=np.uint8)
    counts = np.empty((repetitions,bins**3+1), dtype=np.int32)
    projected_joint = np.zeros_like(observed)
    if pilot:
        stream = (sparse.load_npz(legacy / f"witness_inputs/rep-{j:03d}.npz").tocsr() for j in range(repetitions))
    else:
        stream = n2b_stream(frozen,frozen.x,frozen.groups,legacy,out,repetitions,False)
    for j, matrix in enumerate(stream):
        f = focal_abundance(matrix,frozen.focal_columns)
        checked_metrics(legacy_pairs,pair_metrics(f),"N2b",j)
        projected_joint += joint_count(f, np.ones(n,dtype=bool))
        null_cells[j] = grid_index(frozen.project(matrix)[:, :3], bounds, bins)
        flags[j] = grad_flags(f,config["grid_primary_gradient_threshold"])
        counts[j] = count_cells(null_cells[j],bins)
        if (j+1) % 25 == 0 or j+1 == repetitions:
            print(f"N2b {j+1}/{repetitions} archived draws checked", flush=True)
    if not np.all(counts.sum(axis=1) == n):
        raise ValueError("N2b grid counts lost overflow records")
    if not pilot:
        if not np.array_equal(projected_joint, historical) or not np.array_equal(counts.mean(axis=0), archived_null):
            raise ValueError("full N2b replay differs from the archived E04/R1 aggregates")
        observed_counts = count_cells(region[4], bins)
        mean, low, high, delta = contrast(observed_counts,counts,n,(.025,.975))
        _, recomputed = connected_regions(signed_support(observed_counts,mean,low,high,10),delta,bins)
        if not np.array_equal(recomputed, labels):
            raise ValueError("R1 residual region masks did not reproduce")
    expected = sparse.csr_matrix((np.full(n*repetitions, 1./repetitions),
                                  (np.tile(np.arange(n), repetitions), null_cells.ravel())),
                                 shape=(n,bins**3+1))
    if not np.allclose(np.asarray(expected.sum(axis=1)).ravel(),1.,atol=4e-14,rtol=0.):
        raise ValueError("row-level N2b mass did not conserve")
    np.savez_compressed(out / "null_slices.npz", cells=null_cells, flags=flags, full_grid=counts)
    return expected, flags, repetitions


def measured_gradients(observed_nums, observed_dens, null_nums, null_dens):
    obs = gradient_ratios(observed_nums, observed_dens)
    null = gradient_ratios(null_nums, null_dens)
    valid = np.isfinite(null).sum(axis=0)
    mean = np.divide(np.nansum(null,axis=0), valid, out=np.full(len(METRICS),np.nan), where=valid > 0)
    values = {}
    for j, metric in enumerate(METRICS):
        values[metric] = obs[j] if np.isfinite(obs[j]) else None
        values[metric+"_N2b_mean"] = mean[j] if valid[j] else None
        values[metric+"_N2b_valid"] = valid[j]
        values[metric+"_delta_pp"] = 100 * (obs[j]-mean[j]) if np.isfinite(obs[j]-mean[j]) else None
        if j < len(PAIR_NAMES):
            values[metric+"_numerator"] = observed_nums[j]
            values[metric+"_denominator"] = observed_dens[j]
    return values


def gradient_counts(flags, weight=None, axis=-2):
    eligible, middle = flags > 0, flags == 3
    if weight is not None:
        return tuple(np.tensordot(weight, counts, axes=(0,axis)) for counts in (middle,eligible))
    return middle.sum(axis=axis), eligible.sum(axis=axis)
