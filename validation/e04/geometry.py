"""Evaluate fixed and refitted geometries with matched full-space distance witnesses."""

from collections import Counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, LinearOperator
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from core import focal_abundance, read_tsv, regions, rng_for, species_profile, summarize, write_tsv
from density import neighbours, squared_block, tail_agreement
from models import dense_rows, hellinger, row_norm2


def e03b_directions():
    i = np.arange(96)
    z = 1 - 2 * (i + .5) / len(i)
    angle = np.pi * (3. - np.sqrt(5.)) * i
    radius = np.sqrt(1. - z*z)
    return np.vstack((np.column_stack((radius*np.cos(angle), radius*np.sin(angle), z)), np.eye(3), -np.eye(3)))


def envelope_scores(coords, cutoffs=None):
    directions = e03b_directions()
    cuts = np.quantile(coords @ directions.T, .99, axis=0) if cutoffs is None else cutoffs
    return (coords @ directions.T >= cuts).any(axis=1)


def fixed_grid(coords, reference, bins):
    lower, upper = reference.min(axis=0), reference.max(axis=0)
    tol = 4e-13
    inside = ((coords >= lower-tol) & (coords <= upper+tol)).all(axis=1)
    ids = np.clip(np.floor((coords[inside]-lower) * bins / (upper-lower)).astype(int), 0, bins-1)
    values = np.ravel_multi_index(ids.T, (bins,)*3)
    counts = np.bincount(values, minlength=bins**3)
    return counts, ~inside


def fixed_geometry(matrix, coords, frozen, metadata):
    reference = frozen.real_coords["hellinger"][:, :3]
    bins = frozen.config["grid_bins"]
    grid, outside = fixed_grid(coords, reference, bins)
    ref_grid, _ = fixed_grid(reference, reference, bins)
    envelope = envelope_scores(coords, np.quantile(reference@e03b_directions().T, .99, axis=0))
    envelope_within = envelope_scores(coords)
    common = np.minimum(grid/max(1, grid.sum()), ref_grid/ref_grid.sum()).sum()
    rows = [dict(metadata, metric="reference_grid", n=len(coords), bins_per_axis=bins,
                 occupied_cells=int(np.count_nonzero(grid)), reference_mass_overlap=float(common), outside=int(outside.sum()),
                 observed_envelope_rows=int(envelope.sum()), within_draw_envelope_rows=int(envelope_within.sum()))]
    rarity, dominance, shannon = species_profile(matrix)
    focal = focal_abundance(matrix, frozen.focal_columns)
    for threshold in (.6,.8,.9):
        for region in ("Lc","Li","Gardnerella","remainder"):
            chosen = regions(focal, threshold) == region
            rows.append(dict(metadata, metric="regional_reference_envelope", region=region, threshold=threshold,
                             n=int(chosen.sum()), observed_envelope_rows=int((chosen & envelope).sum())))
    # No prespecified number or identity of candidates. A lead must be unique.
    eligible = np.flatnonzero(envelope_within & (dominance >= .8))
    arr = dense_rows(matrix, eligible)
    winners = arr.argmax(axis=1)
    winners[(arr == arr.max(axis=1, keepdims=True)).sum(axis=1) > 1] = -1
    selected = Counter(winners)
    for species, count in sorted(selected.items()):
        if species < 0 or count < 10:
            continue
        at = eligible[winners==species]
        rows.append(dict(metadata, metric="candidate_end", region=frozen.names[species], n=count,
                         median_dominance=float(np.median(dominance[at])),
                         median_shannon=float(np.median(shannon[at])), median_richness=float(np.median(rarity[at]))))
    return rows


def refit_pca(matrix):
    """Centered covariance action, with no observation-by-observation distance matrix."""
    n, p = matrix.shape
    mean = np.asarray(matrix.mean(axis=0)).ravel()
    trace = float(row_norm2(matrix).sum() - n*(mean@mean))
    if trace <= 1e-15 or min(n,p) <= 3:
        return None, np.zeros(3), trace

    def apply(v):
        return np.asarray(matrix.T @ (matrix @ v)).ravel() - n * mean * np.dot(mean,v)

    cov = LinearOperator((p,p), matvec=apply, dtype=np.float64)
    v0 = np.random.default_rng(7799).standard_normal(p)
    eigen, basis = eigsh(cov, k=3, which="LA", tol=1e-9, v0=v0)
    eigen, basis = eigen[::-1], basis[:, ::-1]
    return matrix@basis - mean@basis, np.maximum(0., eigen/trace), trace


def intrinsic(distances, k):
    nearest = np.partition(distances, k-1, axis=1)[:, :k]
    far = nearest.max(axis=1)
    valid = (nearest > 0).all(axis=1) & np.isfinite(far)
    log_ratio = np.zeros(len(far))
    log_ratio[valid] = np.log(far[valid,None] / nearest[valid]).sum(axis=1)
    output = np.divide(k-2, log_ratio, out=np.full(len(far), np.nan), where=log_ratio > 0.)
    return output


def neighbourhood_witness(matrix, coords, positions, metadata):
    dense = dense_rows(matrix, positions)
    raw, first, group, multiplicity = np.unique(dense, axis=0, return_index=True, return_inverse=True, return_counts=True)
    points = hellinger(raw)
    measurements, stored = [], {}
    ks = (10, 30, 50)
    for name, arr in (("full_Hellinger", points), ("fixed_2D", coords[positions[first],:2]), ("fixed_3D", coords[positions[first],:3])):
        distances, zero, tied, crossing = neighbours(np.ascontiguousarray(arr), multiplicity, ks=ks)
        for at, k in enumerate(ks):
            values = distances[group,at]
            stored[name,k] = values
            row = dict(metadata, metric="matched_witness_kNN", space=name, k=k, n=len(dense),
                       n_unique=len(raw), rows_with_zero_neighbour=int(np.count_nonzero(zero[group])),
                       rows_at_zero_radius=int(np.count_nonzero(values == 0.)),
                       rows_with_crossing_tie=int(crossing[group,at].sum()),
                       mean_boundary_tie_size=float(tied[group,at].mean()), **summarize(values))
            if name != "full_Hellinger":
                row.update(tail_agreement(stored["full_Hellinger",k], values))
            measurements.append(row)
    dist = np.sqrt(squared_block(points, points))
    np.fill_diagonal(dist, np.inf)
    for k in (20,50):
        values = intrinsic(dist, k) if len(points) > k else np.full(len(points), np.nan)
        measurements.append(dict(metadata, metric="exploratory_local_intrinsic_dimension",
                                 estimator="kNN_dimension_(k-2)/sum_log_ratios", space="deduplicated_full_Hellinger",
                                 k=k, n=len(raw), duplicate_excess=len(dense)-len(raw),
                                 zero_pair_count=int(np.count_nonzero(dist == 0.)//2), **summarize(values)))
    return measurements


def correlation(a, b):
    if np.ptp(a) > 0 and np.ptp(b) > 0:
        return float(spearmanr(a,b).statistic)
    return None


def independent_geometry(matrix, positions, frozen, metadata):
    dense = dense_rows(matrix, positions)
    native = {"euclidean": pdist(dense), "hellinger": pdist(hellinger(dense))}
    rows = []
    for space, fit_data in (("euclidean", matrix), ("hellinger", hellinger(matrix))):
        fit, eigen, _ = refit_pca(fit_data)
        fixed = frozen.project(dense, space)[:,:3]
        rows.append(dict(metadata, metric="native_to_view_distance_fidelity", space=space, n=len(positions),
                         fixed_distance_spearman=correlation(native[space], pdist(fixed)),
                         refit_distance_spearman=correlation(native[space], pdist(fit[positions])) if fit is not None else None,
                         pc1_inertia=eigen[0], pc2_inertia=eigen[1], pc3_inertia=eigen[2]))
    count = frozen.config["jsd_witness"]
    sub = dense[:count]
    active = np.count_nonzero(sub,axis=0)>0
    jsd = pdist(sub[:,active], "jensenshannon") / np.sqrt(np.log(2.))
    d2 = squareform(jsd)**2
    centered = -.5*(d2 - d2.mean(axis=1)[:, None] - d2.mean(axis=0)[None, :] + d2.mean())
    eig, vec = np.linalg.eigh(centered)
    idx = np.argsort(eig)[-3:][::-1]
    xy = vec[:,idx]*np.sqrt(np.maximum(eig[idx], 0.))
    positive = eig[eig>0].sum()
    fixed = frozen.project(sub)[:, :3]
    rows.append(dict(metadata, metric="exact_JSD_witness_PCoA", space="sqrt_JSD", n=len(sub),
                     fixed_hellinger_distance_spearman=correlation(jsd,pdist(fixed)),
                     refit_distance_spearman=correlation(jsd,pdist(xy)),
                     positive_inertia_top3=float(eig[idx].sum()/positive) if positive else None,
                     negative_inertia_fraction=float(abs(eig[eig<0]).sum()/np.abs(eig).sum()) if positive else None,
                     raw_native_distance_spearman=correlation(jsd,pdist(sub)),
                     hellinger_native_distance_spearman=correlation(jsd,pdist(hellinger(sub)))))
    return rows


def observed_geometry(frozen, out):
    coords = frozen.real_coords["hellinger"][:,:3]
    saved = frozen.b_file("analysis/boundary_flags.npz")
    with np.load(saved) as flags:
        if not np.array_equal(envelope_scores(coords), flags["envelope"]):
            raise ValueError("E03-B boundary rule did not reproduce the frozen envelope")
    scope = dict(scope="observed_full", arm="observed", n_input=len(coords))
    rows = fixed_geometry(frozen.x, coords, frozen, scope)
    with np.load(frozen.b_file("analysis/sample_density.npz")) as distances:
        keys = {"hellinger_original":"full_Hellinger","projection_2d":"fixed_2D","projection_3d":"fixed_3D"}
        for key, space in keys.items():
            for col,k in enumerate((10,30,50)):
                values = distances[key][:,col]
                aux = {} if key == "hellinger_original" else tail_agreement(distances["hellinger_original"][:,col], values)
                rows.append(dict(scope, metric="archived_full_population_kNN", space=space, k=k, n=len(values),
                                 rows_at_zero_radius=int(np.count_nonzero(values == 0)),
                                 rows_with_zero_neighbour=int(np.count_nonzero(distances[key+"_zeros"])),
                                 rows_with_crossing_tie=int(distances[key+"_crossing_ties"][:,col].sum()),
                                 **summarize(values), **aux))
    positions = frozen.draws["pooled_scale_1_480"]
    rows.extend(neighbourhood_witness(frozen.x, coords, positions, scope))
    rows.extend(independent_geometry(frozen.x, positions, frozen, scope))
    write_tsv(out / "geometry_density_summary.tsv", rows)
    write_tsv(out / "observed_endpoint_composition.tsv", read_tsv(frozen.b_file("analysis/endpoint_composition.tsv")))
