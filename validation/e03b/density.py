"""Exact blocked k-neighbor distance with multiplicities and deterministic tie accounting."""

from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from common import quantile, write_tsv


K_VALUES = (10, 30, 50)


def squared_block(query, reference, reference_norm=None):
    reference_norm = np.einsum("ij,ij->i", reference, reference) if reference_norm is None else reference_norm
    query_norm = np.einsum("ij,ij->i", query, query)
    squared = query @ reference.T
    squared *= -2
    squared += reference_norm[None, :]
    squared += query_norm[:, None]
    # Compute very close pairs directly to avoid cancellation around zero.
    for i, row in enumerate(squared):
        small = np.flatnonzero(row <= 1e-12)
        if len(small):
            delta = reference[small] - query[i]
            row[small] = np.einsum("ij,ij->i", delta, delta)
    return squared


def neighbours(unique, multiplicity, ks=K_VALUES, block=192):
    if sum(multiplicity) <= max(ks):
        raise ValueError("insufficient observations for requested nearest-neighbor k")
    norm = np.einsum("ij,ij->i", unique, unique)
    result = np.empty((len(unique), len(ks)))
    tied = np.empty(result.shape, dtype=np.int32)
    crosses_cutoff = np.empty(result.shape, dtype=bool)
    zero = np.empty(len(unique), dtype=np.int32)
    count = min(max(ks) + 1, len(unique))
    for start in range(0, len(unique), block):
        indexes = np.arange(start, min(start + block, len(unique)))
        distances = squared_block(unique[indexes], unique, norm)
        own_row = np.arange(len(indexes))
        distances[own_row, indexes] = 0.
        nearest = np.argpartition(distances, count - 1, axis=1)[:, :count]
        selected = np.take_along_axis(distances, nearest, axis=1)
        sort = np.argsort(selected, axis=1, kind="stable")
        nearest = np.take_along_axis(nearest, sort, axis=1)
        sorted_distances = np.take_along_axis(selected, sort, axis=1)
        weights = multiplicity[nearest] - (nearest == indexes[:, None])
        cumulative = weights.cumsum(axis=1)
        zero[indexes] = (distances == 0.) @ multiplicity - 1
        for j, k in enumerate(ks):
            loc = np.argmax(cumulative >= k, axis=1)
            cutoff = sorted_distances[own_row, loc]
            tol = np.maximum(5e-15, cutoff * 1e-10)
            tied_at = (np.abs(distances - cutoff[:, None]) <= tol[:, None]) @ multiplicity
            tied_at -= cutoff <= tol
            below = (distances < (cutoff - tol)[:, None]) @ multiplicity - (cutoff > tol)
            tied[indexes, j] = tied_at
            crosses_cutoff[indexes, j] = (below < k) & (below + tied_at > k)
            result[indexes, j] = np.sqrt(cutoff)
    return result, zero, tied, crosses_cutoff


def histogram_counts(coordinates, bins):
    lo = coordinates.min(axis=0)
    span = np.maximum(coordinates.max(axis=0) - lo, 1e-12)
    unit = (coordinates - lo) / span
    cells = np.minimum((unit * bins).astype(int), bins - 1)
    flat = np.ravel_multi_index(cells.T, (bins,) * coordinates.shape[1])
    counts = np.bincount(flat, minlength=bins ** coordinates.shape[1])
    volume = float(np.prod(span / bins))
    return counts[flat] / (len(coordinates) * volume), counts, flat


def tail_agreement(baseline, scores):
    dense = baseline <= np.quantile(baseline, .1)
    sparse = baseline >= np.quantile(baseline, .9)
    high = scores <= np.quantile(scores, .1)
    low = scores >= np.quantile(scores, .9)
    rank_correlation = float(spearmanr(baseline, scores).statistic) if np.ptp(baseline) and np.ptp(scores) else None
    return dict(spearman=rank_correlation,
                dense_overlap=int(np.count_nonzero(dense & high)),
                sparse_overlap=int(np.count_nonzero(sparse & low)),
                dense_denominator=int(dense.sum()), sparse_denominator=int(sparse.sum()),
                compared_dense_count=int(high.sum()), compared_sparse_count=int(low.sum()))


def density(x, hellinger_scores, groups, out):
    unique, inverse, counts = (groups[k] for k in ("unique", "inverse", "counts"))
    original = np.sqrt(x[unique]) / np.sqrt(2.)
    spaces = {"hellinger_original": original, "projection_2d": hellinger_scores[unique, :2],
              "projection_3d": hellinger_scores[unique, :3]}
    result, stats = {}, []
    for name, values in spaces.items():
        distances, zeros, ties, crossing = neighbours(np.ascontiguousarray(values), counts)
        result[name] = distances[inverse]
        result[name + "_zeros"] = zeros[inverse]
        result[name + "_ties"] = ties[inverse]
        result[name + "_crossing_ties"] = crossing[inverse]
        for j, k in enumerate(K_VALUES):
            d = result[name][:, j]
            stats.append(dict(comparison="k_nearest", space=name, k=k, n=len(d),
                              q10=quantile(d, .1), median=quantile(d, .5), q90=quantile(d, .9),
                              zero_k_distance=int(np.count_nonzero(d == 0)),
                              any_zero_neighbour=int(np.count_nonzero(zeros[inverse])),
                              boundary_ties=int(np.count_nonzero(crossing[inverse, j]))))
        print(f"B03 finished exact k-neighbor distances in {name}", flush=True)
    for dimension, bins in ((2, 45), (3, 18)):
        d, grid, _ = histogram_counts(hellinger_scores[:, :dimension], bins)
        name = f"grid_{dimension}d"
        result[name] = d
        result[name + "_counts"] = grid
        stats.append(dict(comparison="equal_volume_histogram", space=name, n=len(d), k="",
                          q10=quantile(d, .1), median=quantile(d, .5), q90=quantile(d, .9),
                          occupied_cells=int(np.count_nonzero(grid)), grid_bins_per_axis=bins))
    for j, k in enumerate(K_VALUES):
        baseline = result["hellinger_original"][:, j]
        for name in ("projection_2d", "projection_3d", "grid_2d", "grid_3d"):
            scores = -result[name] if name.startswith("grid") else result[name][:, j]
            stats.append(dict(comparison="agreement_with_original", space=name, k=k, n=len(baseline),
                              **tail_agreement(baseline, scores)))
    for name in spaces:
        for first, second in combinations(range(len(K_VALUES)), 2):
            stats.append(dict(comparison="agreement_between_k", space=name, reference_k=K_VALUES[first],
                              k=K_VALUES[second], n=len(x), **tail_agreement(result[name][:, first], result[name][:, second])))
    write_tsv(out / "density_summary.tsv", stats)
    np.savez_compressed(out / "sample_density.npz", **result)
    return result
