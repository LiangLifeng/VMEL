"""Signed mass in a fixed grid and composition of its contiguous differences."""

from itertools import combinations

import numpy as np
from scipy.ndimage import label


VIEWS = tuple(combinations(range(3), 2))


def grid_index(coords, bounds, bins):
    """Use the frozen E04 bounds. The last index accounts for all overflow."""
    lo, hi = bounds
    if np.any(lo >= hi):
        raise ValueError("grid axes must have nonzero width")
    inside = ((coords >= lo - 4e-13) & (coords <= hi + 4e-13)).all(axis=1)
    xyz = np.floor((coords[inside] - lo) * bins / (hi - lo)).astype(int)
    xyz = np.clip(xyz, 0, bins - 1)
    result = np.full(len(coords), bins**3, dtype=np.int32)
    result[inside] = np.ravel_multi_index(xyz.T, (bins,)*3)
    return result


def count_cells(indices, bins):
    return np.bincount(indices, minlength=bins**3+1)


def contrast(observed, null_counts, n, interval):
    mean = null_counts.mean(axis=0)
    low, high = np.quantile(null_counts, interval, axis=0)
    return mean, low, high, (observed - mean) * (100/n)


def signed_support(observed, expected, low, high, minimum):
    supported = np.maximum(observed, expected) >= minimum
    return np.where(supported & (observed > high), 1,
                    np.where(supported & (observed < low), -1, 0))


def connected_regions(sign, delta_pp, bins):
    """Six-face connectivity, ranked independently by the size of each signed mass."""
    labels = np.zeros(bins**3 + 1, dtype=np.int32)
    result = []
    for side, prefix in ((1, "E"), (-1, "D")):
        parts, number = label((sign[:-1] == side).reshape((bins,)*3))
        cells = [np.flatnonzero(parts.ravel() == part) for part in range(1, number+1)]
        ranked = sorted(cells, key=lambda ix: (-abs(delta_pp[ix].sum()), ix[0]))
        for order, indexes in enumerate(ranked, 1):
            index = len(result) + 1
            labels[indexes] = index
            result.append(dict(index=index, region=f"{prefix}{order:02d}", sign=side, cells=indexes))
    labels[-1] = len(result) + 1
    return result, labels


class CompositionMass:
    """Pool species mass and occurrences across draws, grouped directly from CSR slots."""

    def __init__(self, bins, p):
        self.abundance = np.zeros((bins**3 + 1, p), dtype=float)
        self.presence = np.zeros_like(self.abundance, dtype=np.uint32)

    def add(self, matrix, cells):
        assigned = np.repeat(cells, np.diff(matrix.indptr))
        flat = assigned.astype(np.int64) * matrix.shape[1] + matrix.indices
        np.add.at(self.abundance.ravel(), flat, matrix.data)
        np.add.at(self.presence.ravel(), flat, 1)

    def verify(self, counts):
        if not np.allclose(self.abundance.sum(axis=1), counts, rtol=2e-12, atol=1e-8):
            raise ValueError("pooled species mass does not reconstruct occupancy")


def focal_groups(vector, columns):
    lc, li, gardnerella = columns
    first = np.array([vector[lc], vector[li], vector[gardnerella].sum()])
    return np.append(first, vector.sum()-first.sum())


def project_counts(counts, bins, view):
    """Marginalize each draw before estimating the reference distribution."""
    axes = tuple(combinations(range(3), 2))
    if view not in axes:
        raise ValueError("expected two distinct ordered grid axes")
    omitted, = set(range(3)) - set(view)
    cubes = counts[..., :-1].reshape((*counts.shape[:-1], bins, bins, bins))
    return cubes.sum(axis=cubes.ndim-3+omitted)


def voxel_centres(bounds, bins, indexes):
    xyz = np.column_stack(np.unravel_index(indexes, (bins,)*3))
    return bounds[0] + (xyz+.5)*(bounds[1]-bounds[0])/bins


def scale_support(regions, delta, signs_by_grid, bins):
    """Compare the sign on each region's weighted cells with nested grids."""
    for region in regions:
        voxels = region["cells"]
        xyz = np.column_stack(np.unravel_index(voxels, (bins,)*3))
        weights = abs(delta[voxels])
        for size, sign in sorted(signs_by_grid.items()):
            if size < bins:
                parent = np.ravel_multi_index((xyz // (bins // size)).T, (size,)*3)
                matched = sign[parent] == region["sign"]
                value = float(np.average(matched, weights=weights))
            else:
                rate = size // bins
                subgrid = (sign[:-1].reshape((bins, rate)*3) == region["sign"]).mean(axis=(1,3,5))
                value = float(np.average(subgrid.ravel()[voxels], weights=weights))
            yield dict(region=region["region"], comparison=f"grid_{size}", value=value,
                       definition="mass-weighted sign share of parent/fine cells")
