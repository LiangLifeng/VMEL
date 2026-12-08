"""PAM BUILD and exact swap deltas on bounded square-root JSD matrices."""

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform

from models import dense_rows


def distance_matrix(x, indexes):
    values = dense_rows(x, indexes)
    distances = squareform(pdist(values, metric="jensenshannon")) / np.sqrt(np.log(2.))
    if not np.isfinite(distances).all():
        raise ValueError("nonfinite square-root JSD witness distances")
    return distances


def project_distances(x, medoids, batch=256):
    """Project all profiles to the fixed catalog rows named as medoids."""
    prototypes = dense_rows(x, medoids)
    output = np.empty((x.shape[0], len(medoids)), dtype=float)
    for start in range(0, x.shape[0], batch):
        block = dense_rows(x, slice(start, start + batch))
        output[start:start + len(block)] = cdist(block, prototypes, "jensenshannon") / np.sqrt(np.log(2.))
    if not np.isfinite(output).all():
        raise ValueError("nonfinite square-root JSD projection")
    return output


def build_order(distance, largest_k):
    centers = [int(np.argmin(distance.sum(axis=0)))]
    best = distance[:, centers[0]]
    for _ in range(1, largest_k):
        cost = np.minimum(best[:, None], distance).sum(axis=0)
        cost[centers] = np.inf
        winner = int(np.argmin(cost))
        centers.append(winner)
        best = np.minimum(best, distance[:, winner])
    return np.array(centers, dtype=int)


def swap_delta(distance, centers):
    current = distance[:, centers]
    owner = current.argmin(axis=1)
    nearest = current[np.arange(len(current)), owner]
    second = (np.partition(current, 1, axis=1)[:, 1] if len(centers) > 1 else np.full(len(current), np.inf))
    candidates = np.flatnonzero(~np.isin(np.arange(len(distance)), centers))
    trial = distance[:, candidates]
    without_swap = np.minimum(nearest[:, None], trial)
    delta = np.broadcast_to((without_swap - nearest[:, None]).sum(axis=0),
                            (len(centers), len(candidates))).copy()
    for position in range(len(centers)):
        replaced = owner == position
        delta[position] += (np.minimum(second[replaced, None], trial[replaced]) - without_swap[replaced]).sum(axis=0)
    return candidates, delta


def improve(distance, initial, max_swaps=100):
    medoids = initial.copy()
    trace = [float(distance[:, medoids].min(axis=1).sum())]
    if len(medoids) == len(distance):
        return medoids, trace, "converged"
    for _ in range(max_swaps):
        trials, delta = swap_delta(distance, medoids)
        old, new = np.unravel_index(np.argmin(delta), delta.shape)
        if delta[old, new] >= -1e-12 * max(1., trace[-1]):
            return medoids, trace, "converged"
        medoids[old] = trials[new]
        current = float(distance[:, medoids].min(axis=1).sum())
        if current > trace[-1] + 1e-10:
            raise ValueError("PAM exact swap increased the objective")
        trace.append(current)
    return medoids, trace, "swap_limit"


def pam_grid(distance, ks):
    if max(ks) > len(distance):
        raise ValueError("PAM dimension exceeds its candidate subset")
    initial = build_order(distance, max(ks))
    return {k: improve(distance, initial[:k]) for k in ks}
