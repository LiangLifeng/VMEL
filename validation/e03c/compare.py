"""Matched reconstruction, center alignment and concordance measures."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from models import hellinger


def alignment(reference, other):
    cost = cdist(hellinger(reference), hellinger(other))
    return linear_sum_assignment(cost), cost


def hard_labels(weights):
    labels = weights.argmax(axis=1)
    confidence = np.max(weights, axis=1)
    labels[np.sum(weights, axis=1) == 0] = -1
    ties = (abs(weights - confidence[:, None]) <= 1e-12).sum(axis=1) > 1
    return labels, ties


def common_silhouette(distances, labels):
    valid = labels >= 0
    count = len(np.unique(labels[valid]))
    if not 1 < count < valid.sum():
        return None
    return float(silhouette_score(distances[np.ix_(valid, valid)], labels[valid], metric="precomputed"))


def concordance(a, b):
    valid = (a >= 0) & (b >= 0)
    if not valid.any():
        return {"matched_n": 0, "ari": None, "nmi": None}
    return {"matched_n": int(valid.sum()), "ari": float(adjusted_rand_score(a[valid], b[valid])),
            "nmi": float(normalized_mutual_info_score(a[valid], b[valid]))}


def representation_agreement(reference_basis, other_basis, a, b):
    (ix, iy), cost = alignment(reference_basis, other_basis)
    first, _ = hard_labels(a)
    second, _ = hard_labels(b)
    scores = concordance(first, second)
    scores["matched_components"] = len(ix)
    scores["mean_matched_center_hellinger"] = float(np.mean(cost[ix, iy]))
    scores["max_matched_center_hellinger"] = float(np.max(cost[ix, iy]))
    valid = (first >= 0) & (second >= 0)
    paired = np.flatnonzero(valid)
    if not len(paired):
        return scores
    if a.shape[1] == b.shape[1]:
        scores["aligned_weight_mae"] = float(np.mean(abs(a[np.ix_(paired, ix)] - b[np.ix_(paired, iy)])))
        mapped = np.empty(len(iy), dtype=int)
        mapped[iy] = ix
        scores["aligned_winner_agreement"] = float(np.mean(first[valid] == mapped[second[valid]]))
    ref = a[paired]
    other = b[paired]
    triangle = np.triu_indices(len(ref), 1)
    if len(triangle[0]):
        pair_a = (ref @ ref.T)[triangle]
        pair_b = (other @ other.T)[triangle]
        if np.ptp(pair_a) > 1e-10 and np.ptp(pair_b) > 1e-10:
            scores["soft_pair_affinity_spearman"] = float(spearmanr(pair_a, pair_b).statistic)
    return scores
