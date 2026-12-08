"""Species-space FKM and unregularized Frobenius NMF for E03-C."""

import warnings

import numpy as np
from scipy.sparse import issparse
from scipy.spatial.distance import pdist
from sklearn.decomposition import NMF, non_negative_factorization
from sklearn.exceptions import ConvergenceWarning


def row_norm2(x):
    if issparse(x):
        return np.asarray(x.multiply(x).sum(axis=1)).ravel()
    return np.einsum("ij,ij->i", x, x)


def dense_rows(x, indices):
    rows = x[indices]
    return rows.toarray() if issparse(rows) else rows


def squared_distances(x, centers, norm=None):
    norm = row_norm2(x) if norm is None else norm
    d2 = -2.0 * (x @ centers.T)
    d2 += norm[:, None]
    d2 += row_norm2(centers)
    # Repair cancellation at coincident or nearly coincident points in bounded blocks.
    rows, columns = np.where(d2 <= 1e-12)
    for start in range(0, len(rows), 512):
        ii, jj = rows[start:start + 512], columns[start:start + 512]
        delta = dense_rows(x, ii) - centers[jj]
        d2[ii, jj] = row_norm2(delta)
    return d2


def fixed_membership(d2, m):
    if not np.isfinite(m) or m <= 1:
        raise ValueError("membership fuzzifier must exceed one")
    zero = d2 == 0
    counts = zero.sum(axis=1)
    u = np.zeros_like(d2)
    exact = counts > 0
    u[exact] = zero[exact] / counts[exact, None]
    logs = np.log(d2[~exact])
    logits = (logs.min(axis=1, keepdims=True) - logs) / (m - 1)
    shifted = np.exp(logits)
    u[~exact] = shifted / shifted.sum(axis=1, keepdims=True)
    return u


def hellinger(x):
    if issparse(x):
        transformed = x.copy()
        transformed.data = np.sqrt(transformed.data / 2.0)
        return transformed
    return np.sqrt(x / 2.0)


def initialized_centers(x, k, rng, norms):
    available = np.ones(x.shape[0], dtype=bool)
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    distance = np.full(x.shape[0], np.inf)
    index = rng.integers(x.shape[0])
    for center in range(k):
        centers[center] = dense_rows(x, [index])[0]
        available[index] = False
        if center + 1 == k:
            break
        distance = np.minimum(distance, squared_distances(x, centers[center:center + 1], norms)[:, 0])
        distance[~available] = 0.0
        mass = distance.sum()
        index = rng.choice(x.shape[0], p=distance / mass) if mass else rng.choice(np.flatnonzero(available))
    return centers


def fixed_fkm(x, centers, m):
    d2 = squared_distances(x, centers)
    u = fixed_membership(d2, m)
    return u, d2


def component_diagnostics(basis, weights, informative=None):
    k = len(basis)
    nonzero = weights.sum(axis=1) > 0 if informative is None else informative
    hard = weights.argmax(axis=1)
    winners = np.bincount(hard[nonzero], minlength=k)
    pairs = pdist(basis)
    flags = []
    if np.any(winners == 0):
        flags.append("component_without_hard_winner")
    if len(pairs) and pairs.min() <= 1e-6:
        flags.append("near_coincident_components")
    if np.any(basis.sum(axis=1) == 0):
        flags.append("zero_basis_component")
    if not nonzero.all():
        flags.append("rows_with_undefined_normalized_weights")
    return {
        "degeneracy": flags, "hard_winner_counts": winners.tolist(),
        "soft_component_mass": weights.sum(axis=0).tolist(),
        "min_component_distance": float(pairs.min()) if len(pairs) else None,
        "undefined_weight_rows": int((~nonzero).sum()),
    }


def fit_fkm(x, k, m, seed, settings):
    """Minimize sum(u**m * squared distance) in the supplied space."""
    n = x.shape[0]
    if not 1 <= k <= n:
        raise ValueError("K must be between 1 and the number of training profiles")
    norms = row_norm2(x)
    centers = (np.asarray(x.mean(axis=0)).reshape(1, -1) if k == 1 else
               initialized_centers(x, k, np.random.default_rng(seed), norms))
    d2 = squared_distances(x, centers, norms)
    u = fixed_membership(d2, m)
    powers = u ** m
    trace = [float(np.sum(powers * d2))]
    shift = 0.0
    status = "single_center" if k == 1 else "iteration_limit"
    if k > 1:
        for iteration in range(1, settings["max_iter"] + 1):
            mass = powers.sum(axis=0)
            next_centers = np.divide((x.T @ powers).T, mass[:, None], out=centers.copy(), where=mass[:, None] > 0)
            shift = float(np.max(np.sqrt(row_norm2(next_centers - centers))))
            centers = next_centers
            d2 = squared_distances(x, centers, norms)
            u = fixed_membership(d2, m)
            powers = u ** m
            current = float(np.sum(powers * d2))
            previous = trace[-1]
            trace.append(current)
            if current > previous + 2e-10 * max(1., previous):
                status = "objective_increase"
                break
            if (abs(previous - current) <= settings["objective_tol"] * max(1., previous)
                    and shift <= settings["center_tol"]):
                status = "converged"
                break
    diagnostic = dict(status=status, iterations=len(trace) - 1, objective=trace[-1],
                      terminal_center_shift=shift, max_membership_row_sum_error=float(abs(u.sum(axis=1)-1.).max()),
                      exact_center_match_rows=int(np.sum(np.any(d2 == 0, axis=1))),
                      **component_diagnostics(centers, u))
    return {"centers": centers, "weights": u, "objective_trace": np.array(trace)}, diagnostic


def composition_centers(centers, geometry):
    mapped = centers ** 2 if geometry == "hellinger_fkm" else centers
    mass = mapped.sum(axis=1)
    if np.any(mass <= 0):
        raise ValueError("cannot map an empty FKM center to the composition simplex")
    return mapped / mass[:, None]


def nmf_scale(w, h):
    scale = h.sum(axis=1)
    basis = np.divide(h, scale[:, None], out=np.zeros_like(h), where=scale[:, None] > 0)
    rescaled = w * scale
    totals = rescaled.sum(axis=1)
    weights = np.divide(rescaled, totals[:, None], out=np.zeros_like(w), where=totals[:, None] > 0)
    return basis, rescaled, weights


def verify_nmf_scale(w, h, rescaled, basis, detail=False):
    """Check factor products, and reconstruct all rows in bounded blocks when requested."""
    if not np.allclose(rescaled, w * h.sum(axis=1), rtol=1e-13, atol=1e-14):
        raise ValueError("NMF coefficient rescaling failed")
    if not np.allclose(basis * h.sum(axis=1)[:, None], h, rtol=1e-13, atol=1e-14):
        raise ValueError("NMF basis rescaling failed")
    rows = w.shape[0]
    indexes = np.arange(rows) if detail else np.unique(np.linspace(0, rows - 1, min(192, rows), dtype=int))
    maximum = 0.0
    for start in range(0, len(indexes), 256):
        at = indexes[start:start + 256]
        native = w[at] @ h
        reconstructed = rescaled[at] @ basis
        maximum = max(maximum, float(np.max(abs(native - reconstructed))))
    if maximum > 1e-11:
        raise ValueError("NMF normalization changed the native reconstruction")
    return maximum, len(indexes)


def fit_nmf(x, rank, seed, settings, check_all=False):
    solver = NMF(n_components=rank, init="random", solver="cd", beta_loss="frobenius",
                 max_iter=settings["max_iter"], tol=settings["tol"], random_state=seed,
                 alpha_W=0.0, alpha_H=0.0, l1_ratio=0.0, shuffle=False)
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always", ConvergenceWarning)
        w = solver.fit_transform(x)
    h = solver.components_
    basis, rescaled, weights = nmf_scale(w, h)
    discrepancy, witness_size = verify_nmf_scale(w, h, rescaled, basis, detail=check_all)
    records = [str(item.message) for item in found]
    limited = any(issubclass(item.category, ConvergenceWarning) for item in found)
    diagnostic = dict(status="iteration_limit" if limited else "converged", iterations=int(solver.n_iter_),
                      objective=float(solver.reconstruction_err_ ** 2), warnings=records,
                      reconstruction_rescale_max_abs_error=discrepancy, reconstruction_rescale_rows=witness_size,
                      **component_diagnostics(basis, weights))
    return {"raw_w": w, "raw_h": h, "basis": basis, "rescaled_w": rescaled, "weights": weights}, diagnostic


def fixed_nmf(x, h, settings):
    frozen = h.copy()
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always", ConvergenceWarning)
        w, observed, iterations = non_negative_factorization(
            x, H=frozen, n_components=len(h), init="custom", update_H=False, solver="cd", beta_loss="frobenius",
            max_iter=settings["max_iter"], tol=settings["tol"], alpha_W=0.0, alpha_H=0.0, l1_ratio=0.0,
            random_state=0, shuffle=False)
    if not np.array_equal(observed, h) or not np.array_equal(frozen, h):
        raise ValueError("NMF fixed projection changed its reference basis")
    basis, rescaled, weights = nmf_scale(w, h)
    return {"raw_w": w, "basis": basis, "rescaled_w": rescaled, "weights": weights}, {
        "projection_iterations": int(iterations),
        "projection_limited": any(issubclass(item.category, ConvergenceWarning) for item in found),
    }


def reconstruction(x, coefficients, basis, cross=None, norms=None):
    gram = basis @ basis.T
    cross = x @ basis.T if cross is None else cross
    norms = row_norm2(x) if norms is None else norms
    sse = norms - 2 * np.einsum("ij,ij->i", coefficients, cross)
    sse += np.einsum("ij,ij->i", coefficients @ gram, coefficients)
    if np.min(sse, initial=0.) < -1e-10:
        raise ValueError("negative reconstruction SSE beyond roundoff")
    return np.maximum(0., sse)
