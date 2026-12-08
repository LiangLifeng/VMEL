"""Common simplex-constrained least squares in original abundance coordinates."""

import numpy as np

from models import reconstruction


def simplex_coefficients(cross, gram, tol=1e-8, max_sweeps=96):
    """Batched primal active-set quadratic optimization on the simplex."""
    n, k = cross.shape
    if gram.shape != (k, k) or not 1 <= k <= 10:
        raise ValueError("expected a Gram matrix for one to ten basis rows")
    if k == 1:
        return np.ones((n, 1)), np.zeros(n), 0

    codes = 1 << np.arange(k)
    vertex = np.argmax(cross - np.diag(gram) / 2, axis=1)
    weights = np.eye(k)[vertex]
    faces = codes[vertex]
    pending = np.ones(n, dtype=bool)
    inverse_by_face = {}
    ridge = 1e-12 * max(float(np.max(np.diag(gram))), 1e-12)

    for sweep in range(1, max_sweeps + 1):
        remaining = np.flatnonzero(pending)
        if not len(remaining):
            break
        current_faces = faces[remaining].copy()
        for face in np.unique(current_faces):
            rows = remaining[current_faces == face]
            support = np.flatnonzero(face & codes)
            if face not in inverse_by_face:
                size = len(support)
                kkt = np.ones((size + 1, size + 1))
                kkt[:-1, :-1] = gram[np.ix_(support, support)] + ridge * np.eye(size)
                kkt[-1, -1] = 0.
                inverse_by_face[face] = np.linalg.inv(kkt)[:, :-1]
            inverse = inverse_by_face[face]
            optimum = cross[np.ix_(rows, support)] @ inverse[:-1] + inverse[-1]
            infeasible = (optimum < -1e-11).any(axis=1)
            if infeasible.any():
                blocked = rows[infeasible]
                old = weights[np.ix_(blocked, support)]
                direction = optimum[infeasible] - old
                ratios = np.divide(-old, direction, out=np.full_like(old, np.inf), where=direction < 0)
                blocker = ratios.argmin(axis=1)
                step = ratios[np.arange(len(blocked)), blocker]
                updated = np.maximum(0., old + step[:, None] * direction)
                updated[np.arange(len(blocked)), blocker] = 0.
                weights[np.ix_(blocked, support)] = updated
                faces[blocked] = face ^ codes[support[blocker]]
            feasible = rows[~infeasible]
            if not len(feasible):
                continue
            fitted = np.maximum(0., optimum[~infeasible])
            fitted /= fitted.sum(axis=1, keepdims=True)
            weights[np.ix_(feasible, support)] = fitted
            fitted_full = weights[feasible]
            gradient = fitted_full @ gram - cross[feasible]
            gradient -= np.sum(fitted_full * gradient, axis=1, keepdims=True)
            positive = fitted_full > 1e-11
            faces[feasible] = positive @ codes
            inactive = np.where(positive, np.inf, gradient)
            entering = inactive.argmin(axis=1)
            add = inactive[np.arange(len(feasible)), entering] < -tol
            faces[feasible[add]] |= codes[entering[add]]
            pending[feasible[~add]] = False

    gradient = weights @ gram - cross
    gradient -= np.sum(weights * gradient, axis=1, keepdims=True)
    residual = np.max(np.where(weights > 1e-10, abs(gradient), np.maximum(0., -gradient)), axis=1)
    return weights, residual, min(sweep, max_sweeps)


def common_mixture(x, basis):
    valid = np.flatnonzero(basis.sum(axis=1) > 0)
    if not len(valid):
        raise ValueError("no positive composition basis rows for common reconstruction")
    view = basis[valid]
    if float(np.max(abs(view.sum(axis=1) - 1.))) > 1e-9:
        raise ValueError("common reconstruction requires closed basis rows")
    cross = x @ view.T
    coeff, residual, sweeps = simplex_coefficients(cross, view @ view.T)
    weights = np.zeros((x.shape[0], len(basis)))
    weights[:, valid] = coeff
    if np.max(abs(weights.sum(axis=1) - 1.)) > 1e-9 or np.min(weights) < 0:
        raise ValueError("simplex optimizer produced infeasible coefficients")
    error = reconstruction(x, coeff, view, cross=cross)
    return weights, error, {
        "valid_basis_components": len(valid), "simplex_sweeps": sweeps,
        "simplex_max_kkt_residual": float(residual.max()),
        "simplex_unverified_rows": int(np.sum(residual > 1e-7)),
    }


def error_summary(sse, p, mass):
    return {"sse": float(sse.sum()), "rmse_per_feature": float(np.sqrt(sse.mean() / p)),
            "median_profile_l2": float(np.median(np.sqrt(sse))),
            "q95_profile_l2": float(np.quantile(np.sqrt(sse), .95)),
            "mean_absolute_mass_error": float(abs(mass - 1.).mean())}


def paired_reconstruction(x, model, family):
    basis = model["basis"]
    native_w = model["raw_w"] if family == "nmf" else model["weights"]
    native_basis = model["raw_h"] if family == "nmf" else basis
    original = reconstruction(x, native_w, native_basis)
    weights, common, diagnostic = common_mixture(x, basis)
    output = {
        "native": error_summary(original, x.shape[1], native_w @ native_basis.sum(axis=1)),
        "common": error_summary(common, x.shape[1], weights @ basis.sum(axis=1)),
    }
    return weights, output, diagnostic
