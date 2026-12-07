"""Deterministic counterexamples for the E00 protocol. No FKM or cohort fit."""
import itertools
import json
import math
import platform

import numpy as np

GRID = 4
TOL = 1e-10


def spectrum(distances):
    squared = distances**2
    centered = -0.5 * (
        squared - squared.mean(axis=0) - squared.mean(axis=1)[:, None] + squared.mean()
    )
    eigenvalues = np.linalg.eigvalsh(centered)
    positive = eigenvalues[eigenvalues > TOL]
    negative = eigenvalues[eigenvalues < -TOL]
    return {
        "positive_rank": len(positive),
        "negative_rank": len(negative),
        "min_eigenvalue": float(eigenvalues[0]),
        "positive_inertia_first_two_fraction": float(sum(positive[-2:]) / sum(positive)),
        "negative_inertia_fraction": float(-sum(negative) / sum(abs(eigenvalues))),
    }


def simplex(dim):
    # Integer compositions with equal point masses and no separate population labels.
    rows = np.array(
        [v for v in itertools.product(range(GRID + 1), repeat=dim) if sum(v) == GRID],
        dtype=float,
    ) / GRID
    delta = rows[:, None] - rows[None, :]
    roots = np.sqrt(rows)
    a = rows[:, None]
    b = rows[None, :]
    mixture = (a + b) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        jsd = 0.5 * np.sum(
            np.where(a > 0, a * np.log2(a / mixture), 0)
            + np.where(b > 0, b * np.log2(b / mixture), 0),
            axis=2,
        )
    Euclidean = spectrum(np.linalg.norm(delta, axis=2))
    assert len(rows) == math.comb(GRID + dim - 1, dim - 1)
    assert np.count_nonzero(np.max(rows, axis=1) == 1) == dim
    assert Euclidean["positive_rank"] == dim - 1 and Euclidean["negative_rank"] == 0
    assert np.max(abs(np.diag(jsd))) <= TOL
    return {
        "components": dim,
        "n": len(rows),
        "vertices": dim,
        "points_all_components_positive": int(np.count_nonzero(np.all(rows > 0, axis=1))),
        "euclidean": Euclidean,
        "hellinger": spectrum(np.linalg.norm(roots[:, None] - roots[None, :], axis=2) / math.sqrt(2)),
        "sqrt_jsd": spectrum(np.sqrt(jsd)),
        "jsd_as_dissimilarity": spectrum(jsd),
    }


def scores(sample, centers, m=2):
    squared = np.sum((sample - centers) ** 2, axis=1)
    assert np.all(squared > 0)
    weights = squared ** (-1 / (m - 1))
    return {
        "eas": float(1 - max(weights) / sum(weights)),
        "edvs": float(math.sqrt(min(squared))),
        "squared_distances": squared.tolist(),
    }


centers = np.array([[0.8, 0.1, 0.1], [0.4, 0.3, 0.3]])
same_a = scores(np.array([0.6, 0.2, 0.2]), centers)
same_b = scores(np.array([0.6, 0.4, 0.0]), centers)
off = np.array([0, 0, 1])
off_centers = np.array([[0.4, 0, 0.6], [0, 1, 0]])
off_grid = {str(m): scores(off, off_centers, m) for m in (1.5, 2, 2.5)}
assert math.isclose(same_a["eas"], same_b["eas"], abs_tol=TOL)
assert math.isclose(same_a["edvs"] ** 2, 0.06, abs_tol=TOL)
assert math.isclose(same_b["edvs"] ** 2, 0.14, abs_tol=TOL)
assert math.isclose(off_grid["2"]["eas"], 4 / 29, abs_tol=TOL)
assert math.isclose(off_grid["2"]["edvs"] ** 2, 0.32, abs_tol=TOL)

print(json.dumps({
    "runtime": {"python": platform.python_version(), "numpy": np.__version__},
    "design": {"lattice_denominator": GRID, "seed": None, "spectral_absolute_tol": TOL},
    "simplex": [simplex(dim) for dim in (2, 3, 4, 5)],
    "same_eas_different_distance": [same_a, same_b],
    "off_reference_fuzzifier_sensitivity": off_grid,
}, indent=2))
