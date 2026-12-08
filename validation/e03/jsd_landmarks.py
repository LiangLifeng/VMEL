"""Bounded exact and validated landmark PCoA for square-root JSD."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import spearmanr

from landscape import fit_pcoa


LOG2_SCALE = math.sqrt(math.log(2))
LANDMARK_SIZES = (256, 512, 768, 1024)
FIDELITY = {"distance_rank": 0.98, "mean_top10_overlap": 0.75, "relative_rmse": 0.12}


def fit(values, train, target, landmark_count, workers):
    """Train on the supplied rows and project requested rows in bounded blocks."""
    references = train
    if landmark_count and landmark_count < len(train):
        references = train[np.linspace(0, len(train) - 1, landmark_count, dtype=int)]
    baseline = values[references]
    training_distances = squareform(pdist(baseline, metric="jensenshannon")) / LOG2_SCALE
    if not np.isfinite(training_distances).all():
        raise ValueError("nonfinite exact square-root JSD training distances")
    original, project, diagnostics, means, loadings = fit_pcoa(training_distances)
    if loadings.shape[1] < 3:
        raise ValueError("square-root JSD reference has fewer than three positive axes")

    def project_block(indices):
        distances = cdist(values[indices], baseline, metric="jensenshannon") / LOG2_SCALE
        if not np.isfinite(distances).all():
            raise ValueError("nonfinite square-root JSD projection distances")
        return project(distances)

    blocks = (target[start:start + 256] for start in range(0, len(target), 256))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        coordinates = np.concatenate(list(executor.map(project_block, blocks)))
    reprojected = project_block(references)
    projection_error = float(np.max(abs(original - reprojected), initial=0))
    if projection_error > 1e-8:
        raise ValueError("square-root JSD reference reprojection mismatch")
    diagnostics.update(estimator="landmark_pcoa" if len(references) < len(train) else "exact_pcoa",
                       reference_rows=len(references), training_pool_rows=len(train),
                       cross_kernel_reference_max_abs_error=projection_error)
    return coordinates, diagnostics, references, means, loadings


def validate(values, witness, units, seed, workers, landmark_sizes=LANDMARK_SIZES):
    """Choose the smallest prespecified landmark count that matches exact geometry."""
    def rank(unit):
        return hashlib.sha256(f"{seed}\tjsd_witness\t{unit}".encode()).digest()

    unique = sorted({units[i] for i in witness}, key=rank)
    check_units = set(unique[:max(1, len(unique) // 5)])
    heldout = np.array([units[i] in check_units for i in witness])
    train = witness[~heldout]
    if len(train) <= landmark_sizes[0] or heldout.sum() < 12:
        return None, {"status": "insufficient_witness", "training_rows": len(train), "test_rows": int(heldout.sum())}
    exact, exact_fit, *_ = fit(values, train, witness, None, workers)
    exact_distances = pdist(exact[heldout])
    exact_neighbors = np.argsort(cdist(exact[heldout], exact[~heldout]), axis=1, kind="stable")[:, :10]
    origin = exact[~heldout].mean(axis=0)
    scale = np.sqrt(np.mean(np.sum((exact[heldout] - origin) ** 2, axis=1)))
    evaluations = []
    selected = None
    for count in landmark_sizes:
        if count >= len(train):
            break
        approximated, _, *_ = fit(values, train, witness, count, workers)
        center = approximated[~heldout].mean(axis=0)
        rotation, _ = orthogonal_procrustes(approximated[~heldout] - center, exact[~heldout] - origin)
        error = (approximated[heldout] - center) @ rotation + origin - exact[heldout]
        relative_rmse = float(np.sqrt(np.mean(np.sum(error ** 2, axis=1))) / scale)
        rho = float(spearmanr(exact_distances, pdist(approximated[heldout])).statistic)
        candidates = np.argsort(cdist(approximated[heldout], approximated[~heldout]), axis=1, kind="stable")[:, :10]
        overlap = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact_neighbors, candidates, strict=True)]))
        passed = rho >= FIDELITY["distance_rank"] and overlap >= FIDELITY["mean_top10_overlap"] and relative_rmse <= FIDELITY["relative_rmse"]
        evaluations.append({"landmarks": count, "distance_rank": rho, "mean_top10_overlap": overlap,
                            "relative_rmse": relative_rmse, "pass": bool(passed)})
        if passed:
            selected = count
            break
    return selected, {"status": "passed" if selected else "no_candidate_passed",
                      "training_rows": len(train), "test_rows": int(heldout.sum()), "test_units": len(check_units),
                      "thresholds": FIDELITY, "tested": evaluations, "chosen_landmarks": selected,
                      "exact_witness_negative_inertia": exact_fit["negative_absolute_inertia_fraction"]}
