"""Align full-species factors and summarize paired reconstruction changes."""

from itertools import combinations, product
import json
import time
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import rel_entr
from scipy.stats import rankdata

from core import HERE, THRESHOLDS, focal_abundance, read_tsv, regions, rng_for, sha256, summarize, write_tsv
from mixtures import common_mixture
from models import dense_rows, fixed_nmf, hellinger
from run_primary import fit_id, fit_primary

RANKS = (3, 4, 5, 10)
RANK_STEPS = tuple(zip(RANKS[:-1], RANKS[1:]))
FAMILIES = ("nmf", "raw_fkm", "hellinger_fkm")
STRATA = ("Lc", "Li", "Gardnerella", "remainder")
SUFFICIENT_N = 3


def e03_settings():
    return json.loads((HERE.parent / "e03c/parameters.json").read_text())


def correlate(first, second):
    if len(first) < SUFFICIENT_N or np.ptp(first) <= 1e-15 or np.ptp(second) <= 1e-15:
        return None
    a, b = first - first.mean(), second - second.mean()
    return float(np.clip(a @ b / (np.linalg.norm(a)*np.linalg.norm(b)), -1., 1.))


def leading(basis, focal, names=None):
    col = int(np.argmax(basis))
    top = float(basis[col])
    if top <= 0 or np.count_nonzero(basis == top) != 1:
        return "ambiguous", "ambiguous", top
    lc, li, g = focal
    tag = "Lc" if col == lc else ("Li" if col == li else ("Gardnerella" if col in g else "other_species"))
    return tag, names[col] if names is not None else int(col), top


def match_components(first, second):
    """Match whole normalized bases and the same training-side weight witness."""
    initial, target = first["basis"], second["basis"]
    a, b = first["weights"], second["weights"]
    valid = (a.sum(axis=1) > 0) & (b.sum(axis=1) > 0)
    if not np.any(valid) or np.any(initial.sum(axis=1) <= 0) or np.any(target.sum(axis=1) <= 0):
        return None
    basis_d = cdist(hellinger(initial), hellinger(target))
    weights_d = cdist(a[valid].T, b[valid].T, metric="cityblock") / valid.sum()
    cost = .5*(basis_d+weights_d)
    low, high = linear_sum_assignment(cost)
    groups = {int(i): [int(j)] for i, j in zip(low, high, strict=True)}
    for j in sorted(set(range(len(b.T))) - set(high)):
        groups[int(cost[:,j].argmin())].append(j)
    return groups, cost


def counts_for_weights(a, b, valid, eps=1e-12):
    high_a, high_b = (a >= .5) & valid, (b >= .5) & valid
    high_union = int(np.sum(high_a | high_b))
    return {
        "high_n_left": int(high_a.sum()), "high_n_right": int(high_b.sum()),
        "high_n_overlap": int(np.sum(high_a & high_b)),
        "high_weight_jaccard": float(np.sum(high_a & high_b)/high_union) if high_union else None,
        "weight_mass_left": float(np.sum(a[valid])), "weight_mass_right": float(np.sum(b[valid])),
        "effective_n_left": float(a[valid].sum()**2/(a[valid]@a[valid])) if np.any(a[valid]) else 0.,
        "effective_n_right": float(b[valid].sum()**2/(b[valid]@b[valid])) if np.any(b[valid]) else 0.,
    }


def alignment_rows(fits, left, right, labels, focal, names, evaluation=None):
    metadata = dict(labels, rank_left=left, rank_right=right)
    if left not in fits or right not in fits:
        return [dict(metadata, status="missing_rank")]
    a, b = fits[left], fits[right]
    status = "converged_pair" if a["status"] == b["status"] == "converged" else "iteration_limit_or_degenerate_pair"
    metadata.update(left_status=a["status"], right_status=b["status"],
                    fit_left=a["fit_id"], fit_right=b["fit_id"], status=status)
    matches = match_components(a, b)
    if matches is None:
        return [dict(metadata, status="undefined_or_empty_basis")]
    groups, cost = matches
    w1, w2 = (a["weights"], b["weights"]) if evaluation is None else (evaluation[left]["weights"], evaluation[right]["weights"])
    valid = (w1.sum(axis=1) > 0.) & (w2.sum(axis=1) > 0.)
    tags1 = [leading(row, focal, names) for row in a["basis"]]
    tags2 = [leading(row, focal, names) for row in b["basis"]]
    rows = []
    for i, indices in groups.items():
        primary = indices[0]
        competitors = np.delete(cost[i], primary)
        margin = float(competitors.min() - cost[i, primary]) if len(competitors) else None
        tagged, species, abundance = tags1[i]
        reverse = sorted(set(range(cost.shape[0])) - {i})
        child_margins = [float(cost[reverse, child].min() - cost[i, child]) for child in indices[1:] if reverse]
        for method, subset in (("single", [primary]), ("composite", indices)):
            if method == "composite" and len(subset) < 2:
                continue
            mt = b["weights"][:, subset].sum(axis=0)
            basis2 = np.average(b["basis"][subset], axis=0, weights=mt) if mt.sum() else b["basis"][subset].mean(axis=0)
            tagged_other, species_other, abundance_other = leading(basis2, focal, names)
            x, y = w1[:, i], w2[:, subset].sum(axis=1)
            shared = dict(metadata, match_kind=method, left_component=i+1,
                          right_components=",".join(str(j+1) for j in subset), children=len(subset),
                          left_label=tagged, left_leading_species=species, left_leading_abundance=abundance,
                          left_label_unique=sum(each[0] == tagged for each in tags1) == 1,
                          right_label=tagged_other, right_leading_species=species_other,
                          right_label_unique=sum(each[0] == tagged_other for each in tags2) == 1,
                          right_leading_abundance=abundance_other,
                          right_child_labels=",".join(tags2[j][0] for j in subset),
                          primary_cost=cost[i,primary], primary_row_margin=margin,
                          additional_child_margin_min=min(child_margins, default=None),
                          ambiguous_primary=margin is not None and margin < .01,
                          ambiguous_additional_child=any(value < .01 for value in child_margins),
                          basis_hellinger=float(np.linalg.norm(hellinger(a["basis"][i]) - hellinger(basis2))),
                          n_evaluated=len(x), n_defined=int(np.sum(valid)), **counts_for_weights(x, y, valid))
            for weight_scope, relevant in (
                ("all_defined", valid),
                ("union_nonzero", valid & ((x > 1e-12) | (y > 1e-12))),
                ("both_nonzero", valid & (x > 1e-12) & (y > 1e-12)),
                ("high_weight_union", valid & ((x >= .5) | (y >= .5))),
            ):
                xsub, ysub = x[relevant], y[relevant]
                rows.append(dict(shared, weight_scope=weight_scope, n_weight_scope=len(xsub),
                                 pearson=correlate(xsub, ysub), spearman=correlate(rankdata(xsub), rankdata(ysub)),
                                 weight_mae=float(np.mean(abs(xsub-ysub))) if len(xsub) else None))
    return rows


def fkm_pairs(model, labels):
    centers, weights = model["centers"], model["weights"]
    tied = (np.abs(weights - weights.max(axis=1, keepdims=True)) <= 1e-12).sum(axis=1) > 1
    winners = np.bincount(weights[~tied].argmax(axis=1), minlength=len(centers))
    for i, j in combinations(range(len(centers)), 2):
        r = correlate(weights[:, i], weights[:, j])
        mae = float(np.mean(abs(weights[:,i]-weights[:,j])))
        yield dict(labels, left=i+1, right=j+1, n=len(weights), tied_winners=int(tied.sum()),
                   wins_left=int(winners[i]), wins_right=int(winners[j]),
                   center_native_distance=float(np.linalg.norm(centers[i]-centers[j])),
                   center_abundance_hellinger=float(np.linalg.norm(hellinger(model["basis"][i])-hellinger(model["basis"][j]))),
                   membership_pearson=r, membership_mae=mae,
                   near_duplicate=r is not None and r >= .99999 and mae <= 1e-4,
                   near_duplicate_loose=r is not None and r >= .9999 and mae <= 1e-3,
                   near_duplicate_strict=r is not None and r >= .999999 and mae <= 1e-5)


def residuals(matrix, coeff, basis):
    answers = np.full((matrix.shape[0], 3), np.nan)
    for start in range(0, len(coeff), 192):
        end = min(start + 192, len(coeff))
        raw = dense_rows(matrix, slice(start, end))
        prediction = coeff[start:end] @ basis
        total = prediction.sum(axis=1)
        good = total > 0
        if not np.any(good):
            continue
        result = answers[start:end]
        raw = raw[good]
        predicted = prediction[good] / total[good, None]
        result[good,0] = np.linalg.norm(raw-predicted, axis=1)
        result[good,1] = np.linalg.norm(hellinger(raw)-hellinger(predicted), axis=1)
        midpoint = .5*(raw+predicted)
        jsd = (rel_entr(raw,midpoint).sum(axis=1) + rel_entr(predicted,midpoint).sum(axis=1)) / (2*np.log(2.))
        result[good,2] = np.sqrt(np.maximum(jsd,0.))
    return answers


def region_comparison(matrix, fits, metadata, focal, step_pairs, thresholds, archived_mixture=None):
    residual_cache = {}
    for dimension, model in fits.items():
        if model["status"] != "converged":
            continue
        bases = model["basis"]
        if archived_mixture is None:
            common, _, info = common_mixture(matrix, bases)
            if info["simplex_unverified_rows"]:
                common = None
        else:
            common = archived_mixture[dimension]
        residual_cache["native_closed", dimension] = residuals(matrix, model["weights"], bases)
        if common is not None:
            residual_cache["common_simplex", dimension] = residuals(matrix, common, bases)
    for manner, (first, second), threshold in product(("native_closed", "common_simplex"), step_pairs, thresholds):
        tag = dict(metadata, reconstruction=manner, rank_left=first, rank_right=second, threshold=threshold)
        a, b = residual_cache.get((manner, first)), residual_cache.get((manner, second))
        if a is None or b is None:
            yield dict(tag, status="paired_converged_verified_fits_unavailable")
            continue
        improvement = a - b
        labels = regions(focal, threshold)
        for region in ("all", *STRATA):
            at = np.ones(len(labels), dtype=bool) if region == "all" else labels == region
            for j, metric in enumerate(("L2", "Hellinger", "sqrt_JSD")):
                values = improvement[at,j]
                values = values[np.isfinite(values)]
                net = float(np.sum(values))
                total = float(np.nansum(improvement[:,j]))
                gains = float(np.sum(np.maximum(values, 0.)))
                gains_total = float(np.nansum(np.maximum(improvement[:,j], 0.)))
                yield dict(tag, status="ok" if len(values) else "no_defined_profiles", region=region, metric=metric,
                           n_region=int(at.sum()), n_total=len(labels), n_improved=int(np.sum(values > 1e-12)),
                           n_worsened=int(np.sum(values < -1e-12)), net_sum=net,
                           net_contribution=net/total if abs(total) > 1e-12 else None,
                           positive_gain_share=gains/gains_total if gains_total > 0. else None, **summarize(values))


def best_fits(matrix, family, dimensions, metadata, starts, errors=None):
    settings = e03_settings()
    view = hellinger(matrix) if family == "hellinger_fkm" else matrix
    selected, records = {}, []
    m = None if family == "nmf" else 2.
    for k in dimensions:
        best_key = None
        for seed in starts:
            start = time.monotonic()
            name = fit_id(family, k, m, seed)
            info = dict(metadata, family=family, dimension=k, seed=seed, fit_id=name)
            try:
                fit, diag = fit_primary(matrix, view, family, k, m, seed, settings)
                if not all(np.isfinite(value).all() for value in fit.values()):
                    raise ValueError("model produced nonfinite output")
                info.update(diag)
                key = (diag["status"] != "converged", diag["objective"], seed)
                if best_key is None or key < best_key:
                    best_key = key
                    selected[k] = dict(fit, fit_id=name, status=diag["status"], objective=diag["objective"])
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                info.update(status="fit_error", exception=type(exc).__name__)
                if errors is not None:
                    with errors.open("a") as stream:
                        stream.write(f"{metadata} {name}\n{traceback.format_exc()}\n")
            info["fit_seconds"] = time.monotonic()-start
            records.append(info)
    return selected, records


def observed_models(frozen, out):
    settings = e03_settings()
    alignments, redundancies, dispositions, errors = [], [], [], []
    for family in FAMILIES:
        nmf = family == "nmf"
        by_seed = {seed: {} for seed in settings["seeds"]}
        winners = {}
        dimensions = range(2, 11) if nmf else range(1, 11)
        for k, m, seed in product(dimensions, [None] if nmf else settings["m_values"], settings["seeds"]):
            name = fit_id(family, k, m, seed)
            stem = f"{family}/fits/{name}"
            info = json.loads(frozen.model(stem + ".json").read_text())
            dispositions.append(dict(fit_id=name, family=family, dimension=k, m=m, seed=seed,
                                     status=info["status"], objective=info["objective"], iterations=info["iterations"]))
            with np.load(frozen.model(stem + ".npz")) as archive:
                keys = ("basis", "weights") if nmf else ("basis", "weights", "centers")
                fit = {key: archive[key] for key in keys}
            fit.update(fit_id=name, status=info["status"], objective=info["objective"])
            if np.any(~np.isfinite(fit["weights"])) or np.any(~np.isfinite(fit["basis"])):
                raise ValueError(f"nonfinite archived model {name}")
            if nmf:
                by_seed[seed][k] = fit
                key = (info["status"] != "converged", info["objective"], seed)
                if k not in winners or key < winners[k][0]:
                    winners[k] = (key, fit)
            else:
                redundancies.extend(fkm_pairs(fit, dict(scope="observed_full", fit_id=name, family=family, dimension=k,
                                                       m=m, seed=seed, status=info["status"])))
        if nmf:
            pairs = sorted(set((k,k+1) for k in range(2,10)) | set((3,k) for k in range(4,11)))
            for seed, fits in (*by_seed.items(), ("lowest_objective", {k: v[1] for k,v in winners.items()})):
                for left, right in pairs:
                    alignments.extend(alignment_rows(fits, left, right, dict(scope="observed_full", start=seed),
                                                      frozen.focal_columns, frozen.names))
            best = {k: winners[k][1] for k in RANKS}
            common = {k: np.load(frozen.model(f"reconstruction/simplex_weights/{fit['fit_id']}.npy"))
                      for k, fit in best.items() if fit["status"] == "converged"}
            errors.extend(region_comparison(frozen.x, best, dict(scope="observed_full", n=frozen.x.shape[0]),
                                            focal_abundance(frozen.x, frozen.focal_columns), RANK_STEPS, THRESHOLDS,
                                            archived_mixture=common))
    for name, table in (("nmf_rank_alignment.tsv", alignments), ("fkm_redundancy.tsv", redundancies),
                        ("observed_fit_disposition.tsv", dispositions), ("regional_reconstruction.tsv", errors)):
        write_tsv(out / name, table)


def observed_holdouts(frozen, out):
    """Reuse the C07 fitted bases and evaluate matches learned on the training side."""
    records, comparisons, errors = [], [], []
    upstream = recovered_holdouts(frozen)
    for index, cohort in enumerate(frozen.config["holdouts"]):
        train = frozen.splits[f"{cohort}_train"]
        test = frozen.splits[f"{cohort}_test"]
        rng = rng_for(frozen.config, 7, index)
        witness = rng.choice(train, min(len(train), 2000), replace=False)
        scope = dict(scope="independent_cohort_projection", cohort=cohort, train_n=len(train), test_n=len(test),
                     verified_subject_rows=int(np.count_nonzero(frozen.subjects[test] != "")))
        learned, projected = {}, {}
        for rank in RANKS:
            fit_test, receipt = upstream[cohort, rank]
            if not np.array_equal(fit_test["test_indexes"], test):
                raise ValueError(f"saved holdout order differs for {cohort}, rank {rank}")
            training, proof = fixed_nmf(frozen.x[witness], fit_test["raw_h"], e03_settings()["nmf"])
            training.update(fit_id=fit_test["fit_id"], status=fit_test["status"])
            learned[rank], projected[rank] = training, fit_test
            records.append(dict(scope, rank=rank, fit_id=fit_test["fit_id"], status=fit_test["status"],
                                objective=fit_test["objective"], reused_e03c=True, **receipt,
                                witness_n=len(witness), witness_projection_limited=proof["projection_limited"]))
        for left, right in (*RANK_STEPS,(3,10)):
            comparisons.extend(alignment_rows(learned, left, right, scope, frozen.focal_columns,
                                               frozen.names, evaluation=projected))
        errors.extend(region_comparison(frozen.x[test], projected, scope,
                                        focal_abundance(frozen.x[test], frozen.focal_columns),
                                        RANK_STEPS, THRESHOLDS,
                                        archived_mixture={k: model["common_weights"] for k,model in projected.items()}))
    write_tsv(out / "holdout_fit_disposition.tsv", records)
    write_tsv(out / "nmf_rank_alignment.tsv", comparisons)
    write_tsv(out / "regional_reconstruction.tsv", errors)


def recovered_holdouts(frozen):
    delivery = frozen.c_manifest["files"]["model_comparison.tsv"]
    # The delivery table concatenates full and supplemental results. Use the
    # signed combined table for selection and verify each chosen archived fit.
    final = frozen.c / "delivery-1039946/model_comparison.tsv"
    if sha256(final) != delivery["sha256"]:
        raise ValueError("E03-C delivered model selection table changed")
    records = [r for r in read_tsv(final) if r["scope"] == "cohort_holdout" and r["family"] == "nmf"]
    out = {}
    for cohort, rank in product(frozen.config["holdouts"], RANKS):
        choices = [r for r in records if r["cohort"] == cohort and int(r["dimension"]) == rank]
        best = min(choices, key=lambda r: (r["status"] != "converged", float(r["objective"]), int(r["seed"])))
        with np.load(frozen.model(f"stability/holdout_models/{best['fit_id']}.npz")) as archive:
            fit = {key: archive[key] for key in archive.files}
        fit.update(fit_id=best["fit_id"], status=best["status"], objective=float(best["objective"]))
        out[cohort,rank] = (fit, dict(projection_iterations=best["projection_iterations"],
                                     projection_limited=best["projection_limited"]))
    return out
