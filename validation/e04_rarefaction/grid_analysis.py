"""Fixed-grid occupancy rarefaction and finite-population validation."""

from collections import defaultdict

import numpy as np
from scipy.stats import hypergeom

from core import summarize, write_tsv
from field import count_cells, grid_index
from geometry import fixed_grid
from sampling import sizes_for


def total_variation(p, q):
    return float(.5 * np.abs(p - q).sum())


def hit_probability(counts, n, population, support=1):
    counts = np.asarray(counts)
    values, inverse = np.unique(counts, return_inverse=True)
    result = hypergeom.sf(support - 1, population, values, n)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite hypergeometric coverage")
    return result[inverse]


def coverage(counts, weight, support):
    """Last cell is the overflow category, outside the geometry denominator."""
    reference = weight[:-1] > 0
    hit = counts >= support
    inside_mass = float(weight[:-1] @ hit[:-1])
    ceiling = weight[:-1].sum()
    return {
        f"voxel_{support}": np.mean(hit[:-1][reference]) if reference.any() else None,
        f"mass_{support}": inside_mass,
        f"mass_conditional_{support}": inside_mass / ceiling if ceiling else None,
        f"mass_including_OUTSIDE_{support}": inside_mass + weight[-1] * hit[-1],
    }


def strata_weights(cell, counts, endpoint, mixed, weight):
    frequencies = {"singleton": counts == 1, "2_to_4": (counts >= 2) & (counts < 5),
                   "5_to_9": (counts >= 5) & (counts < 10), "10_or_more": counts >= 10}
    terminal = np.bincount(cell[endpoint], minlength=len(counts)) * 2 > counts
    boundary = np.bincount(cell[mixed], minlength=len(counts)) * 2 > counts
    groups = dict(frequencies, dominant_endpoint=terminal, intermediate_mixture=boundary,
                  other_composition=~(terminal | boundary))
    results = {key: weight * included for key, included in groups.items()}
    for values in results.values():
        values[-1] = 0
    return results


def prefix_counts(cell, order, sizes, bins):
    counts = np.zeros(bins**3 + 1, dtype=np.int64)
    start = 0
    for n in sizes:
        counts += count_cells(cell[order[start:n]], bins)
        if counts.sum() != n:
            raise ValueError("incomplete grid denominator")
        yield n, counts
        start = n


def summary_rows(rows, expected, replicates, config):
    grouped = defaultdict(list)
    keys = ("pool", "reference", "grid", "n", "stratum")
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    results = []
    for group, draws in grouped.items():
        info = dict(zip(keys, group, strict=True))
        n = info["n"]
        metrics = [key for key in draws[0] if key.startswith(("voxel_", "mass_"))
                   and key not in ("mass_ceiling", "mass_reachable")]
        for metric in metrics:
            samples = [row[metric] for row in draws if row[metric] is not None]
            stat = summarize(samples)
            if not samples:
                results.append(dict(info, metric=metric, **stat, status="empty_reference_stratum",
                                    theory_status="not_applicable", theory_reason="no_defined_observations"))
                continue
            theory = expected.get((*group, metric))
            mc_se = float(np.std(samples, ddof=1) / np.sqrt(len(samples))) if len(samples) > 1 else 0.
            error = stat["mean"] - theory if theory is not None else None
            if theory is None:
                method = draws[0]["method"]
                reason = {"source_quota": "no_uniform_expectation_for_quota",
                          "frozen_49_witness": "fixed_witness_draws"}.get(method, "no_reference_expectation")
            else:
                reason = None
                tolerance = config["max_mc_se"] * mc_se + 2 / replicates
                if not abs(error) <= tolerance:
                    raise ValueError(f"coverage expectation differs: {info} {metric}, {error}, SE {mc_se}")
            targets = {f"fraction_ge_{int(100*t)}": np.mean(np.asarray(samples) >= t - 5e-14)
                       for t in config["coverage_targets"]}
            row = dict(info, metric=metric, **stat, **targets, theory_mean=theory,
                       monte_carlo_se=mc_se, theory_error=error, theory_status=
                       "not_applicable" if theory is None else "pass", theory_reason=reason, status="ok")
            scale = draws[0]["reference_voxels"] if metric.startswith("voxel") else 1.
            row["mean_covered_count_or_mass"] = stat["mean"] * scale
            row["reference_voxels"] = draws[0]["reference_voxels"]
            row["mass_ceiling"] = draws[0]["mass_ceiling"]
            row["mass_reachable"] = draws[0]["mass_reachable"]
            results.append(row)
    sequences = defaultdict(list)
    for row in results:
        if row["status"] == "ok":
            sequences[tuple(row[k] for k in ("pool", "reference", "grid", "stratum", "metric"))].append(row)
    for curve in sequences.values():
        curve.sort(key=lambda r: r["n"])
        for left, right in zip(curve[:-1], curve[1:], strict=True):
            change = right["mean_covered_count_or_mass"] - left["mean_covered_count_or_mass"]
            right["gain_per_1000"] = 1000 * change / (right["n"] - left["n"])
    return results


def coverage_thresholds(summary, config):
    groups = defaultdict(list)
    for row in summary:
        if row["metric"] in ("voxel_1", "mass_1", "voxel_5", "voxel_10"):
            keys = ("pool", "reference", "grid", "stratum", "metric")
            groups[tuple(row[key] for key in keys)].append(row)
    for group, curve in groups.items():
        curve = sorted(curve, key=lambda r: r["n"])
        valid = [r for r in curve if r["status"] == "ok"]
        for target in config["coverage_targets"]:
            column = f"fraction_ge_{int(100 * target)}"
            first = next((r for r in valid if r[column] >= config["repeat_target"]), None)
            median = next((r["n"] for r in valid if r["median"] >= target-5e-14), None)
            yield dict(zip(keys, group, strict=True), target=target, required_repeat_fraction=config["repeat_target"],
                       minimum_n=first["n"] if first else "not_reached", median_crossing=median or "not_reached",
                       attained_fraction=first[column] if first else None, max_evaluated_n=curve[-1]["n"],
                       max_n_median=valid[-1]["median"] if valid else None,
                       status="reached" if first else "empty_reference_stratum" if not valid else "not_reached")


def run_grid(frozen, out, pools, orders, levels, config, endpoint, focal, mixed):
    coords = frozen.real_coords["hellinger"][:, :3]
    bounds = np.stack((coords.min(axis=0), coords.max(axis=0)))
    details, density, expected, display = [], [], {}, []
    end_members = (focal >= .8).any(axis=1)
    mixtures = ~end_members & mixed
    _, cohort_id, counts_by_cohort = np.unique(frozen.cohorts, return_inverse=True, return_counts=True)
    equal_source = 1. / (len(counts_by_cohort) * counts_by_cohort[cohort_id])
    axes = {}
    for bins in config["grid_bins"]:
        cell = grid_index(coords, bounds, bins)
        axes[bins] = cell
        reference = count_cells(cell, bins)
        counts, outside = fixed_grid(coords, coords, bins)
        assert reference.sum() == len(coords) and np.array_equal(reference[:-1], counts)
        assert reference[-1] == outside.sum()
        pooled_weight = reference / reference.sum()
        denom = len(reference)
        global_strata = strata_weights(cell, reference, end_members, mixtures, pooled_weight)
        for pool in pools:
            name = pool.name
            reference_mask = pool.population
            draws = orders[name]
            sample_sizes = sizes_for(len(draws[0]), levels, endpoint)
            size = len(reference_mask)
            source = count_cells(cell[reference_mask], bins)
            own_weight = source / size
            own_name = "own_records"
            if name == "Q":
                own_weight = np.bincount(cell, weights=equal_source, minlength=denom)
                own_name = "own_equal_source_weight"
            references = {"global_records": pooled_weight, own_name: own_weight}
            strata = {"global_records": global_strata, own_name: strata_weights(
                cell[reference_mask], source, end_members[reference_mask], mixtures[reference_mask], own_weight)}
            # Strata use full conditional support in each reference, irrespective of source availability.
            analytic = name != "Q" and not pool.fixed_orders
            definitions = {ref: {"all": w, **(strata[ref] if name in ("G", "H", "O", "Q") else {})}
                           for ref, w in references.items()}
            for n in sample_sizes if analytic else ():
                probabilities = {k: hit_probability(source, n, size, k) for k in config["min_support"]}
                for ref, category in definitions.items():
                    for st, w in category.items():
                        ks = config["min_support"] if st == "all" else (1,)
                        for k in ks:
                            support = w[:-1] > 0
                            v = probabilities[k]
                            base = (name, ref, bins, n, st)
                            ceiling = w[:-1].sum()
                            inside = float(w[:-1] @ v[:-1])
                            expected[(*base, f"voxel_{k}")] = v[:-1][support].mean() if support.any() else None
                            expected[(*base, f"mass_{k}")] = inside
                            expected[(*base, f"mass_conditional_{k}")] = inside / ceiling if ceiling else None
                            expected[(*base, f"mass_including_OUTSIDE_{k}")] = inside + w[-1] * v[-1]
            for rep, order in enumerate(draws):
                previous = defaultdict(float)
                for n, counts in prefix_counts(cell, order, sample_sizes, bins):
                    for ref, category in definitions.items():
                        info = dict(pool=name, reference=ref, grid=bins, n=n, repeat=rep, method=pool.method)
                        prob = counts / n
                        tv = total_variation(prob, references[ref])
                        if not 0 <= tv <= 1 + 1e-12:
                            raise ValueError("invalid total variation")
                        density.append(dict(info, comparison="empirical_reference_includes_draw",
                                            metric="TV", value=tv, observed_OUTSIDE=counts[-1],
                                            reference_OUTSIDE=references[ref][-1]))
                        for st, w in category.items():
                            ks = config["min_support"] if st == "all" else (1,)
                            metrics = {key: value for k in ks for key, value in coverage(counts, w, k).items()}
                            for key, val in metrics.items():
                                tag = (ref, st, key)
                                if val is not None and val < previous[tag] - 1e-13:
                                    raise ValueError(f"nested coverage decreased: {info} {key}")
                                if val is not None:
                                    previous[tag] = val
                            if n == size and ref == own_name and st == "all" and not pool.fixed_orders:
                                assert metrics["voxel_1"] == 1 and np.isclose(metrics["mass_1"], w[:-1].sum())
                            details.append(dict(info, stratum=st, outside=int(counts[-1]),
                                                reference_voxels=int(np.count_nonzero(w[:-1])),
                                                mass_ceiling=float(w[:-1].sum()),
                                                mass_reachable=float(w[:-1][source[:-1] > 0].sum()), **metrics))
                    if (bins == config["primary_grid"] and name in ("G", "H", "O", "Q")
                            and rep == config["display_seed_repeat"] and
                            (n in config["display_sizes"] or n == size)):
                        observed = np.flatnonzero(reference[:-1] > 0)
                        stats = coverage(counts, pooled_weight, 1)
                        display.append(dict(pool=name, n=n, voxel=stats["voxel_1"], mass=stats["mass_1"],
                                            outside=int(counts[-1]), covered=(counts[observed] > 0).tolist()))
        print(f"Finished fixed-grid {bins}³ coverage and density", flush=True)
    summary = summary_rows(details, expected, config["repeats"] if endpoint else config["pilot_repeats"], config)
    write_tsv(out / "coverage_replicates.tsv", details)
    write_tsv(out / "coverage_summary.tsv", summary)
    comparisons = defaultdict(dict)
    for row in details:
        if row["pool"] in ("H","O") and row["reference"] == "global_records" and row["stratum"] == "all":
            comparisons[row["grid"], row["n"], row["repeat"]][row["pool"]] = row
    differences = defaultdict(list)
    for (bins, n, _), entry in comparisons.items():
        if len(entry) == 2:
            for metric in ("voxel_1","mass_1","voxel_5","voxel_10"):
                differences[bins, n, metric].append(entry["H"][metric] - entry["O"][metric])
    write_tsv(out / "equal_size_coverage_differences.tsv",
              (dict(grid=bins,n=n,metric=key,contrast="H_minus_O",**summarize(diff))
               for (bins,n,key),diff in differences.items()))
    return axes, density, list(coverage_thresholds(summary, config)), display
