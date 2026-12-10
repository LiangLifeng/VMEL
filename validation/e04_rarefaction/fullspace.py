"""Fixed-witness exact Hellinger radii with bounded sparse distance blocks."""

from collections import defaultdict

import numpy as np

from core import rng_for, summarize, write_tsv
from sampling import drop_related, sizes_for


def sqrt_profiles(matrix):
    transformed = matrix.copy()
    transformed.data = np.sqrt(matrix.data)
    return transformed


def distance_squared(points, queries, training):
    if not len(queries) or not len(training):
        return np.empty((len(queries), len(training)))
    a, b = points[queries], points[training]
    bounds = (a @ b.T).toarray()
    result = 1. - bounds
    if (result < -5e-13).any() or (result > 1. + 5e-13).any():
        raise ValueError("Hellinger product is inconsistent with closed compositions")
    # Direct subtraction near cancellation preserves exact zeros and tiny positive distances.
    i, j = np.nonzero(result <= 5e-13)
    for row in np.unique(i):
        matches = j[i == row]
        diff = b[matches] - a[np.full(len(matches), row)]
        result[row, matches] = np.asarray(diff.multiply(diff).sum(axis=1)).ravel() / 2
    return result


def prefix_radii(d2, order, sizes, ks):
    """Retain exact top-k distances while exposing only requested prefixes."""
    n_query = d2.shape[0]
    radii = np.full((len(sizes), n_query, len(ks)), np.nan)
    best = np.empty((n_query, 0))
    left = 0
    for j, size in enumerate(sizes):
        block = d2[:, order[left:size]]
        width = min(size, max(ks))
        candidates = np.concatenate((best, block), axis=1) if left else block
        ranked = [k-1 for k in ks if k <= width]
        if width-1 not in ranked:
            ranked.append(width-1)
        best = np.partition(candidates, ranked, axis=1)[:, :width]
        for col, k in enumerate(ks):
            if size >= k:
                radii[j, :, col] = np.sqrt(best[:, k-1])
        left = size
    return radii


def evaluate(points, queries, pool, orders, sizes, ks, block):
    positions = np.searchsorted(pool, np.asarray(orders))
    if not np.array_equal(pool[positions], orders):
        raise ValueError("training orders leave their source pool")
    radii = np.empty((len(orders), len(sizes), len(queries), len(ks)))
    for start in range(0, len(queries), block):
        stop = min(len(queries), start + block)
        d2 = distance_squared(points, queries[start:stop], pool)
        for rep, order in enumerate(positions):
            radii[rep, :, start:stop] = prefix_radii(d2, order, sizes, ks)
    if np.any(np.diff(radii[..., 0], axis=1) > 5e-14):
        raise ValueError("nearest-neighbour radius increased in a nested draw")
    return radii


def calibrate(points, within, identity, config, arm):
    rng = rng_for(config, 31, arm)
    chosen = rng.permutation(within)
    count = min(config["calibration_query_size"], len(chosen) // 3)
    query = chosen[:count]
    disjoint = drop_related(chosen, query, identity)
    anchors = disjoint[:config["calibration_anchors"]]
    if not len(query) or not len(anchors):
        raise ValueError("insufficient independent training-side calibration")
    parts = []
    for start in range(0, len(query), config["query_block"]):
        d2 = distance_squared(points, query[start:start+config["query_block"]], anchors)
        parts.append(np.sqrt(d2.min(axis=1)))
    return np.quantile(np.concatenate(parts), config["calibration_quantiles"]), query, anchors


def reduce_radii(name, train, rng_n, ks, radii, cutoffs, ecdf, metadata):
    values = []
    cuts = np.linspace(0., 1., 101)
    for rep, run in enumerate(radii):
        for n, at_size in zip(rng_n, run, strict=True):
            for j, k in enumerate(ks):
                distances = at_size[:, j]
                info = dict(query_domain=name, training_pool=train, n=n, k=k, repeat=rep, **metadata)
                if not np.isfinite(distances).all():
                    values.append(dict(info, status="insufficient_train_n"))
                    continue
                med, q90, q95, q99 = np.quantile(distances, [.5, .9, .95, .99])
                values.append(dict(info, status="ok", distance_median=med, distance_p90=q90,
                                   distance_p95=q95, distance_p99=q99, zero_fraction=np.mean(distances == 0.),
                                   radius_ref90=cutoffs[0], radius_ref95=cutoffs[1],
                                   coverage_ref90=np.mean(distances <= cutoffs[0]),
                                   coverage_ref95=np.mean(distances <= cutoffs[1])))
                if k == 1:
                    ecdf.setdefault((name, train, n), []).append(
                        np.searchsorted(np.sort(distances), cuts, side="right") / len(distances))
    return values


def fullspace_summary(rows, config):
    fields = ["distance_median", "distance_p90", "distance_p95", "distance_p99", "zero_fraction",
              "coverage_ref90", "coverage_ref95"]
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            groups[row["query_domain"], row["training_pool"], row["k"], row["n"]].append(row)
    summaries = []
    for key, values in groups.items():
        name, train, k, n = key
        for metric in fields:
            column = np.array([v[metric] for v in values])
            target = {f"fraction_ge_{int(100*t)}": np.mean(column >= t) for t in config["coverage_targets"]}
            summaries.append(dict(query_domain=name, training_pool=train, n=n, k=k, metric=metric,
                                  fixed_query_n=values[0]["fixed_query_n"],
                                  matched_train_capacity=values[0]["matched_train_capacity"],
                                  radius_ref90=values[0]["radius_ref90"], radius_ref95=values[0]["radius_ref95"],
                                  **summarize(column), **(target if metric.startswith("coverage") else {})))
    return summaries


def fullspace_thresholds(summaries, config):
    groups = defaultdict(list)
    for row in summaries:
        if row["k"] == 1 and row["metric"].startswith("coverage"):
            groups[row["query_domain"], row["training_pool"], row["metric"]].append(row)
    for (query, train, metric), values in groups.items():
        ceiling = values[0]["matched_train_capacity"]
        curve = sorted((r for r in values if r["n"] <= ceiling), key=lambda r: r["n"])
        for target in config["coverage_targets"]:
            fraction = f"fraction_ge_{int(100*target)}"
            first = next((r for r in curve if r[fraction] >= config["repeat_target"]), None)
            median = next((r for r in curve if r["median"] >= target), None)
            yield dict(pool=train, reference="fixed_query:" + query, grid="full_Hellinger", stratum="all",
                       metric=metric, target=target, required_repeat_fraction=config["repeat_target"],
                       minimum_n=first["n"] if first else "not_reached",
                       median_crossing=median["n"] if median else "not_reached",
                       attained_fraction=first[fraction] if first else None, max_evaluated_n=curve[-1]["n"],
                       max_n_median=curve[-1]["median"], status="reached" if first else "not_reached")


def run_fullspace(frozen, out, pools, levels, config, identity, exact_identity, pilot):
    points = sqrt_profiles(frozen.x)
    n_query = config["pilot_query_size"] if pilot else config["query_size"]
    reps = config["pilot_repeats"] if pilot else config["fullspace_repeats"]
    inventory = {pool.name: pool.population for pool in pools}
    plan = {"G": ("G",), "O": ("O", "H"), "H": ("H", "O"),
            "G_exact_unique": ("G_exact_unique",), "G_one_visit": ("G_one_visit",)}
    rows, ecdf, designs, stored, query_comparisons = [], {}, [], {}, []
    pdense = frozen.x[:48].toarray()
    direct = np.sqrt(pdense / 2.)
    truth = np.square(direct[:, None] - direct[None, :]).sum(axis=-1)
    distance_error = float(np.max(np.abs(distance_squared(points, np.arange(48), np.arange(48)) - truth)))
    if distance_error > 5e-13:
        raise ValueError("sparse Hellinger validation against direct norm failed")
    for arm, (query_domain, donors) in enumerate(plan.items()):
        components = exact_identity if query_domain == "G_exact_unique" else identity
        query = rng_for(config, 30, arm).permutation(inventory[query_domain])[:n_query]
        domains = {name: drop_related(inventory[name], query, components) for name in donors}
        same = domains[query_domain]
        cutoffs, calibration, anchors = calibrate(points, same, components, config, arm)
        stored[query_domain + "/query"] = query
        stored[query_domain + "/calibration_queries"] = calibration
        stored[query_domain + "/calibration_anchors"] = anchors
        common_capacity = min(len(domain) for domain in domains.values())
        common = sizes_for(common_capacity, levels, not pilot)
        for side, (name, pool) in enumerate(domains.items()):
            assert not len(np.intersect1d(components[pool], components[query]))
            orders = [rng_for(config, 32, arm, side, rep).permutation(pool) for rep in range(reps)]
            sizes = sorted(set(common) | set(sizes_for(len(pool), levels, not pilot)))
            stored[query_domain + "/" + name + "/train_orders"] = np.asarray(orders)
            stored[query_domain + "/" + name + "/sizes"] = np.array(sizes)
            metadata = dict(fixed_query_n=len(query), train_capacity=len(pool), matched_train_capacity=common_capacity,
                            calibration_n=len(calibration), calibration_anchor_n=len(anchors),
                            split_policy="identity_and_exact_composition" if components is exact_identity else "known_identity")
            radii = evaluate(points, query, pool, orders, sizes, config["fullspace_k"], config["query_block"])
            rows.extend(reduce_radii(query_domain, name, sizes, config["fullspace_k"], radii, cutoffs, ecdf, metadata))
            designs.append(dict(query_domain=query_domain, training_pool=name, **metadata,
                                radius_ref90=cutoffs[0], radius_ref95=cutoffs[1]))
            query_comparisons.append((query_domain, name, query, pool, common))
            print(f"Finished {name} → {query_domain} Hellinger, {reps} repeats", flush=True)
    summaries = fullspace_summary(rows, config)
    write_tsv(out / "fullspace_replicates.tsv", rows)
    write_tsv(out / "fullspace_coverage.tsv", summaries)
    write_tsv(out / "fullspace_split_summary.tsv", designs)
    write_tsv(out / "fullspace_self_coverage.tsv",
              [dict(query_domain="G", training_pool="G", n=frozen.x.shape[0], k=1, zero_fraction=1.0,
                    status="descriptive_identical_rows_in_query_and_training")])
    cdf = []
    for (name, train, n), values in ecdf.items():
        low, median, high = np.quantile(values, [.025, .5, .975], axis=0)
        cdf.extend(dict(query_domain=name, training_pool=train, n=n, distance=d, cdf_median=m, cdf_q025=l, cdf_q975=h)
                   for d, l, m, h in zip(np.linspace(0, 1, 101), low, median, high, strict=True))
    write_tsv(out / "fullspace_distance_ecdf.tsv", cdf)
    contrasts = defaultdict(dict)
    for row in rows:
        if row["query_domain"] in ("H", "O") and row["n"] <= row["matched_train_capacity"] and row["status"] == "ok":
            key = tuple(row[k] for k in ("query_domain", "n", "k", "repeat"))
            contrasts[key][row["training_pool"]] = row
    matched = defaultdict(list)
    for (query, n, k, _), pair in contrasts.items():
        if len(pair) == 2:
            cross = "H" if query == "O" else "O"
            for metric in ("distance_median", "distance_p95", "coverage_ref90", "coverage_ref95"):
                matched[query, n, k, metric].append(pair[cross][metric] - pair[query][metric])
    write_tsv(out / "fullspace_matched_contrasts.tsv",
              (dict(query_domain=query, n=n, k=k, metric=metric, contrast="cross_minus_within",
                    **summarize(values)) for (query,n,k,metric),values in matched.items()))
    np.savez_compressed(out / "fullspace_indices.npz", **stored)
    return list(fullspace_thresholds(summaries, config)), query_comparisons, distance_error
