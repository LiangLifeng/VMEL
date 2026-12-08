"""B04 composition gradients and B05 continuous-boundary witnesses."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import xlogy

from common import quantile, read_crosswalk, write_tsv


LC = "s__Lactobacillus_crispatus"
LI = "s__Lactobacillus_iners"
FOCAL_PAIRS = (("Lc", "Li"), ("Lc", "Gardnerella"), ("Li", "Gardnerella"))
MINIMUM_MASS = (.60, .80, .90)


def dominant_profiles(x):
    maxima = x.max(axis=1)
    dominant = x.argmax(axis=1)
    tie = np.count_nonzero(x == maxima[:, None], axis=1) > 1
    return np.where(tie, -1, dominant), maxima


def gradients(x, names, crosswalk, out):
    name_index = {name: i for i, name in enumerate(names)}
    gardnerella = [name_index[key] for key, value in crosswalk.items() if value == "Gardnerella"]
    if len(gardnerella) != 21:
        raise ValueError("E03-B requires the reviewed 21-feature Gardnerella lineage")
    abundance = {"Lc": x[:, name_index[LC]], "Li": x[:, name_index[LI]], "Gardnerella": x[:, gardnerella].sum(axis=1)}
    dominant, _ = dominant_profiles(x)
    outside = set(range(len(names))) - {name_index[LC], name_index[LI], *gardnerella}
    counts = Counter(i for i in dominant if i in outside)
    extra = sorted(counts, key=lambda i: (-counts[i], names[i]))[:5]
    for i in extra:
        abundance[names[i]] = x[:, i]
    inventory = list(FOCAL_PAIRS) + [(first, second) for first, second in combinations(abundance, 2)
                                    if (first, second) not in FOCAL_PAIRS]
    summary, detailed = [], {}
    for n, (left, right) in enumerate(inventory):
        combined = abundance[left] + abundance[right]
        ratio = np.divide(abundance[right], combined, out=np.full(len(x), np.nan), where=combined > 0)
        key = f"pair_{n}"
        detailed[key] = np.column_stack((combined, ratio))
        shared = dict(pair=key, left=left, right=right, definition="focal" if n < 3 else "additional_dominant_species",
                      profiles=len(x), zero_mass=int(np.count_nonzero(combined == 0)))
        abundance_bins, _ = np.histogram(combined, bins=np.linspace(0., 1.000000000001, 41))
        for i, count in enumerate(abundance_bins):
            summary.append(dict(shared, kind="sum_histogram", minimum_combined="", lo=i / 40,
                                hi=(i + 1) / 40, count=int(count), denominator=len(x)))
        for threshold in (0., *MINIMUM_MASS):
            chosen = ratio[(combined >= threshold) & np.isfinite(ratio)]
            histogram, _ = np.histogram(chosen, np.linspace(0., 1., 21))
            for i, count in enumerate(histogram):
                summary.append(dict(shared, kind="ratio_histogram", minimum_combined=threshold, lo=i / 20,
                                    hi=(i + 1) / 20, count=int(count), denominator=len(chosen)))
            summary.append(dict(shared, kind="central_20_to_80", minimum_combined=threshold, lo=.2, hi=.8,
                                count=int(np.count_nonzero((chosen >= .2) & (chosen < .8))), denominator=len(chosen)))
    write_tsv(out / "ecological_gradient.tsv", summary)
    np.savez_compressed(out / "gradient_plot_inputs.npz", **detailed)
    return dominant


def boundary_regions(x, scores, names, rows, densities, dominant, out):
    # Deterministic nearly uniform sphere directions, including both ends of the leading PCA axes.
    i = np.arange(96)
    z = 1 - 2 * (i + .5) / len(i)
    angle = np.pi * (3. - np.sqrt(5.)) * i
    radius = np.sqrt(1. - z * z)
    directions = np.vstack((np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z)), np.eye(3), -np.eye(3)))
    projected = scores[:, :3] @ directions.T
    envelope = (projected >= np.quantile(projected, .99, axis=0)).any(axis=1)
    dominance = x.max(axis=1)
    shannon = -xlogy(x, x).sum(axis=1)
    dense = densities["hellinger_original"][:, 1]
    results = []
    populations = {"all_profiles": np.ones(len(x), dtype=bool), "projection_envelope": envelope,
                   "envelope_below_80pct_dominance": envelope & (dominance < .8), "inside_envelope": ~envelope}
    for index in np.unique(dominant[(dominant >= 0) & (dominance >= .8)]):
        strong = (dominant == index) & (dominance >= .8)
        candidate = strong & envelope
        if np.count_nonzero(candidate) >= 10:
            populations[f"end_{names[index]}"] = candidate
    cohort = np.asarray([r["cohort"] for r in rows])
    for region, match in populations.items():
        n = int(match.sum())
        if not n:
            results.append(dict(region=region, facet="status", label="no_profiles", n=0, value=""))
            continue
        for descriptor, values in (("Shannon_natural_log", shannon), ("dominance", dominance), ("original_Hellinger_k30", dense)):
            for rank, q in (("q25", .25), ("median", .5), ("q75", .75)):
                results.append(dict(region=region, facet=descriptor, label=rank, n=n, value=quantile(values[match], q)))
        for key, count in Counter(dominant[match]).most_common(8):
            results.append(dict(region=region, facet="dominant_count", label=names[key] if key >= 0 else "exact_tie", n=n, value=count))
        means = x[match].mean(axis=0)
        for at in np.argsort(-means, kind="stable")[:10]:
            results.append(dict(region=region, facet="top_mean_composition", label=names[at], n=n, value=float(means[at]),
                                nonzero=int(np.count_nonzero(x[match, at]))))
        if region.startswith("end_"):
            focal = region.removeprefix("end_")
            others = [at for at in np.argsort(-means, kind="stable") if names[at] != focal and means[at] > 0]
            for at in others[:10]:
                count = int(np.count_nonzero(x[match, at]))
                results.append(dict(region=region, facet="cooccurring_species", label=names[at], n=n,
                                    value=count / n, nonzero=count, mean_abundance=float(means[at])))
        for label, count in Counter(cohort[match]).most_common():
            results.append(dict(region=region, facet="cohort_count", label=label, n=n, value=count))
    write_tsv(out / "endpoint_composition.tsv", results)
    np.savez_compressed(out / "boundary_flags.npz", envelope=envelope, shannon=shannon, dominance=dominance)


def characterize(config, audit, geo, output):
    from density import density
    from common import table

    x = np.load(audit / "closed.npy", mmap_mode="r")
    names = (audit / "feature_universe.txt").read_text().splitlines()
    rows = table(audit / "admitted.tsv")
    crosswalk = read_crosswalk(Path(config["gardnerella"]), names)
    with np.load(audit / "composition_groups.npz") as groups, np.load(geo / "coordinates.npz") as coordinates:
        y = coordinates["hellinger"]
        distances = density(x, y, groups, output)
    dominant = gradients(x, names, crosswalk, output)
    boundary_regions(x, y, names, rows, distances, dominant, output)
