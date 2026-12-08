"""Static evidence figures and a self-contained, rotatable global view."""

from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import table
from ecology import FOCAL_PAIRS, MINIMUM_MASS, dominant_profiles
from rarefaction import three_axes
from render import PALETTE, TITLES, bounds, draw_interactive, draw_png, label


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def densities(axes, density, out):
    fig = plt.figure(figsize=(16, 4.8), layout="constrained")
    ax = fig.add_subplot(131)
    hexes = ax.hexbin(axes[:, 0], axes[:, 1], gridsize=46, mincnt=1, bins="log", cmap="viridis")
    fig.colorbar(hexes, ax=ax, label="Profiles per bin")
    ax.set(title="2D projected density", xlabel="Hellinger PC1", ylabel="Hellinger PC2")
    for index, name, title in ((132, "grid_3d", "3D projected density"),
                               (133, "hellinger_original", "Original-space 30th-neighbor distance")):
        ax = fig.add_subplot(index, projection="3d")
        values = np.log10(density[name]) if name.startswith("grid") else density[name][:, 1]
        artist = ax.scatter(*axes.T, c=values, s=2, alpha=.7, cmap="viridis" if name.startswith("grid") else "magma",
                            depthshade=False, linewidths=0)
        fig.colorbar(artist, ax=ax, shrink=.66, pad=.12,
                     label="Log10 projected density" if name.startswith("grid") else "Hellinger distance")
        ax.set_title(title, pad=10)
        ax.set_xlabel("PC1", labelpad=9)
        ax.set_ylabel("PC2", labelpad=11)
        ax.text2D(.94, .85, "PC3", ha="right", va="bottom", transform=ax.transAxes)
        ax.tick_params(labelsize=8, pad=1)
    save(fig, out / "density.png")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for j, (k, ax) in enumerate(zip((10, 30, 50), axes, strict=True)):
        for metric, name in (("hellinger_original", "Full Hellinger"), ("projection_2d", "2D"), ("projection_3d", "3D")):
            values = np.sort(density[metric][:, j])
            ax.plot(values, np.arange(1, len(values) + 1) / len(values), label=name, lw=1.7)
        ax.set(title=f"k = {k}", xlabel="Neighbor distance", ylabel="Cumulative share")
    axes[0].legend(frameon=False)
    save(fig, out / "neighbor_distance_ecdf.png")


def gradient_figures(values, out):
    fig, grid = plt.subplots(3, 4, figsize=(14, 9), layout="constrained")
    colors = ("#0d725b", "#5269be", "#bc6925")
    for i, ((left, right), axes) in enumerate(zip(FOCAL_PAIRS, grid, strict=True)):
        x, y = values[f"pair_{i}"].T
        combined = np.sort(x)
        axes[0].plot(combined, np.arange(1, len(x) + 1) / len(x), color="#285170")
        axes[0].set(title=f"{left}–{right}", xlabel="Combined abundance", ylabel="Cumulative share")
        for threshold, color in zip(MINIMUM_MASS, colors, strict=True):
            ratio = y[(x >= threshold) & np.isfinite(y)]
            axes[1].hist(ratio, bins=np.linspace(0, 1, 21), histtype="step", color=color, label=f"≥{threshold:.0%}")
            ratio.sort()
            axes[2].plot(ratio, np.arange(1, len(ratio) + 1) / max(1, len(ratio)), color=color)
        axes[1].set(xlabel=f"{right} share within pair", ylabel="Profiles")
        axes[2].set(xlabel=f"{right} share within pair", ylabel="Cumulative share")
        finite = np.isfinite(y)
        artist = axes[3].hexbin(x[finite], y[finite], mincnt=1, gridsize=32, bins="log", cmap="viridis", extent=(0, 1, 0, 1))
        axes[3].set(xlabel="Combined abundance", ylabel=f"{right} share within pair")
        fig.colorbar(artist, ax=axes[3], label="Profiles per bin")
    grid[0, 1].legend(frameon=False)
    save(fig, out / "composition_gradients.png")


def robustness_plot(rows, n, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained")
    for method in TITLES:
        selected = [r for r in rows if r["comparison"] == "pooled_rarefaction" and r["geometry"] == method]
        sizes = sorted({int(r["n"]) for r in selected})
        if not sizes:
            continue
        by_size = [[float(r["axis3_refit_spearman"]) for r in selected if int(r["n"]) == size] for size in sizes]
        axes[0].plot(sizes, [np.median(v) for v in by_size], marker="o", label=TITLES[method])
        axes[0].fill_between(sizes, list(map(min, by_size)), list(map(max, by_size)), alpha=.14)
    axes[0].set(xscale="log", xlabel="Profiles", ylabel="Fixed vs refitted distance rank")
    axes[0].legend(frameon=False)
    pooled = [r for r in rows if r["comparison"] == "pooled_rarefaction" and r["geometry"] == "hellinger"]
    for repeat in sorted({int(row["repeat"]) for row in pooled}):
        selected = sorted((row for row in pooled if int(row["repeat"]) == repeat), key=lambda row: int(row["n"]))
        axes[1].plot([int(r["n"]) for r in selected], [int(r["occupied_reference_cells"]) for r in selected], color="#0d725b", alpha=.55)
        axes[2].plot([int(r["n"]) for r in selected], [float(r["fixed_witness_median_k30"]) for r in selected], color="#5269be", alpha=.55)
    full = next(r for r in rows if r["comparison"] == "global_full" and r["geometry"] == "hellinger")
    axes[1].scatter(n, int(full["occupied_reference_cells"]), color="#162e2c", s=22)
    axes[2].scatter(n, float(full["fixed_witness_median_k30"]), color="#162e2c", s=22)
    axes[1].set(xscale="log", xlabel="Profiles", ylabel="Occupied fixed 3D cells")
    axes[2].set(xscale="log", xlabel="Profiles", ylabel="Witness median Hellinger 30th neighbor")
    save(fig, out / "replicated_rarefaction.png")


def figures(config, audit, geo, analysis, robustness, out):
    rows = table(audit / "admitted.tsv")
    names = (audit / "feature_universe.txt").read_text().splitlines()
    x = np.load(audit / "closed.npy", mmap_mode="r")
    dominant, dominance = dominant_profiles(x)
    coordinates = {}
    with np.load(geo / "coordinates.npz") as store:
        for key in store.files:
            coordinates[key] = three_axes(store[key])
    y = coordinates["hellinger"]
    with np.load(analysis / "sample_density.npz") as density, np.load(analysis / "gradient_plot_inputs.npz") as gradients:
        densities(y, density, out)
        gradient_figures(gradients, out)
        knots = np.unique(np.quantile(density["hellinger_original"][:, 1], [.1, .3, .7, .9]))
        rank = np.searchsorted(knots, density["hellinger_original"][:, 1], side="left")
    with np.load(analysis / "boundary_flags.npz") as flags:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        first = axes[0].scatter(*y[:, :2].T, c=dominance, cmap="viridis", s=3, linewidths=0)
        fig.colorbar(first, ax=axes[0], label="Maximum species fraction")
        axes[1].scatter(*y[:, :2].T, color="#c7cdca", s=3, linewidths=0)
        axes[1].scatter(*y[flags["envelope"], :2].T, color="#8746a2", s=3, linewidths=0)
        for ax, title in zip(axes, ("Species dominance", "Projected directional extremes"), strict=True):
            ax.set(title=title, xlabel="Hellinger PC1", ylabel="Hellinger PC2")
        save(fig, out / "candidate_boundaries.png")
    robustness_rows = table(robustness / "robustness_summary.tsv")
    robustness_plot(robustness_rows, len(rows), out)
    order = np.random.default_rng(config["seed"] + 7919).permutation(len(rows))
    reverse = np.argsort(order)
    sizes = (*config["sizes"], "all")
    groups = {
        "dominant_species": [names[i] if i >= 0 else "Exact dominance tie" for i in dominant],
        "cohort_id": [r["cohort"] for r in rows],
        "country": [r["country"] for r in rows],
        "local_density": [f"Hellinger k30 · bin {int(k) + 1}" for k in rank],
    }
    for method, points in coordinates.items():
        fields = [f"PCo {i}" if method == "sqrt_jsd" else f"PC {i}" for i in range(1, 4)]
        draw_png(out / f"{method}_rarefaction.png", method, points, fields, "dominant_species", groups, bounds(points), sizes, reverse)
    payload = {"methods": {}, "categories": {}, "rank": reverse.tolist(), "overlayCount": 0,
               "sizes": [{"value": str(n), "label": f"N = {n:,}", "count": n if n <= len(rows) else 0} for n in config["sizes"]]}
    payload["sizes"].append({"value": "all", "label": f"All eligible · {len(rows):,}", "count": len(rows)})
    titles = dict(dominant_species="Dominant species", cohort_id="Source cohort", country="Country", local_density="Original Hellinger density (low bin = closer)")
    for key, values in groups.items():
        keys = sorted(set(values))
        colors = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(keys)}
        if key == "local_density":
            colors = {v: matplotlib.colors.to_hex(plt.cm.viridis(i / max(1, len(keys)-1))) for i, v in enumerate(keys)}
        payload["categories"][key] = {"title": titles[key], "groups": values, "labels": {v: label(v) for v in keys}, "palette": colors}
    for method, points in coordinates.items():
        fields = [f"PCo {i}" if method == "sqrt_jsd" else f"PC {i}" for i in range(1, 4)]
        payload["methods"][method] = {"title": TITLES[method], "axes": fields, "bounds": bounds(points).tolist(),
                                       "xyz": points.round(8).tolist()}
    draw_interactive(out / "global_ecological_landscape_3d.html", payload)
