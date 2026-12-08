#!/usr/bin/env python3
"""Render aligned rarefaction panels and a self-contained 3D view."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from plotly.offline import get_plotlyjs

from rarefaction import CATEGORIES, MISSING, SIZES, three_axes


TITLES = {"euclidean": "Euclidean", "hellinger": "Hellinger", "sqrt_jsd": "√JSD"}
COLOR_BY = dict(zip(CATEGORIES, ("Dominant species", "Existing NMF-CST", "HVMGC clinical annotation", "Cohort")))
PALETTE = ("#0d725b", "#5269be", "#bc6925", "#8746a2", "#285170", "#497f28", "#aa4374",
           "#867022", "#14969a", "#9c4540", "#375bbc", "#657857")


def label(text):
    return text.removeprefix("s__").replace("_", " ") if text else "Unknown"


def bounds(xy):
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = np.maximum((hi - lo) * 0.04, 0.015)
    return np.column_stack((lo - pad, hi + pad))


def draw_png(path, method, xy, fields, color_by, groups, ranges, sizes, rank):
    categories = np.array(groups[color_by])
    frame = rank >= 0
    overlay = ~frame if color_by in ("cohort_id", "clinical_phenotype") else np.zeros(len(rank), dtype=bool)
    frame_count = int(frame.sum())
    counts = Counter(categories[frame | overlay])
    common = [key for key, _ in counts.most_common(8) if key != "Unknown"]
    display = np.array([key if key in common or key == "Unknown" else "Other" for key in categories])
    palette = {key: PALETTE[i] for i, key in enumerate(common)}
    palette.update(Other="#63727c", Unknown="#9b9fa5")
    names = [key for key in ("Unknown", "Other", *reversed(common)) if key in display]
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 9.1), subplot_kw={"projection": "3d"})
    fig.patch.set_facecolor("#fafaf7")
    fig.text(0.055, 0.954, "Ecological landscape rarefaction", fontsize=25, color="#163a39", fontweight="bold")
    overlay_label = f"  /  Projected comparison n = {overlay.sum():,}" if overlay.any() else ""
    fig.text(0.055, 0.918, f"{TITLES[method]}  /  {COLOR_BY[color_by]}  /  Frozen reference{overlay_label}",
             fontsize=12, color="#485550")
    for ax, size in zip(axes.ravel(), sizes, strict=True):
        ax.set_facecolor("#fafaf7")
        title = f"N = {size:,}" if size != "all" else f"All landscape profiles · {frame_count:,}"
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#163a39")
        if size != "all" and size > frame_count:
            ax.set_axis_off()
            ax.text2D(0.16, 0.47, "Above the audited sample count", transform=ax.transAxes, color="#65716d")
            continue
        selected = frame if size == "all" else frame & (rank < size)
        for key in names:
            x, y, z = xy[selected & (display == key)].T
            ax.scatter(x, y, z, color=palette[key], s=7, linewidths=0, alpha=0.67, depthshade=False, rasterized=True)
            if overlay.any():
                x, y, z = xy[overlay & (display == key)].T
                ax.scatter(x, y, z, color=palette[key], s=8, marker="+", alpha=0.45, depthshade=False, rasterized=True)
        ax.set(xlim=ranges[0], ylim=ranges[1], zlim=ranges[2], xlabel=fields[0], ylabel=fields[1], zlabel=fields[2])
        ax.set_box_aspect(np.diff(ranges).ravel())
        ax.view_init(elev=23, azim=-63)
        ax.tick_params(labelsize=7, pad=0)
    handles = [Line2D([], [], marker="o", linestyle="None", markersize=6, color=palette[key], label=label(key))
               for key in reversed(names)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncols=min(5, len(handles)),
               frameon=False, fontsize=9)
    footer = "Point counts are for the landscape frame. Crosses are comparators projected into the frozen reference." if overlay.any() else "Panels share one fit and axis scale. Biological interpretation uses the original compositions."
    fig.text(0.055, 0.025, footer,
             fontsize=9, color="#485550")
    fig.subplots_adjust(left=0.035, right=0.975, top=0.88, bottom=0.16, hspace=0.16, wspace=0.04)
    fig.savefig(path, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_interactive(path, payload):
    payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    path.write_text("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ecological landscape rarefaction</title>
<style>
body{margin:0;background:#fafaf7;color:#163a39;font:15px system-ui,sans-serif}
header{max-width:1280px;margin:auto;padding:20px 22px 0}h1{margin:0 0 14px;font-size:clamp(22px,3vw,32px)}
nav{display:flex;flex-wrap:wrap;gap:8px 20px}select{margin-left:6px;font:inherit;padding:5px;color:#163a39}
#plot{margin:auto;width:min(100%,1320px);height:max(450px,76vh)}p{margin:9px 0;color:#485550}
</style>
<header><h1>Ecological landscape rarefaction</h1><nav>
<label>Distance<select id="metric"></select></label><label>Sample size<select id="size"></select></label>
<label>Color by<select id="color"></select></label><label id="overlay-control"><input id="overlay" type="checkbox">Show projected comparison</label>
</nav><p id="note" aria-live="polite"></p></header>
<div id="plot" aria-label="Rotatable ecological landscape in three dimensions"></div>
<script>""" + get_plotlyjs() + """</script>
<script type="application/json" id="landscapes">""" + payload_json + """</script>
<script>
const data = JSON.parse(document.getElementById('landscapes').textContent);
const metric = document.getElementById('metric'), size = document.getElementById('size'), color = document.getElementById('color');
const overlay = document.getElementById('overlay');
document.getElementById('overlay-control').hidden = !data.overlayCount;
for (const [id, m] of Object.entries(data.methods)) metric.add(new Option(m.title, id));
for (const n of data.sizes) size.add(new Option(n.label, n.value));
for (const [id, f] of Object.entries(data.categories)) color.add(new Option(f.title, id));
metric.value = 'hellinger'; size.value = 'all';
function render() {
    const method = data.methods[metric.value], field = data.categories[color.value];
    const level = data.sizes.find(x => x.value === size.value);
    const grouped = Object.create(null), projected = Object.create(null);
    for (let i = 0; i < data.rank.length; i++) {
        if (data.rank[i] < 0) {
            if (overlay.checked && level.count) (projected[field.groups[i]] ??= []).push(method.xyz[i]);
            continue;
        }
        if (data.rank[i] >= level.count) continue;
        (grouped[field.groups[i]] ??= []).push(method.xyz[i]);
    }
    const traces = Object.keys(grouped).sort((a,b) => grouped[b].length - grouped[a].length).map(name => {
        const coords = grouped[name];
        return {type:'scatter3d',mode:'markers',name:field.labels[name],
            x:coords.map(p=>p[0]),y:coords.map(p=>p[1]),z:coords.map(p=>p[2]),
            marker:{color:field.palette[name],size:3.1,opacity:.72},
            hovertemplate:'%{fullData.name}<br>%{x:.3f}, %{y:.3f}, %{z:.3f}<extra></extra>'};
    });
    for (const [name, coords] of Object.entries(projected)) traces.push({type:'scatter3d',mode:'markers',
        name:field.labels[name]+' · projected',x:coords.map(p=>p[0]),y:coords.map(p=>p[1]),z:coords.map(p=>p[2]),
        marker:{color:field.palette[name],symbol:'cross',size:3.7,opacity:.55},
        hovertemplate:'%{fullData.name}<br>%{x:.3f}, %{y:.3f}, %{z:.3f}<extra></extra>'});
    const comparison = overlay.checked && level.count ? ` + ${data.overlayCount.toLocaleString()} projected comparison` : '';
    document.getElementById('note').textContent = level.count === 0
        ? 'Above the audited sample count.' : `${level.count.toLocaleString()} landscape profiles${comparison} · drag to rotate · scroll to zoom`;
    const axes = [0,1,2].map(i => ({title:method.axes[i],range:method.bounds[i],autorange:false}));
    Plotly.react('plot',traces,{margin:{l:0,r:8,t:0,b:0},paper_bgcolor:'#fafaf7',uirevision:metric.value,
        scene:{xaxis:axes[0],yaxis:axes[1],zaxis:axes[2],aspectmode:'data'},legend:{x:1,y:1}},
        {responsive:true,displaylogo:false});
}
for (const item of [metric,size,color,overlay]) item.addEventListener('change',render);
render();
</script></html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    output = args.results / "figures"
    output.mkdir(exist_ok=False)
    with (args.results / "landscape_samples.tsv").open() as stream:
        samples = list(csv.DictReader(stream, delimiter="\t"))
    rank = np.array([int(row["nested_order"]) for row in samples])
    frame_count = int((rank >= 0).sum())
    groups = {f: [row[f] if row[f].strip().lower() not in MISSING else "Unknown" for row in samples] for f in CATEGORIES}
    sizes = (*SIZES, "all")
    levels = [{"value": str(n), "label": f"N = {n:,}", "count": n if n <= frame_count else 0} for n in SIZES]
    levels.append({"value": "all", "label": f"All landscape profiles · {frame_count:,}", "count": frame_count})
    payload = {"methods": {}, "categories": {}, "sizes": levels, "rank": rank.tolist(),
               "overlayCount": len(samples) - frame_count}
    for field, values in groups.items():
        keys = [x for x, _ in Counter(values).most_common()]
        palette = {key: PALETTE[i % len(PALETTE)] for i, key in enumerate(keys)}
        palette["Unknown"] = "#9b9fa5"
        payload["categories"][field] = {"title": COLOR_BY[field], "groups": values,
                                         "labels": {key: label(key) for key in keys}, "palette": palette}
    with np.load(args.results / "coordinates.npz") as coordinates:
        for method, title in TITLES.items():
            if method not in coordinates:
                continue
            xy = three_axes(coordinates[method])
            fields = [f"PCo {i}" if method == "sqrt_jsd" else f"PC {i}" for i in range(1, 4)]
            ranges = bounds(xy)
            payload["methods"][method] = {"title": title, "axes": fields, "xyz": xy.round(8).tolist(), "bounds": ranges.tolist()}
            for category in CATEGORIES:
                draw_png(output / f"{method}_{category}.png", method, xy, fields, category, groups, ranges, sizes, rank)
    draw_interactive(output / "ecological_landscape_3d.html", payload)


if __name__ == "__main__":
    main()
