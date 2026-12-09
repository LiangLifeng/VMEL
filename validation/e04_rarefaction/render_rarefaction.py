"""Render aggregate figures and build the self-contained landscape explorer."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import read_tsv
from field import voxel_centres

COLORS = {"G":"#243c5a", "H":"#b54e25", "O":"#007e78", "Q":"#7859a0"}
NAMES = {"G":"Global", "H":"In-house", "O":"Other sources", "Q":"Source-balanced draw"}


def theme(axes):
    for ax in np.ravel(axes):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#e6eaf0",linewidth=.65)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)


def scaled_n(ax, n_all):
    marks = [t for t in (100,250,698,2000,5000,10000,19689) if min(n_all) <= t <= max(n_all)]
    ax.set_xscale("log")
    ax.set_xticks(marks, [f"{t:,}" for t in marks])
    ax.set_xlabel("Sampled records (log scale)")


def line(ax, rows, label, color, factor=1, style="-", band=True):
    rows = sorted(rows, key=lambda row: int(row["n"]))
    if not rows:
        return []
    n = [int(row["n"]) for row in rows]
    y = [float(row["median"])*factor for row in rows]
    ax.plot(n,y,style,color=color,marker=".",markersize=3.5,linewidth=1.6,label=label)
    if band:
        ax.fill_between(n,[float(row["q025"])*factor for row in rows],
                        [float(row["q975"])*factor for row in rows],color=color,alpha=.13,linewidth=0)
    return n


def save(fig, out, name, footer):
    fig.text(.04,.016,footer,fontsize=8,color="#546377")
    fig.tight_layout(rect=(0,.048,1,1))
    fig.savefig(out/name,dpi=200,facecolor="white")
    plt.close(fig)


def landscape_figures(out, grid, display, region, pilot):
    tag = "Pilot · " if pilot else ""
    footer = f"{tag}Shaded ranges are descriptive sampling intervals (2.5–97.5% across repeats)."
    cov = read_tsv(out/"coverage_summary.tsv")
    fig,axes = plt.subplots(1,2,figsize=(10.7,4.15))
    for ax, metric, title in zip(axes,("voxel_1","mass_1"),("Observed voxels covered","Reference probability mass covered"),strict=True):
        all_n = []
        for key,color in COLORS.items():
            rows = [r for r in cov if r["pool"]==key and r["grid"]==str(grid) and r["reference"]=="global_records"
                    and r["stratum"]=="all" and r["metric"]==metric]
            all_n.extend(line(ax,rows,NAMES[key],color,100))
        scaled_n(ax,all_n)
        ax.set_title(title,loc="left",fontweight="bold")
        ax.set_ylabel("Global empirical reference (%)")
        ax.set_ylim(0,103)
    theme(axes)
    axes[0].legend(frameon=False,fontsize=8,loc="lower right")
    save(fig,out,"landscape_rarefaction.png",footer+f" Frozen {grid}³ Hellinger PCA grid.")

    rows = read_tsv(out/"fullspace_coverage.tsv")
    fig,axes = plt.subplots(1,3,figsize=(13.4,4.2))
    pool = lambda a,b,k,m: [r for r in rows if (r["query_domain"],r["training_pool"],r["k"],r["metric"])==(a,b,k,m)
                            and int(r["n"]) <= int(r["matched_train_capacity"])]
    for col,q in enumerate(("median","p90","p95","p99")):
        shown = line(axes[0],pool("G","G","1","distance_"+q),q,plt.cm.Blues(.44+.16*col))
    scaled_n(axes[0],shown)
    for ax, metric, title, factor in zip(axes[1:], ("distance_p95","coverage_ref95"),
                                        ("95th-percentile nearest distance","Coverage within a fixed radius"),(1,100),strict=True):
        n = []
        for query, train, style in (("H","H","-"),("H","O","--"),("O","O","-"),("O","H","--")):
            n.extend(line(ax,pool(query,train,"1",metric),f"{train} → {query}",COLORS[query],factor,style))
        scaled_n(ax,n)
        ax.set_title(title,loc="left",fontweight="bold")
    axes[0].set_title("Global fixed witness",loc="left",fontweight="bold")
    axes[0].set_ylabel("Hellinger distance")
    axes[1].set_ylabel("Hellinger distance")
    axes[2].set_ylabel("Query records within radius (%)")
    axes[0].legend(frameon=False,fontsize=8)
    axes[2].legend(frameon=False,fontsize=8)
    theme(axes)
    save(fig,out,"fullspace_representativeness.png",footer+" H = In-house. O = Other sources. Radii use training-only calibration.")

    density = read_tsv(out/"density_summary.tsv")
    residual = read_tsv(out/"residual_summary.tsv")
    fig,axes = plt.subplots(2,2,figsize=(11.2,7.8))
    for key, color in COLORS.items():
        d = [r for r in density if r["pool"]==key and r["reference"]=="global_records" and r["grid"]==str(grid)]
        a = line(axes[0,0],[r for r in d if r["metric"]=="TV"],NAMES[key],color)
        b = line(axes[0,1],[r for r in d if r["metric"]=="E01_mass"],NAMES[key],color,100)
        c = line(axes[1,0],[r for r in residual if r["pool"]==key and r["metric"]=="delta_L1_half_pp"
                            and r["reference"]==("own_equal_source_weight" if key=="Q" else "own_records")],NAMES[key],color)
        if a:
            scaled_n(axes[0,0],a)
        if b:
            scaled_n(axes[0,1],b)
        if c:
            scaled_n(axes[1,0],c)
    for query, train, style in (("H","H","-"),("H","O","--"),("O","O","-"),("O","H","--")):
        intervals = [r for r in density if r["pool"]==train and r["reference"]==query and r["metric"]=="TV"
                     and r["comparison"]=="equal_n_identity_disjoint_split"]
        times = line(axes[1,1],intervals,f"{train} → {query}",COLORS[query],style=style)
        if times:
            scaled_n(axes[1,1],times)
    for ax,title,y in zip(axes.ravel(),("Distribution vs Global","E01 observed probability mass",
                                       "Residual error vs own full field","Non-overlapping equal-size distributions"),
                         ("Total variation","Mass (%)","Half L1 (percentage points)","Total variation"),strict=True):
        ax.set_title(title,loc="left",fontweight="bold")
        ax.set_ylabel(y)
    axes[0,0].legend(frameon=False,fontsize=8)
    axes[1,1].legend(frameon=False,fontsize=8)
    theme(axes)
    save(fig,out,"density_residual_convergence.png",footer+" Residuals pair each draw with the same row indices in the full N2b archive.")

    cohort_fig(out,footer)
    centers = voxel_centres(region[0], grid, np.flatnonzero(np.bincount(region[4],minlength=grid**3+1)[:-1] > 0))
    payload = json.dumps(dict(points=centers.round(8).tolist(),draws=display,grid=grid),separators=(",", ":"),allow_nan=False)
    template = (Path(__file__).parent/"viewer.html").read_text()
    (out/"landscape_coverage_3d.html").write_text(template.replace("%%LANDSCAPE_DATA%%",payload))


def cohort_fig(out, footer):
    match = read_tsv(out/"cohort_size_matched.tsv")
    fig,axes = plt.subplots(1,2,figsize=(10.7,4.2))
    for ax,metric,ylabel in zip(axes,("E01_count","E01_delta_pp"),("Observed E01 records","E01 observed minus N2b (pp)"),strict=True):
        labels = []
        for i,cohort in enumerate(("PRJNA1219227","PRJEB74625","PRJEB37731")):
            selected = [r for r in match if r["cohort"]==cohort and r["metric"]==metric and r["comparator"] in ("H","O","G")
                        and r["status"]=="ok"]
            labels.append(cohort + "\n" + selected[0]["n"] + " records")
            obs = float(selected[0]["actual"])
            for row in selected:
                source = row["comparator"]
                offset = {"H":-.19,"O":0.,"G":.19}[source]
                lo,median,hi = (float(row[key]) for key in ("q025","median","q975"))
                ax.errorbar(i+offset,median,yerr=[[median-lo],[hi-median]],fmt="o",ms=4,elinewidth=1.5,
                            capsize=3,color=COLORS[source],label=NAMES[source]+" background" if i==0 else None)
            ax.scatter(i,obs,marker="D",color="#151b25",s=33,zorder=4,label="Observed cohort" if i==0 else None)
        ax.set_xticks(range(3),labels)
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False,fontsize=8)
    theme(axes)
    save(fig,out,"matched_cohort_comparison.png",footer+" Backgrounds remove the target and known connected records.")
