"""Render the three aggregate source comparison figures."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from context import MAIN, read_tsv
from render_rarefaction import COLORS, line, save, scaled_n, theme

LABELS = {"H":"In-house", "O":"Other sources", "Q":"Other sources · balanced"}
FOOT = "Shaded ranges are 2.5–97.5% descriptive intervals across repeated draws."


def render(out):
    grid=read_tsv(out/"source_rarefaction_summary.tsv")
    fig,axes=plt.subplots(1,2,figsize=(9.7,4.1))
    for ax,metric,title in zip(axes,("voxel_1","mass_1"),("Observed voxel coverage","Reference probability mass"),strict=True):
        for group,label in LABELS.items():
            shown=[r for r in grid if r["scheme"]=="records" and r["source"]==group and r["grid"]==str(MAIN)
                   and r["reference"]=="strict_train_reference" and r["metric"]==metric]
            n=line(ax,shown,label,COLORS[group],100)
        scaled_n(ax,n)
        ticks=list(ax.get_xticks())
        if n[-1] not in ticks:
            ticks.append(n[-1])
            ax.set_xticks(ticks,[f"{tick:,.0f}" for tick in ticks])
        ax.set_ylim(0,103)
        ax.set_title(title,loc="left",fontweight="bold")
        ax.set_ylabel("Strict training reference covered (%)")
    axes[0].legend(frameon=False,fontsize=8)
    theme(axes)
    save(fig,out,"source_equal_n_rarefaction.png",FOOT+" Same n within each comparison.")

    density=read_tsv(out/"source_density_matched.tsv")
    distances=read_tsv(out/"source_fullspace_matched.tsv")
    fig,axes=plt.subplots(1,2,figsize=(10.1,4.15))
    for source in ("H","O"):
        for train in ("H","O","Q"):
            name=f"{train} train · {source} query"
            style="-" if source==train else "--" if train!="Q" else ":"
            for ax,table,metric,k in ((axes[0],density,"TV",None),(axes[1],distances,"p95","1")):
                n=line(ax,[r for r in table if r["scheme"]=="records" and r["query_domain"]==source
                           and r.get("training_pool",r.get("train_source"))==train and r["metric"]==metric
                           and (k is None or r.get("k")==k)],name,COLORS[source],style=style)
                if n:
                    scaled_n(ax,n)
    axes[0].set_title("Within- and cross-source density",loc="left",fontweight="bold")
    axes[0].set_ylabel("Total variation")
    axes[1].set_title("Full-space nearest-neighbour tail",loc="left",fontweight="bold")
    axes[1].set_ylabel("Hellinger 1-NN p95")
    axes[0].legend(fontsize=7,frameon=False)
    theme(axes)
    save(fig,out,"source_density_comparison.png",FOOT+" Each query set is fixed across the donors.")

    regions=read_tsv(out/"source_region_occupancy.tsv")
    chosen=3000
    groups=("records","identity_component_one","exact_unique","unknown_no_keys")
    labels=("Records","One per linked group\n+ unlinked records","Exact profiles","No identity keys")
    fig,ax=plt.subplots(figsize=(8.4,4.35))
    for j,scheme in enumerate(groups):
        for group,offset in (("H",-.12),("O",.12)):
            selected=[r for r in regions if r["scheme"]==scheme and r["source"]==group and r["n"]==str(chosen)
                      and r["train_region"]=="E01" and r["metric"]=="fraction"]
            if not selected:
                continue
            med,lo,hi=(100*float(selected[0][key]) for key in ("median","q025","q975"))
            ax.errorbar(j+offset,med,yerr=[[med-lo],[hi-med]],fmt="o",color=COLORS[group],capsize=3,
                        label=LABELS[group] if j==0 else None)
    ax.set_xticks(range(len(groups)),labels)
    ax.set_ylabel("Training E01 occupancy (%)")
    ax.set_title(f"Identity and exact-profile sensitivity · n = {chosen:,}",loc="left",fontweight="bold")
    ax.legend(frameon=False)
    theme(ax)
    save(fig,out,"identity_sensitivity.png","Bars show descriptive intervals. Known-only H capacity is reported separately.")
