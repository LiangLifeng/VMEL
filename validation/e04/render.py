"""Publication figures derived from count grids and paired aggregate metrics."""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core import PAIR_NAMES
from geometry import fixed_grid

COLORS = {"observed":"#092f47", "N0":"#8f683b", "N1":"#147d83", "N2a":"#583693", "N2b":"#ae3d59"}
REGIONS = {"Lc":"#285f9c","Li":"#16a084","Gardnerella":"#ae5b33","remainder":"#5d536b"}


def clean_style():
    plt.rcParams.update({
        "font.family":"DejaVu Sans", "font.size":9, "axes.spines.right":False,
        "axes.spines.top":False, "axes.grid":True, "grid.color":"#e8ecf2",
        "axes.labelcolor":"#143747", "text.color":"#143747", "figure.dpi":145,
    })


def save(fig, destination):
    fig.savefig(destination, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def count_grid(xyz, reference, bins):
    counts, _ = fixed_grid(xyz,reference,bins)
    edges = np.linspace(reference.min(axis=0), reference.max(axis=0), 2*bins+1)[1::2]
    # Each visible mark represents at least five distinct records in a spatial bin.
    occupied = np.flatnonzero(counts >= 5)
    pos = np.array(np.unravel_index(occupied,(bins,)*3)).T
    return np.column_stack([edges[pos[:,i],i] for i in range(3)]), counts[occupied]


def gallery(names, title):
    columns = min(3, len(names))
    rows = (len(names) + columns - 1)//columns
    cells = [(i//columns + 1, i%columns + 1) for i in range(len(names))]
    specs = [[{"type":"scene"} if (r,c) in cells else None for c in range(1,columns+1)]
             for r in range(1,rows+1)]
    fig = make_subplots(rows=rows,cols=columns,specs=specs,subplot_titles=list(names),
                        horizontal_spacing=.035,vertical_spacing=.09)
    fig.update_layout(title=title,margin=dict(l=18,r=18,t=68,b=18),height=432*rows+72,showlegend=False)
    return fig, cells


def geometric_views(frozen, stages, out, private_path):
    reference = frozen.real_coords["hellinger"][:,:3]
    scores = {"observed":reference}
    for stage in stages:
        name = stage.name.removeprefix("full-")
        receipt = json.loads((stage/"stage.json").read_text())
        if receipt["status"]=="pass" and (stage/"display_coordinates.npy").is_file():
            scores[name] = np.load(stage/"display_coordinates.npy")
    grids = {arm: count_grid(values,reference,frozen.config["grid_bins"]) for arm,values in scores.items()}
    maximum = max(np.log1p(n.max(initial=0)) for _,n in grids.values())
    fig, axes = plt.subplots(len(grids),3,figsize=(10,2.1*len(grids)),squeeze=False, layout="constrained")
    views = [(0,1),(0,2),(1,2)]
    for row,(name,(xyz,n)) in enumerate(grids.items()):
        for column,(a,b) in enumerate(views):
            panel = axes[row,column]
            panel.scatter(xyz[:,a],xyz[:,b],s=7+20*np.log1p(n)/max(maximum,1.),c=np.log1p(n),cmap="viridis",
                          vmin=0,vmax=maximum,alpha=.88,linewidths=0)
            panel.set(xlim=(reference[:,a].min(),reference[:,a].max()),ylim=(reference[:,b].min(),reference[:,b].max()),
                      xlabel=f"Hellinger PC{a+1}",ylabel=f"Hellinger PC{b+1}")
            if column == 0:
                panel.set_title(name,loc="left",fontweight="bold")
    fig.suptitle("Fixed Hellinger reference   |   counts in shared 3D bins ≥ 5",fontweight="bold")
    save(fig,out/"fixed_reference_three_views.png")
    plot, cells = gallery(grids,"VMEL E04 · fixed Hellinger reference · aggregate cells ≥ 5")
    for ((name,(xyz,n)),(row,col)) in zip(grids.items(),cells,strict=True):
        plot.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode="markers",name=name,
                                   customdata=n,hovertemplate="PC1 %{x:.3f}<br>PC2 %{y:.3f}<br>PC3 %{z:.3f}<br>Bin count %{customdata}<extra></extra>",
                                   marker=dict(size=3+4*np.log1p(n)/max(maximum,1.),color=np.log1p(n),
                                               cmin=0,cmax=maximum,colorscale="Viridis",opacity=.8,showscale=False)),
                       row=row,col=col)
        xyz_axes = {f"{axis}axis":dict(title=f"PC{i+1}",range=[reference[:,i].min(),reference[:,i].max()],
                                      tickfont=dict(size=10))
                    for i,axis in enumerate("xyz")}
        plot.update_scenes(**xyz_axes,aspectmode="data",camera=dict(eye=dict(x=1.65,y=1.65,z=1.4)),row=row,col=col)
    plot.write_html(out/"fixed_reference_3d.html",include_plotlyjs=True,full_html=True,
                    config=dict(displaylogo=False,responsive=True))
    make_private_view(scores, private_path)


def make_private_view(scores, path):
    """Keep unrestricted point resolution on the authorized compute workspace."""
    scenes, cells = gallery(scores,"VMEL E04 · fixed Hellinger reference · private point-level review")
    union = np.concatenate(list(scores.values()))
    axis_labels = {f"{name}axis":dict(title=f"PC{i+1}",range=[union[:,i].min(),union[:,i].max()])
                   for i,name in enumerate("xyz")}
    for ((arm,coords),(row,col)) in zip(scores.items(),cells,strict=True):
        scenes.add_trace(go.Scatter3d(x=coords[:,0],y=coords[:,1],z=coords[:,2],mode="markers",
                                     name=arm, hoverinfo="skip",
                                     marker=dict(size=1.65,color=COLORS[arm],opacity=.45)),row=row,col=col)
        scenes.update_scenes(**axis_labels,aspectmode="data",camera=dict(eye=dict(x=1.65,y=1.65,z=1.4)),row=row,col=col)
    scenes.write_html(path,include_plotlyjs=True,full_html=True,config=dict(displaylogo=False,responsive=True))


def pair_charts(full, summary, out):
    source = {}
    for stage in full:
        key = stage.name.removeprefix("full-")
        receipt = json.loads((stage/"stage.json").read_text())
        histogram = stage / "pair_joint_histograms.npz"
        if not histogram.exists():
            continue
        with np.load(histogram) as grid:
            source.setdefault("observed",grid["observed"])
            if grid["simulated"].sum() and receipt["status"]=="pass":
                source[key]=grid["simulated"]
    fig,ax = plt.subplots(len(source),3,figsize=(10,2.23*len(source)),squeeze=False,layout="constrained")
    for y,(arm,data) in enumerate(source.items()):
        for j,(name,pair) in enumerate(zip(PAIR_NAMES,data,strict=True)):
            density = pair/max(1,pair.sum())
            im = ax[y,j].imshow(np.log10(np.maximum(1e-5,density.T)),origin="lower",extent=[0,1,0,1],
                                aspect="auto",vmin=-5,vmax=0,cmap="magma")
            ax[y,j].set(xlabel="Pair mass",ylabel="Second component share")
            ax[y,j].grid(False)
            ax[y,j].plot([.8,1,1,.8,.8],[.2,.2,.8,.8,.2],color="#38c0db",lw=.8)
            ax[y,j].set_title(f"{arm} · {name}",loc="left",fontweight="bold")
    fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.7,label="Log₁₀ fraction of records with a defined ratio")
    save(fig,out/"pair_joint_distributions.png")

    fig, axes = plt.subplots(1,2,figsize=(9.2,3.6),layout="constrained",sharey=True)
    for panel,metric in zip(axes,("T_G","T_L"),strict=True):
        selected = [row for row in summary if row["phase"] == "full" and row["scope"] == "all"
                    and row["metric"] == metric and row["threshold"] == .8]
        names = [row["arm"] for row in selected]
        for i,row in enumerate(selected):
            color = COLORS[row["arm"]]
            if row.get("n_defined"):
                panel.plot([row["q025"],row["q975"]],[i,i],color=color,lw=2.4)
                panel.scatter([row["median"]],[i],color=color,s=34)
            else:
                panel.text(.03,i,"unavailable",transform=panel.get_yaxis_transform(),color="#62717b",va="center")
        if selected:
            panel.axvline(selected[0]["observed"],color=COLORS["observed"],ls="--",lw=1.1)
        panel.axvline(0,color="#a2a6ac",lw=.7)
        panel.set(yticks=range(len(names)),yticklabels=names,xlabel=f"{metric} (proportion difference)",
                  title="Li–G minus Lc–G" if metric=="T_G" else "Lc–Li minus Lc–G")
    fig.suptitle("Observed statistic and central 95% null reference intervals   |   t = 0.8",fontweight="bold")
    save(fig,out/"gradient_null_intervals.png")


def simplex_demo(path, out, config):
    if not path.exists():
        return
    fig, axes = plt.subplots(4,6,figsize=(15,9),subplot_kw={"projection":"3d"},layout="constrained")
    with np.load(path) as x:
        for i,n in enumerate((3,4)):
            for j,a in enumerate(config["n0_alphas"]):
                c = x[f"p{n}_alpha{a:g}"]
                tetra = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3.)
                for k,geometry in enumerate(("Raw","Hellinger")):
                    matrix = c if k==0 else np.sqrt(c/2)
                    xyz = matrix if n==3 else matrix@tetra
                    p = axes[2*i+k,j]
                    p.scatter(*xyz.T,s=1.1,c=c.max(axis=1),cmap="viridis",vmin=1/n,vmax=1.,alpha=.6)
                    p.view_init(elev=22,azim=36)
                    p.set_axis_off()
                    if i==0 and k==0:
                        p.set_title(f"α = {a:g}")
                    if j==0:
                        p.text2D(.02,.02,f"{n} parts · {geometry}",transform=p.transAxes,fontweight="bold")
    fig.suptitle("N0 · independent Gamma components closed to a simplex",fontweight="bold")
    save(fig,out/"n0_simplex_demo.png")


def model_charts(rank_rows, region_rows, out):
    fig, axes = plt.subplots(1,2,figsize=(9.8,4.0),layout="constrained")
    primary = [r for r in rank_rows if r["scope"] == "observed_full" and r.get("start") == "lowest_objective"
               and r.get("rank_left") == "3" and r.get("status") == "converged_pair"]
    for tag, color in REGIONS.items():
        label = "other_species" if tag=="remainder" else tag
        for kind, linestyle in (("single","-"),("composite","--")):
            subset = sorted((int(r["rank_right"]),float(r["weight_mae"])) for r in primary
                            if r.get("left_label")==label and r.get("weight_scope")=="all_defined"
                            and r.get("match_kind")==kind and r.get("weight_mae"))
            if subset:
                axes[0].plot(*zip(*subset,strict=True),label=f"{tag} · {kind}",ls=linestyle,color=color,marker="o")
            subset = sorted((int(r["rank_right"]),float(r["weight_mae"])) for r in primary
                            if r.get("left_label")==label and r.get("weight_scope")=="high_weight_union"
                            and r.get("match_kind")==kind and r.get("weight_mae"))
            if subset:
                axes[1].plot(*zip(*subset,strict=True),label=f"{tag} · {kind}",ls=linestyle,color=color,marker="o")
    for i,panel in enumerate(axes):
        panel.set(xlabel="Matched rank",ylabel="Weight MAE from rank 3",title=("All defined weights","Either matched weight ≥ 0.5")[i])
        if panel.lines:
            panel.legend(loc="best",fontsize=7,frameon=False)
    fig.suptitle("NMF component evolution on the observed full matrix",fontweight="bold")
    save(fig,out/"nmf_rank_evolution.png")

    fig, axes = plt.subplots(2,3,figsize=(11.6,6.4),layout="constrained")
    for y,manner in enumerate(("native_closed","common_simplex")):
        for j,metric in enumerate(("L2","Hellinger","sqrt_JSD")):
            ax = axes[y,j]
            for i,(region,color) in enumerate(REGIONS.items()):
                vals = sorted((int(r["rank_left"]),float(r["median"])) for r in region_rows
                              if r["scope"]=="observed_full" and r.get("region")==region and r.get("metric")==metric
                              and r.get("reconstruction")==manner and r.get("threshold")=="0.8" and r.get("median"))
                if vals:
                    ax.plot(*zip(*vals,strict=True),marker="o",label=region,color=color)
            ax.axhline(0,color="#83909b",lw=.7)
            ax.set(xticks=[3,4,5],xticklabels=["3 → 4","4 → 5","5 → 10"],title=f"{metric} · {manner.replace('_',' ')}",
                   ylabel="Median error reduction")
    if axes[0,0].lines:
        handles,labels = axes[0,0].get_legend_handles_labels()
        if handles:
            axes[0,0].legend(handles,labels,fontsize=7,frameon=False)
    fig.suptitle("Paired rank-by-rank reconstruction changes   |   composition strata at 0.8",fontweight="bold")
    save(fig,out/"regional_reconstruction.png")
