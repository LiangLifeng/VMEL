"""Local aggregate visual review of a frozen fold and its evaluation."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from context import MAIN, read_tsv
from field import voxel_centres
from train_space import Axes, TRACK_A, TRACK_B


def scene(fold, train, test, track, out):
    location=train/"records"/track
    axes=Axes.load(location/"axes.npz")
    with np.load(test/"records"/f"{track}_observed_grid.npz") as x:
        observed=x["observed"]
    fig=go.Figure()
    grid=location/f"grid_{MAIN}.npz"
    if grid.is_file():
        with np.load(grid) as x:
            signed=x["sign"][:-1]
            delta=x["delta"][:-1]
            labels=x["region_names"][x["labels"][:-1]]
        active=np.flatnonzero(signed)
        if len(active):
            coords=voxel_centres(axes.bounds,MAIN,active)
            radius=max(abs(delta[active]))
            fig.add_trace(go.Scatter3d(x=coords[:,0],y=coords[:,1],z=coords[:,2],mode="markers",
                   text=labels[active],customdata=delta[active],name="Frozen train regions",
                   marker=dict(size=5,opacity=.7,color=delta[active],colorscale="RdBu_r",cmin=-radius,cmax=radius,
                               colorbar=dict(title="Train Δ (pp)")),
                   hovertemplate="%{text}<br>Training residual %{customdata:.3f} pp<extra></extra>"))
    used=np.flatnonzero(observed[:-1])
    coords=voxel_centres(axes.bounds,MAIN,used)
    fig.add_trace(go.Scatter3d(x=coords[:,0],y=coords[:,1],z=coords[:,2],mode="markers",
                   name="Occupied holdout voxels",customdata=observed[used],
                   marker=dict(size=3.5,color="#166d66",opacity=.67),
                   hovertemplate="Holdout records %{customdata}<extra></extra>"))
    model="Strict train-only coordinates" if track==TRACK_B else "Frozen Global axes · training-discovered mask"
    total=int(observed.sum())
    title=f"{model} · {fold}"
    foot=f"Holdout n={total:,} · OUTSIDE {int(observed[-1]):,} · local aggregate review"
    fig.update_layout(title=title,template="plotly_white",margin=dict(l=0,r=0,b=32,t=60),
         scene=dict(xaxis_title="PC1",yaxis_title="PC2",zaxis_title="PC3",aspectmode="data",
                    xaxis_range=axes.bounds[:,0].tolist(),yaxis_range=axes.bounds[:,1].tolist(),
                    zaxis_range=axes.bounds[:,2].tolist()),
         legend=dict(x=.02,y=.97),
         annotations=[dict(text=foot,x=.03,y=-.04,xref="paper",yref="paper",showarrow=False)])
    fig.write_html(out,include_plotlyjs=True,full_html=True)


def occupancy_figure(test,out):
    rows=read_tsv(test/"holdout_region_occupancy.tsv")
    holdout=[r for r in rows if r["arm"]=="records" and r["grid"]==str(MAIN) and r["scope"]=="all"]
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
    names=("E01","E02","D01","D02")
    for track,ax in zip((TRACK_A,TRACK_B),axes,strict=True):
        found={r["train_region"]:r for r in holdout if r["track"]==track}
        for j,name in enumerate(names):
            row=found.get(name)
            if row is None or not row.get("n"):
                continue
            denom=int(row["n"])
            ax.bar(j-.11,float(row["observed_fraction"])*100,.22,color="#236c63",
                   label="Observed" if j==0 else "")
            if row.get("null_expected_count"):
                mean,lo,hi=(float(row[k])*100/denom for k in ("null_expected_count","null_q025","null_q975"))
                ax.plot(j+.12,mean,"o",color="#35465e",label="Cohort N2b" if j==0 else "")
                # The mean can lie outside the central interval for an extremely sparse cell.
                ax.vlines(j+.12,lo,hi,color="#35465e")
        ax.set_xticks(np.arange(4),names)
        ax.set_xlabel("Training region rank")
        ax.set_title("Strict train-only axes" if track==TRACK_B else "Frozen Global axes",loc="left")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        if "E01" in found:
            ax.legend(frameon=False,fontsize=8)
        else:
            ax.text(.5,.5,"Training mask unavailable",ha="center",transform=ax.transAxes)
    axes[0].set_ylabel("Holdout occupancy (%)")
    fig.text(.043,.018,"When present, the bars at N2b markers show central 95% descriptive intervals.",fontsize=8)
    fig.tight_layout(rect=(0,.045,1,1))
    fig.savefig(out,dpi=200,facecolor="white")
    plt.close(fig)


def render(fold,train,test,out):
    scene(fold,train,test,TRACK_B,out/"strict_loco_train_to_holdout_3d.html")
    scene(fold,train,test,TRACK_A,out/"frozen_axis_compatibility_3d.html")
    occupancy_figure(test,out/"holdout_region_occupancy.png")
