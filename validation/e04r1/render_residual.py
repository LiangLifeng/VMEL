"""Render signed occupancy and its taxon contributions on the frozen reference."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import plotly.graph_objects as go


GROUP_COLORS = {"Lc":"#7763a6","Li":"#14836c","Gardnerella":"#df9145","Other":"#607481"}
INK = "#163545"
MORE = "#992b3d"
LESS = "#1f5685"


def diverging(values, selected):
    values = abs(values[selected])
    limit = max(float(values.max(initial=0)), .001)
    return TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                         "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#a7b7bf",
                         "xtick.color":INK,"ytick.color":INK,"figure.facecolor":"white",
                         "axes.spines.top":False,"axes.spines.right":False})


def paired_figure(real,mean,delta,bins,pairs,config,path):
    style()
    fig, axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    supported = np.maximum(real,mean)>=config["region_min_count"]
    norm = diverging(delta,supported)
    for i,(ax,name) in enumerate(zip(axes,pairs,strict=True)):
        im = ax.pcolormesh(bins,bins,np.ma.masked_where(~supported[i],delta[i]).T,
                           cmap="RdBu_r",norm=norm,shading="auto")
        start = config["composition_band_threshold"]
        ax.add_patch(Rectangle((start,.2),1-start,.6,fill=False,ls="--",lw=1.05,edgecolor="#1d2f39"))
        ax.set(title=name,xlabel="Combined abundance",ylabel="Second component share" if i==0 else None,
               xlim=(0,1),ylim=(0,1),facecolor="#f2f5f7")
    fig.suptitle("Where pair compositions gain or lose sample mass",fontweight="bold")
    fig.colorbar(im,ax=axes.tolist(),shrink=.76,label="Observed − N2b (percentage points per bin)")
    fig.savefig(path,dpi=185,bbox_inches="tight")
    plt.close(fig)


def short_species(name):
    name = name.removeprefix("s__").replace("_"," ")
    genus,_,remainder = name.partition(" ")
    return f"{genus[0]}. {remainder}" if remainder else genus


def composition_panels(fig,space,rows):
    left = fig.add_subplot(space[1,:2])
    notes = fig.add_subplot(space[1,2])
    notes.axis("off")
    if not rows:
        left.text(.5,.5,"No connected region met the display rule",ha="center",va="center",transform=left.transAxes)
        left.axis("off")
        return
    y = np.arange(len(rows))
    plus,minus = np.zeros(len(rows)),np.zeros(len(rows))
    for feature,color in GROUP_COLORS.items():
        dx = np.array([r[f"{feature}_delta_pp"] for r in rows])
        left.barh(y,dx,left=np.where(dx>=0,plus,minus),height=.62,color=color,label=feature)
        plus += np.maximum(dx,0)
        minus += np.minimum(dx,0)
    left.axvline(0,color="#395561",lw=1)
    left.set(yticks=y,yticklabels=[f'{r["region"]}   {r["delta_pp"]:+.2f} pp' for r in rows],
             xlabel="Species contribution to net occupancy (percentage points)")
    left.set_title("Which groups contribute to each difference?",loc="left",fontweight="bold")
    left.invert_yaxis()
    left.xaxis.set_major_locator(MaxNLocator(6))
    left.grid(axis="x",color="#e9eef1",zorder=0)
    left.set_axisbelow(True)
    left.legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=4,frameon=False,fontsize=8)
    notes.text(.01,1.02,"Highest contributing species",fontweight="bold",va="top",transform=notes.transAxes)
    for j,row in enumerate(rows):
        y0 = .86-j*.22
        color = MORE if row["sign"]>0 else LESS
        notes.text(.01,y0,f'{row["region"]}   {row["real_count"]:,} observed · {row["null_expected_count"]:.1f} expected',
                   color=color,fontweight="bold",fontsize=8.5,va="top",transform=notes.transAxes)
        names = [short_species(v) for v in row["top_residual_species"].split(",")[:2] if v]
        notes.text(.01,y0-.085," · ".join(names),fontsize=8,va="top",transform=notes.transAxes)


def signed_figures(bounds,views,regions,xyz,delta,observed,mean,low,high,sign,labels,n,out):
    style()
    fig = plt.figure(figsize=(13.1,7.9),layout="constrained")
    space = fig.add_gridspec(2,3,height_ratios=(1.12,1.))
    norm = diverging(np.concatenate([v[1].ravel() for v in views]),
                     np.concatenate([v[2].ravel() for v in views]))
    axes = []
    for i,((x,y),difference,keep) in enumerate(views):
        ax = fig.add_subplot(space[0,i])
        axes.append(ax)
        bx = np.linspace(*bounds[:,x],difference.shape[0]+1)
        by = np.linspace(*bounds[:,y],difference.shape[1]+1)
        im = ax.pcolormesh(bx,by,np.ma.masked_where(~keep,difference).T,cmap="RdBu_r",norm=norm,shading="auto")
        ax.set(xlabel=f"Hellinger PC{x+1}",ylabel=f"Hellinger PC{y+1}",facecolor="#f0f4f6")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for region in regions:
            a,b = region[f"pc{x+1}"],region[f"pc{y+1}"]
            choose = MORE if region["sign"]>0 else LESS
            ax.scatter(a,b,s=35,marker="o" if region["sign"]>0 else "D",facecolor=choose,
                       edgecolor="white",linewidth=.95,zorder=4)
            ax.annotate(region["region"],(a,b),xytext=(4,4),textcoords="offset points",color=INK,
                        fontsize=7.5,weight="bold",bbox=dict(facecolor="white",edgecolor="none",alpha=.78,pad=1))
    fig.colorbar(im,ax=axes,location="right",shrink=.83,label="Observed − N2b (pp per projected cell)")
    composition_panels(fig,space,regions)
    fig.suptitle(f"Residual ecological landscape | {n:,} samples\nRed shows excess in the observed profiles · blue shows a deficit",
                 fontsize=14,fontweight="bold")
    fig.savefig(out/"r1b_residual_landscape.png",dpi=190,bbox_inches="tight")
    plt.close(fig)

    keep = sign[:-1] != 0
    loc = xyz[keep]
    values = delta[:-1][keep]
    maxv = max(float(np.max(abs(values),initial=0.)),.001)
    counts = np.column_stack((observed[:-1][keep],mean[:-1][keep],low[:-1][keep],high[:-1][keep],values))
    chart = go.Figure(go.Scatter3d(
        x=loc[:,0],y=loc[:,1],z=loc[:,2],mode="markers",text=labels[:-1][keep],customdata=counts,
        marker=dict(size=3+8*np.sqrt(abs(values)/maxv),color=values,cmin=-maxv,cmax=maxv,
                    colorscale="RdBu_r",colorbar=dict(title="Observed − N2b<br>pp per voxel"),opacity=.88),
        hovertemplate="%{text}<br>Observed %{customdata[0]:.0f}<br>N2b mean %{customdata[1]:.2f}"
                      "<br>N2b range %{customdata[2]:.1f}–%{customdata[3]:.1f}"
                      "<br>Difference %{customdata[4]:+.3f} pp<extra></extra>"))
    if regions:
        chart.add_trace(go.Scatter3d(x=[r["pc1"] for r in regions],y=[r["pc2"] for r in regions],
                                    z=[r["pc3"] for r in regions],mode="text",
                                    text=[r["region"] for r in regions],textfont=dict(size=12),
                                    hoverinfo="skip",showlegend=False))
    axes_config = {f"{axis}axis":dict(title=f"Hellinger PC{i+1}",range=bounds[:,i])
                   for i,axis in enumerate("xyz")}
    chart.update_layout(title="R1 | signed excess and deficit on the frozen Hellinger grid",
                        scene=dict(**axes_config,aspectmode="data"),showlegend=False,
                        height=680,margin=dict(l=10,r=10,t=66,b=10))
    chart.write_html(out/"r1b_residual_landscape_3d.html",include_plotlyjs=True,full_html=True,
                     config=dict(displaylogo=False,responsive=True))
