"""Static membership maps and an offline rotatable view on frozen E03-B axes."""

import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plotly.offline import get_plotlyjs

from prepare import read_tsv, write_json
from records import load_primary_model, primary_records, winning_starts


TITLES = {"raw_fkm": "Raw-abundance FKM", "hellinger_fkm": "Hellinger FKM", "nmf": "NMF"}
FILENAMES = {"raw_fkm": "FKM_raw_membership_landscape.png",
             "hellinger_fkm": "FKM_hellinger_membership_landscape.png",
             "nmf": "NMF_composition_weights_landscape.png"}
PALETTE = {"raw_fkm": "#226b64", "hellinger_fkm": "#7850a0", "nmf": "#b35723", "pam_sqrt_jsd": "#48688a"}


def map_figure(path, xyz, weights, name, fit):
    n, k = weights.shape
    fig, axes = plt.subplots(1, k, figsize=(2.9 * k, 3.8), layout="constrained", sharex=True, sharey=True)
    valid = weights.sum(axis=1) > 0
    labels = "Normalized composition weight" if name == "nmf" else "Membership"
    for j, ax in enumerate(np.atleast_1d(axes)):
        column = weights[:, j]
        order = np.argsort(column[valid], kind="stable")
        selected = np.flatnonzero(valid)[order]
        if not valid.all():
            ax.scatter(*xyz[~valid, :2].T, s=3, color="#b8bdbb", linewidth=0)
        artist = ax.scatter(*xyz[selected, :2].T, c=column[selected], cmap="viridis", vmin=0, vmax=1,
                            s=3.5, alpha=.82, linewidth=0)
        ax.set(title=f"Component {j + 1}", xlabel="Frozen Hellinger PC1")
        if j == 0:
            ax.set_ylabel("Frozen Hellinger PC2")
    fig.colorbar(artist, ax=np.atleast_1d(axes).tolist(), shrink=.72, label=labels)
    parameter = f"Rank {k}" if name == "nmf" else f"K = {k}, m = {fit['m']:g}"
    fig.suptitle(f"{TITLES[name]} · {parameter} · {n:,} profiles", fontsize=15, color="#18363a")
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def reconstruction_figure(path, delivery):
    values = read_tsv(delivery / "reconstruction_summary.tsv")
    sources = ["global_description", *sorted({row.get("cohort", "") for row in values if row["scope"] == "cohort_holdout"})]
    fig, grid = plt.subplots(2, len(sources), figsize=(3.45 * len(sources), 7.), layout="constrained", sharey=True)
    for j, scope in enumerate(sources):
        for z, kind in enumerate(("native", "common")):
            ax = grid[z, j]
            for name in TITLES:
                grouped = defaultdict(list)
                for row in values:
                    if row["family"] != name or row["reconstruction"] != kind or not row["rmse_per_feature"]:
                        continue
                    if scope == "global_description":
                        if row["scope"] != scope:
                            continue
                    elif row.get("cohort") != scope:
                        continue
                    if name != "nmf" and float(row["m"]) != 2.:
                        continue
                    grouped[int(row["dimension"])].append(float(row["rmse_per_feature"]))
                dims = sorted(grouped)
                ax.plot(dims, [np.median(grouped[k]) for k in dims], "o-", ms=3.5, lw=1.5,
                        color=PALETTE[name], label=TITLES[name])
                ax.fill_between(dims, [min(grouped[k]) for k in dims], [max(grouped[k]) for k in dims],
                                color=PALETTE[name], alpha=.13)
            if z == 0:
                ax.set_title("All profiles" if scope == "global_description" else f"Held out · {scope}", fontsize=11)
            if j == 0:
                ax.set_ylabel("Native RMSE" if kind == "native" else "Common simplex RMSE")
            if z == 1:
                ax.set_xlabel("K or rank")
            ax.set_xticks([1, 2, 4, 6, 8, 10])
    grid[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Reconstruction in original composition abundance units", fontsize=15, color="#18363a")
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def offline(path, xyz, payload):
    data = dict(xyz=xyz.T.round(9).tolist(), models=payload, titles=TITLES, defaultDimension=5)
    encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    path.write_text("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VMEL · E03-C ecological landscape</title>
<style>
body{margin:0;background:#fafaf7;color:#14383a;font:15px system-ui,sans-serif}
header{max-width:1260px;margin:0 auto;padding:20px 24px 0}h1{margin:0 0 12px;font-size:clamp(22px,4vw,32px)}
nav{display:flex;flex-wrap:wrap;gap:10px 20px}select{margin-left:6px;padding:4px;color:#14383a;font:inherit}
#plot{margin:auto;width:min(100%,1340px);height:max(460px,76vh)}p{margin:10px 0 0;color:#485951}
</style>
<header><h1>VMEL model comparison</h1><nav>
<label>Model<select id="family"></select></label>
<label>K or rank<select id="dimension"></select></label>
<label>Component<select id="component"></select></label>
</nav><p id="status" aria-live="polite"></p></header>
<div id="plot" aria-label="Frozen Hellinger landscape colored by continuous model weights"></div>
<script>""" + get_plotlyjs() + """</script>
<script type="application/json" id="data">""" + encoded + """</script>
<script>
const data=JSON.parse(document.querySelector('#data').textContent);
const family=document.querySelector('#family'), dimension=document.querySelector('#dimension'),
      component=document.querySelector('#component'), status=document.querySelector('#status');
for (const [model,title] of Object.entries(data.titles)) family.add(new Option(title,model));
function setDimensions(){
  const prior=dimension.value;
  dimension.replaceChildren(...Object.keys(data.models[family.value]).map(k=>new Option(k,k)));
  if ([...dimension.options].some(o=>o.value===prior)) dimension.value=prior;
  else if ([...dimension.options].some(o=>Number(o.value)===data.defaultDimension)) dimension.value=data.defaultDimension;
  setComponents();
}
function setComponents(){
  const prior=component.value;
  component.replaceChildren(...Array.from({length:Number(dimension.value)},(_,i)=>new Option(i+1,i)));
  if ([...component.options].some(o=>o.value===prior)) component.value=prior;
  draw();
}
function draw(){
  const p=data.models[family.value][dimension.value], n=data.xyz[0].length;
  const packed=atob(p.weights), start=Number(component.value)*n*2;
  const colors=new Float64Array(n);
  for(let i=0;i<n;i++){
    const at=start+2*i; colors[i]=(packed.charCodeAt(at)+256*packed.charCodeAt(at+1))/65535;
  }
  const label=family.value==='nmf'?'Composition weight':'Membership';
  const fit=family.value==='nmf'?'rank '+dimension.value:'K = '+dimension.value+' · m = 2';
  status.textContent=n.toLocaleString()+' profiles · '+fit+' · seed '+p.seed+' · '+p.status+' · frozen E03-B axes'+
    (p.undefined?' · '+p.undefined+' undefined normalized weights shown at zero':'')+' · drag to rotate';
  Plotly.react('plot',[{type:'scatter3d',mode:'markers',x:data.xyz[0],y:data.xyz[1],z:data.xyz[2],
    name:label,marker:{size:2.65,color:colors,cmin:0,cmax:1,colorscale:'Viridis',opacity:.83,
      colorbar:{title:{text:label},len:.82,thickness:18}},
    customdata:colors,hovertemplate:label+' %{customdata:.3f}<extra></extra>'}],
    {margin:{l:0,r:8,t:30,b:0},paper_bgcolor:'#fafaf7',uirevision:'frozen-frame',showlegend:false,
     scene:{xaxis:{title:{text:'Hellinger PC1'}},yaxis:{title:{text:'Hellinger PC2'}},
            zaxis:{title:{text:'Hellinger PC3'}},aspectmode:'data'}},
    {responsive:true,displaylogo:false});
}
family.addEventListener('change',setDimensions);
dimension.addEventListener('change',setComponents);
component.addEventListener('change',draw);
setDimensions();
</script></html>
""", encoding="utf-8")


def render(config, run, delivery):
    folder = delivery / "figures"
    folder.mkdir()
    xyz = np.load(run / "input/hellinger_plot.npy")
    fits = winning_starts(primary_records(run, config))
    models = {}
    selections = []
    for family in TITLES:
        models[family] = {}
        dims = config["nmf_ranks"] if family == "nmf" else config["k_values"]
        for k in dims:
            fit = fits.get((family, k, None if family == "nmf" else 2.))
            if fit is None:
                continue
            weights = load_primary_model(run, fit)["weights"]
            packed = np.rint(np.clip(weights.T, 0., 1.) * 65535).astype("<u2").tobytes()
            models[family][k] = dict(weights=base64.b64encode(packed).decode("ascii"), seed=fit["seed"],
                                     status=fit["status"], undefined=fit["undefined_weight_rows"])
            if k == 5:
                map_figure(folder / FILENAMES[family], xyz, weights, family, fit)
            selections.append({key: fit[key] for key in ("fit_id", "family", "dimension", "m", "seed", "status")})
    offline(folder / "E03C_landscape_3d.html", xyz, models)
    reconstruction_figure(folder / "reconstruction_comparison.png", delivery)
    write_json(folder / "figure_selections.json", {"profiles": len(xyz), "reference": "E03-B Hellinger PC1–PC3",
                                                   "interactive_precision": "uint16 fractions in [0,1]",
                                                   "illustrative_static_dimension": 5, "selected_starts": selections})
    print(f"Rendered four figures and an offline 3D view for {len(xyz):,} frozen profiles", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("delivery", type=Path)
    args = parser.parse_args()
    render(json.loads(args.config.read_text()), args.run, args.delivery)
