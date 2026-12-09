"""Assemble aggregate evidence, figures, and a checksum manifest from the HPC stages."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn

from core import file_records, read_tsv, sha256, summarize, write_json, write_tsv
from render import clean_style, geometric_views, model_charts, pair_charts, simplex_demo
from run import ARMS, arguments, load_frozen


def table(location):
    return read_tsv(location) if location.is_file() else []


def known_float(value):
    return float(value) if value is not None and value != "" else np.nan


def effects(rows, baseline, case):
    lookup = {(r.get("scope", "all"),r["metric"],r["threshold"]):r for r in baseline}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.get("scope", "all"),row["metric"],row["threshold"]].append(row)
    result = []
    for key, observed in lookup.items():
        scope, metric, threshold = key
        values = grouped[key]
        null = np.array([known_float(row["value"]) for row in values])
        null = null[np.isfinite(null)]
        truth = known_float(observed["value"])
        quartiles = summarize(null)
        inference = ("descriptive fitted model" if case["arm"]=="N0" else
                     "descriptive correlated conditional chains" if case["arm"].startswith("N2") else
                     "descriptive source-conditional permutation; row exchangeability unverified")
        out = dict(case, scope=scope, metric=metric, threshold=float(threshold), observed_n=observed["n"],
                   observed=None if not np.isfinite(truth) else truth,
                   observed_numerator=observed.get("numerator"), observed_denominator=observed.get("denominator"),
                   observed_status=observed["status"], inference=inference, **quartiles)
        if len(null):
            for key in ("denominator","numerator"):
                counts = [known_float(row.get(key)) for row in values]
                desc = summarize(counts)
                out.update({f"null_{key}_{tag}":desc.get(tag) for tag in ("median","q025","q975")})
            if np.isfinite(truth):
                spread = float(np.std(null,ddof=1)) if len(null)>1 else 0.
                out.update(observed_minus_null_median=truth-quartiles["median"],
                           standardized_against_null=(truth-quartiles["mean"])/spread if spread>0 else None,
                           exceedance_count=int(np.sum(null>=truth)), mc_p=None)
        result.append(out)
    return result


def collect_nulls(root, out, frozen):
    sizes = frozen.config["pilot_sizes"]
    records, constraints, diagnostics, gradient, subgroup, dispositions = [],[],[],[],[],[]
    stages = [root / f"pilot-{n}-{arm}" for n in sizes for arm in ARMS]
    full = [root / f"full-{arm}" for arm in ARMS]
    frozen_real = read_tsv(root/"freeze/observed_gradients.tsv")
    for path in (*stages,*full):
        receipt = json.loads((path/"stage.json").read_text())
        arm = receipt["arm"]
        phase = "full" if path in full else "pilot"
        case = dict(phase=phase,arm=arm,n=receipt["n"],requested=receipt["requested"],valid=receipt["valid"],
                    stage_status=receipt["status"])
        dispositions.append(dict(case, failed_attempts=receipt.get("failed_attempts",0)))
        for filename, dest in (("null_constraint_audit.tsv",constraints),("null_chain_diagnostics.tsv",diagnostics)):
            dest.extend(dict(row,phase=phase) for row in table(path/filename))
        values = table(path/"null_replicate_metrics.tsv")
        records.extend(dict(row,n_input=receipt["n"],phase=phase,planned_arm=arm) for row in values)
        baseline = [row for row in values if row["arm"]=="observed"] if phase=="pilot" else frozen_real
        if not baseline:
            raise ValueError(f"missing observed comparison for {path.name}")
        accepted = receipt["status"] == "pass"
        gradient.extend(effects([row for row in values if row["arm"]==arm and accepted],baseline,case))
    added = table(root/"holdout"/"subsample_n1_pair_metrics.tsv")
    audits = table(root/"holdout"/"subsample_n1_constraint_audit.tsv")
    constraints.extend(dict(row,phase="subsample_conditional") for row in audits)
    baseline = [r for r in added if r["arm"]=="observed"]
    subgroup.extend(effects([r for r in added if r["arm"]=="N1"],baseline,dict(arm="N1",phase="subsample_conditional",
                           scope_method="independent_permutation_after_subsample", stage_status="see_replicate_constraints",
                           requested=frozen.config["pilot_repeats"])))
    observed = []
    for path in full:
        records_here = table(path/"cohort_null_metrics.tsv")
        if records_here:
            observed = [r for r in records_here if r["arm"]=="observed"]
            break
    for path in full:
        receipt = json.loads((path/"stage.json").read_text())
        if receipt["arm"]=="N0":
            continue
        subgroup.extend(effects([r for r in table(path/"cohort_null_metrics.tsv")
                                 if r["arm"]==receipt["arm"] and receipt["status"]=="pass"],
                                observed,dict(arm=receipt["arm"],phase="full",
                                scope_method="within_source_null_evaluated_on_fixed_scope",
                                stage_status=receipt["status"],requested=receipt["requested"],valid=receipt["valid"])))
    for name, data in (("null_constraint_audit.tsv",constraints),("null_chain_diagnostics.tsv",diagnostics),
                       ("null_replicate_metrics.tsv",records),("pair_gradient_null_summary.tsv",gradient),
                       ("cohort_sensitivity.tsv",subgroup),("null_stage_disposition.tsv",dispositions)):
        write_tsv(out/name,data)
    return full, gradient, subgroup


def summary_groups(rows, keys, value):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key,"") for key in keys)].append(known_float(row.get(value)))
    return [dict(zip(keys, key, strict=True), **summarize(values), n_total=len(values))
            for key,values in sorted(grouped.items())]


def anchor_recurrence(aligned):
    by_refit = defaultdict(list)
    for row in aligned:
        if (row["scope"] == "matched_refit" and row["rank_left"]=="3"
                and row["rank_right"] in {"4","10"}
                and row.get("weight_scope","") in {"","all_defined"}):
            by_refit[row["n"],row["arm"],row["rank_right"],row["repeat"]].append(row)
    by_arm = defaultdict(list)
    for (size,arm,rank,repeat), candidates in by_refit.items():
        single = [r for r in candidates if r["status"]=="converged_pair" and r.get("match_kind")=="single"]
        anchors = {r["left_label"]:r for r in single
                   if r["left_label"] in {"Lc","Li"} and r["left_label_unique"]=="True"}
        retained = {name for name,r in anchors.items()
                    if r["right_label"]==name and r["right_label_unique"]=="True"}
        third = None
        if len(single)==3 and len(anchors)==2:
            third = next(r for r in single if r["left_label"] not in anchors)
        child = next((r for r in candidates if third and r.get("match_kind")=="composite"
                      and r["left_component"]==third["left_component"]),None)
        by_arm[size,arm,rank].append(dict(
            defined=len(single)==3, lc_at_rank3="Lc" in anchors, li_at_rank3="Li" in anchors,
            lc_retained="Lc" in retained, li_retained="Li" in retained, both_retained=len(retained)==2,
            both_retained_unambiguous=len(retained)==2 and all(r["ambiguous_primary"]=="False" for r in anchors.values()),
            third_identifiable=third is not None, third_splits=child is not None,
            third_merge_improvement=known_float(third["weight_mae"])-known_float(child["weight_mae"]) if child else None,
        ))
    results = []
    for (size,arm,rank), values in sorted(by_arm.items()):
        counts = {key:sum(row[key] for row in values) for key in values[0] if key!="third_merge_improvement"}
        improvement = summarize([row["third_merge_improvement"] for row in values])
        results.append(dict(n=size,arm=arm,rank_left=3,rank_right=rank,requested_refits=len(values),**counts,
                            **{f"third_merge_improvement_{key}":value for key,value in improvement.items()}))
    return results


def model_evidence(root,out,cfg):
    directories = [root/"observed",root/"holdout"]
    for n in cfg["refit_sizes"]:
        for rep in range(cfg["pilot_repeats"]):
            d = root/f"witness-{n}-{rep}"
            receipt = json.loads((d/"stage.json").read_text())
            if receipt["n"]!=n or receipt["repeat"]!=rep:
                raise ValueError(f"mismatched comparison witness: {d.name}")
            directories.append(d)
    output = {}
    for name in ("nmf_rank_alignment.tsv","fkm_redundancy.tsv","geometry_density_summary.tsv","regional_reconstruction.tsv",
                 "refit_disposition.tsv","unavailable_arms.tsv","observed_fit_disposition.tsv","holdout_fit_disposition.tsv",
                 "observed_endpoint_composition.tsv","archived_model_sensitivity.tsv"):
        output[name] = rows = [row for d in directories for row in table(d/name)]
        if rows:
            write_tsv(out/name,rows)
    aligned = output["nmf_rank_alignment.tsv"]
    region = output["regional_reconstruction.tsv"]
    write_tsv(out/"matched_anchor_recurrence.tsv",anchor_recurrence(aligned))
    comp = [r for r in aligned if r["scope"]=="matched_refit" and r.get("weight_scope") in {"all_defined","high_weight_union"}
            and r.get("rank_left")=="3" and r.get("rank_right") in {"4","10"} and r["status"]=="converged_pair"
            and r.get("left_label_unique")=="True"]
    write_tsv(out/"matched_nmf_alignment_summary.tsv",
              summary_groups(comp,("arm","n","rank_left","rank_right","left_label","match_kind","weight_scope"),"weight_mae"))
    selected = [r for r in region if r["scope"]=="matched_refit" and r.get("region") and r["status"]=="ok"]
    write_tsv(out/"matched_regional_summary.tsv",
              summary_groups(selected,("arm","n","rank_left","rank_right","region","reconstruction","metric"),"mean"))
    geom = [r for r in output["geometry_density_summary.tsv"] if r["scope"]=="matched_refit"]
    compact = []
    for metric,field in (("reference_grid","occupied_cells"),("reference_grid","reference_mass_overlap"),
                         ("reference_grid","outside"),("reference_grid","observed_envelope_rows"),
                         ("native_to_view_distance_fidelity","fixed_distance_spearman"),
                         ("native_to_view_distance_fidelity","refit_distance_spearman"),
                         ("exact_JSD_witness_PCoA","refit_distance_spearman"),
                         ("matched_witness_kNN","median"),("exploratory_local_intrinsic_dimension","median")):
        compact.extend(dict(row, field=field) for row in
                       summary_groups([r for r in geom if r["metric"]==metric],
                                      ("arm","n_input","metric","space","k"),field))
    write_tsv(out/"matched_geometry_summary.tsv",compact)
    counts = Counter((r["n"],r["arm"],r["family"],r["dimension"],r["status"]) for r in output["refit_disposition.tsv"])
    write_tsv(out/"matched_model_disposition_summary.tsv",
              [dict(n=n,arm=arm,family=family,dimension=k,status=status,count=count)
               for (n,arm,family,k,status),count in sorted(counts.items())])
    return output


def materialize(frozen, root, out, commit):
    out.mkdir()
    plots = out/"figures"
    plots.mkdir()
    clean_style()
    full, gradient, _ = collect_nulls(root,out,frozen)
    tables = model_evidence(root,out,frozen.config)
    private_view = root/f"private-points-{out.name}.html"
    geometric_views(frozen,full,plots,private_view)
    pair_charts(full,gradient,plots)
    simplex_demo(root/"pilot-480-N0/low_dimensional.npz",plots,frozen.config)
    model_charts(tables["nmf_rank_alignment.tsv"],tables["regional_reconstruction.tsv"],plots)
    paths = ([r for r in root.glob("**/stage.json")] + list((root/"log").glob("*.status"))
             + list(root.glob("*.sbatch")) + list(root.glob("native-*/*.json")))
    write_json(out/"manifest.json",dict(analysis_base=frozen.config["baseline"],delivery_commit=commit,
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                parameters=frozen.config, e03b_commit=frozen.b_manifest["source_commit"],
                input_audit_sha256=sha256(root/"freeze/input_audit.json"),
                clinical_labels_used=False, run_receipts=file_records(root,sorted(paths)),
                private_view=file_records(root,[private_view]),
                files=file_records(out,sorted(path for path in out.rglob("*") if path.is_file()))))
    print(f"E04 aggregate evidence verified from {len(paths)} receipts; outputs={out}",flush=True)


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("run",type=Path)
    parser.add_argument("commit")
    args = parser.parse_args()
    materialize(load_frozen(args),args.run,args.output,args.commit)
