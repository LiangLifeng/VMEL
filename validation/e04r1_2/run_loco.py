"""Execute and independently read back the frozen VMEL cohort validation stages."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np

from context import CONFIG, GRIDS, MAIN, json_at, load_inputs, read_tsv, receipt, sha256, verified, write_tsv
from field import count_cells, grid_index
from identity_audit import prepare, read_split
from project_holdout import measure_holdout
from train_space import Axes, TRACK_A, TRACK_B, discover, freeze_pca

STAGES = ("prepare","discover","project","review")
PACKAGES = ("numpy","scipy","scikit-learn","plotly","matplotlib","joblib","cloudpickle")


def validate_owner_review(cohort, approval, formal_receipt):
    if approval is None or formal_receipt is None or not approval.is_file() or not formal_receipt.is_file():
        raise ValueError("secondary execution requires the owner approval and primary formal review files")
    owner=json_at(approval)
    evidence=verified(formal_receipt.parent,formal_receipt.name)
    if (owner.get("owner_disposition")!="accepted_primary_result_and_authorized_secondary_folds"
        or cohort not in owner.get("authorized_cohorts", [])
        or owner.get("primary_cohort")!=CONFIG["primary_cohort"]
        or owner.get("primary_review_sha256")!=sha256(formal_receipt)
        or owner.get("primary_source_commit")!=evidence.get("source_commit")
        or evidence.get("cohort")!=CONFIG["primary_cohort"] or evidence.get("pilot") is not False
        or evidence.get("status")!="verification_pass" or evidence.get("strict_main_ready") is not True
        or evidence.get("retained_draw_target")!=CONFIG["n2b_full"]):
        raise ValueError("owner approval does not authorize this cohort on the accepted primary formal result")
    return dict(approval_sha256=sha256(approval),primary_review_sha256=sha256(formal_receipt),
                primary_source_commit=evidence["source_commit"])


def pilot_reference_dirs(pilot_receipt, pilot_freeze):
    if pilot_freeze is None:
        raise ValueError("formal review requires --pilot-freeze for the frozen pilot discovery directory")
    holdout=verified(pilot_receipt.parent,pilot_receipt.name)
    frozen=verified(pilot_freeze,"freeze_manifest.json")
    if (sha256(pilot_freeze/"freeze_manifest.json")!=holdout["freeze_manifest_sha256"]
        or frozen["source_commit"]!=holdout["source_commit"] or frozen["cohort"]!=holdout["cohort"]
        or frozen["retained_draw_target"]!=CONFIG["n2b_pilot"]):
        raise ValueError("pilot discovery and projection receipts do not correspond")
    return pilot_freeze,pilot_receipt.parent


def check_delivery(frozen,args,out,reps):
    split, choices=read_split(frozen,args)
    trained=verified(args.freeze,"freeze_manifest.json")
    test=verified(args.holdout,"holdout_manifest.json")
    if test["freeze_manifest_sha256"]!=sha256(args.freeze/"freeze_manifest.json"):
        raise ValueError("test does not name the exact certified training artifacts")
    if (test["source_commit"],trained["source_commit"],split["source_commit"])!=(args.commit,)*3:
        raise ValueError("the stage commits do not match")
    track_counts=defaultdict(int)
    for row in read_tsv(args.holdout/"holdout_voxel_residuals.tsv"):
        track_counts[row["arm"],row["track"]]+=int(row["observed_count"])
        if row["test_null_status"]!="pass" and row["delta_pp"]:
            raise ValueError("failed test null received a residual estimate")
    rows=read_tsv(args.holdout/"holdout_region_occupancy.tsv")
    pilot_dirs=() if args.pilot else pilot_reference_dirs(args.pilot_receipt,args.pilot_freeze)
    for arm in ("records","exact_unique"):
        train=choices[arm+"_train"]
        trial=choices[arm+"_test"]
        for track in (TRACK_A,TRACK_B):
            assert track_counts[arm,track]==len(trial)
            home=args.freeze/arm/track
            axes=Axes.load(home/"axes.npz")
            replay=grid_index(axes.project(frozen.x[trial]),axes.bounds,MAIN)
            with np.load(args.holdout/arm/f"{track}_observed_grid.npz") as on_disk:
                np.testing.assert_array_equal(on_disk["observed"],count_cells(replay,MAIN))
            for bins in GRIDS:
                zone=[r for r in rows if r["arm"]==arm and r["track"]==track and r["grid"]==str(bins) and r["scope"]=="all"]
                if trained["arms"][arm]["masks_frozen"]:
                    assert sum(int(r["observed_count"]) for r in zone)==len(trial)
                    with np.load(home/f"grid_{bins}.npz") as g:
                        assert len(g["labels"])==bins**3+1 and g["region_names"][g["labels"][-1]]=="OUTSIDE"
                        assert g["observed"].sum()==len(train) and np.all(g["null_counts"].sum(axis=1)==len(train))
                    expected=sum(float(r["null_expected_count"]) for r in zone if r["null_expected_count"])
                    if test["arms"][arm]["test_null_available"]:
                        assert abs(expected-len(trial))<1e-9
        pca=next(row for row in read_tsv(args.freeze/"pca_train_only_audit.tsv") if row["arm"]==arm)
        refit,_,_,_,_=freeze_pca(frozen.x[train],int(pca["pca_seed"]))
        strict=Axes.load(args.freeze/arm/TRACK_B/"axes.npz")
        for name in ("basis","mean","bounds"):
            np.testing.assert_allclose(getattr(refit,name),getattr(strict,name),rtol=0,atol=3e-12)
        for role,base,current_dir in zip(("train","test"),pilot_dirs,(args.freeze,args.holdout)):
            current=json_at(current_dir/arm/(role+"_null")/"null_receipt.json")
            prior=json_at(base/arm/(role+"_null")/"null_receipt.json")
            if prior["available"] and current["retained_hashes"][:CONFIG["n2b_pilot"]]!=prior["retained_hashes"]:
                raise ValueError(f"formal N2b does not reproduce the pilot prefix: {arm}, {role}")
    from render_loco import render
    render(args.cohort,args.freeze,args.holdout,out)
    return test


def entry(args):
    started=monotonic()
    if args.cohort not in (CONFIG["primary_cohort"],*CONFIG["secondary_cohorts"]):
        raise ValueError("cohort is absent from the registered protocol")
    args.owner_review_proof=None
    if args.cohort!=CONFIG["primary_cohort"]:
        args.owner_review_proof=validate_owner_review(args.cohort,args.reviewed_primary,args.primary_review_receipt)
    if not args.pilot and args.stage in ("discover","project","review"):
        if args.pilot_receipt is None:
            raise ValueError("the selected cohort requires the small pilot evidence")
        pilot=verified(args.pilot_receipt.parent,args.pilot_receipt.name)
        if (pilot.get("strict_main_ready") is not True or pilot["source_commit"]!=args.commit
            or pilot["cohort"]!=args.cohort or pilot["retained_draw_target"]!=CONFIG["n2b_pilot"]):
            raise ValueError("the main cohort did not pass the frozen pilot gate")
    args.output.mkdir()
    frozen=load_inputs(args)
    reps=CONFIG["n2b_pilot"] if args.pilot else CONFIG["n2b_full"]
    if args.stage=="prepare":
        prepare(frozen,args,args.output)
        return
    proof, choices=read_split(frozen,args)
    if args.stage=="discover":
        discover(frozen,args,proof,choices,args.output,reps)
        return
    if args.stage=="project":
        measure_holdout(frozen,args,choices,args.output,reps)
        return
    test=check_delivery(frozen,args,args.output,reps)
    timings=[dict(stage="prepare",scientific_status="pass",n_valid_draws=None,n_records=frozen.x.shape[0])]
    for arm in ("records","exact_unique"):
        for stage,root in (("train",args.freeze),("test",args.holdout)):
            stats=json_at(root/arm/(stage+"_null")/"null_receipt.json")
            timings.append(dict(stage=stage,arm=arm,n_valid_draws=stats["valid_draws"],n_requested=stats["requested_draws"],
                                n_records=stats["records"],scientific_status=stats["status"]))
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak=peak//1024 if sys.platform=="darwin" else peak
    timings.append(dict(stage="review",scientific_status=test["strict_main_disposition"],
                        review_elapsed_sec=monotonic()-started,review_maxrss_kib=peak))
    write_tsv(args.output/"runtime_and_validation.tsv",timings)
    result=dict(cohort=args.cohort,source_commit=args.commit,status="verification_pass",
                strict_main_ready=test["strict_main_ready"],strict_main_disposition=test["strict_main_disposition"],
                pilot=args.pilot,retained_draw_target=reps,
                receipts={"split":sha256(args.split/"split_manifest.json"),"freeze":sha256(args.freeze/"freeze_manifest.json"),
                          "holdout":sha256(args.holdout/"holdout_manifest.json")},
                python=sys.version.split()[0],packages={p:version(p) for p in PACKAGES},arms=test["arms"])
    receipt(args.output,"checksums.json",**result)
    print(json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=STAGES)
    p.add_argument("--cohort",default=CONFIG["primary_cohort"])
    for name in ("e03b","e03c","e03c-delivery","e04-run","r1-ab","r11","output"):
        p.add_argument("--"+name,required=True,type=Path)
    for name in ("split","freeze","holdout","pilot-receipt","pilot-freeze","reviewed-primary","primary-review-receipt"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--commit",required=True)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    required={"prepare":(),"discover":("split",),"project":("split","freeze"),"review":("split","freeze","holdout")}
    for key in required[args.stage]:
        if getattr(args,key) is None:
            p.error(f"{args.stage} requires --{key}")
    entry(args)


if __name__=="__main__":
    main()
