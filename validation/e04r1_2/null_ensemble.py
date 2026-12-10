"""Generate and audit conditional N2b with the frozen E04 operator and thresholds."""

import hashlib

import numpy as np

from context import CONFIG, E04, matrix_digest, receipt, write_tsv
from core import focal_abundance, pair_metrics
from nulls import chain_ensemble, diagnose, load_kernel


def role_config(cohort, arm, role):
    fold_key = int.from_bytes(hashlib.sha256(cohort.encode()).digest()[:4],"little")
    seed = np.random.SeedSequence([CONFIG["seed"],E04["seed"],fold_key,
                                   ("records","exact_unique").index(arm),
                                   ("train","test").index(role)]).generate_state(1)[0]
    return dict(E04,seed=int(seed))


def estimate_null(matrix, cohort_labels, columns, cohort, arm, role, repetitions, out, observer):
    out.mkdir()
    cfg = role_config(cohort,arm,role)
    names, groups = np.unique(cohort_labels,return_inverse=True)
    groups = groups.astype(np.int32)
    chains, margins, diagnostics, trace, warm_ok = chain_ensemble(
        matrix,groups,columns,"N2b",cfg,load_kernel(out),matrix.shape[0])
    warm_gates = [row for row in diagnostics if row["record"]=="gate"]
    retains = {key:[[] for _ in chains] for key in ("T_G","T_L")}
    full = repetitions == CONFIG["n2b_full"]
    constraints = []
    valid = 0
    for rep in range(repetitions if warm_ok else 0):
        chain_no = rep % len(chains)
        chain = chains[chain_no]
        chain.step(cfg["n2_draw_spacing_sweeps"])
        simulated = chain.matrix()
        check = margins.audit(simulated,"N2b")
        check.update(replicate=rep,chain=chain_no,sweeps=chain.sweeps,matrix_sha256=matrix_digest(simulated))
        constraints.append(check)
        if check["status"] != "pass":
            continue
        focal = focal_abundance(simulated,columns)
        for measure in pair_metrics(focal,thresholds=(.8,)):
            if measure["metric"] in retains:
                retains[measure["metric"]][chain_no].append(measure["value"])
        observer(rep,simulated)
        valid += 1
        if valid in (1,repetitions) or valid % 50 == 0:
            print(f"{cohort} {arm} {role} N2b {valid}/{repetitions}",flush=True)

    failed_retained = []
    if warm_ok:
        for key,values in retains.items():
            common = min(map(len,values))
            check = diagnose([v[:common] for v in values]) if common else dict(status="missing_draws",rhat=None,ess=None,lag1=None)
            diagnostics.append(dict(record="retained_draw_mixing",statistic=key,draw_count_used=common*len(chains),**check))
            if full and not (check["status"] == "ok" and check["rhat"] <= cfg["n2_max_rhat"]
                             and check["ess"] >= cfg["n2_min_ess"]):
                failed_retained.append(key)
        for number,chain in enumerate(chains):
            diagnostics.extend(dict(record="retained_end_state",chain=number,**d) for d in chain.diagnostics(per_cohort=True))
    for row in diagnostics:
        if row.get("cohort_index") is not None:
            row["cohort"] = names[row["cohort_index"]]
    write_tsv(out/"null_chain_diagnostics.tsv",diagnostics)
    write_tsv(out/"null_chain_traces.tsv",trace)
    write_tsv(out/"null_constraint_audit.tsv",constraints,
              None if constraints else ["replicate","chain","sweeps","status","matrix_sha256"])
    status = "pass"
    if not warm_ok:
        status = "warmup_mixing_or_constraint_failure"
    elif valid != repetitions:
        status = "retained_constraint_failure"
    elif failed_retained:
        status = "retained_mixing_failure"
    available = status == "pass"
    result = dict(status=status,available=available,role=role,arm=arm,cohort=cohort,records=matrix.shape[0],
                  nnz=matrix.nnz,constraints_from_matrix_sha256=matrix_digest(matrix),
                  requested_draws=repetitions,valid_draws=valid,used_draws=valid if available else 0,seed=cfg["seed"],
                  algorithm="E04_cohort_constrained_N2b",warmup_gates=warm_gates,
                  failures_in_retained_traces=failed_retained,
                  per_source_sizes={n:int(np.count_nonzero(cohort_labels==n)) for n in names},
                  retained_hashes=[x["matrix_sha256"] for x in constraints[:CONFIG["n2b_pilot"]]],
                  parameters=cfg)
    receipt(out,"null_receipt.json",**result)
    return result
