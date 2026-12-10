"""Audit identifiers, freeze training and evaluation indices, and verify historical receipts."""

from collections import Counter

import numpy as np

from context import (CONFIG, archive_reference, index_digest, json_at, matrix_digest, metadata_fields,
                     read_tsv, receipt, sha256, verified, write_tsv)
from sampling import composition_codes, drop_related, first_per_code, identity_components, known


def identity_split(cohorts, rows, exact, target):
    test = np.flatnonzero(cohorts == target)
    eligible = np.flatnonzero(cohorts != target)
    if not len(test) or not len(eligible):
        raise ValueError("empty cohort or training pool")
    identity = identity_components(rows)
    all_train = drop_related(eligible,test,identity)
    with_exact = identity_components(rows,exact)
    before_dedup = drop_related(all_train,test,with_exact)
    unique_train = first_per_code(before_dedup,exact)
    unique_test = first_per_code(test,exact)
    return {"records":(all_train,test),"exact_unique":(unique_train,unique_test)}, identity, len(before_dedup)


def key_values(rows, scope, field):
    return {rows[i][field] for i in scope if known(rows[i][field])}


def has_known_key(rows):
    return np.array([any(known(row[key]) for key in ("subject","biosample")) for row in rows])


def verify_split(train, test, rows, identity, exact, strict_exact):
    if not len(train) or not len(test):
        raise ValueError("an empty role cannot establish an independent split")
    if len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test):
        raise ValueError("duplicate record indices in a cohort split")
    counts = dict(record_overlap=len(np.intersect1d(train,test)),
                  subject_overlap=len(key_values(rows,train,"subject") & key_values(rows,test,"subject")),
                  biosample_overlap=len(key_values(rows,train,"biosample") & key_values(rows,test,"biosample")),
                  identity_component_overlap=len(np.intersect1d(identity[train],identity[test])))
    if any(counts.values()):
        raise ValueError(f"train/evaluation leakage: {counts}")
    shared = np.intersect1d(exact[train],exact[test])
    if strict_exact and (len(shared) or len(np.unique(exact[train])) != len(train) or
                          len(np.unique(exact[test])) != len(test)):
        raise ValueError("exact composition survives the deduplicated split")
    return dict(counts, shared_composition_count=len(shared),
                shared_training_records=int(np.isin(exact[train],shared).sum()),
                shared_evaluation_records=int(np.isin(exact[test],shared).sum()))


def scoped_identity(frozen, identity, code, metadata, out):
    known_link = has_known_key(frozen.rows)
    scopes = {"G":np.arange(len(frozen.rows)),
              "H":np.flatnonzero(frozen.cohorts=="inhouse_China"),
              "O":np.flatnonzero(frozen.cohorts!="inhouse_China")}
    scopes.update({name:np.flatnonzero(frozen.cohorts==name) for name in np.unique(frozen.cohorts)})
    details, hist, availability = [], [], []
    for name, members in scopes.items():
        n = len(members)
        subject = np.array([known(frozen.rows[i]["subject"]) for i in members])
        biosample = np.array([known(frozen.rows[i]["biosample"]) for i in members])
        _, multiplicity = np.unique(identity[members],return_counts=True)
        _, known_multiplicity = np.unique(identity[members[known_link[members]]],return_counts=True)
        details.append(dict(scope=name,records=n,known_subject_records=int(subject.sum()),
                            verified_subjects=len(key_values(frozen.rows,members,"subject")),
                            known_biosample_records=int(biosample.sum()),
                            distinguishable_biosamples=len(key_values(frozen.rows,members,"biosample")),
                            unknown_subject_records=int((~subject).sum()),unknown_subject_fraction=float((~subject).mean()),
                            unknown_biosample_records=int((~biosample).sum()),unknown_biosample_fraction=float((~biosample).mean()),
                            unknown_both_records=int((~known_link[members]).sum()),
                            unknown_both_fraction=float((~known_link[members]).mean()),
                            connected_components_including_unlinked_records=len(multiplicity),
                            known_identity_components=len(known_multiplicity),
                            exact_unique=len(np.unique(code[members]))))
        for label,counts in (("all_components_including_unlinked",multiplicity),("known_identity_components",known_multiplicity)):
            for size,freq in sorted(Counter(counts).items()):
                hist.append(dict(scope=name,unit_definition=label,record_count=size,components=freq))
        for field in metadata_fields():
            present = field in metadata[0]
            usable = sum(known(metadata[i][field]) for i in members) if present else 0
            availability.append(dict(scope=name,field=field,records=n,known=usable,missing=n-usable,missing_fraction=1-usable/n,
                                     status="field_present" if present else "field_absent"))
    write_tsv(out/"identity_audit.tsv",details)
    write_tsv(out/"identity_component_sizes.tsv",hist)
    write_tsv(out/"cohort_metadata_availability.tsv",availability)


def verify_archive_history(r11, frozen, output):
    archive = verified_r11_manifest(r11)
    rows = read_tsv(r11/"coverage_summary.tsv")
    selected = [row for row in rows if row["pool"] in ("H","O") and row["grid"]=="18"
                and row["n"]=="9673" and row["reference"]=="global_records"
                and row["metric"] in ("voxel_1","mass_1") and row["stratum"]=="all"]
    if len(selected) != 4:
        raise ValueError("historical H/O anchors are unavailable")
    expected = {("H","voxel_1"):.5648,("O","voxel_1"):.8380,("H","mass_1"):.9382,("O","mass_1"):.9848}
    for row in selected:
        if not np.isclose(float(row["median"]),expected[row["pool"],row["metric"]],rtol=0,atol=.00006):
            raise ValueError("historical H/O reference summary changed")
    audits = [dict(status="historical_shape_matches",value="x".join(map(str,frozen.x.shape))),
              dict(status="historical_R1_1_source_verified",value=archive["source_commit"])]
    write_tsv(output/"historical_reference_audit.tsv",audits)
    write_tsv(output/"historical_reference_coverage.tsv",selected)
    matched = [r for r in read_tsv(r11/"cohort_size_matched.tsv") if r["cohort"]==CONFIG["primary_cohort"]
               and r["comparator"] in ("H","O","G") and r["metric"] in ("E01_count","E01_N2b_expected_count","E01_delta_pp")]
    write_tsv(output/"historical_E01_full_null_slice.tsv",matched)


def verified_r11_manifest(path):
    manifest = json_at(path/"sampling_manifest.json")
    if (manifest["source_commit"] != CONFIG["r11_original"] or manifest["run"] != "formal"
            or manifest["shape"] != [19689,2102] or manifest["null"]["repetitions"] != 199):
        raise ValueError("incorrect historical R1.1 manifest")
    for name in ("coverage_summary.tsv","cohort_size_matched.tsv","parameters.json"):
        if sha256(path/name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"historical R1.1 review file changed: {name}")
    return manifest


def prepare(frozen, args, out):
    frozen.verify(out)
    archive_reference(frozen,args.e04_run,args.r1_ab,out,CONFIG)
    verify_archive_history(args.r11,frozen,out)
    metadata_path = frozen.b_file("audit/admitted.tsv")
    metadata = read_tsv(metadata_path)
    exact = composition_codes(frozen.x)
    if len(np.unique(exact)) != 18714:
        raise ValueError("the frozen exact-composition universe did not reproduce")
    fold, identity, dedup_train_before = identity_split(frozen.cohorts,frozen.rows,exact,args.cohort)
    scoped_identity(frozen,identity,exact,metadata,out)
    known_link = has_known_key(frozen.rows)
    original_n = len(fold["records"][1])
    selections, summaries, proofs = {}, [], {}
    for arm,(train,test) in fold.items():
        checks = verify_split(train,test,frozen.rows,identity,exact,arm=="exact_unique")
        selections[arm+"_train"] = train
        selections[arm+"_test"] = test
        for role,ix in (("train",train),("evaluation",test)):
            summaries.append(dict(arm=arm,role=role,cohort=args.cohort,records=len(ix),
                                  recognized_identity_records=int(known_link[ix].sum()),
                                  unknown_both_records=int((~known_link[ix]).sum()),
                                  unknown_subject_records=sum(not known(frozen.rows[i]["subject"]) for i in ix),
                                  verified_subjects=len(key_values(frozen.rows,ix,"subject")),
                                  distinguishable_biosamples=len(key_values(frozen.rows,ix,"biosample")),
                                  known_identity_components=len(np.unique(identity[ix[known_link[ix]]])),
                                  eligible_train=len(frozen.rows)-original_n,train_after_identity=len(fold["records"][0]),
                                  train_after_exact_connected_exclusion=dedup_train_before,
                                  role_indices_sha256=index_digest(ix),**checks))
            proofs[arm+"_"+role] = dict(sha256=index_digest(ix),matrix_sha256=matrix_digest(frozen.x[ix]))
    np.savez_compressed(out/"split_indices.npz",**selections,identity=identity,exact=exact,known_link=known_link)
    write_tsv(out/"cohort_split_manifest.tsv",summaries)
    input_paths = dict(e03b=frozen.b/"manifest.json",e03c=args.e03c_delivery,
                       e03c_closed=frozen.input("closed_csr.npz"),e03c_subject_table=frozen.input("samples.tsv"),
                       frozen_feature_order=frozen.input("feature_universe.txt"),
                       e03b_admitted=metadata_path,e03b_reference=frozen.b_file("geometry/fixed_reference.npz"),
                       e04=args.e04_run/"delivery-1040025/manifest.json",
                       r1=args.r1_ab/"manifest.json",r11=args.r11/"sampling_manifest.json")
    receipt(out,"split_manifest.json",status="pass",cohort=args.cohort,source_commit=args.commit,parameters=CONFIG,
            inputs={k:{"path":str(v),"sha256":sha256(v)} for k,v in input_paths.items()},split_proofs=proofs,
            primary_owner_review=args.owner_review_proof)
    print(f"{args.cohort}: identity-separated {len(fold['records'][0])} training / {original_n} evaluation records",flush=True)


def read_split(frozen, args):
    manifest = verified(args.split,"split_manifest.json")
    if manifest["cohort"] != args.cohort or manifest["source_commit"] != args.commit or manifest["parameters"] != CONFIG:
        raise ValueError("split is not from the selected cohort, source and parameters")
    with np.load(args.split/"split_indices.npz") as archive:
        choices = dict(archive)
    for arm in ("records","exact_unique"):
        train, test = (choices[arm+"_"+role] for role in ("train","test"))
        if np.any(frozen.cohorts[train] == args.cohort) or np.any(frozen.cohorts[test] != args.cohort):
            raise ValueError("cohort labels disagree with split indices")
        verify_split(train,test,frozen.rows,choices["identity"],choices["exact"],arm=="exact_unique")
        for role,ix in (("train",train),("evaluation",test)):
            proof = dict(sha256=index_digest(ix),matrix_sha256=matrix_digest(frozen.x[ix]))
            if manifest["split_proofs"][arm+"_"+role] != proof:
                raise ValueError(f"split matrix/row provenance changed: {arm}, {role}")
    return manifest, choices
