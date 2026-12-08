#!/usr/bin/env python3
"""Reconcile the public MiMens shotgun runs with HVMGC metadata."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from landscape import sha256

BIOPROJECT = "PRJEB37731"
PUBLISHED_RANGE = range(14864440, 14865714)
ALIAS = re.compile(r"subject(\d+)_day(\d+)")


def tsv(path, key):
    with path.open(newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            value = row[key]
            if not value or value in rows:
                raise ValueError(f"empty or duplicated key in {path.name}")
            rows[value] = row
    return rows


def reconcile(archive, samples, metadata, accessions, existing_cst):
    admitted, excluded, public_runs, participant_days, biological_samples = [], Counter(), 0, set(), set()
    for run, record in archive.items():
        accession = record["secondary_sample_accession"]
        if not re.fullmatch(r"ERS\d+", accession) or int(accession[3:]) not in PUBLISHED_RANGE:
            continue
        public_runs += 1
        alias = ALIAS.fullmatch(record["sample_alias"])
        if record["scientific_name"] != "vaginal metagenome" or alias is None:
            raise ValueError("public shotgun accession failed site or alias check")
        if record["instrument_model"] != "DNBSEQ-G400":
            raise ValueError("public shotgun accession failed instrument check")
        subject = f"{BIOPROJECT}_subject{int(alias[1])}"
        day = int(alias[2])
        if (subject, day) in participant_days or not record["sample_accession"] or record["sample_accession"] in biological_samples:
            raise ValueError("duplicate subject/day or archive BioSample")
        participant_days.add((subject, day))
        biological_samples.add(record["sample_accession"])
        if run not in samples:
            excluded["absent_from_sylph_matrix"] += 1
            continue
        if run not in metadata or run not in accessions:
            excluded["missing_hvmgc_link"] += 1
            continue
        clinical, link = metadata[run], accessions[run]
        supported_accessions = {record["sample_accession"], record["secondary_sample_accession"]}
        if clinical["BioSample"] not in supported_accessions or link["BioSample"] not in supported_accessions:
            excluded["conflicting_biosample"] += 1
            continue
        if link["BioProject"] != BIOPROJECT or clinical["Bioproject"] not in ("", "NA", BIOPROJECT):
            excluded["conflicting_bioproject"] += 1
            continue
        if clinical["Pregnancy"] != "N":
            excluded["nonpregnancy_not_confirmed"] += 1
            continue
        age = clinical["Age"]
        if re.fullmatch(r"\d+(?:\.\d+)?", age) is None or not 18 <= float(age) <= 40:
            excluded["age_outside_or_missing_for_cohort"] += 1
            continue
        admitted.append({
            "sample_id": run, "subject_id": subject, "cohort_id": BIOPROJECT,
            "specimen_site": "vaginal", "life_stage": "reproductive_age", "pregnancy": "nonpregnant",
            "nmf_cst": existing_cst.get(run, {}).get("nmf_group", ""), "visit_day": day,
        })
    if not public_runs:
        raise ValueError("no records in published MiMens shotgun accession range")
    return sorted(admitted, key=lambda row: row["sample_id"]), {
        "archive_shotgun_range_runs": public_runs,
        "cohort": BIOPROJECT, "excluded_before_numeric_qc": dict(excluded),
        "eligible_metadata_records": len(admitted),
        "eligible_subjects": len({r["subject_id"] for r in admitted}),
        "eligible_with_existing_nmf_cst": sum(bool(r["nmf_cst"]) for r in admitted),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("abundance", "ena", "hvmgc-metadata", "accessions", "cst", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with args.abundance.open() as stream:
        ids = stream.readline().rstrip("\r\n").split("\t")[1:]
    rows, summary = reconcile(
        tsv(args.ena, "run_accession"), set(ids), tsv(args.hvmgc_metadata, "Run"),
        tsv(args.accessions, "Run"), tsv(args.cst, "sample_id"),
    )
    fields = ["sample_id", "subject_id", "cohort_id", "specimen_site",
              "life_stage", "pregnancy", "nmf_cst", "visit_day"]
    with (args.output / "metadata.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    summary["input_sha256"] = {
        name: sha256(getattr(args, name))
        for name in ("ena", "hvmgc_metadata", "accessions", "cst")
    }
    (args.output / "metadata_audit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
