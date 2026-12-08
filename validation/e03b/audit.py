"""B01 candidate census, paired-cell reconciliation and registered-specimen audit."""

from collections import Counter, defaultdict
import itertools
from pathlib import Path
import re

import numpy as np

from common import keyed, parse_values, same_profiles, sha256, table, write_json, write_tsv


def load_matrix(filled, prefill, expected):
    with Path(filled).open() as observed, Path(prefill).open() as original:
        header = observed.readline().rstrip("\r\n").split("\t")
        if original.readline().rstrip("\r\n").split("\t") != header:
            raise ValueError("paired sample columns are not identical")
        ids = header[1:]
        if not ids or len(set(ids)) != len(ids) or not all(ids):
            raise ValueError("empty or duplicated abundance sample key")
        matrix = np.empty((len(expected), len(ids)), dtype=np.float64)
        source_state = np.empty(matrix.shape, dtype=np.uint8)
        fields = {name: np.zeros(len(ids), dtype=int) for name in
                  ("source_na", "source_zero", "source_positive", "invalid_cells", "fill_conflict_cells")}
        rows_seen = 0
        for i, (a, b) in enumerate(itertools.zip_longest(observed, original)):
            if a is None or b is None or i >= len(expected):
                raise ValueError("paired tables differ from the frozen feature count")
            x, y = a.rstrip("\r\n").split("\t"), b.rstrip("\r\n").split("\t")
            if len(x) != len(header) or len(y) != len(header) or x[0] != expected[i] or y[0] != x[0]:
                raise ValueError(f"frozen feature or sample alignment failed at row {i + 2}")
            filled_values, filled_missing, filled_bad = parse_values(x[1:])
            source_values, source_missing, source_bad = parse_values(y[1:])
            invalid = filled_missing | filled_bad | source_bad
            explicit = ~(source_missing | source_bad)
            conflict = (explicit & (filled_values != source_values)) | (source_missing & (filled_values != 0))
            fields["source_na"] += source_missing
            fields["source_zero"] += explicit & (source_values == 0)
            fields["source_positive"] += explicit & (source_values > 0)
            fields["invalid_cells"] += invalid
            fields["fill_conflict_cells"] += conflict
            matrix[i] = np.where(invalid | (filled_values == 0), 0., filled_values)
            source_state[i] = np.select((source_missing, source_bad, source_values > 0), (0, 3, 2), default=1)
            rows_seen += 1
        if rows_seen != len(expected):
            raise ValueError("paired tables ended before the frozen feature count")
    return ids, matrix.T, fields, source_state


def registered_biosample(*values):
    valid = {v.upper() for v in values if re.fullmatch(r"SAM[A-Z]+\d+", v.upper())}
    return (next(iter(valid)) if len(valid) == 1 else "", len(valid) > 1)


def catalogue_index(path):
    by_alias = {}
    by_biosample = defaultdict(list)
    for row in table(path, ("Project_NCBI_BioProject", "NCBI_BioSample", "Sample_alias", "Country", "Host_body")):
        project = row["Project_NCBI_BioProject"]
        key = (project, row["Sample_alias"])
        if key in by_alias:
            raise ValueError("duplicate VMGC project/alias key")
        by_alias[key] = row
        if row["NCBI_BioSample"]:
            by_biosample[project, row["NCBI_BioSample"].upper()].append(row)
    return by_alias, by_biosample


def catalogue_site(value):
    site = value.lower()
    if not site:
        return "unknown"
    if "vagin" in site or site == "posterior fornix":
        return "cervicovaginal" if "cervic" in site else "vaginal_catalogue"
    return "outside_vaginal_scope"


def resolve_specimens(rows):
    """Collapse repeat run rows for one unambiguous registered BioSample."""
    by_specimen = defaultdict(list)
    for i, row in enumerate(rows):
        if row["eligible"] and row["biosample"]:
            by_specimen[row["biosample"]].append(i)
    for matched in by_specimen.values():
        if len(matched) == 1:
            continue
        # Different source annotations are preserved for adjudication.
        sites = {rows[i]["site"] for i in matched if rows[i]["site"] != "unknown"}
        subjects = {rows[i]["subject"] for i in matched if rows[i]["subject"]}
        if len(sites) > 1 or len(subjects) > 1:
            for i in matched:
                rows[i].update(eligible=False, exclusion="registered_specimen_conflict")
            continue
        ordered = sorted(matched, key=lambda i: (not bool(rows[i]["subject"]), rows[i]["site"] == "unknown", rows[i]["sample_id"]))
        for i in ordered[1:]:
            rows[i].update(eligible=False, exclusion="same_registered_biosample_extra_run",
                           represented_by=rows[ordered[0]]["sample_id"])


def audit(config, out):
    names = Path(config["features"]).read_text().splitlines()
    if len(names) != len(set(names)) or not names:
        raise ValueError("invalid frozen feature universe")
    ids, abundance, fields, source_state = load_matrix(config["filled"], config["prefill"], names)
    if len(ids) != config["expected_candidates"] or len(names) != config["expected_features"]:
        raise ValueError("input dimensions do not match the frozen experiment")
    geography = keyed(config["geography"], ("ID", "Metainfo_group", "group"), "ID")
    public = keyed(config["open_metadata"], ("SampleID", "BioProject"), "SampleID")
    access = keyed(config["access"], ("Run", "BioSample", "BioProject", "SampleName"), "Run")
    demographics = keyed(config["demographics"], ("Run", "BioSample", "country", "Age", "Pregnancy"), "Run")
    ena = keyed(config["mimens_ena"], ("run_accession", "sample_accession", "secondary_sample_accession",
                                      "scientific_name", "library_strategy", "sample_alias"), "run_accession")
    known = keyed(config["mimens_subjects"], ("sample_id", "subject_id"), "sample_id")
    by_alias, by_biosample = catalogue_index(config["vmgc_catalogue"])
    if not set(ids) <= geography.keys() or not known.keys() <= set(ids):
        raise ValueError("missing established HVMGC geography or MiMens keys")
    mass = abundance.sum(axis=1)
    rows = []
    for i, key in enumerate(ids):
        geo, op, acc, dem = geography[key], public.get(key, {}), access.get(key, {}), demographics.get(key, {})
        archive = ena.get(key, {})
        if geo["Metainfo_group"] == "inhouse_China":
            frame = "inhouse_China"
        elif op:
            frame = "open_catalog"
        elif acc.get("BioProject") == "VIRGO":
            frame = "legacy_VIRGO"
        else:
            frame = "other_source"
        cohort = op.get("BioProject") or acc.get("BioProject") or geo["Metainfo_group"] or "unknown"
        biosample, conflict = registered_biosample(acc.get("BioSample", ""), dem.get("BioSample", ""),
                                                   archive.get("sample_accession", ""), key)
        record = archive.get("scientific_name", "").lower()
        assay = archive.get("library_strategy", "")
        site = "vaginal_archive" if record in ("vaginal metagenome", "human vaginal metagenome") else "unknown"
        site_raw = record if site == "vaginal_archive" else ""
        project = acc.get("BioProject", "") if frame == "legacy_VIRGO" else cohort
        matches = [row for alias in (key, acc.get("SampleName", "")) if (row := by_alias.get((project, alias)))]
        matches.extend(by_biosample.get((project, biosample), []))
        catalogue_sites = {row["Host_body"] for row in matches if row["Host_body"]}
        catalogue_countries = {row["Country"] for row in matches if row["Country"]}
        evidence = "matrix_and_source_inventory"
        if site == "vaginal_archive":
            evidence = f"archived_vaginal_{assay or 'assay_unknown'}"
        elif len(catalogue_sites) == 1:
            site_raw = next(iter(catalogue_sites))
            site = catalogue_site(site_raw)
            assay = assay or "shotgun_catalogue"
            evidence = "VMGC_source_and_accession_match"
        elif frame == "legacy_VIRGO":
            evidence = "VIRGO_vaginal_catalog_study_scope"
        catalogue_country = next(iter(catalogue_countries)) if len(catalogue_countries) == 1 else ""
        country = dem.get("country") or catalogue_country or ("China" if frame == "inhouse_China" else "unknown")
        age = dem.get("Age", "")
        reason = ""
        if fields["invalid_cells"][i] or fields["fill_conflict_cells"][i] or not np.isfinite(mass[i]) or mass[i] <= 0:
            reason = "profile_numeric_or_paired_fill_failure"
        elif record and site == "unknown" and record.endswith("metagenome"):
            reason = "archive_site_outside_vaginal_scope"
        elif site == "outside_vaginal_scope":
            reason = "catalogue_site_outside_vaginal_scope"
        elif len({catalogue_site(s) for s in catalogue_sites}) > 1 and site == "unknown":
            reason = "conflicting_catalogue_specimen_sites"
        elif assay.upper() in ("AMPLICON", "RNA-SEQ", "METATRANSCRIPTOMIC"):
            reason = "archive_assay_outside_shotgun_scope"
        elif conflict:
            reason = "conflicting_registered_biosample"
        elif frame == "other_source" and cohort == "unknown":
            reason = "source_provenance_unresolved"
        rows.append(dict(sample_id=key, frame=frame, cohort=cohort, country=country, region=geo["group"] or "unknown",
                         age=age if re.fullmatch(r"\d+(\.\d+)?", age) else "unknown",
                         pregnancy=dem.get("Pregnancy") or "unknown", biosample=biosample,
                         subject=known.get(key, {}).get("subject_id", ""), site=site, site_raw=site_raw, assay=assay or "unknown",
                         source_evidence=evidence, eligible=not reason, exclusion=reason, represented_by="",
                         retained_mass=float(mass[i]), **{name: int(values[i]) for name, values in fields.items()}))
    resolve_specimens(rows)
    admitted = np.array([i for i, row in enumerate(rows) if row["eligible"]], dtype=int)
    if not len(admitted):
        raise ValueError("no HVMGC profiles pass the technical scope")
    closed = np.ascontiguousarray(abundance[admitted] / mass[admitted, None])
    unique, inverse, counts = same_profiles(closed)
    for i, row in enumerate(rows):
        row["exact_profile_count"] = ""
        row["analysis_index"] = ""
    for j, i in enumerate(admitted):
        rows[i].update(exact_profile_count=int(counts[inverse[j]]), analysis_index=j)
    write_tsv(out / "population_audit.tsv", rows)
    assessability = []
    for i, feature in enumerate(names):
        states = np.bincount(source_state[i], minlength=4)
        included = np.bincount(source_state[i, admitted], minlength=4)
        assessability.append(dict(feature=feature, source_na=int(states[0]), source_zero=int(states[1]),
                                  source_positive=int(states[2]), source_invalid=int(states[3]),
                                  included_na=int(included[0]), included_zero=int(included[1]),
                                  included_positive=int(included[2]), included_invalid=int(included[3])))
    write_tsv(out / "feature_assessability.tsv", assessability)
    write_tsv(out / "admitted.tsv", [rows[i] for i in admitted])
    np.save(out / "closed.npy", closed)
    np.savez_compressed(out / "composition_groups.npz", unique=unique, inverse=inverse, counts=counts)
    (out / "feature_universe.txt").write_text("\n".join(names) + "\n")
    by_frame = Counter((row["frame"], row["exclusion"] or "included") for row in rows)
    counts_by_cohort = Counter(rows[i]["cohort"] for i in admitted)
    counts_by_country = Counter(rows[i]["country"] for i in admitted)
    with_sites = Counter(rows[i]["site"] for i in admitted)
    with_subject = [rows[i] for i in admitted if rows[i]["subject"]]
    missing = Counter(key for i in admitted for key in ("country", "age", "pregnancy", "site", "assay") if rows[i][key] == "unknown")
    total = {"candidates": len(rows), "eligible": len(admitted), "features": len(names),
             "by_frame_disposition": [{"frame": a, "disposition": b, "samples": c} for (a, b), c in sorted(by_frame.items())],
             "cell_states": {k: int(v.sum()) for k, v in fields.items()}, "closed_mass_range": [float(mass[admitted].min()), float(mass[admitted].max())],
             "retained_mass_quantiles": np.quantile(mass[admitted], [0, .05, .5, .95, 1]).tolist(),
             "exact_profiles": len(unique), "identical_composition_groups": int((counts > 1).sum()),
             "identical_composition_excess_rows": int(len(admitted) - len(unique)),
             "known_subject_rows": len(with_subject), "known_subjects": len({x['subject'] for x in with_subject}),
             "mimens_catalog": sum(rows[i]["cohort"] == "PRJEB37731" for i in admitted),
             "mimens_preexisting_keys": len(known), "mimens_keys_appended": 0,
             "countries": dict(counts_by_country), "cohorts": dict(counts_by_cohort), "site": dict(with_sites),
             "unknown_fields": dict(missing), "legacy_sources": dict(Counter(rows[i]["source_evidence"] for i in admitted if rows[i]["frame"] == "legacy_VIRGO")),
             "legacy_site_counts": dict(Counter(row["site"] for row in rows if row["frame"] == "legacy_VIRGO")),
             "legacy_exact_catalogue_matches": sum(row["source_evidence"] == "VMGC_source_and_accession_match"
                                                   for row in rows if row["frame"] == "legacy_VIRGO"),
             "features_positive_in_admitted": sum(f["included_positive"] > 0 for f in assessability),
             "missing_cell_interpretation": "Unreported in the aligned pre-fill export. Detection and assessability require upstream evidence.",
             "inputs_sha256": {k: sha256(config[k]) for k in ("filled", "prefill", "features", "geography", "open_metadata", "access", "demographics", "mimens_ena", "mimens_subjects", "vmgc_catalogue")}}
    write_json(out / "audit_summary.json", total)
    print(f"B01 audited {len(rows)} candidates and admitted {len(admitted)} profiles", flush=True)
