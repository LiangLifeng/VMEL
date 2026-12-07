# Data and reproducibility contract — v0.1

## Inputs

- abundance.tsv: wide sample-by-species table; unique sample_id; finite nonnegative numeric abundances; explicitly declare units (fraction, percent or other quantity); species identifiers and taxonomy release.
- metadata.tsv: sample_id (unique join key), subject_id, cohort_id, specimen_site; sampling time or date where available; clinical phenotype and label definition/source; BV status, Amsel/Nugent/pH when available; treatment, sampling relative to treatment, age/life stage, pregnancy/menstrual/hormonal context, sequencing platform/batch, microbial reads/load and QC where available. Missing values explicitly marked; unknown is not negative.
- taxonomy.tsv: stable species ID, source and release, harmonized taxon ID and label, synonym/collision policy. Keep Gardnerella species distinct; report unclassified mass.
- config: input path, units, taxonomy universe, filtering and closure rules, seed(s), K/m grid, split policy, distance/transform definitions, output path. No implicit feature selection on test data.

Existing sylph profiles can be the first input. Record whether taxonomic or sequence abundance is used, profiler/database versions, detection filters, classified fraction and any rescaling. Avoid mixing 16S and shotgun profiles without explicit compatible feature mapping and separate sensitivity/validation. Missing species columns in an external dataset are not automatically confirmed absent.

## Admission and split rules

1. Report join completeness, duplicates, invalid numeric rows, all-zero profiles, unresolved taxa, classified read fraction and exclusions. Fail fast on conflicting IDs or units.
2. Stratify by body site and life stage; low microbial biomass and contamination risk are separate QC states. If no absolute load exists, do not infer it from relative abundances.
3. Define development, tuning and external test sets by cohort and subject, before fitting transformations, feature filtering, centers, health reference, thresholds or models. A subject cannot span splits. Identify duplicated public accessions and overlapping cohorts where possible. Longitudinal prediction uses only information available at prediction time.
4. Training cohort imbalance: report sizes; compare pooled and balanced sampling/weighting. Never use test labels for choosing K or clinical thresholds.
5. Independent clinical outcomes: record definition and timing; healthy-reference eligibility is outcome-specific and fixed before evaluation. Do not substitute CST for disease diagnosis.

## Expected outputs

- qc/sample_qc.tsv, qc/taxonomy_mapping.tsv, qc/exclusions.tsv
- splits.tsv (sample_id, subject_id, cohort_id, role, fold)
- models/<model_id>/ (reference features, centers or bases, transform, calibration, configuration)
- sample_states.tsv (sample_id, model_id, hard state, membership columns, EAS, EDvS, nearest state, VDS, reference stratum, applicability/QC flags; missing scores use NA + reason)
- sample_distances.tsv and model_diagnostics.tsv (long format permitted)
- figures/ and report.md (definitions, denominators, uncertainties, comparisons, failures)
- manifest.json: git SHA, input fingerprints or permitted identifiers, schema version, package versions, config hash, seeds, artifact paths/checksums, timings.

No sample-level clinical data, reads, personal identifiers, local cluster paths, secrets, or proprietary references in public GitHub. Use synthetic fixtures or appropriately released data; keep real data local/HPC. Use a reproducible environment (conda/environment lock or equivalent), CLI entrypoints, and machine-readable results. All outputs must be traceable to a model version and split.
