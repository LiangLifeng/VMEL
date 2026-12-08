# E02 bounded Sylph landscape pilot

This pilot implements the [v0.2 protocol](../../docs/PROTOCOL_V0.2.md) for a feature-by-sample Sylph taxonomic-abundance TSV and its aligned pre-fill export. It audits all rows, reconciles one public development cohort, and compares three fixed-train principal coordinate analyses. Keep sample-level inputs and outputs on authorized compute storage.

## Input contract

Use native species/SGB IDs in the first column and unique sample IDs in the header. The pre-fill and filled tables must have identical axis order. Read metadata as TSV with unique `sample_id` and required `subject_id`, `cohort_id`, `specimen_site`, `life_stage` and `pregnancy`. The only pilot admission stratum is `vaginal`, `reproductive_age`, `nonpregnant`, with explicit subject and project. The optional `nmf_cst` is an existing label for plot annotation. A no-metadata invocation performs whole-matrix audit without fitting a landscape.

For MiMens, `mimens_metadata.py` scopes the ENA project file to the shotgun sample interval in the study data-availability statement. It verifies vaginal metagenome annotation and instrument, recovers subject and visit from the archive alias, and reconciles Run, BioSample and BioProject with the matching HVMGC tables. It also checks the HVMGC pregnancy code and the cohort-specific 18–40-year range. Pilot participants enter through the audited metadata. The public accession set and cohort rules are defined by [Krog et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11331738/) and [MiMens cohort enrollment](https://pmc.ncbi.nlm.nih.gov/articles/PMC11249552/). The [ENA study](https://www.ebi.ac.uk/ena/browser/view/PRJEB37731) supplies accessions and aliases.

The input is a relative taxonomic abundance export. The analysis closes its admitted profiles within a shared source matrix using documented SGB identifiers and named species. Retain the complete identifier for numeric SGB labels, including documented family/genus prefixes. Identical numbers can appear under different lineages; their full source IDs remain distinct. The non-named SGB mass is a share of the profile, and raw classified-read or undetected fractions remain unknown without a read-level denominator. The audit counts pre-fill missing representations independently of explicit measured zeros. The pilot uses the supplied filled representation with a common feature catalog. Applicability to another reference catalog has not been evaluated.

## Compute and verify

The reference runtime uses Python 3.14.3, NumPy 2.4.2, SciPy 1.18.0 and Matplotlib 3.10.8. From this directory, run `python -B test_landscape.py -v` for synthetic checks, including an independent Jensen–Shannon pair, Euclidean distance reconstruction, projection of holdout rows, malformed inputs, subject isolation and feature preservation.

```sh
python -B validation/e02/mimens_metadata.py \
  --abundance "$FILLED_TSV" --ena "$ENA_RUNS_TSV" \
  --hvmgc-metadata "$HVMGC_METADATA_TSV" --accessions "$HVMGC_ACCESSIONS_TSV" \
  --cst "$EXISTING_CST_TSV" --output decision

python -B validation/e02/landscape.py \
  --abundance "$FILLED_TSV" --prefill "$PREFILL_TSV" \
  --metadata decision/metadata.tsv --seed 20261208 \
  --train-limit 384 --test-limit 96 --output pilot
```

Subject ranking uses SHA-256 of the seed and subject ID, with the first floor(one fifth) of subjects placed in internal holdout. Within each role, take one visit per subject in rounds, with the order determined by SHA-256 of the seed and sample ID. Stop at the fixed role limits. Dominant species labels are determined only after fitting and use the first tied feature in frozen feature order. Legends show at most eight most frequent levels plus Other. Existing CST is displayed descriptively. This single-cohort pilot has no external cohort test.

The same rows and species order are reused across Euclidean, Hellinger and square-root JSD. Hellinger uses square-root proportions scaled by sqrt(2). SciPy cross-distances return natural-log square-root JSD, which is scaled by sqrt(log(2)) to obtain base-2 square-root JSD. Direct JSD is retained separately for eigenvalue diagnosis. Each selected Euclidean/PCoA eigenbasis is fit on training rows only. Save training compositions, ordered feature IDs, squared-distance means and loadings in `frozen_model.npz`. For compatible test data, transform and close against the same ordered features, then multiply the double-centered squared cross-distances by the loadings. The report verifies projection onto the selected training axes via re-projection of the training distances, and checks that a held-out projection does not change with batch composition.

The job computes at most 384² distances per exact training matrix and 96×384 per projection, and retains the spectra including negative eigenvalues in `report.json`. The main costs are serial filled/pre-fill input scans, bounded `O(n²p)` pair calculations and `O(n³)` eigendecomposition. Sample coordinates and labels are stored separately with matching row order. Output figures use equal units across their three axes within each panel and are descriptive. An apparent cone requires separate null-model and external-cohort tests.
