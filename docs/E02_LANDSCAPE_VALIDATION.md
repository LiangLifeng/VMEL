# E02 species-level landscape validation

This single-cohort pilot applies the [signed v0.2 protocol](PROTOCOL_V0.2.md). The [manifest](../validation/e02/manifest.json) identifies the tested computation and rendering commits, software versions and checksums. The [public aggregate results](../validation/e02/expected/) cover profile QC, admission, model diagnostics, dominance/CST counts, and the named-species-only comparison.

## Cohort and inputs

The input is the designated HVMGC V1.0 Sylph species-level taxonomic abundance table and its aligned, pre-fill export. The full 19,866-sample by 2,102-feature input had no invalid or zero-mass profiles in this audit and no filled/pre-fill value disagreement. The pre-fill snapshot had 1,861,959 missing cells. The export does not establish read-level classified fraction or complete feature assessability.

MiMens PRJEB37731 contains multiple sample types. Use the published secondary accession interval ERS14864440–ERS14865713 for the vaginal shotgun subset. Reconcile ENA run accession, BioSample and subject-plus-visit alias with the HVMGC accession and cohort tables. The inclusion logic uses nonpregnant HVMGC metadata and the MiMens enrollment age range. Existing NMF-CST labels are retained as descriptors. The 1,264-run archive interval yielded 1,167 matched and eligible records from 49 subjects. The other 97 runs were absent from the supplied matrix. [MiMens shotgun study](https://doi.org/10.1186/s40168-024-01870-5) · [MiMens cohort study](https://doi.org/10.1093/humrep/deac094)

## Reproduction entrypoints

Run from the VMEL source root with Python 3.14.3, NumPy 2.4.2, SciPy 1.18.0 and Matplotlib 3.10.8. The test uses generated fixtures. The real-data commands require the project-authorized input files and an ENA read-run snapshot with the fields used by the adapter.

```sh
python -B validation/e02/test_landscape.py
python -B validation/e02/mimens_metadata.py --abundance "$SYLPH_FILLED" \
  --ena "$ENA_READ_RUN" --hvmgc-metadata "$HVMGC_METADATA" \
  --accessions "$HVMGC_ACCESSIONS" --cst "$NMF_CST" --output "$ADMISSION_OUT"
python -B validation/e02/landscape.py --abundance "$SYLPH_FILLED" \
  --prefill "$SYLPH_PREFILL" --metadata "$ADMISSION_OUT/metadata.tsv" \
  --seed 20261208 --train-limit 384 --test-limit 96 --output "$PILOT_OUT"
python -B validation/e02/render_pilot.py --coordinates "$PILOT_OUT/sample_coordinates.npz" \
  --assignments "$PILOT_OUT/sample_assignments.tsv" --metadata "$ADMISSION_OUT/metadata.tsv" \
  --output "$FIGURES_OUT"
```

The ENA snapshot is a `read_run` filereport for PRJEB37731 with fields `run_accession,sample_accession,secondary_sample_accession,library_strategy,scientific_name,sample_alias,library_name,experiment_alias,sample_title,instrument_model`. Its digest is in the manifest. [ENA project](https://www.ebi.ac.uk/ena/browser/view/PRJEB37731)

## Results and scope

The pilot uses the same 480 profiles, 2,102 species-level features and closure for Euclidean, Hellinger and square-root JSD. The feature universe includes 114 lineage-qualified unnamed SGBs. The training reference uses 384 samples from 40 participants. Fixed-reference projection uses 96 samples from nine other participants. There is zero subject overlap. The maximum fixed-reference training reprojection discrepancy was below 5e-15. The three-axis positive inertia was 86.93%, 68.55% and 66.53%, respectively. The direct-JSD diagnostic has 13.46% negative absolute inertia. Hellinger and square-root JSD have a Spearman correlation of 0.9962 for distances in these three-dimensional coordinates.

The stage review accepted this single-cohort trial. Complete original-space agreement, local neighborhood retention, higher dimensions, formal triangle/cone hypotheses and external-cohort generalization await their corresponding tests. Repeated visits are represented in the development pilot, with subject grouping enforced for splitting. The original run, sample-level coordinates and frozen real-data model remain in the project's authorized computing environment.
