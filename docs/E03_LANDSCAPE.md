# E03 landscape and sample-size validation

[Issue #4](https://github.com/LiangLifeng/VMEL/issues/4) prioritizes a cross-sectional species-level landscape and its scale diagnostics ahead of model comparison. The [signed v0.2 protocol](PROTOCOL_V0.2.md) governs admission, closure, distances and splitting. The [prior development baseline](E03_DEVELOPMENT_BASELINE.md) records the six comparison arms for E03-C.

## E03-A

Audit the designated HVMGC V1.0 Sylph export (19,866 candidate profiles, 2,102 named or lineage-qualified species-level features) against its pre-fill counterpart. Resolve specimen site, reproductive life stage, pregnancy, specimen identity, participant and cohort against source records before admitting a row. Retain unresolved specimens as explicit audit outcomes. Distinguish missing pre-fill cells from explicit zeros and keep read-level classified fraction and feature assessability unknown where source metadata do not establish them. Use the E02 feature order and positive retained mass for row closure.

Preserve the exact 480 E02 samples and the 40/9 participant role assignment as a historical anchor. Carry all visits from those nine participants into the internal holdout. A separate nested sampling frame uses 480, 1,000, 2,000, 5,000, 10,000 and all currently eligible profiles. Select by cohort, participant and visit in seeded rounds that prioritize new participants over repeated visits and rotate across cohorts. Freeze membership and roles before fitting. The full development training pool defines a separate common reference for each distance. Project all held-out rows with the fixed reference. Use a common camera and axes across sizes within each geometry. Mark sizes above the audited denominator as unavailable.

For a designated natural population, use the owner-approved source group as the reference and rarefaction frame. Carry unresolved clinical and identity fields as unknown. Candidate repeat aliases can define a sampling unit for balancing, and source rows retain their original sample IDs. Project MiMens witnesses from their separate origin into this fixed reference. The projected comparison is optional in the interactive view and the figure denominators count the natural population.

Use exact centered PCA on closed abundance for Euclidean and on square-root abundance divided by √2 for Hellinger. The centered observation Gram matrix equals the double-centered squared-distance matrix. Refit independently at each attainable size and compare the reduced geometries with the common reference for the same samples. Verify exact PCoA agreement on the accepted E02 training and projected rows. Use base-2 √JSD with exact PCoA through 1,600 reference rows. At larger scales, compare the prespecified landmark counts with exact PCoA on a bounded witness with separate alias or participant groups. Use the first size passing 0.98 Spearman correlation for held-out three-axis pair distances, 0.75 mean top-ten neighbor recovery, and 0.12 rigidly aligned relative RMSE. Re-select landmarks from each independent refit in evenly spaced positions of its seed-frozen training order.

The **Ecological landscape rarefaction** panels display the same coordinates colored by dominant species, prior NMF-CST, the source-coded clinical phenotype and cohort. Show missing categories and their coverage. Provide a self-contained rotatable 3D view. Keep the release of sample-level figures, coordinates and model files within the project environment.

### Reproduce the bounded run

Use the recorded versions of Python, NumPy, SciPy, Matplotlib and Plotly. Supply a locally audited sample TSV with `sample_id`, `specimen_id`, globally scoped `subject_id`, `cohort_id`, `role`, `specimen_site`, `life_stage` and `pregnancy`. Rows with `training` and `holdout` roles follow the signed v0.2 primary-stratum criteria. Designated natural samples use role `population`, a documented `admission_basis`, and a known subject or provisional `sampling_unit` for resampling. Include `nmf_cst` and `clinical_phenotype` where documented. Preserve clinical definitions at source. Provenance and upstream candidate dispositions belong in the project audit.

```sh
python -B validation/e03/test_rarefaction.py -v
python -B validation/e03/rarefaction.py --abundance "$SYLPH_FILLED" --prefill "$SYLPH_PREFILL" \
  --admission "$ADMITTED_TSV" --feature-order "$E02_FEATURES" --e02-assignments "$E02_ASSIGNMENTS" \
  --output "$E03_RESULTS"
python -B validation/e03/render.py "$E03_RESULTS"
```

`report.json` records input hashes, the paired profile audit, scale coverage, 3D agreement, weighting sensitivity and original-composition gradient counts. `coordinates.npz` uses the row order in `landscape_samples.tsv`. The `rows_<size>` arrays in `refit_coordinates.npz` map scale-specific coordinates back to that table, with projected comparison rows following the landscape rows. `frozen_reference.npz` contains full feature order, PCA means and loadings, and √JSD reference rows and projection parameters. Scale-specific fits use training rows only.

## E03-B and E03-C

The [E03-B scope decision](E03B_GLOBAL_DESIGN.md) governs the whole-catalog landscape. E03-C remains gated on the E03-B scientific review.

Record newly occupied cells of a frozen 3D reference grid, participation and cohort coverage, concentration in projected neighborhoods, original-space and projected distance agreement, and stability under independent size-specific refits. Use prespecified abundance fractions of *L. crispatus*, *L. iners* and Gardnerella for pairwise gradient witnesses in the original closed profiles, while retaining Gardnerella features as separate species in the matrix. Report counts over composition bins with independent participant and cohort denominators. Preserve empty bins and metric disagreement. Longitudinal direction, stability and causal interpretations require downstream evidence. E04 evaluates compositional nulls and cross-cohort generalization.

For GTDB R232, `--gardnerella-crosswalk` accepts sourced exact identifiers from the frozen feature list. The bundled [crosswalk](../validation/e03/gardnerella_gtdb_r232.tsv) follows the historical Gardnerella lineage, including named or numbered species under GTDB *Bifidobacterium*. The HVMGC species representatives inside the GTDB R232 clade containing the literature anchors add `sp947088155`, `sp947252975` and `vaginale_J`. Representative `sp959020145` falls outside this clade. The crosswalk affects this abundance summary only. The feature columns, ordination and dominant species legends retain original GTDB names. Unresolved *Bifidobacterium* features remain individually available with their abundance coverage reported.

After the landscape and scale diagnostics, compare the six models defined in the E03 baseline.
