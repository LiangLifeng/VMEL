# Residual ecological landscape audit

R1 uses the accepted E04 input and N2b reference. The study baseline is ec4f6d24f77ad1dc9461cf33c9cbe14acbf90209. Coordinates use the unchanged E03-B Hellinger axes. Composition and space are analysed first. The resulting region grid is locked before R1-C.

R1-A repeats the E04 pair measurements and decomposes the differences from the N2b arithmetic means. Each joint distribution includes the denominator of all records. The pair middle fraction uses its own eligible denominator within each draw.

R1-B reports observed occupancy minus mean N2b occupancy in percentage points. The 18³ grid uses the real E03-B bounds. Overflow retains its global denominator and its own accounting. Two-dimensional displays marginalize each draw across the third axis. A connected area uses face-adjacent cells of the same sign. The sign rule requires ten observed or expected records and placement outside the two central reference quantiles. This rule locates differences descriptively. Regions are numbered by absolute net mass within each sign. The two largest of each sign are labelled in the main figure. All cells and regions remain in the tables.

The signed species contribution uses the sum of the closed species abundances in a region divided by the full study size, minus the N2b expectation under the identical definition. It sums to the signed occupancy difference. The region tables also report conditional mean abundance and prevalence for both arms. Zero occupancy leaves conditional composition undefined. The 9³ and 36³ grids and frozen E04 subsets test sensitivity to binning and source composition.

R1-C uses the E04 matched 2,000 and 5,000 row witnesses and the archived rank and seed settings. Selected region rows are then evaluated using within-rank seed alignment and between-rank weight alignment. Anchors follow the E04 full-feature matching rule. Region names describe a spatial difference relative to the conditional reference. They do not imply a discrete state, clinical status, or temporal process.

## Run

Run python -B validation/e04r1/test_residuals.py for the small controls. The HPC executor supplies the same E03-B and E03-C frozen paths as validation/e04 and the previous E04 run root through --e04-run. Run audit.py --pilot to exercise the path on the frozen 2,000 row witness. Run audit.py with a fresh output directory for the formal A/B audit. The A/B manifest records replay, archived witness equality, cohort accounting, grid closure and result digests. The formal data and intermediate region grid remain on authorized storage.

Use stability.py with the completed A/B directory supplied to --ab. Run the witness command for both sizes and all 20 registered E04 repetitions. The collect command verifies their receipts. The comparison uses total variation of per-record composition weights after the E04 alignment. Within-rank seed pairs are averaged within each matched draw before comparing both arms. Rows with fewer than ten defined records on either side remain in the detailed table and are absent from the paired summaries.
