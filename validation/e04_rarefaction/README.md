# E04-R1.1 landscape rarefaction

This experiment measures how finite record collections represent the frozen E03-B landscape and the full 2,102-feature Hellinger space. The E04 null and R1 masks remain fixed. C1 describes the finite empirical reference. C2 uses fixed held-out queries for full-dimensional distances and pairs real subsamples with the identical row indices of every frozen full-null draw. C3 compares H and O at equal sizes and leaves each target cohort and all known identity-connected records out of the matched control pools.

## Execution

Use CPython 3.14.3 with the versions in [requirements.txt](requirements.txt). The lock includes the inherited scikit-learn and Plotly imports as well as NumPy, SciPy, Matplotlib and their supporting packages. The installed version of each distribution is recorded by the isolated smoke test. Set BLAS threads to match allocated CPUs.

~~~sh
python3.14 -m venv vmelenv
vmelenv/bin/python -m pip install -r "$CHECKOUT/validation/e04_rarefaction/requirements.txt"
. vmelenv/bin/activate
~~~

For formal N2b replay, the project runtime can supply the certified native library via the documented environment variable. Building a replacement locally requires a C++17 compiler. Run the synthetic controls, then the workflow from a fresh working directory on authorized compute. E03-B and E03-C inputs and the historical full E04 N2b and R1 A/B directories are required.

~~~sh
python -B "$CHECKOUT/validation/e04_rarefaction/test_rarefaction.py"
python -B "$CHECKOUT/validation/e04_rarefaction/run_rarefaction.py" \
  --e03b "$E03B" --e03c "$E03C" --e03c-delivery "$E03C_DELIVERY" \
  --e04-run "$E04" --r1-ab "$R1_AB" --commit "$SHA" --output "$OUT" --pilot
~~~

Drop the pilot flag and choose a new output path for the formal run. The inherited E04 configuration can be supplied through the inherited parameters argument. The formal run checks the first 20 replayed CSR matrices and all 199 gradient records, the joint histogram and the frozen R1 regional mask. The pilot reads 20 archived CSR witnesses. Formal execution uses the same archived native kernel when its path is set through VMEL_E04_NATIVE_LIBRARY and passes its existing binary and source digest checks.

## Reading the results

- Global and population-specific reference weights are explicit. Q uses capacity-limited round-robin draws with random source ordering and within-source permutations. Its global reference uses original record mass. Its own reference gives equal total mass to each source. At full record capacity the Q draw recovers the natural empirical counts.
- Grid occupancy and mass in the 9³, 18³ and 36³ frozen ranges include thresholds of 1, 5 and 10 supporting records. OUTSIDE is a separate category and enters total variation. For dominant and mixed strata, a cell is assigned when strictly more than half its reference records qualify. Dominance uses a focal abundance of at least 0.8. Intermediate composition uses the E04 pair definition among non-dominant records. The old 2D histogram edges are audited against direct sample classifications and remain unchanged.
- Candidate fullspace radii use the training-only distribution of 1-NN on up to 480 calibration queries against up to 2,000 identity-disjoint training anchors. Each H or O evaluation witness uses the same calibration for both training sources. Reported identity exclusions apply to recorded subject or specimen links. Unknown subjects are tracked separately. In the exact composition sensitivity, both identity and exact profile equality are held apart. The one-visit sensitivity retains unknown subjects.
- Residuals for each prefix target the respective pool's full conditional field and the Global field. Correlations use the union of observed or null mass across both draws and return a missing value when variance is zero. The full-null slice preserves the archived null constraints at the original levels. Subsample margins may change. Composition gradient null means average per-draw defined ratios, with original numerators and denominators and a record of valid draws.
- The main coverage threshold is the smallest measured n where at least 90% of repeated draws meet the stated criterion. Repeats are nested within seeds and intervals are descriptive. The isolated-query thresholds are limited to the common usable H/O training capacity. C3 hypergeometric probabilities describe a uniform draw from a specified finite donor pool. The local interactive view uses aggregate cell centers from one fixed seed.
- Blank numeric cells in TSV encode undefined or inapplicable values. Detailed indices and N2b slices are restricted. Review the aggregation and disclosure rules before exporting any figures or tables externally.
