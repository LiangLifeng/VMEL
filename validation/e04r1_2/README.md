# VMEL E04-R1.2 independent ecological landscape validation

The registered primary fold is PRJNA1219227. It uses the admissible Sylph species matrix, frozen GTDB R232 feature order, E04 N2b parameters and R1 connected-region definitions. The base also includes the two reviewed R1.1 corrections. The experiment fits one strict training-only Hellinger PCA and separately applies the historical full-data coordinate system. Region discovery in both tracks excludes held-out records and known subject or BioSample connections.

## Run a fold

Use the pinned CPython 3.14.3 and package [lock](../e04_rarefaction/requirements.txt). Use fresh stage directories on authorized compute. The front end verifies the manifest and input file digests before each consuming stage. To replay the historical E04 native kernel, use the validated library and its companion digest record.

~~~sh
python -B "$CHECKOUT/validation/e04r1_2/test_independent.py"
args=(--e03b "$E03B" --e03c "$E03C" --e03c-delivery "$E03C_DELIVERY"
      --e04-run "$E04" --r1-ab "$R1_AB" --r11 "$R11" --commit "$SHA")
cli="$CHECKOUT/validation/e04r1_2/run_loco.py"
python -B "$cli" prepare "\${args[@]}" --output "$SPLIT"
python -B "$cli" discover "\${args[@]}" --split "$SPLIT" --pilot --output "$FREEZE"
python -B "$cli" project "\${args[@]}" --split "$SPLIT" --freeze "$FREEZE" --pilot --output "$TEST"
python -B "$cli" review "\${args[@]}" --split "$SPLIT" --freeze "$FREEZE" --holdout "$TEST" --pilot --output "$REVIEW"
~~~

For formal execution, use new paths for discovery, projection and review. Replace the pilot flag with `--pilot-receipt "$PILOT_TEST/holdout_manifest.json"`. For formal review also provide `--pilot-freeze "$PILOT_FREEZE"`, the corresponding pilot discovery directory. The receipt verifies which freeze directory was actually used and these two paths can have any names. The formal analysis requires the primary record-level pilot to pass and independently checks the prefix of the formal N2b stream. Train and evaluation runs each use their own N2b constraints. A warm-up, retained-draw or constraint failure leaves the affected null unestimated and preserves its diagnostics. Successful training masks remain available for descriptive evaluation even if the test null is unestimated.

## Interpretation

- Compatibility track uses the full Global fitted coordinates and bounds, with training-only region discovery. Strict track fits only the training Hellinger transform. It uses the E03-B Gram eigendecomposition and fixes each sign by the feature with largest absolute loading. The training project's first three axes and bounds remain fixed during evaluation. OUTSIDE remains in all denominators.
- Both tracks use the R1 support and connectivity rules. Names such as E01 are within-fold ranks. Matching compares full-dimensional observed mean compositions of regions with the same sign. The threshold is Hellinger distance 0.20. One candidate gives a match, multiple candidates give ambiguity, and zero candidates leave the region unmatched. Matching is an annotation. It does not choose evaluation masks or change the primary regional rank.
- Exact sensitivity excludes both sides' cross-role equality links with their known identity connections. It then selects the first frozen row for each composition within each role. The primary split keeps exact repeated compositions as part of the record distribution and reports cross-role duplicates. Component counts with links and unlinked record placeholders are reported separately. BioSample and subject describe distinct units.
- Within-evaluation sensitivities score known identifiers, one record per known BioSample/component, known subject one-visit and exact profiles separately. Their same-row null slices, when available, derive from the held-out cohort's independently fitted N2b. The full evaluation arm is the cohort-specific estimate. Blank numeric cells encode unavailable values with disposition fields.
- Figure HTML is a local aggregate view. The training masks, indices, full signatures and restricted inputs reside in the project compute environment. To run another registered cohort, provide the explicit cohort flag, `--reviewed-primary "$OWNER_APPROVAL"` and `--primary-review-receipt "$PRIMARY_REVIEW/checksums.json"`. The approval lists authorized cohorts and binds the primary formal result's source SHA and SHA256 digest. This check runs before any secondary output is written.

## Source matching on the primary fold

After a verified formal primary result, run the source-specific stage with the same frozen reference, using the exact primary analysis SHA for its input manifests and the source-comparison code SHA for its output manifest.

~~~sh
python -B "$CHECKOUT/validation/e04r1_2/test_matched_sources.py"
python -B "$CHECKOUT/validation/e04r1_2/matched_sources.py" \
  --e03b "$E03B" --e03c "$E03C" --e03c-delivery "$E03C_DELIVERY" \
  --split "$SPLIT" --freeze "$FREEZE" --review "$REVIEW" --commit "$PRIMARY_SHA" \
  --source-commit "$SHA" --output "$SOURCES"
~~~

The primary H/O benchmarks use the unchanged strict record-level training mask across all source sensitivities. Q controls the composition of O by randomly ordering cohorts, then drawing within each with a capacity-limited round robin. Source-equal reference weights are available separately from natural reference counts. The independent distance unit is a fixed identity-separated query record within each comparison, with the same query and training n for the within- and cross-source curves. Density and occupancy use 100 nested draws. Full-space Hellinger summaries use 20 draws and preserve all distances in private arrays to make the repeated exact search tractable. Known-only subject and component arms remain explicitly unassessed at sizes exceeding their shared capacity.
