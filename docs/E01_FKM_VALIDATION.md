# E01 fuzzy k-means validation

This experiment implements and checks the E01 portion of the [signed-off protocol](PROTOCOL_V0.2.md). The primary VMEL model closes nonnegative assessable species profiles and uses raw composition coordinates and Euclidean distance. K=2–10 and m=2 with m=1.5 and 2.5 sensitivity are evaluated without requiring a particular K. K=1 is a separately computed centroid baseline. This experiment supplies algorithm evidence. VMEL ecological group count and clinical performance are outside its acceptance scope.

## Versions and replay boundaries

The public [Keller archive](https://github.com/grp-bork/enterotypes/tree/460130766b5f385ab6777555a2e0a2600cab0c8e) is fixed at commit `460130766b5f385ab6777555a2e0a2600cab0c8e`. The upstream fit uses `fclust::FKM(data_used, k=1:15, index="SIL")` after applying the feature filter to the public relative-abundance matrix. The tagged [CRAN fclust 2.1.3 source](https://github.com/cran/fclust/tree/88b266de2c0d1c273023af18c259912c959781ec) uses defaults m=2, one random start, no standardization, convergence 1e-9 and maximum 1,000,000 iterations. Its SIL implementation uses squared Euclidean distances and the largest membership for hard assignment. Its K-vector validator falls back to K=2–6 when a requested K contains 1. The publisher did not specify the exact runtime package version or original RNG state, so the effective historical K search and full original fit remain unconfirmed.

The E01 bounded replay uses R 4.5.3 and fclust 2.1.3 with Rcpp 1.1.1-1.1, RcppArmadillo 15.2.6-1 and MASS 7.3-65. The [published EDS reconstruction](../validation/e00/README.md) uses a separate published-strength reconciliation arm. E01 refits a de novo FKM to a deterministically sampled subset of the released gut matrix to check current runtime behavior. It checks the feature-mask expression including its first-column exclusion before sampling. It uses seed 3347, 320 training and 64 test rows. A diagnostic archived K=3 comparison learns the label permutation on training rows and evaluates on test rows. It measures disagreement without treating the archive's full-data membership as a held-out biological benchmark. It does not select K=3 for VMEL.

## Run and project

Run from the VMEL repository root. The core checks are independent base-R arithmetic. Fit and replay also require the pinned fclust version.

```bash
Rscript --vanilla validation/e01/check_e01.R
Rscript --vanilla validation/e01/run_e01.R E01_RESULTS /path/to/pinned/enterotypes
Rscript --vanilla validation/e01/e01_cli.R fit TRAIN.tsv MODEL.rds 4 2 3347
Rscript --vanilla validation/e01/e01_cli.R project MODEL.rds HOLDOUT.tsv SCORES.tsv
```

The fit CLI accepts one candidate K per call. Each input TSV has a unique `sample_id` column followed by exactly the assessed features in the frozen order. The CLI fails on nonnumeric, negative, missing, all-zero or mismatched inputs. It uses training only for fitting and calibration, then serializes centers, exact feature order, m, K, model geometry, seed and convergence diagnostics. Output includes the full membership and squared distance vectors, raw EAS, minimum distance, top-two margin and entropy. If there are several exact zero distances the VMEL model shares membership equally and flags the tie. fclust 2.1.3 awards all membership to the first zero-distance center. The model records any positive-distance maximum tie within 1e-12 and assigns the hard label by argmax, first on an exact tie.

Within-winning-class calibrated EAS is the negative z-score of the training maximum membership. EDS uses (max training z − z) / (max training z − min training z) with fixed training limits. The implementation retains values outside 0–1 in held-out data and reports insufficient training variation by class. Neither score is a clinical threshold. The model also honors unassessable values as errors during projection. Metadata-level assessment and frozen feature preparation are outside the E01 CLI.

## Scale and acceptance

The synthetic fixture contains 90 rows by 5 features with 78 training and 12 fixed test rows. The native synthetic grid fits 27 combinations and 3 single-center baselines. Report row-sum, independent fixed-center membership, native membership, and objective deltas per case. Gates are 1e-8 for row sums, 1e-6 for independent and native regular memberships, and 1e-8 relative to max(1, objective) for objective deltas. Fixed-center ownership, weighted objectives, exact zero, repeated centers, positive-distance ties, bad rows, calibration edge cases, model serialization, and holdout batch invariance are tested separately.

The pilot product is bounded to the documented small fits. Direct fixed-center projection scales as O(nKp) time and O(np+nK) memory. Native SIL computes pairwise squared distances, with quadratic space and approximately O(n²(p+K)) work per candidate. A complete native silhouette run on 16,772 rows allocates about 2.10 GiB for the distance matrix alone before other objects and uses up to 1,022 matrix columns. The bounded replay limits any native silhouette matrix to 320 × 320 and does not establish production-scale feasibility.

## Observed results

| Check | Verified outcome |
|---|---|
| Synthetic grid | 30/30 cases, including three K=1 baselines. Maximum row-sum error 2.22e-16, independent membership error 5.00e-16, native membership error 3.89e-16 and objective error 4.44e-16. |
| Deterministic edge cases | Exact and repeated zeros, positive-distance ties, invalid inputs, weighted objective, label permutation, frozen projection and calibration edge cases passed. |
| Synthetic model CLI | A serialized K=4 fixture model and its 12 held-out projections passed the row-sum assertion. K=4 is one CLI control, independent of candidate selection. |
| Keller subset | 16,772 source profiles and 1,022 retained features, bounded to 320 fit and 64 held-out rows. The requested 1:15 grid and explicit 2:6 produced identical centers, memberships and criteria. K=6 had the highest tested silhouette, 0.333842. |
| Keller fixed-center verification | Native compared to independent vectorized membership error 4.44e-16, fitting objective discrepancy 5.33e-15 and scalar held-out membership error 1.67e-16. |
| Historical K=3 diagnostic | Training label agreement 97.19%, held-out agreement 95.31%, held-out membership mean absolute error 0.05418 and maximum error 0.14891. The historical full-data output was not reproduced by the bounded refit. |
| EDS reconciliation | Re-ran the previously published E00 archive audit with its original inputs and held-out RIFSYS witness. Both assertions passed under R 4.5.3. |

The numerical and behavioral gates passed on Slurm with the candidate source at `c2f76e705888ae9b37358f22abe82c706aeb7f8f`. The replay used two allocated CPU cores, a 4 GiB allocation and one BLAS thread. Compute ran on the `gpu` partition as a CPU job. Program elapsed time was 12.55 seconds, maximum RSS 587,232 KiB and exit code 0. The subsequent documentation commit records that evidence without changing the tested computation.

## Public aggregate evidence

The [manifest](../validation/e01/manifest.json) records environments, source commits, seed and output checksums. The [aggregate tables](../validation/e01/expected/) retain all synthetic cases, the distinct zero-distance policies, the bounded Keller grid/replay and the disagreement with archived K=3 strengths. The stage review accepted the E01 numerical scope. Full historical FKM refitting remains outside the next VMEL development stage.
