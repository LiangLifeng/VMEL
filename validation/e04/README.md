# E04 composition nulls

The analysis uses the E03-B/C frozen species matrix and GTDB R232 crosswalk. Absence in this matrix means a zero in the analysis representation. It conveys no additional evidence of biological absence. All three pair gradients, T_G and T_L are evaluated at 0.6, 0.8 and 0.9. The primary statistic is T_G at 0.8. The orientation of the contrast and the inclusion of the lower ratio boundary follow Issue #5.

## Scale and execution budget

The frozen 19,689 × 2,102 float64 matrix would occupy 316 MiB. The matching CSR contains 276,041 positive cells. The run uses cohort-stratified sparse permutations and exchanges, bounded dense blocks for fitted Dirichlet generation and reconstruction, and fixed-size distance witnesses. A 480² float64 witness distance matrix occupies 1.76 MiB. The exact sqrt-JSD witness is limited to 160 rows. No full pairwise matrix is required. Full-size simulations retain scalar or aggregate summaries and a display witness. The 2,000 and 5,000 row model runs keep one fit and the rank winners in memory as needed.

Pilot sizes 480 and 2,000 each use 20 draws per arm. The full run attempts 199 draws in each arm that passes and 20 in N0. The model grid uses four dimensions in each of NMF, raw FKM and Hellinger FKM and three starts per dimension. With five arms, two sizes and 20 draws, the refit budget is 7,200 starts. Use a Slurm array with bounded concurrency, one BLAS thread per analysis process, and 4 GiB RAM per job initially. Four chain workers or sequential native updates suffice for N2. Expect the high-dimensional Dirichlet arm and exact witnesses to dominate compute. Keep checkpoints and capture elapsed time and RSS in Slurm logs. Check the target filesystem and scheduling queues before copying or submission. Use the 480 and 2,000 pilot to validate these estimates.

## Feasibility rules

- N1 uses independent column permutations within cohort. Every permuted column must reproduce its pre-closure positive value multiset and zero count. If more than 1% of all rows are empty, or more than 5% of a cohort with at least 100 rows is empty, the replicate fails the denominator check. Every empty row stays represented as missing in the evaluated statistics.
- N2a and N2b use a lazy symmetric exchange kernel over immutable value slots. Each slot has a row, abundance, and optional bin. Only species labels move. Fixing the slot proposal groups before simulation makes each legal move and its reverse equally likely. For N2b, two selected slots must share a bin. A positive rectangle exchange moves opposite labels within both rows only when the two counterpart slots also share a bin. The bin edges and all restrictions are frozen in `parameters.json`.
- N2 uses four independently seeded chains starting from the observed feasible matrix. The warm-up ladder is 24, 72 and 216 proposals per positive slot. Each attempt uses 24 diagnostic samples per chain at three-sweep spacing. Invariant checks must pass. Each chain must reach 0.5% acceptance, 20% loss of initial support, 10% change in the set of maximum-abundance labels and 15% relabeling of rare slots, when such slots exist. Rare is a frozen pooled prevalence at most 1%. Report corresponding within-cohort diagnostics. Split rank-normalized/folded R-hat ≤ 1.15 and bulk ESS ≥ 20 are required for pooled T_G, T_L on estimable pilot witnesses, and for support and dominant turnover, while reporting rare turnover, signed edge counts and lag autocorrelations. Trace limits and the failed ladder attempts are retained. Successful diagnostics establish practical movement in these summaries. Reachability of the full constrained state space has not been established.
- N0 is a fitted mathematical check. N2 produces correlated conditional simulations. Reference distributions and their differences from the observation are descriptive for these arms. A formal Monte Carlo p-value for N1 requires exchangeability of the rows within source after conditioning and a valid, defined statistic throughout the randomization. The repeated visits and unknown identities limit that claim for the pooled data. Participant-balanced and externally held-out summaries are reported separately.
- Advance a null arm only after its 2,000-row pilot passes. A smaller pilot can be unavailable under its more restrictive conditional state space. The full-size arms have a separate feasibility check. For N2, confirm the same R-hat and ESS limits on the retained full-size draws used in the comparison. Retain failed chain traces and exclude failed phases from qualified reference intervals.

The per-sample and exchange-chain artifacts stay under the authorized HPC run. Source, aggregate tables and privacy-reviewed visualizations are suitable for the scientific review. Keep Issue #5 open for approval.

## Real and simulated model comparisons

The alignment cost averages full-species basis Hellinger distance and normalized weight MAE on the shared training witness. A rectangular one-to-one assignment precedes allocation of each extra component to its lowest-cost origin. We report ambiguous matches with a cost margin below 0.01. The aggregate basis uses training weight mass. Taxon names are assigned by the unique leading species after alignment, with the reviewed 21-feature lineage used for Gardnerella tags. The weight comparison keeps all defined rows, the nonzero union, the nonzero intersection and the high-weight union as separate views. Archived primary starts remain identifiable by status. Objective-based winners favor convergence, then smallest training objective, then seed.

For the frozen cohort holdouts, match on a 2,000-row training witness or all available training rows when fewer. Evaluate consistency and fit residuals using the archived fixed weights on the holdout. Never use these rows to learn the match. The full-feature Dirichlet training set is the intersection of the three E03-C training folds. Report N1 and N2 holdout contrasts from the source-conditional draws separately from the independent fixed model projection.

The matched refits use 20 seed-dependent subsets at each of 2,000 and 5,000. Accepted sparse null draws are matched by row positions to the real data. Sample positions with an empty N1 result are excluded from all matched arms for that draw. The full-feature Dirichlet arm uses the shared sample size and the same train-only concentration. Original row composition determines the real strata. Each simulated row's composition determines its null stratum. Preserve regional denominators and reporting of gains and losses separately.

Diagnostic references include [fixed-margin swaps](https://doi.org/10.1890/03-0101), [split rank and folded R-hat](https://doi.org/10.1214/20-BA1221), and [local likelihood-based dimension](https://papers.nips.cc/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html). Four chains share the observed feasible starting state and have independent random streams. The practical diagnostics cannot verify mixing across disconnected components of the state space.

## Reproduce the run

Pass the frozen E03-B output, E03-C run and E03-C delivery manifest as absolute input paths. The destination of each command is a new directory under the authorized study run. These commands show one arm and one witness. The parameters file and recorded job invocations give the full sweep.

```bash
e04=validation/e04
common=(--e03b "$E03B_OUTPUT" --e03c "$E03C_RUN" --e03c-delivery "$E03C_DELIVERY_MANIFEST")
python -B -m unittest discover -s "$e04" -p 'test_*.py'
python -B "$e04/run.py" "${common[@]}" --output "$E04_RUN/freeze" freeze
python -B "$e04/stages.py" "${common[@]}" --output "$E04_RUN/observed" observed
python -B "$e04/run.py" "${common[@]}" --output "$E04_RUN/pilot-2000-N2b" null N2b 2000
python -B "$e04/run.py" "${common[@]}" --output "$E04_RUN/full-N2b" null N2b full --pilot-root "$E04_RUN"
python -B "$e04/stages.py" "${common[@]}" --output "$E04_RUN/holdout" holdout
python -B "$e04/stages.py" "${common[@]}" --output "$E04_RUN/witness-2000-0" witness "$E04_RUN" 2000 0
python -B "$e04/deliver.py" "${common[@]}" --output "$E04_DELIVERY" "$E04_RUN" "$(git rev-parse HEAD)"
```

Dependencies are Python, NumPy, SciPy, scikit-learn, Matplotlib, Plotly and a C++17 compiler. A host with the compiler can prepare the shared kernel. Set `VMEL_E04_NATIVE_LIBRARY` to its path and provide the adjacent JSON with the SHA-256 of the source and the binary. This layout was used on the Slurm workers. The run root contains the generated inputs, repeat-level diagnostics and operational receipts. The delivery directory contains review aggregates, binned figures and a manifest referencing the calculation receipts.
