# VMEL experiment roadmap — v0.1

Each experiment is an independent GitHub Issue with inputs, outputs, prerequisites and acceptance criteria. Numerical grid and metrics are proposed defaults; changes require a documented rationale before external evaluation. A negative scientific finding is not an engineering failure.

| ID | Phase | Objective | Prerequisites |
|---|---|---|---|
| E00 | P0 | Review/freeze theory, literature, data and math contracts | None |
| E01 | P0 | Reproduce source FKM methodology, validate implementation | E00 |
| E02 | P0 | Audit species data and construct ecological landscape | E00 |
| E03-A | P0 | Audit and construct the large-scale species-level landscape | E01,E02 |
| E03-B | P0 | Evaluate geometry and continuity across nested sample sizes | E03-A |
| E03-C | P0 | Compare direct FKM, NMF, PAM, CST, and NMF+FKM | E03-B |
| E04 | P0 | Test state number, cross-cohort robustness and compositional nulls | E03 |
| E05 | P1 | Assignment ambiguity (EAS) | E04 |
| E06 | P1 | Absolute ecological deviation (EDvS) | E04 |
| E07 | P1 | Health-reference deviation (VDS) | E02,E04 |
| E08 | P1 | Clinical associations and independent validation | E05,E06,E07 |
| E09 | P2 | Observed longitudinal transitions | E04,E08 |
| E10 | P2 | Recovery/resilience and clinical recurrence prediction | E09 |
| E11 | P3 | Incremental PIFM functional determinants | E10 |

## Execution gates

P0: establish data integrity, mathematical correctness, and reproducible representations. No clinical fitting is used to select the primary ecological structure.

P1: quantify geometry and validate clinical relevance separately. Use held-out cohorts and uncertainty, not significance alone. P1 can fail to support VDS as a useful marker.

P2: use real longitudinal timing and clinical follow-up. Cross-sectional pseudo-trajectories cannot validate prediction or causality.

P3: add species-specific functional potential only after baseline models and temporal validation are available. Do not rebuild PIFMflow in VMEL.

## Delivery expectations

For every Issue: a dedicated branch or PR, exact CLI/config, pinned environment, unit tests, machine-readable results, figures, interpretation and limitations, and an immutable commit/checksum manifest. Avoid heavy computation until a small end-to-end smoke test passes. Report failed runs and exclusions, not only successful samples.

No production clinical decision thresholds are established by this plan. E00 owner review is required before formal scientific protocol freeze. Code and scientific validation have not yet been performed.
