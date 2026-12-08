# VMEL — development instructions for coding agents

Read README and all docs/ protocol files before work. Use separate branches for each experiment and respect prerequisite gates. E01 and E02 may proceed in parallel under the signed-off v0.2 protocol.

- The science contract separates assignment ambiguity, ecological deviation, clinical health, temporal stability and measurement reliability.
- Do not hardcode K=3, LC/Li/Gardnerella endpoints, healthy CSTs, universal disease thresholds, or obligatory Li transitions.
- First reproduce upstream R FKM behavior, pin upstream commit and dependencies, then implement alternatives separately. No claims of exact reproduction without numerical evidence.
- Use versioned fixed model objects for held-out inference. Keep all subject and cohort splits leakage-free; no test-set-derived filtering, normalization, reference fitting or model selection.
- Do not use PCoA coordinates alone as biological proof. Include compositional nulls and cohort sensitivity; distinguish mathematical structure from ecology.
- Use synthetic data for deterministic numerical tests. Use real data for biological validation only when provided or appropriately accessible; never fabricate outcomes, cohort counts or results.
- No restricted datasets, private identifiers, HPC locations, credentials or patient metadata in the public repository.
- Prefer simple reproducible CLI, structured TSV/JSON outputs and conda-compatible dependencies. Language/package choices beyond upstream replication remain open until evidence supports them.
- Open a focused PR and attach report, artifact manifest, commands, runtime and tests. A negative hypothesis is a valid scientific outcome. Do not close an Issue as scientifically validated without actual results and owner review.
- Protocol changes require documentation and versioning; report unresolved scientific decisions instead of silently changing definitions.
