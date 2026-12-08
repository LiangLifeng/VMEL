# E03 representation comparison development baseline

This baseline combines the [signed v0.2 protocol](PROTOCOL_V0.2.md), [E01 numerical validation](E01_FKM_VALIDATION.md) and [E02 MiMens pilot](E02_LANDSCAPE_VALIDATION.md) for [Issue #4](https://github.com/LiangLifeng/VMEL/issues/4). The stage review accepted E01 numerical validation and the E02 single-cohort trial. The source and aggregate results are available for review. The baseline sets the next experiment's scope.

E03 begins with [landscape construction and scale validation](E03_LANDSCAPE.md). The six comparison arms below are E03-C.

| Input | Published commit |
|---|---|
| v0.2 protocol | `31c216108f64d9347c83385a3474fc41aa324166` |
| E01 FKM and aggregate checks | `04e0e12a73f5f46bdaa593d7c371514d27744d6a` |
| E02 pilot and aggregate checks | `8f12e4c0d68e853978887e29f38f5f1b2548c135` |

## Comparison arms

| Arm | Method | Question |
|---|---|---|
| A | FKM on closed abundance in Euclidean geometry | How consistently do profiles associate with fixed ecological centers? |
| B | FKM in Hellinger geometry | How do reference centers and memberships change when raw abundance differences are downweighted? |
| C | PAM with square-root JSD | How reproducible are medoid assignments under a composition-aware distance? |
| D | NMF on closed abundance | How well do nonnegative basis compositions reconstruct held-out profiles? |
| E | FKM on normalized NMF coordinates | Does a second-stage center model add reproducible structure in the composition-weight space? |
| F | Existing NMF-CST labels | How does the historical descriptive representation correspond to the fitted arms? |

Run K or rank 2–10 where applicable with multiple fixed seeds, retaining a single-center or single-component baseline where defined. The historical NMF-CST labels are fixed comparators. VALENCIA may enter only after verified taxonomy compatibility. Preserve the distinction between FKM membership and NMF mixture-like weights. For NMF, normalize each basis row and inversely rescale its coefficients so the original reconstruction is preserved. Project held-out rows against fixed centers, medoids or basis as appropriate.

## Acceptance focus

1. **Stability.** Compare centers, medoids and basis components after label/component alignment. Use training-only seeds and subject-level resampling. Report convergence failures, seeds, effect sizes and uncertainty.
2. **Geometry.** Compare complete species-space distances, 3D projections and views through axes 4–10 on matched rows and features. Report pairwise rank agreement, local neighbor retention and ties, per-axis inertia, truncation or negative-inertia diagnostics where relevant. Test the equivalence of Hellinger PCoA and PCA/SVD on the centered square-root abundance matrix before relying on the scalable route. For species contributions, distinguish contributions to pairwise distance from contributions to recoverable axes or reconstruction residuals.
3. **Reconstruction.** Define an explicit center-weighted FKM reconstruction alongside normalized NMF and assess both on the same held-out compositions. Freeze the mapping back to closed abundance for transformed models before viewing outcomes. Use the same evaluation metrics and zero-handling rules in all comparable arms.
4. **Concordance.** Align labels or components from training evidence. Measure continuous and hard-assignment concordance separately; include when membership magnitudes and mixture weights agree or diverge.
5. **Participant balance.** Compare sample-weighted fits with subject-balanced fitting or resampling. Record visits per participant and perform uncertainty calculations at participant level.
6. **Scale.** Compare the existing 480-sample pilot with the 1,167 eligible MiMens visits using fixed subject splits and the same feature contract. A larger development arm must preserve the held-out people and keep their visits outside training. Report memory, time, I/O and projection behavior. The 19,866-sample table is available for input audit and later cohort qualification, with no cohort-wide fit in this comparison.

Freeze the evaluation geometry, metrics and split before looking at held-out outcomes. A silhouette from one metric space cannot rank algorithms across different spaces on its own. Record failures and negative results, including disagreement across geometries and cohort sizes.

## Downstream evidence

Preserve the available subject keys, visit day or date, menstrual context and original MiMens VCD labels with provenance and explicit missingness in the authorized project environment for a later longitudinal phase. Event labels and time information are excluded from E03 model fitting and K selection. MiMens is an internal development cohort. An external cohort and the formal composition nulls are separate evidence for E04 or later stages. This baseline introduces no state count or tri-vertex conclusion.
