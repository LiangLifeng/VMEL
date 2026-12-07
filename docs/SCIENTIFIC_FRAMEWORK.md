# VMEL scientific framework — v0.1

Status: proposed research protocol, 2026-12-07. It records hypotheses and design constraints, not validated findings.

## 1. Central question

Can the vaginal microbiome be represented in a reproducible continuous ecological landscape, and can its current position and species-internal functional variation explain or predict future ecological transitions and clinical outcomes?

Scope in v0.1: vaginal samples, primarily reproductive-age, with other life stages and specimen sites explicitly stratified rather than silently pooled. Generalization to the wider reproductive tract is a separate research question.

## 2. Origin and adaptation

Keller et al. (2026) studied 16,772 fecal metagenomes from 129 studies and 38 countries, using fuzzy k-means (FKM) to quantify membership in compositional states. Their EDS inverts the strongest membership, then standardizes and scales it. See Fig. 1, Fig. 5 and Methods pp. 13–15. FKM was applied to the relative abundance matrix; JSD-based PCoA was used for visualization.

The transferable idea is a continuous compositional landscape with regions of preferential density, not the assumption that all typical states are healthy. In the vaginal niche a disease-associated community can be highly typical and persistent. A mixed composition can be healthy, recovering or deteriorating. Typicality, clinical health, dynamics and measurement reliability are different quantities.

## 3. Hypotheses (testable and falsifiable)

- H1: species-level profiles support reproducible preferential community configurations across cohorts, potentially connected by gradients. The number, identity and shape of states are unknown.
- H2: ambiguity of assignment and absolute deviation from reference configurations are complementary, and distinguish mixed from out-of-reference samples.
- H3: independently defined health-reference deviation provides clinical information beyond hard CST, dominant species abundance, Lactobacillus abundance and Shannon diversity. Incremental benefit over the full species profile is an empirical predictive question, not new molecular information.
- H4: within-person temporal trajectories distinguish persistent, recovering and relapsing states beyond cross-sectional composition. Membership is not temporal stability.
- H5: within comparable species-level states, species-internal functional potential (e.g. PIFM in L. iners or L. crispatus) predicts future transition or relapse beyond composition, host factors and treatment history. Functional association is not causation.

## 4. Candidate ecological succession

L. crispatus, L. iners and Gardnerella-associated communities are candidate endpoints to test, not predetermined centers. In BV treatment, L. iners may serve as a pioneer population for some individuals after antibiotics, followed by transition toward a Lactobacillus-rich state, persistence, or recurrence of a BV-associated community. Direct and alternative paths must be retained. Differences in L. iners functional programs may help explain branching; variation in L. crispatus may help explain persistence. Neither is established. Gardnerella is a genus with several species; avoid conflating it with G. vaginalis.

A triangle in ordination may arise simply from three abundant components and closure, or from distance/projection choices. Compare with compositional mixture nulls and across independent cohorts; do not infer ecological attractors, basin depths, or direction of motion from a PCoA figure or density alone. Longitudinal transitions, persistence and perturbation/recovery evidence are needed even to propose alternative stable states.

## 5. Research layers

1. Species-level landscape: NMF, FKM, PAM, existing CST and PCoA; compare rather than assume equivalence.
2. Ecological measurement: EAS (assignment ambiguity), EDvS (reference deviation), VDS (health-reference deviation).
3. Clinical validation: independent outcomes; calibration and generalization, including asymptomatic non-Lactobacillus-dominant states.
4. Dynamics: observed transitions and resilience after perturbations, with irregular sampling and repeated individuals.
5. Functional determinants: optional integration of read-supported species-internal functional features; no dependency in Phase 1.
6. Translation: future prediction only after prospective/temporal and external validation; not a clinical diagnostic.

## 6. Prior art and interpretation

- Keller et al., *Microbiome* 14:235 (2026), DOI [10.1186/s40168-026-02531-5](https://doi.org/10.1186/s40168-026-02531-5). Upstream [code](https://github.com/grp-bork/enterotypes); pin version and compare published Methods before claiming replication.
- VALENCIA reference CST classification, vaginal topic modeling, and manifold-based analyses are important prior art; E00/E03 must audit their primary publications and exact reference compatibility before asserting novelty.
- Dillen et al., *The female urogenital microbiome: Ecological insights, therapeutic strategies, and molecular mechanisms*, DOI [10.1016/j.chom.2026.03.015](https://doi.org/10.1016/j.chom.2026.03.015): reviews gradients and complementary topic/network representations.
- Bloom et al., *Vaginal microbiota impacts of a Lactobacillus crispatus live biotherapeutic and predictors of colonization in randomized controlled trial*, DOI [10.1016/j.chom.2026.03.003](https://doi.org/10.1016/j.chom.2026.03.003): longitudinal post-MTZ succession and composition/strain changes; motivates testing rather than assuming the pioneer hypothesis.

## 7. Decision policy

Failure to reproduce three endpoints, or lack of incremental clinical value, is a valid result. Prefer the simplest representation supported by data. Freeze choices before external testing. Public documentation must not contain identifiable, restricted or unpublished sample-level data. Research protocol revisions require explicit rationale and versioning.
