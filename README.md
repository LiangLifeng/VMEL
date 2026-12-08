# VMEL

**Vaginal Microbiome Ecological Landscape**

A research-oriented computational framework for characterizing the continuous ecological landscape, ecological states, dysbiosis and temporal transitions of the vaginal microbiome.

## Scientific objective

Represent vaginal microbial communities as positions in a continuous ecological space rather than only as discrete community state types (CSTs). Test whether ecological typicality, deviation from common community configurations, and deviation from clinically supported healthy reference communities capture complementary information. Ultimately investigate whether intraspecies functional heterogeneity helps explain differences in ecological transitions.

VMEL is an independent research project. PIFM-based functional analysis is a later integration, not a requirement for the initial species-level experiments.

## Development principles

- Do not assume the number of ecological states, three endpoints, or the existence of alternative stable states.
- Distinguish compositional structure, ecological typicality, host health, temporal stability and future risk.
- Learn reference models on training data only and project independent samples into fixed models.
- Require reproducible, cohort-aware computational experiments and report negative results.
- Start from existing species-level relative-abundance profiles (e.g. sylph); do not require new sequencing.
- This is research software, not a validated diagnostic or clinical decision tool.

## Documentation and roadmap

- [Signed-off v0.2 protocol](docs/PROTOCOL_V0.2.md)
- [Scientific framework](docs/SCIENTIFIC_FRAMEWORK.md)
- [Mathematical definitions and candidate metrics](docs/MATHEMATICAL_DEFINITIONS.md)
- [Data and reproducibility contract](docs/DATA_CONTRACT.md)
- [Experiment roadmap](docs/EXPERIMENT_ROADMAP.md)
- [E03 landscape and sample-size validation](docs/E03_LANDSCAPE.md)
- [E03-B global ecological landscape design](docs/E03B_GLOBAL_DESIGN.md)
- [E03-B global ecological landscape scientific review](docs/GLOBAL_LANDSCAPE_REPORT.md)
- [E03 model comparison baseline](docs/E03_DEVELOPMENT_BASELINE.md)
- [E03-C model comparison methods](docs/E03C_METHODS.md)
- [E03-C scientific review](docs/E03C_MODEL_COMPARISON_REPORT.md)
- [Agent development instructions](AGENTS.md)

The owner signed off protocol v0.2 for species-level development on 2026-12-08. No ecological or clinical claims have yet been validated in this repository. Code implementation follows the experiment issues and their acceptance criteria.

## Primary inspiration

Keller et al. (2026), *Refined enterotyping reveals dysbiosis in global fecal metagenomes*, Microbiome 14:235. DOI: [10.1186/s40168-026-02531-5](https://doi.org/10.1186/s40168-026-02531-5).
