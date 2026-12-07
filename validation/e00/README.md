# VMEL E00 verification

This package accompanies the [scientific review](../../docs/PROTOCOL_DECISIONS.md) and [theory checks](../../docs/E00_THEORY_CHECKS.md). It contains the exact analysis scripts used for the public Keller archive reconciliation and the deterministic synthetic calculation, along with their aggregate reference results. The input artifacts are versioned in the [manifest](manifest.json).

## Reproduce the Keller audit

The reference run used R 4.2.1 and base R. From the VMEL checkout, clone the public reference and pin its commit. Verify the input SHA-256 values against the manifest before running the audit.

```sh
upstream_dir="$(mktemp -d)"
git clone https://github.com/grp-bork/enterotypes.git "$upstream_dir/enterotypes"
git -C "$upstream_dir/enterotypes" checkout --detach 460130766b5f385ab6777555a2e0a2600cab0c8e
(cd "$upstream_dir/enterotypes" && shasum -a 256 data/motusMatrix_Genuslevel_gtdb_adults_filtered.rds data/metadata.rds data/EnterotypeAssignment_fuzzyClustering_k3_Patel_2020_RIFSYS.tsv)
Rscript --vanilla validation/e00/audit_keller.R "$upstream_dir/enterotypes" | sed -E 's/[[:blank:]]+$//' > "$upstream_dir/keller_audit.tsv"
diff -u validation/e00/expected/keller_audit.tsv "$upstream_dir/keller_audit.tsv"
```

The audit checks metadata key order, membership row sums, class-specific z scores, training EDS and fixed-calibration RIFSYS EDS. It reports all failed scaling candidates alongside the verified formula. The script records its R version in the first row. Compare numeric values within the script's stated tolerances if the runtime formats them differently. The result applies to EDS reconciliation of published strengths. The original FKM fitting session and the live classifier's edge cases remain unverified.

## Reproduce the synthetic calculation

The reference run used Python 3.14.3 and NumPy 2.4.2. Run the script in that environment or compare an alternative environment against the reference.

```sh
scratch_dir="$(mktemp -d)"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B validation/e00/theory.py > "$scratch_dir/theory.json"
python -m json.tool "$scratch_dir/theory.json" > /dev/null
```

Compare the `design`, `simplex`, `same_eas_different_distance` and `off_reference_fuzzifier_sensitivity` sections with [the reference JSON](expected/theory.json). The design and counts should match exactly. Compare floating-point fields within an absolute tolerance of `1e-10` and record the runtime versions. The script has assertions for the known Euclidean rank, JSD diagonal, and fixed-center examples. All lattice points for each of the four specified dimensions are included, with no random seed. This experiment uses synthetic points only.

The Slurm reference run used 1 CPU and 1 GiB, completed with exit code 0, and produced the expected JSON. The manifest records the resource observations and artifact hashes. E00 remains subject to owner sign-off.
