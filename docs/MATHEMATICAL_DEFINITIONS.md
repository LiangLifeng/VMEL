# Mathematical definitions — v0.1

Candidate specification for implementation and review. Do not treat metrics as clinically validated or assume K=3.

## 1. Input and geometry

Let X be an n × p nonnegative species-abundance matrix. For a sample with a positive total, define x_i = X_i / sum(X_i). Preserve the full taxonomic feature universe, original identified mass, unresolved fraction, and quality metadata. Reject all-zero and nonfinite rows rather than imputing uniform composition. Absent vs unassessed features must be distinguished. Closure is explicit and identical for training and projection.

Primary replication geometry: raw relative abundance, Euclidean FKM. Sensitivity analyses: square-root abundance (Hellinger geometry) and composition-aware alternatives with explicit zero handling. For JSD, use log base 2, 0 log 0 = 0, and distance d_JS = sqrt(JSD). Do not conflate JSD with its square root. Use PCoA for visualization; do not infer stability from plots or fit on truncated PCoA coordinates as the primary method. Record negative eigenvalues, axis variance and any corrections. Report out-of-sample projection method.

## 2. Fuzzy k-means

For K >= 2 and fuzzifier m > 1, minimize

$$J_m(U,C)=\sum_{i=1}^{n} w_i\sum_{k=1}^{K} u_{ik}^{m}\lVert x_i-c_k\rVert_2^2$$

subject to u_ik >= 0, sum_k u_ik = 1. Default replication arm uses w_i=1; cohort-balanced weights/subsampling are separate robustness arms. For positive distances:

$$u_{ik}=\left[\sum_{j=1}^{K}(d_{ik}/d_{ij})^{2/(m-1)}\right]^{-1}$$

$$c_k=\frac{\sum_i w_i u_{ik}^m x_i}{\sum_i w_i u_{ik}^m}$$

If exactly one distance is zero assign membership 1 there; if multiple zero distances tie, divide membership equally and flag duplicated/degenerate centers. Record random seeds, convergence, objective, iterations, ties and label alignment. Hard label is argmax(u), with deterministic tie rule and explicit tie flag. Fuzzy memberships are relative geometric memberships, not posterior probabilities or mixture proportions. Starting candidate m=2, sensitivity m=1.5, 2.5; verify upstream fclust settings separately. K=2–10 initially, with K=1 null/reference where applicable; no forced K=3. Fit only on training data, then use fixed centers and feature transformation for held-out samples.

## 3. NMF

X ≈ W H, W>=0, H>=0. Specify loss, initialization, regularization and convergence. For each component k with s_k=sum_j H_kj>0, set H'_k=H_k/s_k and W'_ik=W_ik*s_k to preserve reconstruction. Define mixture-like coordinates q_ik=W'_ik/sum_j W'_ij where the denominator is positive. These are compositional representation weights, not FKM memberships. Report reconstruction error (absolute and normalized) and non-identifiability across seeds. Project held-out rows by solving nonnegative coefficients with fixed H; never refit on test samples. Compare direct FKM and FKM on q as separate hypotheses. Use Hellinger/JSD diagnostics on valid closed reconstructions as sensitivity checks.

## 4. EAS — ecological ambiguity score

$$EAS_i=1-\max_k u_{ik}$$

Range [0, 1-1/K]. Larger means weaker assignment to one reference state; it does not imply poor health, instability, or low read quality. Optional normalized EAS divides by (1-1/K); compare only for fixed K and m and fixed reference geometry, or explicitly assess sensitivity. Also report membership entropy and top-two margin. For exact paper reproduction, separately record the inverted/standardized/rescaled EDS, verifying the published code and fixed training scaling; no clipping without documentation.

## 5. EDvS — ecological deviation score

$$EDvS_i=\min_{k=1,\ldots,K}d(x_i,c_k)$$

Raw metric uses the same space/metric as fitted centers (Euclidean for raw FKM, bounded by sqrt(2) for closed profiles); alternative JSD distance uses centers valid in the composition simplex and is a separate named variant. Report nearest center, all distances, and training-calibrated within-state distance quantiles as a secondary metric. A large relative membership can occur even if all distances are large. Thresholds for out-of-reference detection require training-only calibration and held-out testing; no universal cutoff.

## 6. VDS — vaginal dysbiosis score (candidate)

$$VDS_i=\min_{h\in\mathcal H(z_i)} d(x_i,h)$$

Here H(z_i) is a set of healthy reference centers or prototypes learned from independent clinically characterized controls in the training data, potentially stratified by life stage or other prespecified context z. Do not restrict to L. crispatus, require a Lactobacillus dominance threshold, or define healthy using CST. Controls must use independently measured criteria appropriate to the outcome. A BV-specific control may not be generally healthy. Train on controls, freeze centers and any calibration/thresholds, and test on independent subjects/cohorts. If no adequate reference stratum exists, return NA with reason. Report raw distance, reference label, empirical percentile if calibrated, and applicability. VDS is deviation from a defined health reference, not an absolute diagnostic or future risk probability. Compare with simple Lactobacillus/LC abundance, Shannon, CST, nearest-reference baselines and full-profile models. Avoid outcome leakage and describe diagnostic incorporation bias for outcomes defined partly by microbial morphology (Nugent).

## 7. Longitudinal descriptors (Phase 2)

For fixed model z_i(t)=U_i(t) (or NMF coordinates, separately), define delta z = z(t2)-z(t1) and velocity delta z / (t2-t1) for positive time intervals with consistent units. Use actual observed dates and intervals, never infer direction from pseudotime alone. Report changes in EAS, EDvS, VDS and original-space distance. Estimate transition probabilities conditional on elapsed time/treatment; use continuous-time or interval-specific methods if justified. Persistence and resilience require longitudinal evidence; pre-perturbation reference, event timing, return criterion and censoring must be defined. Separate ecological transitions from clinical recurrence.

## 8. Functional extension (Phase 3)

Test prediction of future states or events using baseline composition, host/treatment covariates, and optional species-conditional PIFM features. Distinguish true absence, low coverage/unassessable, and species absence; control target-species abundance and depth, use sample-matched comparisons and avoid conditioning on post-baseline data. Use subject/cohort-level splits, incremental predictive performance, uncertainty and sensitivity analysis. Associations generate hypotheses; no causal claims without appropriate evidence.

## 9. Required tests

Membership row sums; exact zero/ties; deterministic fixed-center inference; invalid/missing values; scale-invariant closure; NMF rescaling invariance; metric identity and symmetry; EAS high in equal-membership case; EDvS large but EAS small in a constructed out-of-reference example; typical disease prototype can have low EAS and high VDS; no eligible health reference => NA. Unit and integration tests must be documented. Synthetic fixtures are numerical tests, not clinical validation.
