# Native fclust replay and validation, with optional bounded Keller archive.
source("validation/e01/check_e01.R")
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || length(args) > 2L || dir.exists(args[1L])) {
  stop("Usage: Rscript validation/e01/run_e01.R NEW_OUTPUT_DIRECTORY [UPSTREAM_ROOT]")
}
out <- args[1L]
dir.create(out, recursive = TRUE)
options(digits = 16)
require_fclust()
writeLines(capture.output(sessionInfo()), file.path(out, "session_info.txt"))
write_tsv <- function(x, name) {
  write.table(x, file.path(out, name), quote = FALSE, sep = "\t", row.names = FALSE)
}

# Fitting and inference share the reference center order. When comparing K=3
# against the archived labels, explicitly maximize agreement over all pairings.
seed <- 3347L
fx <- fixture()
saveRDS(fx, file.path(out, "synthetic_fixture.rds"))
synthetic <- list()
for (m in c(1.5, 2, 2.5)) {
  for (k in 1:10) {
    model <- fit_vmel(fx$train, k, m, seed)
    frozen <- project_model(model, fx$held_out)
    scalar <- compare_fixed(fx$held_out, model$centers, m)
    # A positive-distance fclust check on identical centers. Its exact-zero
    # branch is a separate policy check and differs for duplicated centers.
    native <- fclust:::memb_degree(frozen$squared_distance, m, nrow(fx$held_out),
                                   nrow(model$centers), ncol(fx$held_out))
    regular <- frozen$zero_count == 0
    native_error <- max(abs(native[regular, ] - frozen$membership[regular, ]))
    stopifnot(is.finite(native_error), native_error <= 1e-6)
    training <- project_model(model, fx$train)
    fit_objective <- sum(training$membership^m * training$squared_distance)
    if (k > 1L) {
      best_objective <- min(model$provenance$objective_by_start)
      stopifnot(abs(best_objective - fit_objective) <= 1e-8 * max(1, fit_objective))
    }
    synthetic[[length(synthetic) + 1L]] <- data.frame(
      k = k, m = m, row_sum_abs_error = unname(scalar["rowsum"]),
      independent_max_abs_error = unname(scalar["membership"]),
      native_max_abs_error = native_error, objective_abs_error = unname(scalar["objective"]),
      train_objective = fit_objective, status = model$provenance$status,
      max_iter_used = if (k > 1L) max(model$provenance$iterations) else NA_integer_,
      duplicated_centers = model$provenance$duplicate_centers,
      silhouette = if (k > 1L) model$provenance$silhouette else NA_real_
    )
    if (m == 2) {
      saveRDS(model, file.path(out, paste0("synthetic_model_k", k, ".rds")))
    }
  }
}
synthetic <- do.call(rbind, synthetic)
write_tsv(synthetic, "synthetic_grid.tsv")

d2 <- matrix(c(0, 0, 2, 2, 0, 2), byrow = TRUE, ncol = 3)
native_zero <- fclust:::memb_degree(d2, 2, nrow(d2), ncol(d2), 3L)
stopifnot(identical(as.numeric(native_zero[1, ]), c(1,0,0)),
          identical(as.numeric(native_zero[2, ]), c(0,1,0)))
write_tsv(data.frame(case = c("duplicate_zero", "single_zero"),
                     native = c("1,0,0", "0,1,0"), vmel = c("0.5,0.5,0", "0,1,0")),
          "zero_policy.tsv")
cat("Completed all 30 bounded synthetic K/m fits and 12 held-out profiles per fit.\n")

if (length(args) == 2L) {
  upstream <- args[2L]
  x <- na.omit(readRDS(file.path(upstream, "data", "motusMatrix_Genuslevel_gtdb_adults_filtered.rds")))
  # Match the source expression before sampling, including the first-column
  # exclusion in the feature mask. Preserve the -1 row if upstream retains it.
  x <- t(x[rowSums(x[, -1L, drop = FALSE]) > 0, , drop = FALSE])
  meta <- readRDS(file.path(upstream, "data", "metadata.rds"))
  stopifnot(identical(rownames(x), meta$internal_id))
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  selected <- sort(sample.int(nrow(x), 384L))
  training_indices <- selected[seq_len(320)]
  test_indices <- selected[321:384]
  a <- x[training_indices, , drop = FALSE]
  b <- x[test_indices, , drop = FALSE]
  stopifnot(max(abs(rowSums(a) - 1)) < 1e-10, max(abs(rowSums(b) - 1)) < 1e-10)
  requested <- fclust::FKM(a, k = 1:15, index = "SIL", seed = seed)
  explicit <- fclust::FKM(a, k = 2:6, index = "SIL", seed = seed)
  stopifnot(identical(names(requested$criterion), paste("SIL k=", 2:6, sep = "")),
            identical(requested$criterion, explicit$criterion), identical(requested$U, explicit$U),
            identical(requested$H, explicit$H))
  real_calc <- fixed_membership(a, requested$H, 2)
  replay_own <- compare_fixed(a, requested$H, 2)
  model <- create_model(requested$H, 2, a, list(method = "Keller_384_bounded_replay",
                        seed = seed, effective_k = 2:6, R = as.character(getRversion()),
                        fclust = "2.1.3", criterion = requested$criterion,
                        iterations = requested$iter, objective = requested$value))
  held_out <- project_model(model, b)
  replay_held <- compare_fixed(close_profiles(b)$values, model$centers, 2)
  u_err <- max(abs(requested$U - real_calc$membership))
  obj_err <- abs(unname(requested$value) -
                 sum(real_calc$membership^2 * real_calc$squared_distance))
  stopifnot(u_err <= 1e-6, obj_err <= 1e-8 * max(1, abs(requested$value)))
  write_tsv(data.frame(k = 2:6, silhouette = unname(requested$criterion)), "keller_grid.tsv")
  write_tsv(data.frame(whole_matrix_n = nrow(x), feature_n = ncol(x), fit_n = nrow(a),
                       held_n = nrow(b), k_selected = unname(requested$k),
                       n_iterations = unname(requested$iter), training_objective = unname(requested$value),
                       upstream_to_own_membership_error = u_err, replay_objective_error = obj_err,
                       train_independent_max_abs_error = unname(replay_own["membership"]),
                       holdout_independent_max_abs_error = unname(replay_held["membership"]),
                       holdout_row_sum_abs_error = unname(replay_held["rowsum"]),
                       holdout_eds_outside_training_range =
                         sum(held_out$eds < 0 | held_out$eds > 1, na.rm = TRUE)),
            "keller_bounded_replay.tsv")
  saveRDS(list(train = training_indices, holdout = test_indices), file.path(out, "keller_rows.rds"))
  saveRDS(model, file.path(out, "keller_bounded_model.rds"))

  comparand <- fclust::FKM(a, k = 3, index = "SIL", seed = seed)
  archive_groups <- c("Bact_Phoc", "Prevotella", "Firmicutes")
  archive_u <- as.matrix(meta[test_indices, paste0("prob_", archive_groups)])
  stopifnot(all(meta$fkm_k3[test_indices] %in% archive_groups))
  trial <- fixed_membership(b, comparand$H, 2)
  permutations <- as.matrix(expand.grid(rep(list(1:3), 3L)))
  permutations <- permutations[apply(permutations, 1L, anyDuplicated) == 0, , drop = FALSE]
  # The archived holdout is evaluated using a label alignment learned only on the training rows.
  train_hard <- as.character(meta$fkm_k3[training_indices])
  fit_hard <- max.col(comparand$U, ties.method = "first")
  agreement <- apply(permutations, 1L, function(p) mean(archive_groups[p[fit_hard]] == train_hard))
  alignment <- which.max(agreement)
  chosen <- permutations[alignment, ]
  aligned <- trial$membership[, order(chosen), drop = FALSE]
  write_tsv(data.frame(training_agreement = max(agreement),
                       held_hard_agreement = mean(archive_groups[chosen[trial$cluster]] == meta$fkm_k3[test_indices]),
                       held_strength_mae = mean(abs(aligned - archive_u)),
                       held_strength_max_abs_error = max(abs(aligned - archive_u)),
                       alignment = paste(chosen, collapse = ",")),
            "keller_k3_archived_comparison.tsv")
  cat("Completed bounded Keller FKM replay and train-aligned archived K=3 comparison.\n")
}
