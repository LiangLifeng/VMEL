# Species-level fuzzy k-means projection and training-only calibration.
close_profiles <- function(x, features = colnames(x)) {
  if (!is.matrix(x) || !is.numeric(x) || nrow(x) < 1L || ncol(x) < 1L ||
      is.null(features) || anyNA(features) || any(!nzchar(features)) ||
      anyDuplicated(features) || !identical(colnames(x), features)) {
    stop("Expected a nonempty numeric matrix in the model's exact feature order")
  }
  if (any(!is.finite(x)) || any(x < 0)) {
    stop("Profiles contain missing, nonfinite or negative abundance")
  }
  mass <- rowSums(x)
  if (any(!is.finite(mass) | mass <= 0)) {
    stop("Profiles must have finite positive abundance mass")
  }
  list(values = x / mass, mass = mass)
}

fixed_membership <- function(x, centers, m) {
  if (length(m) != 1L || !is.finite(m) || m <= 1) {
    stop("m must be one finite number greater than 1")
  }
  if (!is.matrix(centers) || !is.numeric(centers) || nrow(centers) < 1L ||
      !identical(colnames(centers), colnames(x)) ||
      any(!is.finite(centers)) || any(centers < 0) ||
      any(abs(rowSums(centers) - 1) > 1e-10)) {
    stop("Centers must be closed, finite and match the feature order")
  }
  d2 <- matrix(0, nrow(x), nrow(centers))
  for (k in seq_len(nrow(centers))) {
    d2[, k] <- rowSums(sweep(x, 2L, centers[k, ], "-")^2)
  }
  zero <- d2 == 0
  zero_count <- rowSums(zero)
  u <- matrix(0, nrow(d2), ncol(d2))
  exact <- zero_count > 0L
  u[exact, ] <- zero[exact, , drop = FALSE] / zero_count[exact]
  if (any(!exact)) {
    log_distance <- log(d2[!exact, , drop = FALSE])
    row_min <- apply(log_distance, 1L, min)
    weights <- exp(-(log_distance - row_min) / (m - 1))
    u[!exact, ] <- weights / rowSums(weights)
  }
  best <- max.col(u, ties.method = "first")
  confidence <- u[cbind(seq_len(nrow(x)), best)]
  # Endpoint differences can show rounding noise, so record near-ties too.
  tie <- rowSums(abs(u - confidence) <= 1e-12) > 1L
  list(membership = u, squared_distance = d2, cluster = best,
       strength = confidence, tie = tie, zero_count = zero_count)
}

fit_calibration <- function(strength, cluster, k) {
  group_n <- tabulate(cluster, nbins = k)
  mu <- sigma <- rep(NA_real_, k)
  for (label in seq_len(k)) {
    selected <- strength[cluster == label]
    if (length(selected) > 0L) mu[label] <- mean(selected)
    if (length(selected) > 1L && sd(selected) > 0) sigma[label] <- sd(selected)
  }
  z <- (strength - mu[cluster]) / sigma[cluster]
  limits <- if (any(is.finite(z))) range(z[is.finite(z)]) else c(NA_real_, NA_real_)
  list(n = group_n, mean = mu, sd = sigma, z_range = limits)
}

score_calibration <- function(calibration, strength, cluster) {
  z <- (strength - calibration$mean[cluster]) / calibration$sd[cluster]
  limits <- calibration$z_range
  span <- diff(limits)
  valid <- is.finite(z) & is.finite(span) & span > 0
  eds <- rep(NA_real_, length(z))
  eds[valid] <- (limits[2L] - z[valid]) / span
  reason <- rep("ok", length(z))
  reason[!is.finite(z)] <- "insufficient_within_class_variation"
  reason[is.finite(z) & !valid] <- "degenerate_training_range"
  list(eas_class_z = -z, eds = eds, calibration_status = reason)
}

create_model <- function(centers, m, training, provenance) {
  closed <- close_profiles(training, colnames(centers))$values
  fixed <- fixed_membership(closed, centers, m)
  list(schema = "vmel-fkm-1", geometry = "closed_raw_euclidean",
       features = colnames(centers), centers = centers, k = nrow(centers), m = m,
       calibration = fit_calibration(fixed$strength, fixed$cluster, nrow(centers)),
       provenance = provenance)
}

project_model <- function(model, input) {
  if (!identical(model$schema, "vmel-fkm-1") ||
      !identical(model$geometry, "closed_raw_euclidean") ||
      length(model$k) != 1L || is.na(model$k) || model$k != nrow(model$centers)) {
    stop("Unrecognized FKM model")
  }
  closed <- close_profiles(input, model$features)
  fixed <- fixed_membership(closed$values, model$centers, model$m)
  u <- fixed$membership
  logs <- matrix(0, nrow(u), ncol(u))
  logs[u > 0] <- log(u[u > 0])
  margin <- if (ncol(u) > 1L) {
    apply(u, 1, function(row) { ranked <- sort(row, decreasing = TRUE); ranked[1] - ranked[2] })
  } else rep(NA_real_, nrow(u))
  c(fixed, score_calibration(model$calibration, fixed$strength, fixed$cluster),
    list(mass = closed$mass, eas = 1 - fixed$strength,
         entropy = -rowSums(u * logs), margin = margin,
         edvs = sqrt(apply(fixed$squared_distance, 1L, min))))
}

require_fclust <- function() {
  if (!requireNamespace("fclust", quietly = TRUE) ||
      as.character(utils::packageVersion("fclust")) != "2.1.3") {
    stop("Fitting and upstream replay require pinned fclust 2.1.3")
  }
}

fit_vmel <- function(input, k, m, seed, starts = 3L, maxit = 4000L) {
  require_fclust()
  if (length(k) != 1L || !is.finite(k) || k != floor(k) ||
      k < 1L || k > min(10L, floor(nrow(input) / 2)) ||
      length(m) != 1L || !is.finite(m) || m <= 1 ||
      length(seed) != 1L || !is.finite(seed) || seed < 0 ||
      seed > .Machine$integer.max || seed != floor(seed) ||
      length(starts) != 1L || !is.finite(starts) || starts < 1 ||
      starts != floor(starts) || length(maxit) != 1L ||
      !is.finite(maxit) || maxit < 2L || maxit != floor(maxit)) {
    stop("Invalid K, m, seed, starts or iteration limit")
  }
  closed <- close_profiles(input)$values
  if (ncol(closed) < 2L) stop("FKM fitting requires at least two features")
  rng <- c("Mersenne-Twister", "Inversion", "Rejection")
  do.call(RNGkind, as.list(rng))
  record <- list(seed = seed, rng = rng, starts = starts, maxit = maxit,
                 conv = 1e-9, R = as.character(getRversion()), fclust = "2.1.3")
  if (k == 1L) {
    centers <- matrix(colMeans(closed), nrow = 1L, dimnames = list("C1", colnames(closed)))
    record$method <- "single_center_baseline"
    record$status <- "single_center"
  } else {
    # A single K is fit per call. The caller's candidate grid never relies on
    # fclust's fallback for a vector containing K=1.
    fit <- fclust::FKM(closed, k = k, m = m, seed = seed, RS = starts,
                       stand = 0, index = "SIL", conv = 1e-9, maxit = maxit)
    centers <- fit$H
    if (nrow(centers) != k) stop("fclust altered the requested K")
    record$method <- "fclust_FKM_SIL"
    record$silhouette <- unname(fit$criterion)
    record$iterations <- unname(fit$iter)
    record$objective_by_start <- unname(fit$value)
    record$status <- if (any(fit$iter >= maxit)) "iteration_limit_seen" else "finished"
  }
  record$duplicate_centers <- anyDuplicated(as.data.frame(centers)) > 0L
  create_model(centers, m, input, record)
}
