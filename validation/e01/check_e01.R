# Independent scalar arithmetic verifies the fixed-center vectorized kernel.
source("validation/e01/fkm_model.R")

oracle <- function(x, centers, m, w = rep(1, nrow(x))) {
  u <- matrix(0, nrow(x), nrow(centers))
  objective <- 0
  for (i in seq_len(nrow(x))) {
    distances <- numeric(nrow(centers))
    for (k in seq_len(nrow(centers))) {
      distances[k] <- sqrt(sum((x[i, ] - centers[k, ])^2))
    }
    zeros <- which(distances == 0)
    if (length(zeros)) {
      u[i, zeros] <- 1 / length(zeros)
    } else {
      for (k in seq_along(distances)) {
        u[i, k] <- 1 / sum((distances[k] / distances)^(2 / (m - 1)))
      }
    }
    objective <- objective + w[i] * sum(u[i, ]^m * distances^2)
  }
  list(u = u, objective = objective)
}

compare_fixed <- function(x, centers, m) {
  calculated <- fixed_membership(x, centers, m)
  expected <- oracle(x, centers, m)
  objective <- sum(calculated$membership^m * calculated$squared_distance)
  errors <- c(rowsum = max(abs(rowSums(calculated$membership) - 1)),
              membership = max(abs(calculated$membership - expected$u)),
              objective = abs(objective - expected$objective))
  stopifnot(errors["rowsum"] <= 1e-8, errors["membership"] <= 1e-6,
            errors["objective"] <= 1e-8 * max(1, expected$objective))
  errors
}

fixture <- function() {
  set.seed(3347)
  n <- 90L
  group <- rep(1:4, length.out = n)
  x <- matrix(rgamma(n * 5, shape = 2), ncol = 5,
              dimnames = list(sprintf("s%03d", seq_len(n)), paste0("taxon", 1:5)))
  x[cbind(seq_len(n), group)] <- x[cbind(seq_len(n), group)] + 18
  test <- seq_len(12)
  list(train = close_profiles(x[-test, , drop = FALSE])$values,
       held_out = close_profiles(x[test, , drop = FALSE])$values)
}

checks <- function() {
  features <- c("a", "b", "c")
  centers <- matrix(c(1,0,0, 1,0,0, 0,1,0), byrow = TRUE, ncol = 3,
                    dimnames = list(NULL, features))
  x <- rbind(c(1,0,0), c(0,1,0), c(.5,.5,0), c(0,0,1))
  colnames(x) <- features
  got <- fixed_membership(x, centers, 2)
  stopifnot(identical(got$membership[1, ], c(.5,.5,0)),
            identical(got$membership[2, ], c(0,0,1)),
            isTRUE(all.equal(got$membership[3, ], rep(1/3,3))),
            identical(got$cluster, c(1L,3L,1L,1L)),
            identical(got$tie, c(TRUE,FALSE,TRUE,TRUE)),
            all(got$zero_count == c(2L,1L,0L,0L)))
  for (m in c(1.5, 2, 2.5)) compare_fixed(x, centers, m)
  w <- c(1, 2, 0.5, 3)
  weighted <- sum(w * rowSums(got$membership^2 * got$squared_distance))
  stopifnot(abs(weighted - oracle(x, centers, 2, w)$objective) < 1e-12)

  invalid <- x
  invalid[1, 1] <- -1
  stopifnot(inherits(try(close_profiles(invalid), silent = TRUE), "try-error"))
  invalid[1, 1] <- Inf
  stopifnot(inherits(try(close_profiles(invalid), silent = TRUE), "try-error"))
  invalid[1, 1] <- NA_real_
  stopifnot(inherits(try(close_profiles(invalid), silent = TRUE), "try-error"))
  invalid[1, ] <- 0
  stopifnot(inherits(try(close_profiles(invalid), silent = TRUE), "try-error"))

  fx <- fixture()
  centers <- fx$train[c(4, 11, 15), , drop = FALSE]
  model <- create_model(centers, 1.5, fx$train, list(method = "fixed_fixture"))
  expected <- project_model(model, fx$held_out)
  projected <- project_model(model, fx$held_out * 100)
  stopifnot(max(abs(projected$membership - expected$membership)) < 1e-12)
  alone <- project_model(model, fx$held_out[1L, , drop = FALSE])
  stopifnot(max(abs(alone$membership - expected$membership[1L, ])) < 1e-12,
            identical(alone$eds, expected$eds[1L]))
  swapped <- fx$held_out[, c(2, 1, 3:5)]
  stopifnot(inherits(try(project_model(model, swapped), silent = TRUE), "try-error"))
  frozen <- fixed_membership(fx$held_out, centers[c(3L, 1L, 2L), ], 1.5)
  stopifnot(max(abs(frozen$membership[, c(2L, 3L, 1L)] - expected$membership)) < 1e-12)

  cal <- fit_calibration(c(.6, .8, .65, .85, 1), c(1, 1, 2, 2, 3), 3)
  held <- score_calibration(cal, c(.99, .55, 1.0), c(1, 2, 3))
  stopifnot(held$eds[1] < 0, held$eds[2] > 1, is.na(held$eds[3]),
            held$calibration_status[3] == "insufficient_within_class_variation")
  one <- fit_calibration(rep(1, 5), rep(1L, 5), 1)
  stopifnot(all(is.na(score_calibration(one, 1, 1)$eds)))
  serialized <- unserialize(serialize(model, NULL))
  stopifnot(identical(serialized, model),
            identical(project_model(serialized, fx$held_out), expected))
  cat("Synthetic fixed center, exact zeros, ties, weighted objective, invalid rows,",
      "label permutation, projection, calibration and model round trip passed.\n")
}

checks()
