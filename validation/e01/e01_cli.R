args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0L || args[1L] %in% c("-h", "--help")) {
  cat("Usage from VMEL repository root:\n",
      "  Rscript validation/e01/e01_cli.R fit TRAIN.tsv MODEL.rds K M SEED\n",
      "  Rscript validation/e01/e01_cli.R project MODEL.rds INPUT.tsv SCORES.tsv\n",
      "The TSV starts with a unique sample_id and uses frozen, ordered feature columns.\n",
      sep = "")
  quit(status = 0)
}
source("validation/e01/fkm_model.R")

read_profiles <- function(path) {
  table <- read.delim(path, header = TRUE, sep = "\t", check.names = FALSE,
                       stringsAsFactors = FALSE, quote = "", comment.char = "",
                       colClasses = "character")
  if (ncol(table) < 2L || names(table)[1L] != "sample_id" ||
      anyNA(table[[1L]]) || any(!nzchar(table[[1L]])) || anyDuplicated(table[[1L]])) {
    stop("Expected unique nonempty sample_id and at least one abundance column")
  }
  ids <- table[[1L]]
  feature_names <- names(table)[-1L]
  values <- suppressWarnings(as.numeric(as.matrix(table[-1L])))
  matrix(values, nrow = nrow(table), dimnames = list(ids, feature_names))
}

if (identical(args[1L], "fit") && length(args) == 6L) {
  if (file.exists(args[3L])) stop("Model output already exists")
  model <- fit_vmel(read_profiles(args[2L]), as.numeric(args[4L]), as.numeric(args[5L]),
                    as.numeric(args[6L]))
  saveRDS(model, args[3L], version = 3L)
} else if (identical(args[1L], "project") && length(args) == 4L) {
  if (file.exists(args[4L])) stop("Score output already exists")
  model <- readRDS(args[2L])
  input <- read_profiles(args[3L])
  projected <- project_model(model, input)
  result <- data.frame(sample_id = rownames(input), cluster = projected$cluster,
                       tie = projected$tie, zero_centers = projected$zero_count,
                       input_mass = projected$mass, eas = projected$eas,
                       eas_class_z = projected$eas_class_z, edvs = projected$edvs,
                       eds = projected$eds, entropy = projected$entropy,
                       margin = projected$margin, calibration_status = projected$calibration_status)
  colnames(projected$membership) <- paste0("membership_C", seq_len(model$k))
  colnames(projected$squared_distance) <- paste0("squared_distance_C", seq_len(model$k))
  result <- cbind(result, projected$membership, projected$squared_distance)
  write.table(result, args[4L], sep = "\t", row.names = FALSE, quote = FALSE)
} else {
  stop("Invalid arguments. Use --help")
}
