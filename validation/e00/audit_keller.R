options(digits = 13)
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
setwd(args[1])
x <- readRDS("data/motusMatrix_Genuslevel_gtdb_adults_filtered.rds")
y <- readRDS("data/metadata.rds")
s <- y$max_prob
group <- y$fkm_k3
u <- as.matrix(y[, c("prob_Bact_Phoc", "prob_Firmicutes", "prob_Prevotella")])
e <- y$ET_dysbiosis

report <- function(label, ...) cat(label, ..., "\n", sep = "\t")
compare <- function(label, prediction, observed) {
  residual <- prediction - observed
  report(label, max(abs(residual)), sqrt(mean(residual^2)))
}
minmax <- function(v) (v - min(v)) / diff(range(v))

report("R", R.version.string)
report("matrix dimensions", dim(x))
report("metadata dimensions", dim(y))
report("unique keys and exact order", !anyDuplicated(colnames(x)),
       !anyDuplicated(y$internal_id), identical(colnames(x), y$internal_id))
report("complete matrix rows, rows retained by FKM script",
       sum(complete.cases(x)), sum(rowSums(x[, -1]) > 0))
report("column sums", range(colSums(x)))
report("column sums without -1", range(colSums(x[rownames(x) != "-1", ])))
report("-1 fraction range and number exceeding 0.10",
       range(x["-1", ]), sum(x["-1", ] > .1))
report("membership sums and maximum strength check",
       range(rowSums(u)), max(abs(apply(u, 1, max) - s)))
report("paired EDS observations", sum(complete.cases(s, group, e)))
report("residual columns", "maximum absolute error", "RMSE")
compare("one global scaling", minmax(as.numeric(scale(1 - s))), e)
compare("min-max independently within each group", ave(1 - s, group, FUN = minmax), e)
compare("reciprocal alternative", minmax(1 / s), e)

means <- tapply(s, group, mean)
sds <- tapply(s, group, sd)
z <- (s - means[group]) / sds[group]
scale_from_training <- function(z_new) (max(z) - z_new) / diff(range(z))
report("training z range", range(z))
compare("group z vs archived prob_scaled", z, y$prob_scaled)
compare("group z plus reversed global min-max", scale_from_training(z), e)
print(cbind(n = table(group), mean = means, sd = sds))

q <- read.delim("data/EnterotypeAssignment_fuzzyClustering_k3_Patel_2020_RIFSYS.tsv")
u_ext <- as.matrix(q[, names(means)])
k <- colnames(u_ext)[max.col(u_ext, ties.method = "first")]
s_ext <- apply(u_ext, 1, max)
z_ext <- (s_ext - means[k]) / sds[k]
e_ext <- scale_from_training(z_ext)
report("RIFSYS rows and winning class agreement", nrow(q), sum(k == q$enterotype))
report("RIFSYS strength sums, predicted EDS range", range(rowSums(u_ext)), range(e_ext))
compare("RIFSYS fixed calibration", e_ext, q$Enterotype_Dysbiosis_Score)

stopifnot(identical(colnames(x), y$internal_id),
          max(abs(rowSums(u) - 1)) < 1e-12,
          max(abs(z - y$prob_scaled)) < 1e-12,
          max(abs(scale_from_training(z) - e)) < 1e-12,
          all(k == q$enterotype),
          max(abs(e_ext - q$Enterotype_Dysbiosis_Score)) < 1e-6)
