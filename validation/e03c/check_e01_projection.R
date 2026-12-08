args <- commandArgs(trailingOnly = TRUE)
source(args[[1L]])
x <- as.matrix(read.delim(args[[2L]], check.names = FALSE))
centers <- as.matrix(read.delim(args[[3L]], check.names = FALSE))
u <- fixed_membership(x, centers, as.numeric(args[[4L]]))$membership
write.table(u, file = args[[5L]], sep = "\t", row.names = FALSE, col.names = FALSE, quote = FALSE)
