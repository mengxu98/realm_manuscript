suppressPackageStartupMessages(library(Banksy))
suppressPackageStartupMessages(library(SpatialExperiment))
stopifnot(as.character(packageVersion("Banksy")) == "1.9.1")
args <- commandArgs(trailingOnly = TRUE)
g <- as.integer(args[2])
for (d in args[1]) {
  coords <- as.matrix(read.table(file.path(d, "coords.tsv")))
  n <- nrow(coords)
  X <- matrix(readBin(file.path(d, "expr.bin"), "double", n * g), nrow = g)
  stopifnot(all(is.finite(X)))
  rownames(X) <- paste0("g", seq_len(nrow(X)))
  colnames(X) <- paste0("s", seq_len(n))
  spe <- SpatialExperiment(assays = list(logcounts = X), spatialCoords = coords)
  spe <- computeBanksy(
    spe,
    assay_name = "logcounts",
    k_geom = 15L,
    compute_agf = FALSE,
    verbose = FALSE
  )
  for (seed in as.integer(strsplit(args[3], ",")[[1]])) {
    res <- runBanksyPCA(
      spe,
      lambda = c(0.2, 0.8),
      npcs = 20L,
      use_agf = FALSE,
      seed = seed
    )
    for (weight in c("0.2", "0.8")) {
      z <- reducedDim(res, paste0("PCA_M0_lam", weight))
      stopifnot(all(is.finite(z)), nrow(z) == n, ncol(z) == 20L)
      writeBin(
        as.double(t(z)),
        file.path(d, paste0("bank", weight, "_", seed, ".bin"))
      )
    }
  }
  message("finished ", d)
}
