library(realm)
args <- commandArgs(trailingOnly = TRUE)
d <- args[1]
for (seed in c(11L, 19L, 29L, 41L, 53L)) {
  a <- as.matrix(read.table(file.path(d, paste0(seed, ".tsv"))))
  for (sp in c(0, 1)) {
    z <- realm(
      a[, -(1:2)],
      coords = if (sp == 1) a[, 1:2] else NULL,
      d = 12L,
      omega = 0.6 * sp,
      seed = seed,
      check_connectivity = TRUE,
      cores = 2L
    )
    final_res <- utils::tail(z$trajectory$max_cg_rel_residual, 1L)
    stopifnot(
      z$energy_monotone,
      z$cg_converged,
      z$n_components_init == z$n_components_final,
      final_res <= 1e-5
    )
    orth <- max(abs(crossprod(z$gene_basis) - diag(12L)))
    stopifnot(orth < 1e-8)
    write.table(
      cbind(z$embedding, z$energy_final, final_res, orth),
      file = file.path(d, paste0("r", seed, "_", sp, ".tsv")),
      sep = "\t",
      row.names = FALSE,
      col.names = FALSE
    )
  }
}
