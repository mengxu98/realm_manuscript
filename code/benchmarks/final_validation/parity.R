library(realm)
args <- commandArgs(trailingOnly = TRUE)
td <- args[1]

Ae_t <- as.matrix(read.table(file.path(td, "Ae_coo.tsv")))
As_t <- as.matrix(read.table(file.path(td, "As_coo.tsv")))
B <- as.matrix(read.table(file.path(td, "B_rhs.tsv")))
n_l1 <- nrow(B)
Ae <- Matrix::sparseMatrix(
  i = Ae_t[, 1] + 1L,
  j = Ae_t[, 2] + 1L,
  x = Ae_t[, 3],
  dims = c(n_l1, n_l1),
  repr = "C"
)
As <- Matrix::sparseMatrix(
  i = As_t[, 1] + 1L,
  j = As_t[, 2] + 1L,
  x = As_t[, 3],
  dims = c(n_l1, n_l1),
  repr = "C"
)
Au <- methods::as(Ae + As, "dgCMatrix")
cache <- realm:::cpp_create_graph_cache(
  n_l1,
  Ae@p,
  Ae@i,
  as.numeric(Ae@x),
  As@p,
  As@i,
  as.numeric(As@x),
  Au@p,
  Au@i
)
wu <- realm:::cpp_fuse_cached(cache, as.numeric(Ae@x), as.numeric(As@x), 0.6)
s0 <- realm:::cpp_block_pcg_cached(
  cache,
  wu,
  0.0,
  3.5,
  t(B),
  matrix(0.0, nrow = ncol(B), ncol = n_l1),
  1e-10,
  500L,
  FALSE,
  FALSE
)
write.table(
  t(s0$Z_t),
  file.path(td, "r_l1_pcg.tsv"),
  sep = "\t",
  row.names = FALSE,
  col.names = FALSE
)

for (seed in c(11L, 19L, 29L, 41L, 53L)) {
  X <- as.matrix(read.table(file.path(td, sprintf("X_%d.tsv", seed))))
  xy <- as.matrix(read.table(file.path(td, sprintf("xy_%d.tsv", seed))))
  for (mode in c("explicit", "auto")) {
    for (sp in c(0L, 1L)) {
      res <- if (mode == "explicit") {
        realm(
          X,
          coords = if (sp == 1L) xy else NULL,
          d = 12L,
          omega = 0.6 * sp,
          lam = 3.5,
          k_spat = 6L,
          k_expr = 15L,
          seed = seed,
          cores = 1L,
          check_connectivity = TRUE
        )
      } else {
        realm(
          X,
          coords = if (sp == 1L) xy else NULL,
          d = 12L,
          omega = if (sp == 1L) "auto" else 0.0,
          lam = "auto",
          seed = seed,
          cores = 1L,
          check_connectivity = TRUE
        )
      }
      final_res <- utils::tail(res$trajectory$max_cg_rel_residual, 1L)
      stopifnot(
        res$energy_monotone,
        res$cg_converged,
        res$n_components_init == res$n_components_final,
        final_res <= 1e-5
      )
      orth <- max(abs(crossprod(res$gene_basis) - diag(12L)))
      stopifnot(orth < 1e-8)
      write.table(
        res$embedding,
        file.path(td, sprintf("r_%s_%d_%d.tsv", mode, seed, sp)),
        sep = "\t",
        row.names = FALSE,
        col.names = FALSE
      )
      writeLines(
        sprintf(
          "%.10f\t%.10f\t%.10f\t%.10f\t%d",
          res$omega_eff,
          res$lam_eff,
          res$energy_final,
          final_res,
          res$k_macro
        ),
        file.path(td, sprintf("rmeta_%s_%d_%d.txt", mode, seed, sp))
      )
    }
  }
}
