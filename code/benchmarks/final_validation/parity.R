library(realm)
args <- commandArgs(trailingOnly = TRUE)
td <- args[1]

read_matrix <- function(name, cols) {
  values <- readBin(
    file.path(td, name),
    "double",
    n = 300L * cols,
    endian = "little"
  )
  stopifnot(length(values) == 300L * cols)
  matrix(values, nrow = 300L)
}
write_matrix <- function(x, name) {
  path <- file.path(td, name)
  stopifnot(!file.exists(path))
  writeBin(as.double(x), path, endian = "little")
}
graph <- build_local_affinity_graph(read_matrix("X_11.bin", 70L), cores = 1L)
write_matrix(as.matrix(graph), "r_graph.bin")

for (seed in c(11L, 19L, 29L, 41L, 53L)) {
  X <- read_matrix(sprintf("X_%d.bin", seed), 70L)
  xy <- read_matrix(sprintf("xy_%d.bin", seed), 2L)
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
      write_matrix(res$embedding, sprintf("r_%s_%d_%d.bin", mode, seed, sp))
      writeLines(
        sprintf(
          "%.17g\t%.17g\t%.17g\t%.17g\t%d",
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
