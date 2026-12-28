#!/usr/bin/env Rscript
# Run official Tessera (korsunskylab/tessera) tiling on a single spatial section.
# Inputs:
#   args[1]: input directory containing coords.tsv (N x 2), emb.bin (N x D float64 row-major)
#   args[2]: N (integer)
#   args[3]: D (integer)
#   args[4]: seed (integer)
#   args[5]: max_npts (integer, default 50)
#   args[6]: min_npts (integer, default 5)
#   args[7]: output directory
#   args[8]: R_libs path containing tessera

args <- commandArgs(trailingOnly = TRUE)
in_dir <- args[1]
n <- as.integer(args[2])
d <- as.integer(args[3])
seed <- as.integer(args[4])
max_npts <- as.integer(args[5])
min_npts <- as.integer(args[6])
out_dir <- args[7]
r_lib <- args[8]

.libPaths(c(r_lib, .libPaths()))
suppressPackageStartupMessages({
  library(tessera)
  library(Matrix)
})

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

coords <- as.matrix(read.table(file.path(in_dir, "coords.tsv")))
stopifnot(nrow(coords) == n, ncol(coords) == 2L)

# emb.bin is row-major (N x D) from Python
raw_vec <- readBin(file.path(in_dir, "emb.bin"), what = "double", n = n * d)
stopifnot(length(raw_vec) == n * d, all(is.finite(raw_vec)))
emb <- matrix(raw_vec, nrow = n, ncol = d, byrow = TRUE)
rownames(emb) <- paste0("c", seq_len(n))
colnames(emb) <- paste0("PC", seq_len(d))

set.seed(seed)
t0 <- proc.time()[["elapsed"]]
res <- suppressWarnings(GetTiles(
  X = coords[, 1],
  Y = coords[, 2],
  embeddings = emb,
  max_npts = max_npts,
  min_npts = min_npts,
  .progress = FALSE,
  verbose = FALSE
))
fit_s <- proc.time()[["elapsed"]] - t0

# Map every original cell 1..N to a 1-based tile index.
# Following GetTiles.Seurat (add.isolated.cells = TRUE), any pruned isolated cells
# become singleton tiles with concatenated embeddings matching aggs$pcs width.
tile_ids <- res$aggs$meta_data$id
tile_pcs <- as.matrix(res$aggs$pcs)
d_out <- ncol(tile_pcs)
stopifnot(nrow(tile_pcs) == length(tile_ids))

cell_tile <- rep(NA_integer_, n)
orig_ids <- as.integer(res$dmt$pts$ORIG_ID)
agg_match <- match(res$dmt$pts$agg_id, tile_ids)
stopifnot(!any(is.na(agg_match)))
cell_tile[orig_ids] <- agg_match

iso <- which(is.na(cell_tile))
n_pruned <- length(iso)
n_tiles_core <- nrow(tile_pcs)

if (n_pruned > 0L) {
  n_rep <- as.integer(d_out / d)
  stopifnot(n_rep * d == d_out)
  iso_emb <- do.call(
    cbind,
    replicate(n_rep, emb[iso, , drop = FALSE], simplify = FALSE)
  )
  tile_pcs <- rbind(tile_pcs, iso_emb)
  cell_tile[iso] <- seq.int(n_tiles_core + 1L, n_tiles_core + n_pruned)
}

stopifnot(
  !any(is.na(cell_tile)),
  all(cell_tile >= 1L),
  all(cell_tile <= nrow(tile_pcs))
)
stopifnot(all(is.finite(tile_pcs)))

n_tiles_total <- nrow(tile_pcs)

# Write outputs:
# 1) cell_tile.bin: int32 length N (0-based tile index)
writeBin(
  as.integer(cell_tile - 1L),
  file.path(out_dir, "cell_tile.bin"),
  size = 4L
)
# 2) tile_pcs.bin: float64 row-major (n_tiles_total x d_out)
writeBin(as.double(t(tile_pcs)), file.path(out_dir, "tile_pcs.bin"))
# 3) meta.tsv: summary stats
meta <- data.frame(
  tessera_version = as.character(packageVersion("tessera")),
  n_cells = n,
  d_in = d,
  d_out = d_out,
  max_npts = max_npts,
  min_npts = min_npts,
  n_tiles_core = n_tiles_core,
  n_pruned = n_pruned,
  n_tiles_total = n_tiles_total,
  fit_s = fit_s
)
write.table(
  meta,
  file.path(out_dir, "meta.tsv"),
  sep = "\t",
  row.names = FALSE,
  quote = FALSE
)
cat(sprintf(
  "OK tiles_core=%d pruned=%d total=%d d_out=%d fit_s=%.3f\n",
  n_tiles_core,
  n_pruned,
  n_tiles_total,
  d_out,
  fit_s
))
