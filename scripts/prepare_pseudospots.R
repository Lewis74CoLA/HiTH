#!/usr/bin/env Rscript

# Reconstruct near-adjacent CODEX cell -> Visium pseudospot membership from the
# author-supplied Module6_CODEX.R rule. The geometry is unchanged: each aligned
# CODEX cell is assigned to its nearest Visium center only when it lies within
# scalef_hires * 0.55 / 2. The primary cell universe intentionally retains
# T_cell and B_cell, as frozen in the preprocessing plan; Module 6's default
# exclusion of those two populations is retained as provenance, not applied.

args <- commandArgs(trailingOnly = TRUE)
if ("--help" %in% args) {
  cat("Usage: Rscript scripts/prepare_pseudospots.R INPUT_RDS_DIR NEW_OUTPUT_DIR\n")
  quit(status = 0)
}
if (length(args) != 2) stop("Provide the Codex RDS directory and a fresh output directory")
suppressPackageStartupMessages({
  library(data.table)
  library(RANN)
})

root <- normalizePath(args[1], mustWork = TRUE)
out <- args[2]
if (dir.exists(out)) stop("Choose a fresh output directory")
dir.create(out, recursive = TRUE)
setDTthreads(4)
read_input <- function(name) readRDS(file.path(root, name))
require_columns <- function(x, columns, object_name) {
  missing <- setdiff(columns, names(x))
  if (length(missing)) {
    stop(object_name, " lacks required columns: ", paste(missing, collapse = ", "))
  }
}

cells_aligned <- as.data.table(read_input("cells_aligend_codex.RDS"))
cells_table <- as.data.table(read_input("cells_table.RDS"))
visium_positions <- as.data.table(read_input("visium_spot_positions_all.RDS"))
pseudospots_author <- as.data.table(read_input("pseudospots_aligned_codex.RDS"))
scalefactors <- as.data.table(read_input("scale_factors_hires.RDS"))
mat_raw <- read_input("mat_raw.RDS")
marker_contract <- as.character(read_input("marker.RDS"))
excluded_features <- c("circularity", "solidity", "area", "DAPI")

require_columns(
  cells_aligned,
  c("sample", "cell_name", "aligned_x", "aligned_y", "cell_type_tidy"),
  "cells_aligend_codex.RDS"
)
require_columns(
  cells_table,
  c("sample", "cell_name", "cell_type_tidy", "cell_type_final", "cell_type_figure", "malignant"),
  "cells_table.RDS"
)
require_columns(visium_positions, c("sample", "spot_id", "spot_x", "spot_y"), "visium_spot_positions_all.RDS")
require_columns(pseudospots_author, c("sample", "spot_id", "n_total"), "pseudospots_aligned_codex.RDS")
require_columns(scalefactors, c("sample", "scalef_hires"), "scale_factors_hires.RDS")
if (!is.matrix(mat_raw) || nrow(mat_raw) != length(marker_contract)) {
  stop("mat_raw.RDS must be a marker-by-cell matrix matching marker.RDS")
}
if (is.null(rownames(mat_raw))) {
  stop("mat_raw.RDS must expose marker row names")
}
if (is.null(colnames(mat_raw))) {
  stop("mat_raw.RDS must expose cell_name column names for explicit aggregation")
}
if (anyDuplicated(colnames(mat_raw))) {
  stop("mat_raw.RDS cell_name columns are not unique")
}

# The 38th axis has a documented unresolved identity: marker.RDS labels it
# P2Y12 while both matrix objects label it S100B. It cannot be a formal target.
marker_mismatch <- which(marker_contract != rownames(mat_raw))
if (length(marker_mismatch) != 1L || marker_contract[marker_mismatch] != "P2Y12" ||
    rownames(mat_raw)[marker_mismatch] != "S100B") {
  stop("Unexpected marker.RDS/mat_raw.RDS identity mismatch; do not infer marker identity")
}

to_matrix_cell_name <- function(cell_name) {
  value <- as.character(cell_name)
  value <- sub("^ZH881_1_B_", "ZH811_1_B_", value)
  value <- sub("^ZH881_INF_v6_", "ZH811_INF_v6_", value)
  sub("^ZH881_T1_v6_", "ZH811_T1_v6_", value)
}

# Exact author sample aliases, as used in Module6_CODEX.R key_sample.
pairs <- data.table(
  codex_sample_id = c(
    "ZH916_INF", "ZH881_INF_v6", "ZH1007_INF", "ZH1019_INF", "ZH916_T1_B",
    "ZH881_T1_v6", "ZH1007_NEC_B", "ZH1019_T1_A", "ZH881_1_B"
  ),
  sample_id = c(
    "ZH916inf", "ZH881inf", "ZH1007inf", "ZH1019inf", "ZH916T1",
    "ZH881T1", "ZH1007nec", "ZH1019T1", "ZH8811Bbulk"
  ),
  registration_tier = c(
    "deform_LDDMM", "deform_LDDMM", "deform_LDDMM", "affine", "deform_LDDMM",
    "deform_LDDMM", "affine", "affine", "affine"
  )
)

# Start from the closure-approved biological features, then remove only axes
# whose identity or availability fails direct author-object validation.
candidate_markers <- setdiff(rownames(mat_raw), excluded_features)
panel_exclusions <- data.table(
  marker = c(excluded_features, "S100B"),
  reason = c(
    "non-protein morphology measurement", "non-protein morphology measurement",
    "non-protein morphology measurement", "technical nuclear channel",
    "matrix row S100B conflicts with marker.RDS P2Y12 at the same row"
  )
)
for (marker in candidate_markers) {
  row_index <- match(marker, rownames(mat_raw))
  missing_samples <- character()
  for (codex_sample in pairs$codex_sample_id) {
    source_columns <- which(as.character(cells_table$sample) == codex_sample)
    if (!any(is.finite(mat_raw[row_index, source_columns]))) {
      missing_samples <- c(missing_samples, codex_sample)
    }
  }
  if (length(missing_samples)) {
    panel_exclusions <- rbind(
      panel_exclusions,
      data.table(
        marker = marker,
        reason = paste0("all raw values missing in paired CODEX sample(s): ", paste(missing_samples, collapse = ";"))
      )
    )
  }
}
panel_exclusions <- unique(panel_exclusions, by = "marker")
protein_markers <- setdiff(candidate_markers, panel_exclusions$marker)
if (length(protein_markers) != 39L) {
  stop("Validated shared protein panel must contain 39 markers; observed ", length(protein_markers))
}

for (i in seq_len(nrow(pairs))) {
  pair <- pairs[i]
  sample_cells_all <- cells_aligned[sample == pair$codex_sample_id]
  if (!nrow(sample_cells_all)) {
    stop("No aligned CODEX cells for ", pair$codex_sample_id)
  }
  if (anyDuplicated(sample_cells_all$cell_name)) {
    stop("Aligned cell_name is not unique for ", pair$codex_sample_id)
  }

  cells_table_index <- match(sample_cells_all$cell_name, cells_table$cell_name)
  if (anyNA(cells_table_index)) {
    stop("Aligned cell_name cannot be explicitly joined to cells_table for ", pair$codex_sample_id)
  }
  cell_metadata <- cells_table[cells_table_index]
  if (!identical(as.character(cell_metadata$sample), as.character(sample_cells_all$sample))) {
    stop("Aligned cell sample disagrees with cells_table for ", pair$codex_sample_id)
  }
  explicit_excluded <-
    as.character(cell_metadata$cell_type_tidy) == "excluded" |
    as.character(cell_metadata$cell_type_final) == "artifact" |
    as.character(cell_metadata$cell_type_figure) == "excluded" |
    as.character(cell_metadata$malignant) == "excluded"
  # Plan-defined primary universe: exclude only explicit author exclusion/QC
  # flags; T_cell and B_cell are deliberately retained.
  cells <- sample_cells_all[
    !explicit_excluded & is.finite(aligned_x) & is.finite(aligned_y)
  ]
  spots <- copy(visium_positions[sample == pair$sample_id])
  if (!nrow(spots)) {
    stop("No Visium spot positions for ", pair$sample_id)
  }
  if (anyDuplicated(spots$spot_id)) {
    stop("Visium spot_id is not unique for ", pair$sample_id)
  }
  if (any(!is.finite(spots$spot_x)) || any(!is.finite(spots$spot_y))) {
    stop("Non-finite Visium spot coordinates for ", pair$sample_id)
  }

  scalef <- scalefactors[sample == pair$sample_id, scalef_hires]
  if (length(scalef) != 1L || !is.finite(scalef) || scalef <= 0) {
    stop("Expected one positive scalef_hires value for ", pair$sample_id)
  }
  radius <- scalef * 0.55 / 2

  # Hard-gate reproduction: use Module 6's original T/B-excluding filter and
  # require its published pseudospot spot set and n_total values exactly.
  author_cells <- sample_cells_all[
    !cell_type_tidy %in% c("T_cell", "B_cell", "excluded") &
      is.finite(aligned_x) & is.finite(aligned_y)
  ]
  author_nearest <- nn2(
    data = as.matrix(spots[, .(spot_x, spot_y)]),
    query = as.matrix(author_cells[, .(aligned_x, aligned_y)]),
    k = 1L
  )
  author_assigned_spot <- spots$spot_id[author_nearest$nn.idx[, 1L]]
  author_assigned <- author_assigned_spot[author_nearest$nn.dists[, 1L] <= radius]
  reproduced_author_counts <- as.data.table(table(author_assigned, useNA = "no"))
  setnames(reproduced_author_counts, c("spot_id", "n_total"))
  reproduced_author_counts[, n_total := as.integer(n_total)]
  setorder(reproduced_author_counts, spot_id)
  published_author_counts <- copy(pseudospots_author[sample == pair$sample_id, .(spot_id, n_total)])
  published_author_counts[, `:=`(spot_id = as.character(spot_id), n_total = as.integer(n_total))]
  setorder(published_author_counts, spot_id)
  if (!identical(reproduced_author_counts$spot_id, published_author_counts$spot_id) ||
      !identical(reproduced_author_counts$n_total, published_author_counts$n_total)) {
    stop("FAIL_AUTHOR_MEMBERSHIP_REPRODUCTION for ", pair$sample_id,
         "; Module6 original pseudospot counts do not reproduce exactly")
  }

  # Equivalent computational implementation of Module6's expand_grid +
  # arrange(distance) + slice_head(n = 1), using exact nearest-neighbor search.
  k <- min(2L, nrow(spots))
  nearest <- nn2(
    data = as.matrix(spots[, .(spot_x, spot_y)]),
    query = as.matrix(cells[, .(aligned_x, aligned_y)]),
    k = k
  )
  cells[, source_cell_row := .I]
  cells[, nearest_spot_row := nearest$nn.idx[, 1L]]
  cells[, spot_id := spots$spot_id[nearest_spot_row]]
  cells[, barcode := spot_id]
  cells[, spot_x := spots$spot_x[nearest_spot_row]]
  cells[, spot_y := spots$spot_y[nearest_spot_row]]
  cells[, distance := nearest$nn.dists[, 1L]]
  cells[, assignment_status := fifelse(distance <= radius, "ASSIGNED", "OUTSIDE_AUTHOR_RADIUS")]
  cells[, sample_id := pair$sample_id]
  cells[, codex_sample_id := pair$codex_sample_id]
  cells[, registration_tier := pair$registration_tier]
  cells[, author_membership_rule := "Module6 nearest spot within scalef_hires*0.55/2"]
  cells[, primary_cell_universe := "author explicit excluded/artifact flags removed; T_cell/B_cell retained"]
  cells[, tie_for_nearest_spot := FALSE]
  if (k == 2L) {
    cells[, tie_for_nearest_spot := abs(nearest$nn.dists[, 1L] - nearest$nn.dists[, 2L]) <=
      (.Machine$double.eps * pmax(1, nearest$nn.dists[, 1L], nearest$nn.dists[, 2L]))]
  }
  if (any(cells$tie_for_nearest_spot)) {
    stop("Nearest-spot tie requires direct author-order adjudication for ", pair$sample_id)
  }
  assigned <- cells[assignment_status == "ASSIGNED"]
  raw_column_index <- match(to_matrix_cell_name(assigned$cell_name), colnames(mat_raw))
  if (anyNA(raw_column_index)) {
    stop("Assigned aligned cells lack explicit mat_raw columns for ", pair$sample_id)
  }
  raw_values <- t(mat_raw[protein_markers, raw_column_index, drop = FALSE])
  raw_dt <- as.data.table(raw_values)
  setnames(raw_dt, protein_markers)
  raw_dt[, spot_id := assigned$spot_id]
  means <- raw_dt[, lapply(.SD, mean), by = spot_id, .SDcols = protein_markers]
  setkey(means, spot_id)
  # Raw fluorescence is nonnegative; the prescribed within-section transform is
  # log1p followed by per-marker z-score. Constant markers remain missing, never 0.
  normalized <- copy(means)
  for (j in seq_along(protein_markers)) {
    marker <- protein_markers[[j]]
    values <- means[[marker]]
    if (any(!is.finite(values)) || any(values < 0)) {
      stop("Primary raw mean is not finite/nonnegative for ", pair$sample_id, " marker ", marker)
    }
    logged <- log1p(values)
    marker_sd <- sd(logged)
    normalized[[marker]] <- if (is.finite(marker_sd) && marker_sd > 0) {
      (logged - mean(logged)) / marker_sd
    } else {
      rep(NA_real_, length(logged))
    }
  }
  fwrite(normalized, file.path(out, paste0(pair$sample_id, "_protein_normalized.csv")))
  message(pair$sample_id, " ", nrow(normalized))
}
