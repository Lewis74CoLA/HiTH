# Recover paper tasks

Exact paper registration and fitting require the [optional registration files](external_resources.md). The roster and membership checks work separately.

## Membership

Place the original source files as described in [data preparation](data_preparation.md). Alternatively supply `--locations locations.tsv` with columns `section` and `path` to the roster command.

```bash
python -m hith.rosters raw observations.tsv
python -m hith.splits observations.tsv runs --check-only
python -m hith.splits observations.tsv runs --unit A0_16564ff15d30d4
```

The roster reader checks the sorted, unfiltered file axis. `sections.json.gz` maps sorted indices to retained order, folds and biological groups. `assignments.json.gz` maps section folds to T (training), V (validation) and E (evaluation). The output contains section, id, fold, group and role. The checker verifies each membership digest using sorted section and observation pairs. It never draws replacement folds. Remove both flags to export all task tables. Membership verification covers 334,908 retained positions in 63 sections. It is independent of assay value and image verification.

Unified, A1 and B1 use within-section, within-dataset multisection and cross-dataset CV. A2 and B2 hold out sections within and across datasets. B3-S and B3-R use strict and relaxed tissue exclusions. The frozen assignments encode the resulting exclusions. Keep outer roles separate from inner spatial guards and calibration splits.

## Fit a registered task

Use [registered inputs](registered_inputs.md) to build all 63 matrix files from the local copies of the study sources.

Copy `configs/assets.tsv` to `assets.tsv` and fill in local paths. Each contributing section needs six rows with columns `section,encoder,scale,path,matrix`. Use embeddings with observation_ids or spot_ids and embeddings. Set matrix to the registered NPZ from [data preparation](data_preparation.md), or a matching canonical H5AD. The latter uses obs/var indices, the layer named in `manifests/layers.json`, obsm/spatial, the obsm entries and zero-based columns or mouse feature IDs in `channels.tsv` and any protein_measured_mask. `domains.json.gz` binds gene axes, training order, platform maps and coordinate precision to the original domains. Coordinate rounding can change nearest-neighbor ties.

```bash
python -m hith.paper A0_16564ff15d30d4 observations.tsv assets.tsv result
```

The runner saves one domain checkpoint per training domain and `pred.npz` with section, spot, protein and pred. It uses only T supervision and internal cross-fitting. It does not read E protein labels for prediction. Use a fresh destination. The public runner was checked on 20 representative tasks with frozen embeddings. The earlier full 1,036-task comparison belongs to the reference implementation.

## Evaluation

Construct native-scale score records using `hith.comparison.records(unit, panel, ids, sections, proteins, truth, measured, predictions)`. Pass a method-to-array dictionary aligned to the same observation and protein axes as truth. For donor weighting use a [verified section registry](analysis.md). Concatenate records to TSV or parquet. Use complete method sets as identified in `examples/panels.tsv`.

```bash
python -m hith.comparison atoms.tsv scores.tsv --weight task
python -m hith.comparison atoms.tsv oof.tsv --weight section --role FULL_SECTION_OOF
python -m hith.comparison atoms.tsv held.tsv --weight donor --registry registry.tsv --role FULL_SECTION_HELDOUT
```

Metrics are PCC, Spearman, RMSE and MAE. The comparison checks method counts, common finite measured positions and position hashes within task, section and protein. Fig. 2a retains metric-specific valid entries across three methods. Fig. 2b requires eight methods valid on all four metrics. Fig. 2c requires six and Fig. 3a requires eight factorial arms. Average entries inside each selected unit first, then average units equally. Avoid pooling errors across heterogeneous scales. The example tables contain display inputs, never fallback predictions or score targets.

## Image memberships

```bash
python -m hith.image_roles observations.tsv image_runs --check-only
python -m hith.image_roles observations.tsv one_image_run --unit A0_013e8f149efa75
```

The [image index](../manifests/image_tasks.tsv) gives the assigned group, training and validation counts, evaluation sections and test counts. The compressed plan stores retained row indices and ordered hashes. The command validates the original axes, joins the external training and validation members to the designated task evaluation subset and rejects overlapping observations. Join by section and ID, preserving unique keys and the confirmed image panel order. These files recover membership only. The exact images, augmentation caches, scales, reference masks and weights remain external. See [comparison design](comparisons.md).

## Recompute from native-scale predictions

Supply a truth NPZ with `section`, `keys`, `proteins`, `y` and Boolean `mask`. Each prediction NPZ must contain the identical ordered keys and proteins and a `pred` matrix. Use globally unique keys and common native reference values. For the published image comparison first restrict to the designated evaluation sections and verified common assay support. Do not substitute predictions for missing methods.

```bash
python -m analysis.predictions example 2a truth.npz atoms.tsv --prediction F111 joint.npz --prediction RNA_ONLY rna.npz --prediction HISTOLOGY_ONLY image.npz
python -m hith.comparison atoms.tsv scores.tsv --weight task
```

For multiple tasks concatenate the per-task files with one header before summarizing. `analysis.benchmark` instead reads the two complete, already matched task tables in `examples/` and checks the method grids against both manifests. Its error reductions use the indicated reference model relative to each row's comparator. The frozen task means alone cannot reconstruct spot-level support or new section-level scores.
