# Additional experiments

## Ablations

Run `python -m hith.paper UNIT observations.tsv assets.tsv result --arm RNA_ONLY`. Other arms are HISTOLOGY_ONLY, MLP_ONLY, SK_ONLY and F000 through F111 (SSR, HR and BRC bits). The default is F111. For each separate output choose `--view FULL`, CTP32, CTP64, HOPT32, HOPT64, S1, S2, S3, S1_S2, S1_S3, S2_S3 or SHUFFLED. The last preserves singleton positions during feature assignment. For the study comparison exclude the four nonpermutable test spots (one per affected task) before scoring on common support. Retain the four tasks. This evaluation filter is separate from the fit command. For Fig. 3d compare F111 and Z_F111 in the frozen component table. The z-score control has a separate single-domain runner.

```bash
python -m experiments.zscore train_projected.npz query_projected.npz z_predictions.npz
```

Use float32 `rna` and `image` projections fitted on subset 0, a matching scalar `projection` ID and `section` and globally unique `keys` on both sides. Supply training `coordinates`, `proteins`, `y` and `mask` on the registered eligible panel. Use an unlabeled query. The runner fits separate measured-entry population moments for each cross-fit, the head and the full refit. It requires at least ten measured observations per channel in each fit bank and in subset 3. It does not reconstruct historical domain routing or panel selection. The published comparison uses the archived task scores. External RNA methods have their own [target settings](benchmarks.md).

## Transfer and partial measurements

```bash
python -m experiments.transfer source.npz target.npz transfer.npz --draw 80
python -m experiments.assisted A2_9a3d6084b2554f anchor 0 measured.npz anchor.npz
python -m experiments.assisted A2_9a3d6084b2554f sparse 0 measured.npz sparse.npz
```

For transfer provide aligned projected x, transformed y, mask, keys and roles (train or test) per domain. Use disjoint biological groups appropriate to the route. The command compares target-only, joint training and a source-pretrained MLP with target fine-tuning. It covers the expert component. Full cross-tissue route preparation and fusion require additional data.

For assisted prediction start from the paper output spot, protein and pred arrays in E order. Supply aligned truth and coordinates. Anchor calibration also needs held_residuals in panel order and held_role equal to 4 for held training rows. `manifests/measurement.json.gz` contains the anchor and sparse plans for six tasks, indexed from zero. Anchor residuals and sparse KNN or inverse-distance corrections use additional measurements. Keep evaluation rows or channels separate from reference measurements. Output includes model predictions, common support and scores.

## Unmeasured channels

```bash
python -m experiments.tonsil tonsil assets.tsv observations.tsv B2_01ff65c25cb8a2/domain_0.pt filtered_feature_bc_matrix.h5 case
python -m analysis.tonsil marker_inputs adjusted.tsv
```

Repeat with tonsil_add and its own native H5 and destination. Obtain the projection checkpoint from the indicated B2 task. The optional `--frozen` argument requires a trusted fitted tuple. Neither native tonsil panel contains Galectin-3 (MAC2/LGALS3) or TOX. The three human GSE308167 source sections contribute via an explicit union mask. GSM9239733 supplies MAC2 and GSM9239732 supplies TOX. Save per-source support alongside the predictions. Assess spatial associations with measured reference markers. There is no direct target-section ground truth for these two proteins.

The marker analysis expects tonsil_adjustment.npz and tonsil_add_adjustment.npz with predicted P, predicted names p, measured M, panel and adjustment covariates base as used in `analysis/tonsil.py`. It reports rank associations and reference-level changes across prediction groups.

## Spatial evaluation

```bash
python -m analysis.spatial maps.tsv statistics.tsv
python -m analysis.spatial cross.tsv donors.tsv --bootstrap --s3
```

Supply section, protein, key, x, y, truth and pred. Optional umi, region, marker_* and fraction_* columns support transcript detection strata, tissue regions, marker co-enrichment and cell fractions. The graph and endpoint modules compute neighborhood statistics, Moran's I, Geary's C, hotspot overlap, average precision and boundary F1. Provide external annotations with a documented origin. The donor table uses endpoint, dataset, donor, verified, section and paired delta. See the [analysis guide](analysis.md). Bootstrap samples donors after averaging within sections. The S3 option selects the single-gene 0.8 AUPRC comparison seeds and omits a test against the selected best baseline. Omit it for general endpoints.
