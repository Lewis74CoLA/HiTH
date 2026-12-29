# Supplementary analyses

Use Python 3.11 and install `.[analysis]`. Run commands from the checkout root. Work with unrounded values and use the display copies for manuscript comparisons.

```bash
python -m analysis.supplementary_tables --config configs/supplementary_tables.json --output outputs/tables
python -m visualization.comparisons examples outputs/comparisons.pdf
python -m visualization.supplement_one examples outputs/Supplementary_FigS1.pdf
python -m analysis.tissue summary examples outputs/tissue.tsv
python -m visualization.supplement_two outputs/tissue.tsv outputs/Supplementary_FigS2.pdf
```

## Tables

Each `Table_S*.tsv` has a display copy, rounded only on export. Inputs are frozen study summaries. The display order is configurable for method comparisons. F111 denotes HiTH.

|Table|Support and calculation|
|---|---|
|S1|Select one unimodal arm per task by higher validation PCC (710 RNA, 326 image). Pool test PCC sums and counts by task or physical section on metric-specific support, then average the resulting 1,036 or 63 means equally. Divide the difference in means by the selected baseline mean for relative gain.|
|S2|Use records finite on all four metrics for all eight models. Average within each of 63 sections, then across sections. Count strict PCC and MAE wins for HiTH against each method separately. HiTH uses H1 and RNA baselines use training-only z-scores.|
|S3|Six methods on 541 tasks across 41 sections, primary H1 track.|
|S4|Mean absolute error for Moran's I and Geary's C, and hotspot IoU at 10% and 20%. Use the k=6 eight-model spatial summary with equal physical-section weights. Consult `spatial_summary.tsv` for endpoint-specific valid counts. See `Table_S4_support.tsv` for the 999 graph tasks and 989 and 997 valid hotspot tasks.|
|S5|Matched PCC for target-only (M0), joint training (M1) and source pretraining followed by target fine-tuning (M2). Average balanced task and seed pairs separately for every direction, source set, branch and schedule.|
|S6|Paired PCC change M2 minus M0 for the same-donor B1 to A1 route only. The companion file `Table_S6_channels.tsv` uses frozen channel means and sign proportions. Report 28 channels in thousandths of PCC. Two arms cover 13 tasks and three arms cover 10, each with three seeds. Count positive means separately from stability (at least 80% positive or at least 80% negative).|
|S7|Count unique registered task IDs by split family and species, including the human tissue holdouts.|

`matched_tasks.tsv` stores means of section-protein records within task. Rebuild them using `hith.comparison.matched` on per-model scores with the same support hashes and cell counts, then group by panel, unit and model and average each finite metric. Panel 2a permits metric-specific missingness. Panels 2b and 2c restrict scores to common finite four-metric records. `panels.tsv` independently checks the equal-task means. For S1 use validation.tsv and section_pcc.tsv from panel 2a. For S2 group panel 2b records by section and method before averaging, as in rna_sections.tsv. The spatial input starts at section-weighted summary estimates. Transfer starts at matched task-seed records. The table command never fits a model or reads a paper.

## Fig. S1 · Transfer

The comparison plot includes aggregated route and protein contrasts. [Route settings](../configs/transfer_routes.tsv) list the observed branches, directions, task counts and actual seeds. H18 compares regions from one donor. D1 belongs to a different donor. Human liver routes use the archived specimen labels. Consult the [donor analysis](analysis.md) before treating sections as independent.

For disjoint source and target cohorts prepare training and unlabeled query NPZs as in [training](training.md), including both feature blocks. Use dataset-qualified keys, native masked labels and unique gene symbols. Prepare aliases upstream if feature IDs differ. Only the target training split fits the projection. Source fitting uses its own H1 transform. Require at least 80% shared target HVGs and at least 256 matches or all HVGs for smaller panels.

```bash
python -m experiments.prepare_transfer source.npz target.npz query.npz projected
python -m experiments.routes projected/source.npz projected/target.npz projected/query.npz result --branch F111 --seeds 23 29 31 --check-only
python -m experiments.mouse_transfer mouse.npz schedule.npz --route M02
```

For Fig. S1d the source is [GSE213264](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE213264) (spleen alone or spleen, kidney, intestine and colon). This is an additional transfer source outside the benchmark. The targets are GSE198353 spleen replicates 1 and 2 for M02 and M03. The source provides RNA transfer data. The joint target branch uses target images.

Mouse inputs contain scalar `unit`, unique string `keys`, Boolean `fit` and row-by-protein `observed`, and eligible disjoint `source_fit_keys`. Use the frozen role roster and exclude section overlap before preparing inputs. The planner selects inner validation rows by the original key hash. The [matched protocol](../configs/mouse_transfer.json) records excluded tasks and full-source reference counts. CM matches compute. UEM scales M1 draws and source loss by the subset fraction and makes one unique pass per M2 pretraining epoch. The planner outputs masks and JSON budgets. Replaying the original GPU optimizer, source overlap policies and frozen expert banks requires the historical runtime. The disjoint human example and mouse planner cover preparation and checks, without establishing numerical training equivalence.

## Fig. S2 · Tissue composition and architecture

The summary reads one row per historical test, section, marker set and target. The first part of the historical test identifier is a source key. Each row compares the joint score with the better unimodal score on identical support. Positive gain denotes higher average precision or lower error. Report wins per record. This descriptive count does not estimate independent patient effects. The groups cover breast immune markers, combined markers, broad components, PD-1, immune co-enrichment, vascular profiles and regional enrichment. Detailed bin errors for ZH916T1 reproduce the root mean square of bin errors divided by the stored scale.

For spot-level reconstruction supply one held-out section as Parquet with `section, spot_id, protein, outer_unit_id, graph_index, x, y, truth, hith, rna_only, histology_only`. Use the same observed assay space and spatial coordinates throughout. Get the breast panel from GSE289326, brain markers from GSE263079 and glioblastoma CODEX and cell labels from [GSE237183 and its linked release](data_preparation.md). Use `analysis.endpoints.dominant` to reduce cell labels by strict majority when reproducing an annotation join. Region Parquet requires one `ivy_class` per `section, spot_id`. Exclude unmatched regions from restricted analyses.

```bash
python -m analysis.tissue composition breast.parquet fractions.tsv
python -m analysis.tissue pair brain.parquet immune.tsv --markers PDCD1 CD8A
python -m analysis.tissue pair gbm.parquet roi.tsv --annotations labels.parquet --region infiltrating --markers NEUN CD8
```

Component estimates use a fixed 19-marker, six-column design with positive centered ranks and ridge-regularized nonnegative least squares. Unassigned mass is reported separately. Components are marker proxies. A cell-type reference is unnecessary for that endpoint. For other reference-based analyses supply matched cell-by-marker measurements and curated cell types separately. Pair analysis restricts the region first, joins on observation and fold, then averages the second marker over self and up to six neighbors within 1.6 median pitches. Use `--symmetric` to smooth both. Evaluate the smaller percentile rank against joint upper-quintile enrichment. External masks, cell positions, tissue images, reference profiles and manual layouts are outside this package. The summary pipeline uses frozen metrics when the upstream map or annotation process is unavailable.

### Rebuild the score ledger

Run `python -m analysis.tissue_maps inputs rebuilt.tsv --recovery recovery.tsv` with the files below. Only the test, section, marker, target and metric columns of the design select the requested comparisons. Each output is computed from held-out maps. Use a separate copy of the examples directory and replace its tissue scores with the regenerated file to rerun the summary. The optional recovery file counts measured upper-quintile positives unique to one unimodal call and those recovered by HiTH. Calls use strict score thresholds at the quantile corresponding to the measured prevalence. This covers the selected historical records, without reconstructing the original discovery and selection process.

|Local path under inputs|Source and columns|
|---|---|
|oof/STUDY__SAMPLE.parquet|One file per section in the long format above. Replace the double colon by two underscores.|
|annotations.parquet|CODEX majority labels as above.|
|geometry.parquet|GSE237183 registered section, spot_id, pathology and cd31_otsu_distance_um to Otsu-positive structures. Exclude spots labelled outside entire_tumor for this profile.|
|members.csv|Cell-to-spot membership for the same study with sample_id, codex_sample_id, barcode, spot_x and spot_y. Use the same registered pixel coordinate system as the vascular cells.|
|vessels.tsv|Author-labelled vascular cells with sample, aligned_x and aligned_y. Distances use the median nearest-spot pitch.|
|proxy.parquet|GSE263079 section, spot_id, aif1_rna on shared marker support. Nonmissing AIF1 defines eligibility for the symmetric comparison.|

For multimarker endpoints the measured label requires at least half the markers above their 80th percentiles. Average rank is the score. For distance profiles use bins with at least ten observations. Normalize profile RMSE by the larger of the measured IQR and population standard deviation. Inputs depend on external primary measurements, derived spatial geometry and study annotations whose redistribution has not been cleared.

## Fig. S3 · Transcript detection

Use the [cohort commands](analysis.md) and provide the section registry independently. The historical 47-section inference includes four GSE278662 specimens as separate donors on indirect evidence. Include a sensitivity analysis excluding them. [GSE304749](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304749) explicitly groups A1 and B1 together and separates D1. Recompute each endpoint using `--s3`. For the restricted analysis, copy the registry and set `verified=false` for the four GSE278662 rows. Keep all sections in the input table. Run the same commands with this registry and a fresh output directory for a separate plot. Only the donor panel changes.
