# Reproduce the endpoint analyses

Use the checkout root and install the analysis extra. Analysis inputs are tab-separated except where indicated. Keep local sample keys in a private workspace. Use the public study accessions in [registered inputs](registered_inputs.md) and the source annotations for that study. The repository does not supply donor identity evidence, tissue annotations, deconvolution estimates or fitted models.

## Statistical units

Define a registry with one row per physical section and columns `section, dataset, donor, verified`. Use a unique `dataset::specimen` key for section and explicit true or false flags. Use an empty donor and false for unresolved specimens. Check identities against the study metadata before analysis. Section and donor codes are scoped to dataset. Use one spelling for a physical section throughout. Do not use fold names or biological groups as donor IDs. Do not infer identity from the absence of missing values.

For each metric average finite records within section, sections within donor and donors within the cohort. The output distinguishes input rows, identity-eligible rows and finite records, sections, tasks and donors for each metric. In cross-validation, combine disjoint out-of-fold predictions for a physical map before measuring the map. Include the observed position and section in each key, reject overlapping held-out keys and check for complete coverage. Distinct outer tasks in the benchmark remain separate. Use `hith.statistics.paired` for a difference on identical positions, or pass aligned per-instance differences to `donor_values`. A per-instance best comparator is descriptive. The resampling function expects one difference per donor in sorted order. It computes 4,999 paired percentile draws. It skips interval estimation below three donors.

```bash
python tests/donors.py
python -m analysis.cohorts s3 strata.tsv s3 --registry registry.tsv
python -m analysis.spatial s3/cross.tsv s3/inference.tsv --bootstrap --s3
(cd s3 && python -m visualization.supplement_three)
python -m analysis.cohorts immune hotspots.tsv immune --registry registry.tsv
python -m analysis.cohorts patient endpoints.tsv patients --registry registry.tsv
python -m analysis.cohorts stage composition.tsv stages --registry registry.tsv
python -m analysis.cohorts region maps.tsv regions
```

Supply new output directories. For S3 use the stratified table with section, protein, mapping_status (single), quantile (0.8), task (G02 or G03), endpoint (RNA+ low-Q classification or RNA0 high-Q classification), metric (AUPRC), HiTH, RNA_only, Histology_only and delta_vs_best. The latter subtracts the larger unimodal AUPRC on the same section and protein. Use strict upper and inclusive lower quantiles. The plotting module checks both endpoints against the supplied registry results and recomputes the intervals. Both endpoints must have the same eligible donors. The plot assigns sequential donor aliases. Intermediate tables contain local labels. Keep them private until reviewed.

For patient and immune summaries use paired direction-adjusted gains delta_vs_RNA, delta_vs_Histology and delta_vs_best. The patient table uses task_id, target, protein, metric, grade, section and primary. Register paired patient changes under a single, unique analysis-unit key after computing the within-patient change. The stage command takes the primary fraction errors and model columns above, with S1 or S2 in the section key. It combines technical sections within each patient and stage. Cell fractions must come from a matching reference panel and linked section. Keep measured and inferred fractions on the same scale. Immune comparisons use target `Measured protein hotspot top 20%`, metric AUPRC, source_group (original or new) and immune_group (immune or other curated). Contrast the two classes inside each section before averaging donor values. Region maps use section, protein, spot_id, x, y, truth, hith, rna_only, histology_only and region. Join author-provided annotation tables to the registered positions. Use `analysis.endpoints.dominant` for a strict majority of cell labels per barcode. Unannotated spots are excluded. The region command reports exclusions and region contrasts.

## Transfer

```bash
python -m experiments.routes src.npz train.npz query.npz result --branch F111 --seeds 23 29 31 --check-only
python -m analysis.assemble transfer triples.tsv route_scores.tsv
```

Omit `--check-only` to fit the three human arms for the supplied seeds. Select seeds and cohorts from the experiment design. `RNA_ONLY` transfers only the RNA representation. Each file has a scalar projection identifier, unique dataset-qualified keys and float32 rna and image features projected with the same target-training transform. RNA-only source data may omit image. Supply section and two-column domain arrays for target and query. Training files require y and Boolean mask. Source y is in its own training-only H1 space. Target y is on the observed scale and requires proteins and coordinates. Supply disjoint source, target and query observations. Match biological groups to the route before fitting. M0 trains from scratch. M1 uses a separate source head, equal loss coefficients and one source draw per supervised target row. M2 pretrains on the source and replaces the output layer before fine-tuning. Each branch rebuilds the target cross-fitted experts, kernel predictions and fusion model. Mouse schedules with inner validation and partially overlapping source cohorts require separate preparation. See `examples/routes.tsv` for display labels.

The frozen triple table requires report_contract (MAIN_H1_PTFT_P31_MATCHED), route, source_form, branch, triple_arm, metric, seed, unit, M0, M1, M2, atoms and support_cells. Use common-support scores for each task and seed. The command orients error differences so positive indicates improvement. It retains the raw scores.

## Measurement assistance

```bash
python -m experiments.calibration domain.pt held.npz evaluation.npz measured.npz
python -m experiments.assisted A2_1e611c6a47b8ff sparse 0 measured.npz sparse.npz --paired
```

Use a trusted training checkpoint. The held file contains keys, role (4), protein, section, domain, rna, image, experts (out-of-fold predictions in the fusion coordinate system, rows by proteins by two estimators by two modalities), truth and mask. The evaluation file contains spot, protein, pred, truth and coordinates. Supply globally unique keys for overlap checks. The calibration command reconstructs native residuals. `experiments.calibration.select` ranks candidate anchors using held training residuals. The recorded plans freeze query identities and selections. `--paired` uses the separate matched archive, including fixed reference permutations for five-neighbor interpolation. Regular plans support both inverse-distance and nearest-neighbor controls. Supply only the additional observations allowed by each design. The output common mask is for evaluation.

## Additional diagnostics

```bash
python -m analysis.assemble images atoms.parquet common.tsv
python -m analysis.publication image_summaries.tsv spatial.tsv internal.tsv external.tsv rebuilt
cp examples/diagnostic_4_key.tsv examples/panels.tsv rebuilt/
python -m analysis.diagnostics rebuilt tables.md
```

The images command uses the six-model common score records from [reproduction](reproduction.md). Diagnostics 1 and 2 require task-equal image summaries with scope SIX_MODEL or THREE:method, track H1 or PAPER_ADAPTED, input_analysis ALL_SIGNED_INPUTS, weighting task_equal, support four_metric_common, model, tasks, physical_sections, proteins and the four metric columns. Diagnostic 3 takes matched spatial summaries with k, weighting, scope, input_analysis, endpoint, model, estimate and defined_atoms. Use k=6, physical_section_equal, EIGHT_MODEL_RNA, ALL_SIGNED_INPUTS and Hotspot_IoU10 or Hotspot_IoU20. Diagnostic 4 uses section, fraction, sampler, seed, protein and the same four metric columns. Internal rows use arm and support_sha. External rows use method on previously matched queries. See `analysis/publication.py` for label mappings. Compute differences within matched records, then weight sections equally. Error differences in this table are candidate minus reference.

## Fig. S3 donor sensitivity

The primary registry grouped 47 sections into 23 presumed donors. Four groupings rely on an assumption about distinct specimens from GSE278662. Here `verified` is the historical eligibility field. It does not certify independent identity evidence. Supply the additional Boolean column `conservative` for every section to restrict the sensitivity analysis to 43 sections from 19 documented donors.

```bash
python -m analysis.cohorts s3 strata.tsv s3_documented --registry registry.tsv --cohort documented
python -m analysis.spatial s3_documented/cross.tsv s3_documented/inference.tsv --bootstrap --s3
(cd s3_documented && python -m visualization.supplement_three)
```

Use opaque donor aliases and preserve the original sorted dataset and within-dataset donor order when authorized. Changing the order can change a finite bootstrap interval. Both runs average paired differences within sections, then average sections within donors and give each donor equal weight. The comparison key seeds 4,999 draws with replacement. The eligibility restriction applies to panel c. The descriptive panels a and b retain the full instance set. The RNA-zero interval crosses zero in the documented subset. Keep registry, intermediate tables and donor-level outputs private.
