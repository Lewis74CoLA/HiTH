# What the paper comparisons measure

## Evaluation units

Each registered task has one vote within its comparison, including tasks whose observations recur under other designs. The 1,036 tasks are correlated. They do not represent 1,036 independent biological samples. Whole-section out-of-fold maps combine disjoint held-out positions before map-level scoring. Averages over sections, proteins, tasks and donors answer different questions.

The three-method modality comparison uses metric-specific support. The RNA, image and factorial comparisons use complete four-metric support across eight, six and eight models, respectively. This explains why the same predictor has different mean PCC values in Fig. 2a and 2b. For errors use `100 × (comparator − HiTH) / comparator` on unrounded means. Absolute error also depends on assay units. The complete fusion model ranks first for MAE and second for RMSE under task weighting.

## Fitting and selection

HiTH fits each applicable measurement domain separately. Its outer training set supplies inner spatial splits. The full refit uses every eligible training row in that domain. A shared gene axis or an eligibility rule based on measured channels can use panel metadata. This differs from learning numerical transforms or supervising on protein abundances.

RNA comparators pool the scheduled training rows and apply per-protein measurement masks and training-only z-scores. The six iterative methods use outer validation for selection. scLinear fits directly. DGAT, DPAS-Graph, NicheTrans and STProtein can propagate covariate information across a within-section graph that includes test positions. Within-section spatial cross-validation also allows nearby image crops to overlap.

| Design | Interpretation |
|---|---|
| Unified, A1, A2 | Within-section spatial CV, within-dataset multisection CV and whole-section holdout |
| B1 | Of 140 tasks, 70 have one dataset and 70 have multiple datasets. HiTH combines evaluation records from separate domain fits. RNA comparators pool sources in the latter 70. |
| B2 | Of 98 whole-section holdouts, 90 include target-dataset training supervision. Of the remaining eight, two include target-dataset validation labels for iterative comparators. |
| B3-S, B3-R | Hold out datasets within strict or relaxed tissue definitions. These 12 tasks contribute to overall scores and are outside the five designs shown in Fig. 2e. |

## Image comparison

The four image methods reuse 30 training and validation groups. Their training rows differ from HiTH in all 541 tasks. In 398 within-section CV tasks HiTH uses other locations on the test section and image comparators hold out the section. In 72 multisection CV tasks only the designated subset of evaluation sections contributes. The six-model evaluation also requires compatible references, common finite predictions and defined metrics. In the historical reference check the absolute tolerance was 0.00002. The eligible set therefore depends on outputs.

Image checkpoints use separate validation data. For MIPHEI-ViT, earlier test results were available before a revised training schedule was evaluated for six groups covering 75 tasks. Treat those comparisons as exploratory. The results describe complete prediction workflows under these conditions. They cannot isolate architectural effects or establish generalization to previously unseen datasets.

## Reference scales

For GSE237183, channel standardization follows within-section aggregation and log1p. For GSE322883 it follows the centered log-ratio transform with subsequent clipping. These upstream reference scales were defined before outer splitting. Within-section training values can therefore depend indirectly on test-section protein statistics. This affects 170 RNA comparison tasks and the HiTH and companion unimodal inputs in 142 image comparison tasks. Training-only H1 or z-score fitting later in the pipeline preserves that dependence. Historical reference-scale analyses cannot establish performance for raw measurements standardized entirely inside a training split.
