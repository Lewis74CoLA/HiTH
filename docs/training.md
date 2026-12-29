# Train on paired samples

Run `python -m hith.workflow train paired.npz model.pt --seed 23 --arm F111` after [data preparation](data_preparation.md). Use training observations only. The training process uses internal spatial splits, cross-fitted experts, full-training refits and a validation-selected fusion head. Reference settings are documented in `configs/paper_reproduction.json`. The counts workflow takes the seed and arm directly. It does not interpret arbitrary JSON overrides.

## NPZ schema

Use Unicode labels and numeric arrays without pickled objects. N is the number of observations. G and P are the numbers of genes and proteins.

| Key | Shape and meaning |
|---|---|
| keys, section | N unique observation keys and N physical section names |
| domain | N × 2, study and platform-assay, constant per section |
| coordinates | N × 2 registered x and y |
| genes, counts | G unique IDs and N × G raw counts. Alternatively supply CSR data, indices and indptr. |
| ctranspath, optimus | Two N-row feature matrices. Concatenate S1, S2, S3 in that order within each encoder. |
| proteins, y, mask | P ordered names, N × P native assay targets, N × P Boolean measurement indicators |

For multiple sections, establish a common RNA axis before stacking counts. Keep the original library denominator. Match feature IDs before collapsing aliases. The dedicated paper runner handles mouse and cross-assay column maps. Use `hith.preprocessing.union(y, mask, proteins, panel)` for each section with a shared ordered panel. Absent channels stay masked even when other sections measure them. Check support in the training subsets. Some proteins can remain unsupported.

Counts are library normalized and log transformed. HVG selection and RNA and image projections use the designated fitting subset. H1 parameters are fitted inside the applicable training roles. The checkpoint contains the fitted projections, gene order, model, target transforms and panel. The head saves improvements starting in epoch 1. Stopping becomes eligible in epoch 6, with patience 4 and a 40-epoch cap.

## Batch execution

```bash
python scripts/batch.py examples/jobs.tsv
```

Run after creating the demo inputs. Rows use `mode=counts`. Checkpoint paths in prediction rows must refer to trusted files. A completed output and matching receipt allow a restart. Change output directories when changing the software version. For already projected data see `python -m hith --help`.

## Inner spatial roles

Subset 0 supplies feature fitting. Experts trained on 0 + 2 predict subset 1 and those trained on 0 + 1 predict subset 2. The fusion training scale uses 1 and 2. Subset 3 selects the head. Subset 4 supplies held residuals for anchor analyses and is masked for head fitting and selection. All eligible rows of the applicable training domain enter the final base refit, including subset 4 and spatial guard rows. Use the outer evaluation set for performance estimates.

New count-workflow bundles store hashes of training keys and check for overlap at prediction time. Older bundles lack this check. Maintain disjoint, globally unique observation IDs independently. Keep checkpoints private. The model requires sufficient spatial extent and sample counts for the inner split. Inspect `hith.features.split` if a small domain fails the spatial guards.
