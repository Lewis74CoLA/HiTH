# From an assay to model input

## Sources

Use the GEO accession links below and download the supplementary matrices, positions, image files and scale factors for the samples in [sources.tsv](../manifests/sources.tsv). Check provider terms and version before use. Extract trusted archives into one directory per section, e.g. `tar -xf study.tar -C raw` after inspecting `tar -tf study.tar`. TSV and MTX readers also accept gzip. Keep original barcodes, suffixes, feature order and case. A section named `study::sample` maps to `raw/study/sample/`. Native file names and optional alternative locations are described in the reproduction guide.

| Source | Sections | Inputs and adapter |
|---|---:|---|
| [GSE263079](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263079) | 16 | One combined MTX per biological section. Split gene and antibody rows. Include controls in CLR before discarding them. |
| [GSE278662](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE278662) | 4 | Visium, CLR including controls |
| [GSE289326](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE289326) | 13 | Visium, remove controls before CLR |
| [GSE322883](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE322883) | 3 | Visium, CLR after control removal, section standardization and clipping for paper rows |
| [10x Genomics](https://www.10xgenomics.com/datasets) | 4 | Visium CytAssist gene and protein expression. Match breast, glioblastoma and both tonsils by barcode digest. Use the native filtered H5 and spatial directory. |
| [GSE237183](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE237183), [associated files](https://zenodo.org/records/8105466) | 9 | Visium plus CODEX. Supply the pseudospots CSV produced by scripts/prepare_pseudospots.R for the historical workflow. |
| [GSE304749](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304749) | 3 | Visium MTX plus `pla` pair-by-barcode TSV. The adapter remaps pair labels, sums both endpoints and removes controls. |
| [GSE308167](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE308167) | 3 | Human DBiT. See the [first](https://doi.org/10.5281/zenodo.17153112) and [second](https://doi.org/10.5281/zenodo.17153187) companion deposits. `format=dbit` takes `matrix` spot-by-gene TSV, `codex` cell CSV with spotname and `markers`, and `registered` ID coordinates. |
| [GSE198353](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE198353), [GSE263333](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263333) | 2 each | Mouse. Use Visium H5 for joint assays or `format=paired` with separate `rna` and `antibody` triples [matrix, barcodes, features] in MTX/TSV order, plus `registered`. Match feature IDs. |
| Duchini et al., UnumLocalia | 4 | Obtain the matching [UnumLocalia data](https://doi.org/10.5281/zenodo.21713660) including Xenium, COMET and independent H&E core folders from the authors' release. For `format=xenium` provide `cells` CSV, `transcripts` parquet, cell-aligned `comet` CSV and `he_matrix` 3×3 CSV. Use only the independent H&E image. Check the release and registration frame against the study before use. |

GSE213264 contributed to separate mouse RNA work. Its image registration was unresolved and it has no task in this multimodal manifest.

The 14 GSE289326 series entries include P1-S1 (GSM8789203), outside the benchmark after the spatial fold check. P4-S1 contributes eight folds to the benchmark and is excluded from the 12-section complete-coverage tissue analysis. The two 10x CytAssist breast and glioblastoma image inputs are DAPI-only. See the [transfer protocol](supplementary.md) for the additional mouse source.

## Build one section

Save this example as `section.json`. Paths are relative to the working directory. Registered TSVs use columns `id,x,y` in image pixels. The x axis follows columns and y follows rows. For standard full-resolution Visium positions, omit `scalefactors` when using the full image. Include the JSON for hires. Avoid double scaling.

```json
{"format":"visium","platform":"Visium","section":"visium_cytAssist_four::tonsil",
 "matrix":"raw/visium_cytAssist_four/tonsil/filtered_feature_bc_matrix.h5",
 "positions":"raw/visium_cytAssist_four/tonsil/spatial/tissue_positions.csv",
 "scalefactors":"raw/visium_cytAssist_four/tonsil/spatial/scalefactors_json.json",
 "paper_rows":true}
```

```bash
python -m hith.datasets section.json section.npz
```

For a new assay set `paper_rows` to false, apply your own documented QC, and use a unique section name. Supply `query:true` for unlabeled Visium inputs. MTX inputs also require `barcodes` and `features` paths. The command exports CSR counts, an optional masked protein block and `section.points.tsv`. Check ID uniqueness, nonnegative counts, finite coordinates, spot overlays and modality-specific orientation. Missing measurements are represented by a false mask.

[Visium configurations](../configs/visium.json) give individual runnable records for 40 historical sections. Extract one JSON object. The paths assume flattened per-section directories. `paper_registration` takes the original full-resolution positions without manual scaling, applies the frozen affine map and floating-point residuals and checks the exact resulting pixel digest. Both input axes and the historical subset are checked. See [registered inputs](registered_inputs.md) for all 63 sections, including the R step for the nine CODEX sections. The 23 additional records are in [other assays](../configs/other_assays.json).

## Frozen image features

Obtain CTransPath from [TransPath](https://github.com/Xiyue-Wang/TransPath) and [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) under the providers' terms. Use the original PyTorch weights. Check dimensions, crop lengths and padding against [image scales](../manifests/image_scales.tsv). For illustration, set WIDTH and HEIGHT to the actual source dimensions. The crop sizes below are examples only.

```bash
python -m hith.extract image.png section.points.tsv ctranspath.pth features --encoder CTransPath --size "$WIDTH" "$HEIGHT" --crops 20 59 196 --padding reflect
python -m hith.extract image.png section.points.tsv pytorch_model.bin features --encoder H-Optimus-0 --size "$WIDTH" "$HEIGHT" --crops 20 59 196 --padding reflect
```

Add `"embeddings":"features"` to the JSON and rerun `python -m hith.datasets section.json paired.npz`. The loader joins S1, S2 and S3 by ID for each encoder. Retain full scale order. Training fits image projections separately. For each new image, weight or registration version use a fresh directory. Some historical inputs are low resolution, grayscale, DAPI-only or of uncertain stain or scale. A relative field of view does not establish a physical length.
