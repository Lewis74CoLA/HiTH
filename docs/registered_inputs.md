# Historical input reconstruction

Exact paper registration and fitting require the [optional registration files](external_resources.md). The roster and membership checks work separately.

The configuration files specify source basenames and every section. Download the study files in the [source guide](data_preparation.md). Unpack the archives and stage inputs under `raw/STUDY/SAMPLE/`. Preserve compressed extensions shown in the configuration. To use a different directory layout, edit copies of the two JSON arrays and pass both files to `scripts/prepare.py --configs`. Paths are resolved from the working directory. The roster command can use a separate two-column path manifest.

| Section collection | Files to prepare |
|---|---|
| 40 Visium and CytAssist sections | [Visium records](../configs/visium.json). Keep the exact primary GSM per biological replicate, original feature order and native full-resolution positions. |
| GSE304749 | From GSE304749_RAW.tar take the combined MTX inputs, positions and paired PLA count files GSM9156300, GSM9156303 and GSM9156305 for A1, B1 and D1. |
| GSE237183 | Use the nine matching Visium outputs from Inputs/general/GBM_data and the authors' Inputs/Codex RDS files. Run the R command below once. |
| GSE308167 | Extract the human expression TSV and aligned in-spot CODEX CSV. Use the marker lists in the configuration. The third section restricts gene mapping to simple transcript features. Pixel centers use the registered DBiT grid. |
| GSE198353 | Spleen replicates 1 and 2, feature H5 and corresponding spatial positions. |
| GSE263333 | ME13_20um and 5M_20um paired MTX files. Place protein files in antibody/ and the matched spatial positions in the section directory. |
| Duchini et al. | For each core use UnumLocalia xenium/cells.csv and transcripts.parquet, he/matrix_he.csv and the corresponding Cell_quantifications CSV. The native cell table links the assays. The intensity columns exclude DAPI. |

[Other assay records](../configs/other_assays.json) contain the 23 corresponding input specifications. For GSE237183 use R with data.table and RANN. The tested versions were R 4.1.2, data.table 1.17.8 and RANN 2.6.2. Use only trusted RDS inputs. The R program checks the supplied reference assignment, retains T and B cells in the analysis, averages raw marker intensities within matched spots and uses log1p followed by within-section sample standard deviation scaling.

```bash
Rscript --vanilla scripts/prepare_pseudospots.R Inputs/Codex pseudospots
python scripts/prepare.py --section GSE237183_zenodo8105466::ZH1007inf
```

For a section that does not require CODEX pseudospots, run the Python command directly. To prepare all sections omit the section option and use a fresh output directory. Outputs are `matrices/STUDY/SAMPLE.npz` and a registered points TSV. Each section uses a frozen filtered axis, feature and antibody maps, and a checked registration derived from the historical pixel centers. These reproduce the original coordinates, without providing an independent anatomical validation. The study's full-resolution and hires frames differ. Use [image scales](../manifests/image_scales.tsv) when extracting features.

Each of the 63 local source sets was compared with its reference after filtering. The comparison checks counts, gene and protein order, measured targets in float32, masks and pixel centers. This validation starts with the released assay and aligned annotation files. It does not regenerate primary sequencing or vendor registrations, establish rights to the annotations or verify a fresh download. The exact benchmark uses the historical floating-point feature caches.
