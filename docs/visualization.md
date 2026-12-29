# Figures and supplementary tables

Run from the repository root after installing the analysis extra.

```bash
python -m visualization.comparisons examples plots.pdf
python -m analysis.diagnostics examples tables.md
```

The PDF plots the comparison summaries for Fig. 2a–c and 3a and the transfer contrasts for Supplementary Fig. S1 (panels a–e). This is a new layout. The Markdown file renders the supplied aggregate values for Diagnostics 1–4 and checks the HiTH row against the strict image comparison at displayed precision. These commands work without raw data. They do not derive every aggregate from predictions.

For the original figure layout obtain authorized copies of the component artwork, tissue rasters, ROI coordinates, panel summaries and reference files. `configs/figure_inputs.tsv` lists the external workspace inputs and digests. Use only a separate, disposable work directory. `bash visualization/render.sh WORK` builds panels and figures in WORK, followed by revisions to Figs. 2, 4 and 5 in revision/. The rendering code uses local helper modules from visualization/. Schematic artwork and editorial positioning in Fig. 1 require the original vector sources. Run `schematic.py` separately from a directory containing the corresponding source/ artwork and QA/ folder.

For S3 use the [donor workflow](analysis.md). For S2 and Tables S1–S7 see [supplementary analyses](supplementary.md). Fig. S1 shows gains over target-only training. Panel d uses equal steps and Table S5 additionally includes matched coverage.

## Panel index and summary plots

The [panel index](../configs/figure_panels.tsv) follows the article and supplement PDF page order. Paths in the external asset manifest retain the original filenames for digest verification. Asset numbers can differ from final panel numbers.

```bash
python -m analysis.benchmark examples outputs/summary.tsv
python -m visualization.results outputs/summary.tsv examples outputs/results.pdf
```

The second PDF shows the species and design breakdowns for Fig. 2d–e, the scale, shuffle and transformation comparisons for Fig. 3b–d, additional encoder and regressor comparisons, Fig. 4a–d and Fig. 5c,e,f. The last two groups use frozen assistance and marker summaries. Fig. 4a and 4b use different query designs. For Fig. 5 the two section labels follow the order `tonsil` and `tonsil_add`. See [experiments](experiments.md) for raw inputs. Fig. 1, the field-of-view illustration, tissue maps in 2f, 3e, 4e, 5b and 5d, and the workflow drawing in 5a require external artwork or images. Replaying original layouts also requires the external vector and raster assets, fonts and image-processing dependencies. A successful layout run does not establish new anatomical registration or redraw manual components.
