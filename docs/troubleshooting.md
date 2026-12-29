# Troubleshooting

- **Module missing.** Activate the environment, install this checkout with the required extras and inspect `python -I -c 'import hith; print(hith.__file__)'`. Remove stale editable installations.
- **Wrong identity or registration.** Compare assay version, barcode suffixes, section identity, input files and pixel frames. Never regenerate a supposedly equivalent random fold. Check the raw antibody and gene orders.
- **Missing HVGs or ambiguous proteins.** Align by stable identifiers and review aliases. Blind zero filling changes predictions.
- **Undefined correlation.** Check measured support, constant channels and finite predictions. Preserve missing scores.
- **Different numerical results.** Compare row order, array strides, projection input order, pixel precision and BLAS thread count. Encoder batch size and float16 storage matter.
- **Image mismatch.** Check the actual source size, padding and bit depth. Do not silently mix a corrected image with historical caches. Use a new destination after any change.
- **Out of memory.** Process one task at a time. Keep counts sparse. Reduce encoder batch size only for exploratory work and record the change.
- **Untrusted files.** Checkpoint loading may execute Python code. Only load weights and run upstream repositories from trusted sources.
